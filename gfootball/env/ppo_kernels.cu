// The kernels of ppo_kernels.py, compiled at run time by NVRTC (sizes are
// defined there).  Rows are in time order: row t * segments + i is step t of
// the minibatch's segment i, which is segment index[i] of the rollout.

#define LANES 32
#define ALL 0xffffffffu
#define EACH(m, count) _Pragma("unroll") for (int m = 0; m < count; ++m)

__device__ __forceinline__ float sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// One step of the LSTM, a thread per row and unit.  `gates` holds the gates'
// inputs from the observations and `recurrent` those from the memory; the
// gates replace the former.  `hidden` is the output and `squashed` tanh of
// the cell; the memory the next step starts from (before_*) is zero where an
// episode starts.
extern "C" __global__ void lstm_forward(
    float* gates, const float* recurrent, const float* cell_before,
    float* hidden, float* squashed, float* hidden_next, float* cell_next,
    const unsigned char* starts, const long long* index, int step) {
  const int row = blockIdx.x, unit = threadIdx.x, at = row * UNITS + unit;
  float gate[4];
  EACH(g, 4) gate[g] = gates[(row * 4 + g) * UNITS + unit] +
      recurrent[(row * 4 + g) * UNITS + unit];
  const float before = cell_before[at];
  gate[0] = sigmoid(gate[0]);
  gate[1] = sigmoid(gate[1]);
  gate[2] = tanhf(gate[2]);
  gate[3] = sigmoid(gate[3]);
  const float cell = gate[1] * before + gate[0] * gate[2];
  const float bounded = tanhf(cell);
  EACH(g, 4) gates[(row * 4 + g) * UNITS + unit] = gate[g];
  hidden[at] = gate[3] * bounded;
  squashed[at] = bounded;
  if (step + 1 < HORIZON) {
    const bool start = starts[index[row] * HORIZON + step + 1];
    hidden_next[at] = start ? 0.0f : gate[3] * bounded;
    cell_next[at] = start ? 0.0f : cell;
  }
}

// And back: the gradient of the gates' inputs replaces the gates.
// `recurrent_grad` and `cell_grad` are the gradients of the memory the next
// step started from; the latter becomes this step's.
extern "C" __global__ void lstm_backward(
    float* gates, const float* squashed, const float* cell_before,
    const float* hidden_grad, const float* recurrent_grad, float* cell_grad,
    const unsigned char* starts, const long long* index, int step) {
  const int row = blockIdx.x, unit = threadIdx.x, at = row * UNITS + unit;
  float gate[4];
  EACH(g, 4) gate[g] = gates[(row * 4 + g) * UNITS + unit];
  const float before = cell_before[at], bounded = squashed[at];
  float dh = hidden_grad[at], dc = 0.0f;
  if (step + 1 < HORIZON && !starts[index[row] * HORIZON + step + 1]) {
    dh += recurrent_grad[at];
    dc = cell_grad[at];
  }
  dc += dh * gate[3] * (1.0f - bounded * bounded);
  cell_grad[at] = dc * gate[1];
  const float grad[4] = {
      dc * gate[2] * gate[0] * (1.0f - gate[0]),
      dc * before * gate[1] * (1.0f - gate[1]),
      dc * gate[0] * (1.0f - gate[2] * gate[2]),
      dh * bounded * gate[3] * (1.0f - gate[3])};
  EACH(g, 4) gates[(row * 4 + g) * UNITS + unit] = grad[g];
}

// Adds up x[0..2] of all threads of the block; everyone gets the sums.
__device__ __forceinline__ void block_sum(double* x, double (*shared)[3]) {
  EACH(k, 3) shared[threadIdx.x][k] = x[k];
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step /= 2) {
    if (threadIdx.x < step) EACH(k, 3) shared[threadIdx.x][k] += shared[threadIdx.x + step][k];
    __syncthreads();
  }
  EACH(k, 3) x[k] = shared[0][k];
  __syncthreads();
}

// (number of trainable steps, mean and standard deviation of their
// advantages) over the minibatch; one block.
extern "C" __global__ void advantage_statistics(
    const float* weight, const float* advantages, const long long* index,
    float* statistics, int segments) {
  __shared__ double shared[256][3];
  double x[3] = {0, 0, 0};
  for (int i = threadIdx.x; i < segments; i += blockDim.x) {
    for (int t = 0; t < HORIZON; ++t) {
      const long long at = index[i] * HORIZON + t;
      x[0] += weight[at];
      x[1] += (double)weight[at] * advantages[at];
    }
  }
  block_sum(x, shared);
  const double count = x[0], shown = fmax(count, 1.0), mean = x[1] / shown;
  x[0] = x[1] = x[2] = 0;
  for (int i = threadIdx.x; i < segments; i += blockDim.x) {
    for (int t = 0; t < HORIZON; ++t) {
      const long long at = index[i] * HORIZON + t;
      const double apart = advantages[at] - mean;
      x[0] += weight[at] * apart * apart;
    }
  }
  block_sum(x, shared);
  if (threadIdx.x == 0) {
    statistics[0] = count;
    statistics[1] = mean;
    statistics[2] = fmax(sqrt(x[0] / shown), 1e-8);
  }
}

template <int N>
__device__ __forceinline__ void warp_sum(float* x) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2) {
    EACH(n, N) x[n] += __shfl_xor_sync(ALL, x[n], step);
  }
}

// PpoUpdate's loss for one row per warp.  `outputs` are the scores of the
// choices (the first DIRECTIONS of them one choice, the others another) and
// the value; the loss's gradient replaces them.  `parts` gets the row's
// share of each statistic (PpoUpdate.LOSS_NAMES).
extern "C" __global__ void ppo_loss(
    float* outputs, const float* acting, const ACTION* actions,
    const float* logprobs, const float* old_values, const float* advantages,
    const float* returns, const float* weight, const long long* index,
    const float* statistics, const float* uniform_kl_weight, float* parts,
    int segments) {
  enum { MINE = (CHOICES + LANES - 1) / LANES, GROUPS = 1 + (DIRECTIONS < CHOICES) };
  const int row = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
  const int lane = threadIdx.x % LANES;
  if (row >= segments * HORIZON) return;
  const long long at = index[row % segments] * HORIZON + row / segments;
  float* const output = outputs + row * (CHOICES + 1);
  const float w = weight[at] / fmaxf(statistics[0], 1.0f);

  float score[MINE], theirs[MINE], top[GROUPS], total[GROUPS];
  EACH(g, GROUPS) { top[g] = -1e30f; total[g] = 0.0f; }
  EACH(k, MINE) {
    const int choice = k * LANES + lane, g = choice >= DIRECTIONS;
    const bool there = choice < CHOICES;
    score[k] = there ? output[choice] : -1e30f;
    theirs[k] = there ? acting[at * CHOICES + choice] : 0.0f;
    EACH(n, GROUPS) { if (n == g) top[n] = fmaxf(top[n], score[k]); }
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2) {
    EACH(g, GROUPS) top[g] = fmaxf(top[g], __shfl_xor_sync(ALL, top[g], step));
  }
  EACH(k, MINE) {
    const int choice = k * LANES + lane, g = choice >= DIRECTIONS;
    EACH(n, GROUPS) {
      if (n == g && choice < CHOICES) total[n] += expf(score[k] - top[n]);
    }
  }
  warp_sum<GROUPS>(total);
  EACH(g, GROUPS) top[g] += logf(total[g]);

  // Log-probability of the action taken, then each choice's entropy and KL
  // from the acting policy.
  const long long action = (long long)actions[at];
  const int taken[2] = {
      GROUPS == 1 ? (int)action : (int)(action / (CHOICES - DIRECTIONS)),
      GROUPS == 1 ? -1 : DIRECTIONS + (int)(action % (CHOICES - DIRECTIONS))};
  float p[MINE], logp[MINE], sums[1 + 2 * GROUPS];
  EACH(n, 1 + 2 * GROUPS) sums[n] = 0.0f;
  EACH(k, MINE) {
    const int choice = k * LANES + lane, g = choice >= DIRECTIONS;
    p[k] = logp[k] = 0.0f;
    if (choice < CHOICES) {
      EACH(n, GROUPS) { if (n == g) logp[k] = score[k] - top[n]; }
      p[k] = expf(logp[k]);
      if (choice == taken[0] || choice == taken[1]) sums[0] += logp[k];
      EACH(n, GROUPS) {
        if (n == g) {
          sums[1 + n] -= p[k] * logp[k];
          sums[1 + GROUPS + n] += p[k] * (logp[k] - theirs[k]);
        }
      }
    }
  }
  warp_sum<1 + 2 * GROUPS>(sums);
  float entropy = 0.0f, past_kl = 0.0f;
  EACH(g, GROUPS) { entropy += sums[1 + g]; past_kl += sums[1 + GROUPS + g]; }

  const float log_ratio = sums[0] - logprobs[at], ratio = expf(log_ratio);
  const float advantage = (advantages[at] - statistics[1]) / statistics[2];
  const float plain = -advantage * ratio;
  const float clipped = -advantage * fminf(fmaxf(ratio, 1.0f - CLIP), 1.0f + CLIP);
  const bool inside = ratio >= 1.0f - CLIP && ratio <= 1.0f + CLIP;
  const float value = output[CHOICES], old = old_values[at], target = returns[at];
  const float moved = value - old;
  const float bounded = old + fminf(fmaxf(moved, -VALUE_CLIP), VALUE_CLIP);
  const float error = value - target, bounded_error = bounded - target;
  const float loss = error * error, bounded_loss = bounded_error * bounded_error;
  const float uniform_weight = *uniform_kl_weight;

  // d loss / d (log-probability, entropy, value).  Where a maximum's two
  // sides are equal each counts half.
  const float take = plain > clipped ? 1.0f : plain < clipped ? 0.0f : 0.5f;
  const float dlogp = plain * (take + (inside ? 1.0f - take : 0.0f));
  const float dentropy = -(ENTROPY_COEF + uniform_weight);
  const float take_value = loss > bounded_loss ? 1.0f : loss < bounded_loss ? 0.0f : 0.5f;
  const float dvalue = VALUE_COEF * (take_value * error +
      (fabsf(moved) <= VALUE_CLIP ? (1.0f - take_value) * bounded_error : 0.0f));
  EACH(k, MINE) {
    const int choice = k * LANES + lane, g = choice >= DIRECTIONS;
    if (choice < CHOICES) {
      const float hit = choice == taken[0] || choice == taken[1] ? 1.0f : 0.0f;
      float from_entropy = 0.0f, from_kl = 0.0f;
      EACH(n, GROUPS) {
        if (n == g) {
          from_entropy = -p[k] * (logp[k] + sums[1 + n]);
          from_kl = p[k] * (logp[k] - theirs[k] - sums[1 + GROUPS + n]);
        }
      }
      output[choice] = w * (dlogp * (hit - p[k]) + dentropy * from_entropy +
                            PAST_KL_COEF * from_kl);
    }
  }
  if (lane == 0) {
    output[CHOICES] = w * dvalue;
    const float share[STATISTICS] = {
        w * fmaxf(plain, clipped), 0.5f * w * fmaxf(loss, bounded_loss),
        w * entropy, 0.0f, -w * log_ratio, w * ((ratio - 1.0f) - log_ratio),
        fabsf(ratio - 1.0f) > CLIP ? w : 0.0f, w * ratio, weight[at],
        w * past_kl, w * (LOG_ACTIONS - entropy)};
    EACH(n, STATISTICS) parts[row * STATISTICS + n] = share[n];
  }
}
