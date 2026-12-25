// The kernels of rollout_kernels.py, compiled at run time by NVRTC (sizes and
// the places of the fields in a block, AT_*, are defined there).  Segment
// `row` of the epoch is agent row % AGENTS of block taken[row / AGENTS].

#define EACH(n, count) _Pragma("unroll") for (int n = 0; n < count; ++n)
// Steps read at once.
#define AHEAD (HORIZON % 4 ? 1 : 4)

__device__ __forceinline__ const float* observations_of(
    const float* blocks, const long long* taken, int row) {
  return blocks + taken[row / AGENTS] * BLOCK + AT_OBSERVATIONS +
      row % AGENTS * (HORIZON * FEATURES);
}

// Which steps the learner played (the others have empty observations), and
// the sums of the played observations and of their squares, both taken from
// `mean`.  A thread per feature; a thread block adds up ROWS_PER_BLOCK rows.
extern "C" __global__ void observe(
    const float* blocks, const long long* taken, const float* mean,
    float* played, float* sums, int* counts) {
  const int feature = threadIdx.x;
  const bool mine = feature < FEATURES;
  const float middle = mine ? mean[feature] : 0.0f;
  float sum = 0.0f, squares = 0.0f;
  int count = 0;
  const int first = blockIdx.x * ROWS_PER_BLOCK;
  for (int row = first; row < min(first + ROWS_PER_BLOCK, ROWS); ++row) {
    const float* const from = observations_of(blocks, taken, row) + feature;
    for (int t = 0; t < HORIZON; t += AHEAD) {
      float x[AHEAD];
      EACH(n, AHEAD) x[n] = mine ? from[(t + n) * FEATURES] : 0.0f;
      EACH(n, AHEAD) {
        const bool any = __syncthreads_or(x[n] != 0.0f);
        if (feature == 0) played[row * HORIZON + t + n] = any;
        if (any) {
          const float apart = x[n] - middle;
          sum += apart;
          squares += apart * apart;
          ++count;
        }
      }
    }
  }
  if (mine) {
    sums[blockIdx.x * 2 * FEATURES + feature] = sum;
    sums[(blockIdx.x * 2 + 1) * FEATURES + feature] = squares;
  }
  if (feature == 0) counts[blockIdx.x] = count;
}

// RunningNormalizer.update from those sums; also how many steps were played.
// One thread block, a thread per feature.
extern "C" __global__ void update_normalizer(
    const float* sums, const int* counts, float* mean, float* var,
    float* count, float* played) {
  const int feature = threadIdx.x;
  double sum = 0, squares = 0;
  long long steps = 0;
  for (int i = 0; i < (ROWS + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK; ++i) {
    sum += sums[i * 2 * FEATURES + feature];
    squares += sums[(i * 2 + 1) * FEATURES + feature];
    steps += counts[i];
  }
  const double before = *count, total = before + steps;
  __syncthreads();
  if (feature == 0) *played = steps;
  if (steps < 2) return;
  const double delta = sum / steps;
  const double variance = squares / steps - delta * delta;
  mean[feature] += delta * steps / total;
  var[feature] = (var[feature] * before + variance * steps +
                  delta * delta * before * steps / total) / total;
  if (feature == 0) *count = total;
}

// Copies the fields the update reads often out of the blocks, and works out
// advantages and returns (generalized_advantages with the step after the
// last), the steps whose memory starts from zero (FootballPolicy.reset_flags)
// and where each row's observations are.  A thread block per row.
extern "C" __global__ void take_rows(
    const float* blocks, const long long* taken, const float* played,
    float* acting, ACTION* actions, float* logprobs, float* values,
    float* rewards, float* terminals, float* start_h, float* start_c,
    float* advantages, float* returns, unsigned char* starts,
    long long* origins) {
  const int row = blockIdx.x, agent = row % AGENTS, thread = threadIdx.x;
  const float* const from = blocks + taken[row / AGENTS] * BLOCK;
  for (int i = thread; i < HORIZON * CHOICES; i += blockDim.x)
    acting[row * (HORIZON * CHOICES) + i] =
        from[AT_LOG_PROBABILITIES + agent * (HORIZON * CHOICES) + i];
  for (int i = thread; i < UNITS; i += blockDim.x) {
    start_h[row * UNITS + i] = from[AT_START_H + agent * UNITS + i];
    start_c[row * UNITS + i] = from[AT_START_C + agent * UNITS + i];
  }
  const int line = agent * HORIZON, to = row * HORIZON;
  for (int t = thread; t < HORIZON; t += blockDim.x) {
    const float over = from[AT_TERMINALS + line + t];
    actions[to + t] = (ACTION)__float_as_int(from[AT_ACTIONS + line + t]);
    logprobs[to + t] = from[AT_LOGPROBS + line + t];
    values[to + t] = from[AT_VALUES + line + t];
    rewards[to + t] = from[AT_REWARDS + line + t];
    terminals[to + t] = over;
    starts[to + t] = over != 0.0f || (t && played[to + t - 1] == 0.0f);
  }
  if (thread) return;
  origins[row] = observations_of(blocks, taken, row) - blocks;
  float next_value = from[AT_BOOTSTRAP_VALUES + agent];
  float reward = from[AT_BOOTSTRAP_REWARDS + agent];
  float on = from[AT_BOOTSTRAP_TERMINALS + agent] != 0.0f ? 0.0f : 1.0f;
  float running = 0.0f;
  for (int t = HORIZON - 1; t >= 0; --t) {
    const float value = from[AT_VALUES + line + t];
    running = reward + GAMMA * next_value * on - value +
        GAMMA * GAE_LAMBDA * on * running;
    advantages[to + t] = running;
    returns[to + t] = running + value;
    next_value = value;
    reward = from[AT_REWARDS + line + t];
    on = from[AT_TERMINALS + line + t] != 0.0f ? 0.0f : 1.0f;
  }
}
