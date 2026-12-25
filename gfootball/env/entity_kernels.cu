// The kernels of entity_kernels.py, compiled at run time by NVRTC (sizes and
// feature positions are defined there).  A vector of 64 features is held by
// one warp, two features per lane; a longer one as rows of 64, so that every
// load and store of a warp is 128 or 256 adjacent bytes.  Gradients of layer norms and biases are
// added up in float32 over a warp's rows; each warp stores its own sum, `parts`
// floats after the one before it (atomic additions would queue up).

#define D 64
#define HEAD 16
static_assert(HEAD * HEADS == D, "the heads share the width");
#define ALL 0xffffffffu
#define EACH(m, count) _Pragma("unroll") for (int m = 0; m < count; ++m)

typedef unsigned short S;
__device__ __forceinline__ float low(unsigned x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float high(unsigned x) { return __uint_as_float(x & 0xffff0000u); }
// Round to nearest, ties to even; the result is the upper 16 bits.
__device__ __forceinline__ unsigned rounded(float f) {
  unsigned u = __float_as_uint(f);
  return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ unsigned pack(float a, float b) {
  return (rounded(a) >> 16) | (rounded(b) & 0xffff0000u);
}
__device__ __forceinline__ void get2(const S* p, float* v) {
  const unsigned x = *(const unsigned*)p;
  v[0] = low(x); v[1] = high(x);
}
__device__ __forceinline__ void put2(S* p, const float* v) {
  *(unsigned*)p = pack(v[0], v[1]);
}
__device__ __forceinline__ void get8(const S* p, float* v) {
  const uint4 x = *(const uint4*)p;
  v[0] = low(x.x); v[1] = high(x.x); v[2] = low(x.y); v[3] = high(x.y);
  v[4] = low(x.z); v[5] = high(x.z); v[6] = low(x.w); v[7] = high(x.w);
}
__device__ __forceinline__ void put8(S* p, const float* v) {
  *(uint4*)p = make_uint4(pack(v[0], v[1]), pack(v[2], v[3]),
                          pack(v[4], v[5]), pack(v[6], v[7]));
}

// Stores two numbers and leaves in `v` what the storage type kept of them, so
// that whoever reads them back later continues from the same numbers.
__device__ __forceinline__ void keep2(S* p, float* v) {
  const unsigned x = pack(v[0], v[1]);
  *(unsigned*)p = x;
  v[0] = low(x); v[1] = high(x);
}

// Sums over the lanes of a warp, N at a time: the shuffles of one sum wait for
// each other, those of different sums do not.
template <int N>
__device__ __forceinline__ void warp_sum(float* x) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2) {
#pragma unroll
    for (int n = 0; n < N; ++n) x[n] += __shfl_xor_sync(ALL, x[n], step);
  }
}

// N vectors, C elements of each per lane: x becomes (x - mean) / std, and
// scale 1 / std.
template <int N, int C>
__device__ __forceinline__ void standardize(float (*x)[C], float* scale) {
  float mean[N];
#pragma unroll
  for (int n = 0; n < N; ++n) {
    mean[n] = 0.0f;
#pragma unroll
    for (int c = 0; c < C; ++c) mean[n] += x[n][c];
  }
  warp_sum<N>(mean);
#pragma unroll
  for (int n = 0; n < N; ++n) {
    mean[n] *= 1.0f / (C * LANES);
    scale[n] = 0.0f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      x[n][c] -= mean[n];
      scale[n] += x[n][c] * x[n][c];
    }
  }
  warp_sum<N>(scale);
#pragma unroll
  for (int n = 0; n < N; ++n) {
    scale[n] = rsqrtf(scale[n] * (1.0f / (C * LANES)) + 1e-5f);
#pragma unroll
    for (int c = 0; c < C; ++c) x[n][c] *= scale[n];
  }
}

// Turns `grad`, the gradient of a layer norm's output, into that of its
// input, and adds up the gradients of the gain and the bias.  `x` and
// `scale` come from standardize.
template <int N, int C>
__device__ __forceinline__ void norm_backward(
    const float (*x)[C], const float* scale, const float* gain,
    float (*grad)[C], float* gain_grad, float* bias_grad) {
  float mean[2 * N];
#pragma unroll
  for (int n = 0; n < N; ++n) {
    mean[n] = mean[N + n] = 0.0f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      gain_grad[c] += grad[n][c] * x[n][c];
      bias_grad[c] += grad[n][c];
      grad[n][c] *= gain[c];
      mean[n] += grad[n][c];
      mean[N + n] += grad[n][c] * x[n][c];
    }
  }
  warp_sum<2 * N>(mean);
#pragma unroll
  for (int n = 0; n < N; ++n) {
#pragma unroll
    for (int c = 0; c < C; ++c)
      grad[n][c] = scale[n] * (grad[n][c] - (1.0f / (C * LANES)) * (
          mean[n] + x[n][c] * mean[N + n]));
  }
}

template <int C>
__device__ __forceinline__ void store(float* to, const float* sum) {
  for (int c = 0; c < C; ++c) to[c] = sum[c];
}

__device__ __forceinline__ float bounded(float x, float least, float most) {
  return fminf(fmaxf(x, least), most);
}
__device__ __forceinline__ float direction(float x, float y, float* ux, float* uy) {
  const float square = x * x + y * y + 1e-8f, scale = rsqrtf(square);
  *ux = x * scale; *uy = y * scale;
  return square * scale;
}

#define WARP (blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES)
#define LANE (threadIdx.x % LANES)

// EntityEncoderV2._build_features.  Token masks, one bit per token: [0] can
// be attended to, [1] the agent itself, [2] teammates, [3] opponents.  The
// player inputs have a zero row for the context and ball tokens and for
// absent players.  With origins the rows are those of `segments` segments,
// step by step, and segment index[i] starts at origins[index[i]].
extern "C" __global__ void features(
    const float* observations, const long long* origins,
    const long long* index, S* context, S* ball, S* players,
    unsigned* masks, int segments, int rows) {
  const int row = WARP, lane = LANE;
  if (row >= rows) return;
  const float* raw = observations + (origins
      ? origins[index[row % segments]] + row / segments * ROW
      : (long long)row * ROW);
  bool present = false, mate = false, self = false;
  if (lane == 0) {
    float x[CONTEXT_IN];
    for (int i = 0; i < CONTEXT; ++i) x[i] = bounded(raw[i], -10.0f, 10.0f);
    x[STEPS_LEFT] *= 1.0f / 3.0f;
    const float gx = raw[GOAL] * PITCH_X, gy = raw[GOAL + 1] * PITCH_Y;
    float* y = x + CONTEXT;
    y[0] = bounded(direction(gx, gy, y + 1, y + 2), 0.0f, 3.0f);
    direction(gx, gy + POST_Y, y + 3, y + 4);
    direction(gx, gy - POST_Y, y + 5, y + 6);
    y[7] = bounded(y[5] * y[4] - y[6] * y[3], -1.0f, 1.0f);
    for (int i = 0; i < CONTEXT_IN; i += 8) put8(context + row * CONTEXT_IN + i, x + i);
  } else if (lane == 1) {
    float x[BALL_IN];
    for (int i = 0; i < BALL; ++i) x[i] = bounded(raw[CONTEXT + i], -10.0f, 10.0f);
    const float gx = raw[GOAL] * PITCH_X, gy = raw[GOAL + 1] * PITCH_Y;
    const float bx = raw[CONTEXT + BALL_X] * PITCH_X;
    const float by = raw[CONTEXT + BALL_X + 1] * PITCH_Y;
    float* y = x + BALL;
    y[0] = bounded(direction(bx, by, y + 1, y + 2), 0.0f, 3.0f);
    y[3] = bounded(direction(gx - bx, gy - by, y + 4, y + 5), 0.0f, 3.0f);
    for (int i = 0; i < BALL_IN; i += 8) put8(ball + row * BALL_IN + i, x + i);
  }
  if (lane < TOKENS) {
    float x[PLAYER_IN];
    for (int i = 0; i < PLAYER_IN; ++i) x[i] = 0.0f;
    if (lane >= 2) {
      const float* p = raw + CONTEXT + BALL + (lane - 2) * PLAYER;
      present = p[PRESENT] > 0.5f;
      mate = p[TEAMMATE] > 0.5f;
      self = p[IS_SELF] > 0.5f;
      if (present) {
        for (int i = 0; i < PLAYER; ++i) x[i] = bounded(p[i], -10.0f, 10.0f);
        float* y = x + PLAYER;
        direction(p[OFFSET_X] * PITCH_X, p[OFFSET_Y] * PITCH_Y, y, y + 1);
        direction(p[BALL_OFFSET_X] * PITCH_X, p[BALL_OFFSET_Y] * PITCH_Y, y + 2, y + 3);
        const bool keeper = p[GOALKEEPER] > 0.5f;
        const int role = self ? 0 : mate ? (keeper ? 1 : 2) : (keeper ? 3 : 4);
        for (int i = 0; i < 5; ++i) y[4 + i] = i == role ? 1.0f : 0.0f;
      }
    }
    for (int i = 0; i < PLAYER_IN; i += 8)
      put8(players + (row * TOKENS + lane) * PLAYER_IN + i, x + i);
  }
  const unsigned here = __ballot_sync(ALL, present);
  const unsigned mates = __ballot_sync(ALL, mate);
  const unsigned selves = __ballot_sync(ALL, self);
  if (lane < 4) {
    masks[row * 4 + lane] = lane == 0 ? here | 3u : lane == 1 ? here & selves
        : lane == 2 ? here & mates & ~selves : here & ~mates;
  }
}

// Puts the embedded tokens together (absent players zero).
extern "C" __global__ void embed(
    const S* context, const S* ball, const S* players, const unsigned* masks,
    S* tokens, int rows) {
  const int row = WARP, at = LANE * 2;
  if (row >= rows) return;
  const unsigned here = masks[row * 4];
  EACH(token, TOKENS) {
    const int to = (row * TOKENS + token) * D + at;
    const S* const from = token == 0 ? context + row * D + at
        : token == 1 ? ball + row * D + at : players + to;
    *(unsigned*)(tokens + to) = here >> token & 1 ? *(const unsigned*)from : 0u;
  }
}

// Scores are query . key / 4.  Queries are scaled so that they come out as
// powers of two, which is what the exponential instruction takes.
#define SCORE (0.25f * 1.4426950408889634f)

// The layer norm of the last tokens, pooled: context, ball, self, then the
// mean and maximum of the teammates and the opponents.
extern "C" __global__ void pool(
    const S* tokens, S* pooled, const float* gain, const float* bias,
    const unsigned* masks, int rows) {
  const int row = WARP, at = LANE * 2;
  if (row >= rows) return;
  const unsigned self = masks[row * 4 + 1], mates = masks[row * 4 + 2],
      others = masks[row * 4 + 3];
  const float g[2] = {gain[at], gain[at + 1]}, b[2] = {bias[at], bias[at + 1]};
  float x[TOKENS][2], out[7][2], scale[TOKENS];
#pragma unroll
  for (int i = 0; i < 7; ++i) out[i][0] = out[i][1] = i == 4 || i == 6 ? -1e30f : 0.0f;
#pragma unroll
  for (int token = 0; token < TOKENS; ++token) {
    get2(tokens + (row * TOKENS + token) * D + at, x[token]);
  }
  standardize<TOKENS, 2>(x, scale);
#pragma unroll
  for (int token = 0; token < TOKENS; ++token) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float value = x[token][c] * g[c] + b[c];
      if (token < 2) {
        out[token][c] = value;
      } else {
        if (self >> token & 1) out[2][c] += value;
        if (mates >> token & 1) { out[3][c] += value; out[4][c] = fmaxf(out[4][c], value); }
        if (others >> token & 1) { out[5][c] += value; out[6][c] = fmaxf(out[6][c], value); }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    out[2][c] /= max(1, __popc(self));
    out[3][c] /= max(1, __popc(mates));
    out[5][c] /= max(1, __popc(others));
    if (!mates) out[4][c] = 0.0f;
    if (!others) out[6][c] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) put2(pooled + (row * 7 + i) * D + at, out[i]);
}

// The gradient of the last tokens from that of pooled.
extern "C" __global__ void pool_backward(
    const S* pooled_grad, const S* tokens, const float* gain, const float* bias,
    const unsigned* masks, S* tokens_grad, float* gain_grad, float* bias_grad,
    int parts, int rows) {
  const int warp = WARP, at = LANE * 2;
  const float g[2] = {gain[at], gain[at + 1]}, b[2] = {bias[at], bias[at + 1]};
  float dg[2] = {0, 0}, db[2] = {0, 0};
  for (int row = warp * ROWS_PER_WARP; row < min(rows, (warp + 1) * ROWS_PER_WARP); ++row) {
    const unsigned self = masks[row * 4 + 1], mates = masks[row * 4 + 2],
        others = masks[row * 4 + 3];
    float in[7][2], x[TOKENS][2], grad[TOKENS][2], scale[TOKENS];
#pragma unroll
    for (int i = 0; i < 7; ++i) get2(pooled_grad + (row * 7 + i) * D + at, in[i]);
#pragma unroll
    for (int token = 0; token < TOKENS; ++token)
      get2(tokens + (row * TOKENS + token) * D + at, x[token]);
    standardize<TOKENS, 2>(x, scale);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      in[2][c] /= max(1, __popc(self));
      in[3][c] /= max(1, __popc(mates));
      in[5][c] /= max(1, __popc(others));
      float best[2] = {-1e30f, -1e30f};
      int from[2] = {-1, -1};
#pragma unroll
      for (int token = 2; token < TOKENS; ++token) {
        const float value = x[token][c] * g[c] + b[c];
        if ((mates >> token & 1) && value > best[0]) { best[0] = value; from[0] = token; }
        if ((others >> token & 1) && value > best[1]) { best[1] = value; from[1] = token; }
      }
      grad[0][c] = in[0][c];
      grad[1][c] = in[1][c];
#pragma unroll
      for (int token = 2; token < TOKENS; ++token) {
        float d = 0.0f;
        if (self >> token & 1) d += in[2][c];
        if (mates >> token & 1) d += in[3][c];
        if (others >> token & 1) d += in[5][c];
        if (from[0] == token) d += in[4][c];
        if (from[1] == token) d += in[6][c];
        grad[token][c] = d;
      }
    }
    norm_backward<TOKENS, 2>(x, scale, g, grad, dg, db);
#pragma unroll
    for (int token = 0; token < TOKENS; ++token)
      put2(tokens_grad + (row * TOKENS + token) * D + at, grad[token]);
  }
  store<2>(gain_grad + warp * parts + at, dg);
  store<2>(bias_grad + warp * parts + at, db);
}

// The gradient of the embedded tokens, in place: absent players get none.
// Its sums are those of the three embeddings' biases (context, ball, players).
extern "C" __global__ void embed_backward(
    S* grad, float* bias_grad, int parts, const unsigned* masks, int rows) {
  const int warp = WARP, at = LANE * 2;
  float sum[3][2] = {{0, 0}, {0, 0}, {0, 0}};
  for (int row = warp * ROWS_PER_WARP; row < min(rows, (warp + 1) * ROWS_PER_WARP); ++row) {
    const unsigned here = masks[row * 4];
    float x[TOKENS][2];
    EACH(token, TOKENS) get2(grad + (row * TOKENS + token) * D + at, x[token]);
    EACH(token, TOKENS) {
      const int kind = token < 2 ? token : 2;
      if (here >> token & 1) {
        EACH(c, 2) sum[kind][c] += x[token][c];
      } else {
        *(unsigned*)(grad + (row * TOKENS + token) * D + at) = 0;
      }
    }
  }
  EACH(i, 3) store<2>(bias_grad + warp * parts + i * D + at, sum[i]);
}

#define OUT_ROWS (OUT / D)
__device__ __forceinline__ void get_row(const S* from, float* x) {
  EACH(k, OUT_ROWS) get2(from + k * D, x + 2 * k);
}
__device__ __forceinline__ void get_row(const float* from, float* x) {
  EACH(k, OUT_ROWS) {
    const float2 two = *(const float2*)(from + k * D);
    x[2 * k] = two.x; x[2 * k + 1] = two.y;
  }
}
__device__ __forceinline__ void put_row(float* to, const float* x) {
  EACH(k, OUT_ROWS) *(float2*)(to + k * D) = make_float2(x[2 * k], x[2 * k + 1]);
}

// The encoder's output: the layer norm of the last ReLU's output.
extern "C" __global__ void finish(
    const S* hidden, float* encoded, const float* gain, const float* bias,
    int rows) {
  const int row = WARP, at = LANE * 2;
  if (row >= rows) return;
  float x[1][2 * OUT_ROWS], scale[1], g[2 * OUT_ROWS], b[2 * OUT_ROWS];
  get_row(hidden + row * OUT + at, x[0]);
  get_row(gain + at, g);
  get_row(bias + at, b);
  standardize<1, 2 * OUT_ROWS>(x, scale);
  EACH(c, 2 * OUT_ROWS) x[0][c] = x[0][c] * g[c] + b[c];
  put_row(encoded + row * OUT + at, x[0]);
}

extern "C" __global__ void finish_backward(
    const float* encoded_grad, const S* hidden, const float* gain, S* hidden_grad,
    float* gain_grad, float* bias_grad, float* change_grad, int parts,
    int rows) {
  const int warp = WARP, at = LANE * 2;
  float g[2 * OUT_ROWS], dg[2 * OUT_ROWS], db[2 * OUT_ROWS], dc[2 * OUT_ROWS];
  get_row(gain + at, g);
  EACH(c, 2 * OUT_ROWS) dg[c] = db[c] = dc[c] = 0.0f;
  for (int row = warp * ROWS_PER_WARP; row < min(rows, (warp + 1) * ROWS_PER_WARP); ++row) {
    float x[1][2 * OUT_ROWS], grad[1][2 * OUT_ROWS], scale[1];
    bool on[2 * OUT_ROWS];
    get_row(hidden + row * OUT + at, x[0]);
    get_row(encoded_grad + row * OUT + at, grad[0]);
    EACH(c, 2 * OUT_ROWS) on[c] = x[0][c] > 0.0f;
    standardize<1, 2 * OUT_ROWS>(x, scale);
    norm_backward<1, 2 * OUT_ROWS>(x, scale, g, grad, dg, db);
    EACH(c, 2 * OUT_ROWS) {
      if (!on[c]) grad[0][c] = 0.0f;
      dc[c] += grad[0][c];
    }
    EACH(k, OUT_ROWS) put2(hidden_grad + row * OUT + k * D + at, grad[0] + 2 * k);
  }
  put_row(gain_grad + warp * parts + at, dg);
  put_row(bias_grad + warp * parts + at, db);
  put_row(change_grad + warp * parts + at, dc);
}
