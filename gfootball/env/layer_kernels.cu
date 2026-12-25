// One residual branch of an encoder layer per kernel (layer norm, then
// attention or the feed-forward layers), forward and backward; appended to
// entity_kernels.cu.
//
// A thread block of WARPS warps works through many groups of GROUP rows, one
// after the other.  Tokens enter and leave through global memory, everything
// between stays in registers and shared memory, and so do the weights and the
// sums of their gradients, which a block writes once at its end.  Matrix
// products run on the tensor cores, in tiles of 16 x 8 results that share 16
// terms:  C (16 x 8) += A (16 x 16) B (16 x 8).  How the lanes hold a tile is
// set by the instruction: with g = lane / 4 and t = lane % 4 a lane has
//   A: rows g and g + 8, columns 2t and 2t + 1 (and 8 further: registers 2, 3)
//   B: column g, rows 2t and 2t + 1 (and 8 further: register 1)
//   C: rows g and g + 8, columns 2t and 2t + 1, in float32.

enum {
  GROUP_TOKENS = GROUP * TOKENS, TILES = GROUP_TOKENS / 16,
  OWN = GROUP_TOKENS / WARPS,  // tokens a warp normalizes
  SCRATCH = 32
};
static_assert(TILES * 16 == GROUP_TOKENS && OWN * WARPS == GROUP_TOKENS,
              "tiles and warps share the tokens of a group evenly");
static_assert(WARPS == GROUP * HEADS, "a warp works on one head of one row");
#define G (threadIdx.x % LANES / 4)
#define PAIR (threadIdx.x % 4 * 2)

typedef S Tokens[GROUP_TOKENS * D];

__device__ __forceinline__ void multiply(
    float* c, const unsigned* a, const unsigned* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ unsigned shared_address(const S* p) {
  unsigned address;
  asm("{ .reg .u64 wide; cvta.to.shared.u64 wide, %1; cvt.u32.u64 %0, wide; }\n"
      : "=r"(address) : "l"(p));
  return address;
}

// Matrices in shared memory have WIDTH numbers per row.  The 32 banks of
// shared memory repeat every 128 bytes, so eight rows of a tile would all be
// in the same four; groups of eight numbers trade places within a row such
// that they are in all 32.
template <int WIDTH>
__device__ __forceinline__ int place(int row, int column) {
  const int turn = WIDTH == SCRATCH ? row / 2 % 4 : row % 8;
  return row * WIDTH + (column / 8 ^ turn) * 8 + column % 8;
}

// Tiles of such a matrix from a row and column on: A or B as it is stored, or
// its transpose.
template <int WIDTH>
__device__ __forceinline__ void tile_a(unsigned* a, const S* x, int row, int column) {
  const int lane = threadIdx.x % LANES;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
      : "r"(shared_address(x + place<WIDTH>(row + lane % 16, column + lane / 16 * 8))));
}
template <int WIDTH>
__device__ __forceinline__ void tile_a_transposed(unsigned* a, const S* x, int row, int column) {
  const int lane = threadIdx.x % LANES;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
      : "r"(shared_address(x + place<WIDTH>(
            row + lane % 8 + lane / 16 * 8, column + lane / 8 % 2 * 8))));
}
template <int WIDTH>
__device__ __forceinline__ void tile_b(unsigned* b, const S* x, int row, int column) {
  const int lane = threadIdx.x % LANES;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(b[0]), "=r"(b[1])
      : "r"(shared_address(x + place<WIDTH>(row + lane % 16, column))));
}
template <int WIDTH>
__device__ __forceinline__ void tile_b_transposed(unsigned* b, const S* x, int row, int column) {
  const int lane = threadIdx.x % LANES;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(b[0]), "=r"(b[1])
      : "r"(shared_address(x + place<WIDTH>(row + lane % 8, column + lane / 8 % 2 * 8))));
}

// The weights (outputs, inputs) as B tiles: transposed to multiply inputs, as
// they are to multiply gradients of outputs.
__device__ __forceinline__ void weights_forward(
    unsigned* b, const S* weights, int inputs, int output, int input) {
  const S* const p = weights + (output + G) * inputs + input + PAIR;
  b[0] = *(const unsigned*)p;
  b[1] = *(const unsigned*)(p + 8);
}
__device__ __forceinline__ void weights_backward(
    unsigned* b, const S* weights, int inputs, int output, int input) {
  const S* const p = weights + (output + PAIR) * inputs + input + G;
  b[0] = p[0] | (unsigned)p[inputs] << 16;
  b[1] = p[8 * inputs] | (unsigned)p[9 * inputs] << 16;
}

// A tile of results to where they belong in a matrix; and its first half.
template <int WIDTH>
__device__ __forceinline__ void put_half(S* x, int row, int column, const float* c) {
  put2(x + place<WIDTH>(row + G, column + PAIR), c);
}
template <int WIDTH>
__device__ __forceinline__ void put_tile(S* x, int row, int column, const float* c) {
  put_half<WIDTH>(x, row, column, c);
  put_half<WIDTH>(x, row + 8, column, c + 2);
}
__device__ __forceinline__ void put_sums(float* x, int width, const float* c) {
  *(float2*)(x + G * width + PAIR) = make_float2(c[0], c[1]);
  *(float2*)(x + (G + 8) * width + PAIR) = make_float2(c[2], c[3]);
}
__device__ __forceinline__ void start_tile(float* c, const float* bias) {
  c[0] = c[2] = bias[0]; c[1] = c[3] = bias[1];
}
__device__ __forceinline__ void clear_tile(float* c) { EACH(r, 4) c[r] = 0.0f; }

// The tokens a warp owns, two features per lane; rows past the end are zero.
__device__ __forceinline__ void get_own(
    const S* tokens, int group, int rows, float (*x)[2]) {
  const int warp = threadIdx.x / LANES, at = threadIdx.x % LANES * 2;
  EACH(n, OWN) {
    const int token = group * GROUP_TOKENS + warp * OWN + n;
    x[n][0] = x[n][1] = 0.0f;
    if (token < rows * TOKENS) get2(tokens + token * D + at, x[n]);
  }
}
__device__ __forceinline__ void put_own(
    S* tokens, int group, int rows, const float (*x)[2]) {
  const int warp = threadIdx.x / LANES, at = threadIdx.x % LANES * 2;
  EACH(n, OWN) {
    const int token = group * GROUP_TOKENS + warp * OWN + n;
    if (token < rows * TOKENS) put2(tokens + token * D + at, x[n]);
  }
}
#define OWNED(tokens) (tokens + place<D>( \
    threadIdx.x / LANES * OWN + n, threadIdx.x % LANES * 2))

// Standardizes x and stores its layer norm.
__device__ __forceinline__ void normalize_own(
    float (*x)[2], float* scale, const float* gain, const float* bias,
    Tokens& normed) {
  standardize<OWN, 2>(x, scale);
  EACH(n, OWN) {
    const float y[2] = {x[n][0] * gain[0] + bias[0], x[n][1] * gain[1] + bias[1]};
    put2(OWNED(normed), y);
  }
}

// Whether a group has only rows without any player: of agents that nobody asks
// for an action, or that another policy plays.  What the encoder makes of them
// is not used and no gradient comes back, so they are skipped; the numbers
// left in their place are zero.
__device__ __forceinline__ bool idle(const unsigned* masks, int group, int rows) {
  const int first = group * GROUP;
  return (masks[first * 4] | masks[min(first + GROUP, rows) * 4 - 4]) == 3u;
}
__device__ __forceinline__ void put_nothing(S* tokens, int group, int rows) {
  float x[OWN][2];
  EACH(n, OWN) x[n][0] = x[n][1] = 0.0f;
  put_own(tokens, group, rows, x);
}

// What the warps have summed per feature pair of a lane, added up.
__device__ __forceinline__ void put_lane_sums(
    float (*room)[D], const float* sum, float* to) {
  const int warp = threadIdx.x / LANES, at = threadIdx.x % LANES * 2;
  __syncthreads();
  room[warp][at] = sum[0]; room[warp][at + 1] = sum[1];
  __syncthreads();
  if (threadIdx.x < D) {
    float total = 0.0f;
    EACH(w, WARPS) total += room[w][threadIdx.x];
    to[threadIdx.x] = total;
  }
}
// What a warp has summed over the rows of result tiles, columns 0 to 7.
__device__ __forceinline__ void add_quads(float* sum) {
  for (int step = 4; step < 32; step *= 2) {
    EACH(c, 2) sum[c] += __shfl_xor_sync(ALL, sum[c], step);
  }
}

// Sums the parts of all blocks: a thread per number.
extern "C" __global__ void add_parts(
    const float* parts, float* total, int count, int size) {
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  if (at >= size) return;
  float sum = 0.0f;
  int i = 0;
  for (; i + 8 <= count; i += 8) {
    float x[8];
    EACH(n, 8) x[n] = parts[(long long)(i + n) * size + at];
    EACH(n, 8) sum += x[n];
  }
  for (; i < count; ++i) sum += parts[(long long)i * size + at];
  total[at] = sum;
}

// ---- Feed-forward -------------------------------------------------------

// The hidden activations of the group's tokens for the two tiles of outputs a
// warp has, after ReLU.
struct Up {
  unsigned weights[2][4][2];
  float bias[2][2];
  __device__ __forceinline__ void load(const S* up, const float* up_bias) {
    const int warp = threadIdx.x / LANES;
    EACH(n, 2) {
      const int output = (warp * 2 + n) * 8;
      EACH(k, 4) weights_forward(weights[n][k], up, D, output, k * 16);
      EACH(c, 2) bias[n][c] = up_bias[output + PAIR + c];
    }
  }
  __device__ __forceinline__ void run(
      const Tokens& normed, int tile, float (*c)[4]) const {
    EACH(n, 2) start_tile(c[n], bias[n]);
    EACH(k, 4) {
      unsigned a[4];
      tile_a<D>(a, normed, tile * 16, k * 16);
      EACH(n, 2) multiply(c[n], a, weights[n][k]);
    }
    EACH(n, 2) { EACH(r, 4) c[n][r] = fmaxf(c[n][r], 0.0f); }
  }
};

extern "C" __global__ void feed_forward(
    const S* before, S* after, const float* gain, const float* gain_bias,
    const S* up, const float* up_bias, const S* down, const float* down_bias,
    const unsigned* masks, int rows) {
  __shared__ __align__(16) Tokens normed;  // later what is added
  __shared__ __align__(16) S hidden[GROUP_TOKENS * 2 * D];
  const int warp = threadIdx.x / LANES, at = threadIdx.x % LANES * 2;
  const float g[2] = {gain[at], gain[at + 1]};
  const float b[2] = {gain_bias[at], gain_bias[at + 1]};
  const float down_start[2] = {down_bias[warp * 8 + PAIR], down_bias[warp * 8 + PAIR + 1]};
  Up first;
  first.load(up, up_bias);
  unsigned second[8][2];
  EACH(k, 8) weights_forward(second[k], down, 2 * D, warp * 8, k * 16);
#pragma unroll 1
  for (int group = blockIdx.x; group * GROUP < rows; group += gridDim.x) {
    if (idle(masks, group, rows)) {
      put_nothing(after, group, rows);
      continue;
    }
    float x[OWN][2], y[OWN][2], scale[OWN];
    get_own(before, group, rows, x);
    EACH(n, OWN) { EACH(c, 2) y[n][c] = x[n][c]; }
    __syncthreads();
    normalize_own(y, scale, g, b, normed);
    __syncthreads();
    EACH(tile, TILES) {
      float c[2][4];
      first.run(normed, tile, c);
      EACH(n, 2) put_tile<2 * D>(hidden, tile * 16, (warp * 2 + n) * 8, c[n]);
    }
    __syncthreads();
    float c[TILES][4];
    EACH(tile, TILES) start_tile(c[tile], down_start);
    EACH(k, 8) {
      EACH(tile, TILES) {
        unsigned a[4];
        tile_a<2 * D>(a, hidden, tile * 16, k * 16);
        multiply(c[tile], a, second[k]);
      }
    }
    EACH(tile, TILES) put_tile<D>(normed, tile * 16, warp * 8, c[tile]);
    __syncthreads();
    EACH(n, OWN) {
      float change[2];
      get2(OWNED(normed), change);
      EACH(i, 2) x[n][i] += change[i];
    }
    put_own(after, group, rows, x);
  }
}

// `grad` is the gradient of the tokens after and becomes that of the tokens
// before.  The block's sums go to its part of each parameter's gradient,
// `parts` numbers after the part of the block before.
extern "C" __global__ void feed_forward_backward(
    const S* before, S* grad, const float* gain, const float* gain_bias,
    const S* up, const float* up_bias, const S* down, const unsigned* masks,
    float* gain_grad,
    float* gain_bias_grad, float* up_grad, float* up_bias_grad,
    float* down_grad, float* down_bias_grad, int parts, int rows) {
  __shared__ __align__(16) Tokens normed;
  __shared__ __align__(16) Tokens pull;      // the gradient that comes in
  __shared__ __align__(16) Tokens push;      // the gradient of normed
  __shared__ __align__(16) S hidden[GROUP_TOKENS * 2 * D];
  __shared__ __align__(16) S hidden_grad[GROUP_TOKENS * 2 * D];
  const int warp = threadIdx.x / LANES, at = threadIdx.x % LANES * 2;
  const float g[2] = {gain[at], gain[at + 1]};
  const float b[2] = {gain_bias[at], gain_bias[at + 1]};
  Up first;
  first.load(up, up_bias);
  unsigned down_back[2][4][2], up_back[8][2];
  EACH(n, 2) {
    EACH(k, 4) weights_backward(down_back[n][k], down, 2 * D, k * 16, (warp * 2 + n) * 8);
  }
  EACH(k, 8) weights_backward(up_back[k], up, D, k * 16, warp * 8);
  // The weight gradients a warp adds up: 16 outputs by all or half the inputs.
  float up_sum[8][4], down_sum[8][4];
  EACH(n, 8) { clear_tile(up_sum[n]); clear_tile(down_sum[n]); }
  const int down_output = warp % 4 * 16, down_input = warp / 4 * D;
  float dg[2] = {0, 0}, db[2] = {0, 0}, dc[2] = {0, 0}, du[2][2] = {{0, 0}, {0, 0}};
#pragma unroll 1
  for (int group = blockIdx.x; group * GROUP < rows; group += gridDim.x) {
    if (idle(masks, group, rows)) continue;
    float x[OWN][2], rest[OWN][2], scale[OWN];
    get_own(before, group, rows, x);
    get_own(grad, group, rows, rest);
    __syncthreads();
    normalize_own(x, scale, g, b, normed);
    EACH(n, OWN) {
      put2(OWNED(pull), rest[n]);
      EACH(c, 2) dc[c] += rest[n][c];
    }
    __syncthreads();
    EACH(tile, TILES) {
      float c[2][4], d[2][4];
      first.run(normed, tile, c);
      EACH(n, 2) {
        put_tile<2 * D>(hidden, tile * 16, (warp * 2 + n) * 8, c[n]);
        clear_tile(d[n]);
      }
      EACH(k, 4) {
        unsigned a[4];
        tile_a<D>(a, pull, tile * 16, k * 16);
        EACH(n, 2) multiply(d[n], a, down_back[n][k]);
      }
      EACH(n, 2) {
        EACH(r, 4) {
          if (!(c[n][r] > 0.0f)) d[n][r] = 0.0f;
          du[n][r % 2] += d[n][r];
        }
        put_tile<2 * D>(hidden_grad, tile * 16, (warp * 2 + n) * 8, d[n]);
      }
    }
    __syncthreads();
    EACH(tile, TILES) {
      unsigned a[4], b[2];
      tile_a_transposed<2 * D>(a, hidden_grad, tile * 16, warp * 16);
      EACH(n, 8) {
        tile_b<D>(b, normed, tile * 16, n * 8);
        multiply(up_sum[n], a, b);
      }
      tile_a_transposed<D>(a, pull, tile * 16, down_output);
      EACH(n, 8) {
        tile_b<2 * D>(b, hidden, tile * 16, down_input + n * 8);
        multiply(down_sum[n], a, b);
      }
    }
    float c[TILES][4];
    EACH(tile, TILES) clear_tile(c[tile]);
    EACH(k, 8) {
      EACH(tile, TILES) {
        unsigned a[4];
        tile_a<2 * D>(a, hidden_grad, tile * 16, k * 16);
        multiply(c[tile], a, up_back[k]);
      }
    }
    EACH(tile, TILES) put_tile<D>(push, tile * 16, warp * 8, c[tile]);
    __syncthreads();
    float own[OWN][2];
    EACH(n, OWN) get2(OWNED(push), own[n]);
    norm_backward<OWN, 2>(x, scale, g, own, dg, db);
    EACH(n, OWN) { EACH(i, 2) rest[n][i] += own[n][i]; }
    put_own(grad, group, rows, rest);
  }
  const long long part = (long long)blockIdx.x * parts;
  EACH(n, 8) {
    put_sums(up_grad + part + warp * 16 * D + n * 8, D, up_sum[n]);
    put_sums(down_grad + part + down_output * 2 * D + down_input + n * 8, 2 * D, down_sum[n]);
  }
  EACH(n, 2) {
    add_quads(du[n]);
    if (threadIdx.x % LANES < 4) store<2>(up_bias_grad + part + (warp * 2 + n) * 8 + PAIR, du[n]);
  }
  float (*const room)[D] = (float (*)[D])normed;
  put_lane_sums(room, dg, gain_grad + part);
  put_lane_sums(room, db, gain_bias_grad + part);
  put_lane_sums(room, dc, down_bias_grad + part);
}

// ---- Attention ----------------------------------------------------------

// The queries, keys and values of the group's tokens for the tile of outputs
// a warp has of each.
struct Project {
  unsigned weights[3][4][2];
  float bias[3][2];
  __device__ __forceinline__ void load(const S* qkv, const float* qkv_bias) {
    EACH(n, 3) {
      const int output = n * D + threadIdx.x / LANES * 8;
      EACH(k, 4) weights_forward(weights[n][k], qkv, D, output, k * 16);
      EACH(c, 2) bias[n][c] = qkv_bias[output + PAIR + c];
    }
  }
  __device__ __forceinline__ void run(const Tokens& normed, Tokens* to) const {
    EACH(tile, TILES) {
      float c[3][4];
      EACH(n, 3) start_tile(c[n], bias[n]);
      EACH(k, 4) {
        unsigned a[4];
        tile_a<D>(a, normed, tile * 16, k * 16);
        EACH(n, 3) multiply(c[n], a, weights[n][k]);
      }
      EACH(n, 3) put_tile<D>(to[n], tile * 16, threadIdx.x / LANES * 8, c[n]);
    }
  }
};

// A head's weights of one row, or anything else per pair of its tokens, as
// result tiles: [i][j] has tokens 16 i on as queries and 8 j on as keys.
// There are 24 tokens: the last 8 rows of the second tile stay zero.
struct Pairs {
  float tile[2][3][4];
  __device__ __forceinline__ void clear() {
    EACH(i, 2) { EACH(j, 3) clear_tile(tile[i][j]); }
  }
  // Queries (or something else per query) times keys, from shared memory.
  __device__ __forceinline__ void multiply_heads(
      const S* queries, const S* keys, int row, int column) {
    unsigned a[2][4], b[2];
    clear();
    EACH(i, 2) tile_a<D>(a[i], queries, row + i * 16, column);
    EACH(j, 3) {
      tile_b_transposed<D>(b, keys, row + j * 8, column);
      EACH(i, 2) multiply(tile[i][j], a[i], b);
    }
  }
  // The number of query row m (of the three a lane has).
  __device__ __forceinline__ float& at(int m, int j, int c) {
    return tile[m / 2][j][m % 2 * 2 + c];
  }
  // As A tile: keys 16 k on are the terms.
  __device__ __forceinline__ void as_a(unsigned* a, int i, int k) const {
    a[0] = pack(tile[i][2 * k][0], tile[i][2 * k][1]);
    a[1] = i ? 0 : pack(tile[i][2 * k][2], tile[i][2 * k][3]);
    a[2] = k ? 0 : pack(tile[i][1][0], tile[i][1][1]);
    a[3] = k || i ? 0 : pack(tile[i][1][2], tile[i][1][3]);
  }
  __device__ __forceinline__ void put(S* to) const {
    EACH(j, 3) {
      put_tile<SCRATCH>(to, 0, j * 8, tile[0][j]);
      put_half<SCRATCH>(to, 16, j * 8, tile[1][j]);
    }
  }
};

// Sums over the keys: a lane has six of a row's 24, the other three lanes of
// its quad the rest.
__device__ __forceinline__ void add_keys(float* sum) {
  for (int step = 1; step < 4; step *= 2) {
    EACH(m, 3) sum[m] += __shfl_xor_sync(ALL, sum[m], step);
  }
}

// Softmax of query . key / 4 over the keys that are `here`.
__device__ __forceinline__ void attention_weights(
    const S* queries, const S* keys, int row, int column, unsigned here,
    Pairs& p) {
  p.multiply_heads(queries, keys, row, column);
  float top[3] = {-1e30f, -1e30f, -1e30f}, total[3] = {0.0f, 0.0f, 0.0f};
  EACH(j, 3) {
    EACH(c, 2) {
      const bool on = here >> (j * 8 + PAIR + c) & 1;
      EACH(m, 3) {
        float& x = p.at(m, j, c);
        x = on ? x * SCORE : -1e30f;
        top[m] = fmaxf(top[m], x);
      }
    }
  }
  for (int step = 1; step < 4; step *= 2) {
    EACH(m, 3) top[m] = fmaxf(top[m], __shfl_xor_sync(ALL, top[m], step));
  }
  EACH(j, 3) {
    EACH(c, 2) {
      EACH(m, 3) {
        float& x = p.at(m, j, c);
        x = exp2f(x - top[m]);
        total[m] += x;
      }
    }
  }
  add_keys(total);
  EACH(m, 3) total[m] = 1.0f / total[m];
  EACH(j, 3) { EACH(c, 2) { EACH(m, 3) p.at(m, j, c) *= total[m]; } }
}

// Pairs times something per key (a head's 16 features from `column` on, a
// row's tokens from `row` on): a result per query.  `sum` adds up the results
// over the queries.
__device__ __forceinline__ void put_queries(
    S* to, int row, int column, const float (*c)[2][4]) {
  EACH(n, 2) {
    put_tile<D>(to, row, column + n * 8, c[0][n]);
    put_half<D>(to, row + 16, column + n * 8, c[1][n]);
  }
}
__device__ __forceinline__ void add_queries(float (*sum)[2], const float (*c)[2][4]) {
  EACH(n, 2) { EACH(i, 2) sum[n][i] += c[0][n][i] + c[0][n][2 + i] + c[1][n][i]; }
}
__device__ __forceinline__ void times_keys(
    const Pairs& p, const S* keys, int row, int column, float (*c)[2][4]) {
  EACH(i, 2) { EACH(n, 2) clear_tile(c[i][n]); }
  EACH(k, 2) {
    unsigned a[2][4], b[2];
    EACH(i, 2) p.as_a(a[i], i, k);
    EACH(n, 2) {
      tile_b<D>(b, keys, row + k * 16, column + n * 8);
      if (k) b[1] = 0;
      EACH(i, 2) multiply(c[i][n], a[i], b);
    }
  }
}
// The transpose of Pairs, stored at `pairs`, times something per query: a
// result per key.
__device__ __forceinline__ void times_queries(
    const S* pairs, const S* queries, int row, int column,
    float (*c)[2][4]) {
  EACH(i, 2) { EACH(n, 2) clear_tile(c[i][n]); }
  EACH(k, 2) {
    unsigned a[2][4], b[2];
    EACH(i, 2) {
      tile_a_transposed<SCRATCH>(a[i], pairs, k * 16, i * 16);
      if (k) a[i][2] = a[i][3] = 0;
    }
    EACH(n, 2) {
      tile_b<D>(b, queries, row + k * 16, column + n * 8);
      if (k) b[1] = 0;
      EACH(i, 2) multiply(c[i][n], a[i], b);
    }
  }
}

extern "C" __global__ void attention(
    const S* before, S* after, const float* gain, const float* gain_bias,
    const S* qkv, const float* qkv_bias, const S* mix, const float* mix_bias,
    const unsigned* masks, int rows) {
  // Tiles read past the 24 tokens of a row (and drop what they read), so what
  // follows `split` matters.
  __shared__ __align__(16) struct {
    Tokens split[3];
    Tokens attended;
    Tokens normed;  // later what is added
  } room;
  Tokens (&split)[3] = room.split;
  Tokens &attended = room.attended, &normed = room.normed;
  const int warp = threadIdx.x / LANES, at = threadIdx.x % LANES * 2;
  const int row = warp / HEADS, head = warp % HEADS, first = row * TOKENS;
  const float g[2] = {gain[at], gain[at + 1]};
  const float b[2] = {gain_bias[at], gain_bias[at + 1]};
  const float mix_start[2] = {mix_bias[warp * 8 + PAIR], mix_bias[warp * 8 + PAIR + 1]};
  Project project;
  project.load(qkv, qkv_bias);
  unsigned mixing[4][2];
  EACH(k, 4) weights_forward(mixing[k], mix, D, warp * 8, k * 16);
#pragma unroll 1
  for (int group = blockIdx.x; group * GROUP < rows; group += gridDim.x) {
    if (idle(masks, group, rows)) {
      put_nothing(after, group, rows);
      continue;
    }
    const int mine = group * GROUP + row;
    const unsigned here = mine < rows ? masks[mine * 4] : 3u;
    float x[OWN][2], y[OWN][2], scale[OWN];
    get_own(before, group, rows, x);
    EACH(n, OWN) { EACH(c, 2) y[n][c] = x[n][c]; }
    __syncthreads();
    normalize_own(y, scale, g, b, normed);
    __syncthreads();
    project.run(normed, split);
    __syncthreads();
    {
      Pairs p;
      float c[2][2][4];
      attention_weights(split[0], split[1], first, head * HEAD, here, p);
      times_keys(p, split[2], first, head * HEAD, c);
      put_queries(attended, first, head * HEAD, c);
    }
    __syncthreads();
    float c[TILES][4];
    EACH(tile, TILES) start_tile(c[tile], mix_start);
    EACH(k, 4) {
      EACH(tile, TILES) {
        unsigned a[4];
        tile_a<D>(a, attended, tile * 16, k * 16);
        multiply(c[tile], a, mixing[k]);
      }
    }
    EACH(tile, TILES) put_tile<D>(normed, tile * 16, warp * 8, c[tile]);
    __syncthreads();
    EACH(n, OWN) {
      float change[2];
      get2(OWNED(normed), change);
      EACH(i, 2) x[n][i] += change[i];
    }
    put_own(after, group, rows, x);
  }
}

// As feed_forward_backward.  With weight p and value v the score of (query i,
// key j) has the gradient p (g_i v_j - g_i a_i), where g_i is the gradient of
// i's result a_i; g_i a_i is the sum of p g_i v_j over the keys j.
struct AttentionRoom {
  Tokens split[3], split_grad[3];
  Tokens normed, pull, attended;
  Tokens push;  // the gradient of attended, later that of normed
  S scratch[WARPS][TOKENS * SCRATCH];
  // Tiles read past the 24 tokens of a row (and drop what they read).
  S margin[8 * D];
};
static_assert(sizeof(AttentionRoom) == ATTENTION_ROOM,
              "launch_branch reserves the memory that attention needs");

extern "C" __global__ void attention_backward(
    const S* before, S* grad, const float* gain, const float* gain_bias,
    const S* qkv, const float* qkv_bias, const S* mix, const unsigned* masks,
    float* gain_grad, float* gain_bias_grad, float* qkv_grad,
    float* qkv_bias_grad, float* mix_grad, float* mix_bias_grad, int parts,
    int rows) {
  extern __shared__ __align__(16) char memory[];
  AttentionRoom& room = *(AttentionRoom*)memory;
  const int warp = threadIdx.x / LANES, at = threadIdx.x % LANES * 2;
  const int row = warp / HEADS, head = warp % HEADS;
  const int first = row * TOKENS, feature = head * HEAD;
  const float g[2] = {gain[at], gain[at + 1]};
  const float b[2] = {gain_bias[at], gain_bias[at + 1]};
  Project project;
  project.load(qkv, qkv_bias);
  unsigned mix_back[4][2], qkv_back[3][4][2];
  EACH(k, 4) weights_backward(mix_back[k], mix, D, k * 16, warp * 8);
  EACH(p, 3) { EACH(k, 4) weights_backward(qkv_back[p][k], qkv, D, p * D + k * 16, warp * 8); }
  // Of the 12 tiles of qkv's outputs a warp has one with all inputs and half
  // of another; of mix's four one with half the inputs.
  float qkv_sum[8][4], half_sum[4][4], mix_sum[4][4];
  EACH(n, 8) clear_tile(qkv_sum[n]);
  EACH(n, 4) { clear_tile(half_sum[n]); clear_tile(mix_sum[n]); }
  const int whole_plane = warp / 4, whole_output = warp % 4 * 16;
  const int half_output = warp / 2 * 16, half_input = warp % 2 * 32;
  const int mix_output = warp % 4 * 16, mix_input = warp / 4 * 32;
  float dg[2] = {0, 0}, db[2] = {0, 0}, dc[2] = {0, 0}, split_sum[3][2][2];
  EACH(p, 3) { EACH(n, 2) split_sum[p][n][0] = split_sum[p][n][1] = 0.0f; }
#pragma unroll 1
  for (int group = blockIdx.x; group * GROUP < rows; group += gridDim.x) {
    if (idle(masks, group, rows)) continue;
    const int mine = group * GROUP + row;
    const unsigned here = mine < rows ? masks[mine * 4] : 3u;
    float x[OWN][2], rest[OWN][2], scale[OWN];
    get_own(before, group, rows, x);
    get_own(grad, group, rows, rest);
    __syncthreads();
    normalize_own(x, scale, g, b, room.normed);
    EACH(n, OWN) {
      put2(OWNED(room.pull), rest[n]);
      EACH(c, 2) dc[c] += rest[n][c];
    }
    __syncthreads();
    project.run(room.normed, room.split);
    {
      float c[TILES][4];
      EACH(tile, TILES) clear_tile(c[tile]);
      EACH(k, 4) {
        EACH(tile, TILES) {
          unsigned a[4];
          tile_a<D>(a, room.pull, tile * 16, k * 16);
          multiply(c[tile], a, mix_back[k]);
        }
      }
      EACH(tile, TILES) put_tile<D>(room.push, tile * 16, warp * 8, c[tile]);
    }
    __syncthreads();
    {
      const S *const queries = room.split[0], *const keys = room.split[1],
          *const values = room.split[2], *const pull = room.push;
      S* const scratch = room.scratch[warp];
      Pairs p, along;
      float c[2][2][4], mean[3] = {0.0f, 0.0f, 0.0f};
      attention_weights(queries, keys, first, feature, here, p);
      times_keys(p, values, first, feature, c);
      put_queries(room.attended, first, feature, c);
      p.put(scratch);
      along.multiply_heads(pull, values, first, feature);
      EACH(j, 3) {
        EACH(i, 2) {
          EACH(m, 3) {
            along.at(m, j, i) *= p.at(m, j, i);
            mean[m] += along.at(m, j, i);
          }
        }
      }
      add_keys(mean);
      EACH(j, 3) {
        EACH(i, 2) {
          EACH(m, 3) along.at(m, j, i) = 0.25f * (along.at(m, j, i) - p.at(m, j, i) * mean[m]);
        }
      }
      times_keys(along, keys, first, feature, c);
      put_queries(room.split_grad[0], first, feature, c);
      add_queries(split_sum[0], c);
      __syncwarp(ALL);
      times_queries(scratch, pull, first, feature, c);
      put_queries(room.split_grad[2], first, feature, c);
      add_queries(split_sum[2], c);
      __syncwarp(ALL);
      along.put(scratch);
      __syncwarp(ALL);
      times_queries(scratch, queries, first, feature, c);
      put_queries(room.split_grad[1], first, feature, c);
      add_queries(split_sum[1], c);
    }
    __syncthreads();
    EACH(tile, TILES) {
      unsigned a[4], half[4], b[2];
      tile_a_transposed<D>(a, room.split_grad[whole_plane], tile * 16, whole_output);
      tile_a_transposed<D>(half, room.split_grad[2], tile * 16, half_output);
      EACH(n, 8) {
        tile_b<D>(b, room.normed, tile * 16, n * 8);
        multiply(qkv_sum[n], a, b);
      }
      EACH(n, 4) {
        tile_b<D>(b, room.normed, tile * 16, half_input + n * 8);
        multiply(half_sum[n], half, b);
      }
      tile_a_transposed<D>(a, room.pull, tile * 16, mix_output);
      EACH(n, 4) {
        tile_b<D>(b, room.attended, tile * 16, mix_input + n * 8);
        multiply(mix_sum[n], a, b);
      }
    }
    float c[TILES][4];
    EACH(tile, TILES) clear_tile(c[tile]);
    EACH(p, 3) {
      EACH(k, 4) {
        EACH(tile, TILES) {
          unsigned a[4];
          tile_a<D>(a, room.split_grad[p], tile * 16, k * 16);
          multiply(c[tile], a, qkv_back[p][k]);
        }
      }
    }
    EACH(tile, TILES) put_tile<D>(room.push, tile * 16, warp * 8, c[tile]);
    __syncthreads();
    float own[OWN][2];
    EACH(n, OWN) get2(OWNED(room.push), own[n]);
    norm_backward<OWN, 2>(x, scale, g, own, dg, db);
    EACH(n, OWN) { EACH(i, 2) rest[n][i] += own[n][i]; }
    put_own(grad, group, rows, rest);
  }
  const long long part = (long long)blockIdx.x * parts;
  EACH(n, 8)
    put_sums(qkv_grad + part + (whole_plane * D + whole_output) * D + n * 8, D, qkv_sum[n]);
  EACH(n, 4) {
    put_sums(qkv_grad + part + (2 * D + half_output) * D + half_input + n * 8, D, half_sum[n]);
    put_sums(mix_grad + part + mix_output * D + mix_input + n * 8, D, mix_sum[n]);
  }
  // The biases of queries, keys and values: both rows' warps of a head.
  __syncthreads();
  float (*const sums)[D] = (float (*)[D])room.normed;
  EACH(p, 3) {
    EACH(n, 2) {
      add_quads(split_sum[p][n]);
      if (threadIdx.x % LANES < 4)
        store<2>(sums[row * 3 + p] + feature + n * 8 + PAIR, split_sum[p][n]);
    }
  }
  __syncthreads();
  if (threadIdx.x < 3 * D)
    qkv_bias_grad[part + threadIdx.x] = sums[0][threadIdx.x] + sums[3][threadIdx.x];
  put_lane_sums(sums, dg, gain_grad + part);
  put_lane_sums(sums, db, gain_bias_grad + part);
  put_lane_sums(sums, dc, mix_bias_grad + part);
}
