#include "entity_policy.hpp"

#include <cassert>
#include <map>
#include <stdexcept>
#include <vector>

#include "entity_network.hpp"

#ifdef ENTITY_NETWORK_AMX
#include <sys/syscall.h>
#include <unistd.h>

namespace entity_network {

bool Supported() {
  static const bool supported = [] {
    if (!__builtin_cpu_supports("avx512f") ||
        !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512vl") ||
        !__builtin_cpu_supports("avx512bf16") ||
        !__builtin_cpu_supports("amx-tile") ||
        !__builtin_cpu_supports("amx-bf16")) {
      return false;
    }
    // Linux gives a process the tile registers only when it asks.
    constexpr int kRequestPermission = 0x1023, kTileData = 18;
    return syscall(SYS_arch_prctl, kRequestPermission, kTileData) == 0;
  }();
  return supported;
}

}  // namespace entity_network
#endif

namespace entity_policy {

#ifdef ENTITY_NETWORK_AMX

using namespace entity_network;

namespace {

// Agents encoded at a time.  Their tokens fill three tiles, and everything the
// transformer reads and writes for them stays in the 48 KB first-level cache.
constexpr int kBatch = 2;
constexpr int kBatchTokens = kBatch * kTokens;
static_assert(kBatchTokens == 3 * 16, "a batch fills whole tiles");
constexpr int kMaxChoices = 256;  // of a head

}  // namespace

#pragma GCC push_options
#pragma GCC target( \
    "avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,fma,amx-tile,amx-bf16")

namespace {

// Hands out consecutive parts of the packed weights.
class Arena {
 public:
  explicit Arena(char* base) : base_(base) {}
  template <typename T>
  T* Take(size_t count) {
    T* part = reinterpret_cast<T*>(base_ + used_);
    used_ += (count * sizeof(T) + 63) / 64 * 64;
    return part;
  }
  size_t used() const { return used_; }

 private:
  char* const base_;
  size_t used_ = 0;
};

// A matrix product with constant weights: rows x in  ->  rows x out.
class Linear {
 public:
  void Place(Arena& arena, int in, int out) {
    in_blocks_ = RoundUp(in, kPairs) / kPairs;
    out_blocks_ = RoundUp(out, kLanes) / kLanes;
    out_ = out;
    weights_ = arena.Take<Half>(static_cast<size_t>(in_blocks_) * out_blocks_ *
                                kLanes * kPairs);
    bias_ = arena.Take<float>(out_blocks_ * kLanes);
  }

  // Writes the weights to where they were placed.  They come as parts that
  // each cover some of the inputs, side by side.
  struct Part {
    const float* weight;
    int inputs;
    int output_step, input_step;  // floats between outputs, between inputs
  };
  void Pack(const std::vector<Part>& parts, const float* bias) const {
    for (int o = 0; o < out_blocks_ * kLanes; o++) {
      bias_[o] = o < out_ ? bias[o] : 0.0f;
    }
    Half* packed = weights_;
    for (int out_block = 0; out_block < out_blocks_; out_block++) {
      for (int i = 0; i < in_blocks_ * kPairs; i += 2, packed += kPairs) {
        const __m512 even = Input(parts, out_block * kLanes, i);
        const __m512 odd = Input(parts, out_block * kLanes, i + 1);
        const __m512i low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20,
                                              5, 21, 6, 22, 7, 23);
        const __m512i high = _mm512_add_epi32(low, _mm512_set1_epi32(8));
        _mm512_store_si512(packed,
                           Halves(_mm512_permutex2var_ps(even, low, odd),
                                  _mm512_permutex2var_ps(even, high, odd)));
      }
    }
  }

  int in_stride() const { return in_blocks_ * kPairs; }
  int out_stride() const { return out_blocks_ * kLanes; }
  const float* bias() const { return bias_; }

  // Reads and writes `rows` rounded up to 16 rows, in_stride() values and
  // out_stride() sums apart.
  __attribute__((noinline)) void Multiply(const Half* in, int rows,
                                          float* out) const {
    const int chunks = RoundUp(rows, 16) / 16;
    for (int out_block = 0; out_block < out_blocks_; out_block += 2) {
      const bool wide = out_block + 1 < out_blocks_;
      for (int chunk = 0; chunk < chunks; chunk += 2) {
        const bool tall = chunk + 1 < chunks;
        if (tall) {
          wide ? Block<true, true>(in, out, chunk, out_block)
               : Block<true, false>(in, out, chunk, out_block);
        } else {
          wide ? Block<false, true>(in, out, chunk, out_block)
               : Block<false, false>(in, out, chunk, out_block);
        }
      }
    }
  }

  // 16 of the outputs, the ones from 16 * out_block on, for `chunks` times 16
  // rows; with or without the bias.
  template <int chunks, bool biased>
  INLINE_MEMBER void Columns(const Half* in, int out_block, float* out,
                             int out_stride) const {
    static_assert(chunks == 2 || chunks == 3, "two or three tiles of rows");
    const long in_bytes = in_stride() * sizeof(Half);
    const long out_bytes = out_stride * sizeof(float);
    const Half* weights = weights_ + static_cast<long>(out_block) * in_blocks_ *
                                         kLanes * kPairs;
    const float* bias = bias_ + out_block * kLanes;
    if (biased) {
      _tile_loadd(0, bias, 0);
      _tile_loadd(1, bias, 0);
      if (chunks == 3) _tile_loadd(2, bias, 0);
    } else {
      _tile_zero(0);
      _tile_zero(1);
      if (chunks == 3) _tile_zero(2);
    }
    for (int i = 0; i < in_blocks_; i++) {
      const Half* x = in + i * kPairs;
      _tile_loadd(6, weights + i * kLanes * kPairs, 64);
      _tile_loadd(3, x, in_bytes);
      _tile_dpbf16ps(0, 3, 6);
      _tile_loadd(4, x + 16 * in_stride(), in_bytes);
      _tile_dpbf16ps(1, 4, 6);
      if (chunks == 3) {
        _tile_loadd(5, x + 32 * in_stride(), in_bytes);
        _tile_dpbf16ps(2, 5, 6);
      }
    }
    _tile_stored(0, out, out_bytes);
    _tile_stored(1, out + 16 * out_stride, out_bytes);
    if (chunks == 3) _tile_stored(2, out + 32 * out_stride, out_bytes);
  }

 private:
  // The weights of input `i` in the 16 outputs from `first` on.
  __m512 Input(const std::vector<Part>& parts, int first, int i) const {
    const __mmask16 columns = 0xffff >> std::max(0, first + kLanes - out_);
    for (const Part& part : parts) {
      if (i < part.inputs) {
        const __m512i outputs = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                                  10, 11, 12, 13, 14, 15);
        return _mm512_mask_i32gather_ps(
            _mm512_setzero_ps(), columns,
            _mm512_mullo_epi32(outputs, _mm512_set1_epi32(part.output_step)),
            part.weight + static_cast<long>(first) * part.output_step +
                static_cast<long>(i) * part.input_step, 4);
      }
      i -= part.inputs;
    }
    return _mm512_setzero_ps();
  }

  template <bool tall, bool wide>
  INLINE void Kernel(const Half* in, float* out, const Half* weights,
                     const float* bias, int in_blocks, int out_blocks) {
    const long in_bytes = in_blocks * kPairs * sizeof(Half);
    const long out_bytes = out_blocks * kLanes * sizeof(float);
    const long next = static_cast<long>(in_blocks) * kLanes * kPairs;
    // Every row starts as the bias.
    _tile_loadd(0, bias, 0);
    if (wide) _tile_loadd(1, bias + kLanes, 0);
    if (tall) _tile_loadd(2, bias, 0);
    if (tall && wide) _tile_loadd(3, bias + kLanes, 0);
    for (int in_block = 0; in_block < in_blocks; in_block++) {
      const Half* w = weights + in_block * kLanes * kPairs;
      const Half* x = in + in_block * kPairs;
      _tile_loadd(4, x, in_bytes);
      _tile_loadd(6, w, 64);
      _tile_dpbf16ps(0, 4, 6);
      if (wide) {
        _tile_loadd(7, w + next, 64);
        _tile_dpbf16ps(1, 4, 7);
      }
      if (tall) {
        _tile_loadd(5, x + 16 * in_blocks * kPairs, in_bytes);
        _tile_dpbf16ps(2, 5, 6);
        if (wide) _tile_dpbf16ps(3, 5, 7);
      }
    }
    _tile_stored(0, out, out_bytes);
    if (wide) _tile_stored(1, out + kLanes, out_bytes);
    if (tall) _tile_stored(2, out + 16 * out_blocks * kLanes, out_bytes);
    if (tall && wide) {
      _tile_stored(3, out + 16 * out_blocks * kLanes + kLanes, out_bytes);
    }
  }

  template <bool tall, bool wide>
  void Block(const Half* in, float* out, int chunk, int out_block) const {
    Kernel<tall, wide>(
        in + static_cast<long>(chunk) * 16 * in_stride(),
        out + static_cast<long>(chunk) * 16 * out_stride() + out_block * kLanes,
        weights_ +
            static_cast<long>(out_block) * in_blocks_ * kLanes * kPairs,
        bias_ + out_block * kLanes, in_blocks_, out_blocks_);
  }

  int out_ = 0, in_blocks_ = 0, out_blocks_ = 0;
  Half* weights_ = nullptr;
  float* bias_ = nullptr;
};

struct Add {
  __m512 operator()(__m512 a, __m512 b) const { return _mm512_add_ps(a, b); }
};
struct Max {
  __m512 operator()(__m512 a, __m512 b) const { return _mm512_max_ps(a, b); }
};

// Combines each of 16 registers into one float.
template <typename Combine>
INLINE __m512 Reduce(const __m512* in, Combine combine) {
  __m512 a[8], b[4];
  for (int i = 0; i < 8; i++) {
    a[i] = combine(_mm512_unpacklo_ps(in[2 * i], in[2 * i + 1]),
                   _mm512_unpackhi_ps(in[2 * i], in[2 * i + 1]));
  }
  for (int i = 0; i < 4; i++) {
    const __m512d x = _mm512_castps_pd(a[2 * i]);
    const __m512d y = _mm512_castps_pd(a[2 * i + 1]);
    b[i] = combine(_mm512_castpd_ps(_mm512_unpacklo_pd(x, y)),
                   _mm512_castpd_ps(_mm512_unpackhi_pd(x, y)));
  }
  const __m512 low = combine(_mm512_shuffle_f32x4(b[0], b[1], 0x88),
                             _mm512_shuffle_f32x4(b[0], b[1], 0xdd));
  const __m512 high = combine(_mm512_shuffle_f32x4(b[2], b[3], 0x88),
                              _mm512_shuffle_f32x4(b[2], b[3], 0xdd));
  return combine(_mm512_shuffle_f32x4(low, high, 0x88),
                 _mm512_shuffle_f32x4(low, high, 0xdd));
}

// Layer norm of 16 tokens, to bfloat16 or in place.  First adds `change` and
// its `shift`, the same for every token, and keeps those sums (null: neither).
INLINE void Normalize(float* tokens, const float* change, const float* shift,
                      const float* weight, const float* bias, Half* out) {
  __m512 sums[16], squares[16];
  for (int t = 0; t < 16; t++) {
    float* token = tokens + t * kWidth;
    __m512 x[4];
    for (int i = 0; i < 4; i++) {
      x[i] = _mm512_load_ps(token + i * kLanes);
      if (change != nullptr) {
        x[i] = _mm512_add_ps(
            _mm512_add_ps(x[i], _mm512_load_ps(change + t * kWidth +
                                               i * kLanes)),
            _mm512_load_ps(shift + i * kLanes));
        _mm512_store_ps(token + i * kLanes, x[i]);
      }
    }
    sums[t] = _mm512_add_ps(_mm512_add_ps(x[0], x[1]), _mm512_add_ps(x[2], x[3]));
    __m512 square = _mm512_mul_ps(x[0], x[0]);
    for (int i = 1; i < 4; i++) square = _mm512_fmadd_ps(x[i], x[i], square);
    squares[t] = square;
  }
  const __m512 share = _mm512_set1_ps(1.0f / kWidth);
  const __m512 mean = _mm512_mul_ps(Reduce(sums, Add()), share);
  const __m512 variance = _mm512_add_ps(
      _mm512_max_ps(_mm512_fnmadd_ps(mean, mean,
                                     _mm512_mul_ps(Reduce(squares, Add()),
                                                   share)),
                    _mm512_setzero_ps()),
      _mm512_set1_ps(1e-5f));
  const __m512 guess = _mm512_rsqrt14_ps(variance);
  const __m512 half = _mm512_mul_ps(variance, _mm512_set1_ps(0.5f));
  const __m512 scale = _mm512_mul_ps(
      guess, _mm512_fnmadd_ps(_mm512_mul_ps(guess, guess), half,
                              _mm512_set1_ps(1.5f)));
  alignas(64) float scales[16], shifts[16];
  _mm512_store_ps(scales, scale);
  _mm512_store_ps(shifts, _mm512_mul_ps(scale, mean));
  __m512 w[4], b[4];
  for (int i = 0; i < 4; i++) {
    w[i] = _mm512_load_ps(weight + i * kLanes);
    b[i] = _mm512_load_ps(bias + i * kLanes);
  }
  for (int t = 0; t < 16; t++) {
    float* token = tokens + t * kWidth;
    const __m512 by = _mm512_set1_ps(scales[t]);
    const __m512 less = _mm512_set1_ps(shifts[t]);
    __m512 y[4];
    for (int i = 0; i < 4; i++) {
      y[i] = _mm512_fmadd_ps(
          _mm512_fmsub_ps(_mm512_load_ps(token + i * kLanes), by, less), w[i],
          b[i]);
    }
    if (out != nullptr) {
      _mm512_store_si512(out + t * kWidth, Halves(y[0], y[1]));
      _mm512_store_si512(out + t * kWidth + kPairs, Halves(y[2], y[3]));
    } else {
      for (int i = 0; i < 4; i++) _mm512_store_ps(token + i * kLanes, y[i]);
    }
  }
}

// Turns 16 registers, each holding eight pairs of two tokens, into eight with
// a pair of 16 tokens each; `in` has the tokens 0 to 15 two by two.
INLINE void TransposePairs(const __m512i* in, Half* out) {
  __m512i a[8], b[8];
  // in[i]: tokens 2i, 2i + 1, four 128-bit parts: (2i: 0-3, 4-7, 2i+1: ...).
  for (int i = 0; i < 8; i += 4) {
    // Tokens 2i and 2i + 2: pairs 0-3 / 4-7 of four tokens at a time.
    a[i] = _mm512_unpacklo_epi32(in[i], in[i + 1]);
    a[i + 1] = _mm512_unpackhi_epi32(in[i], in[i + 1]);
    a[i + 2] = _mm512_unpacklo_epi32(in[i + 2], in[i + 3]);
    a[i + 3] = _mm512_unpackhi_epi32(in[i + 2], in[i + 3]);
    b[i] = _mm512_unpacklo_epi64(a[i], a[i + 2]);
    b[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 2]);
    b[i + 2] = _mm512_unpacklo_epi64(a[i + 1], a[i + 3]);
    b[i + 3] = _mm512_unpackhi_epi64(a[i + 1], a[i + 3]);
  }
  // b[p]: tokens 0 2 4 6 of pair p | of pair p + 4 | tokens 1 3 5 7 of both;
  // b[p + 4]: the same of tokens 8 to 15.
  const __m512i first = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17,
                                          25, 18, 26, 19, 27);
  const __m512i second = _mm512_add_epi32(first, _mm512_set1_epi32(4));
  for (int p = 0; p < 4; p++) {
    _mm512_store_si512(out + p * kPairs,
                       _mm512_permutex2var_epi32(b[p], first, b[p + 4]));
    _mm512_store_si512(out + (p + 4) * kPairs,
                       _mm512_permutex2var_epi32(b[p], second, b[p + 4]));
  }
}

// Two rows of numbers as pairs of bfloat16 values, cut off rather than rounded.
// That makes them 0.28% smaller on average; whoever uses them corrects for it.
constexpr float kCutOff = 1.0f + 0.00281794f;
constexpr __mmask32 kSecondOfPairs = 0xaaaaaaaa;
INLINE __m512i Pairs(__m512 first, __m512 second,
                     __mmask32 with = kSecondOfPairs) {
  return _mm512_mask_blend_epi16(
      with, _mm512_srli_epi32(_mm512_castps_si512(first), 16),
      _mm512_castps_si512(second));
}

// Turns the scores of 16 queries, 24 keys each and 32 floats apart, into shares
// that add up to one, among the keys in `present`: two and two queries have the
// same.  Writes them as pairs: keys 0 and 16, 1 and 17, ... 7 and 23, then 8 to
// 15 alone.  Good to bfloat16's eight bits, no more.  The last eight keys of
// two queries share a register.
//
// Without `safe` it returns false if the scores of a query are so large, or
// all so small, that their powers leave the range of a float.
template <bool safe>
INLINE bool Shares(const float* scores, const uint32_t* present, Half* out) {
  static_assert(kTokens == kLanes + 8, "a register and a half of keys");
  constexpr __mmask16 kFirst = 0x00ff, kSecond = 0xff00;
  // As powers of two, over sqrt(head width) = 4.
  const __m512 unit = _mm512_set1_ps(1.44269504f * 0.25f);
  const auto last_keys = [&](int i) __attribute__((always_inline)) {
    const float* row = scores + i * 4 * kLanes + kLanes;
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(row)),
                              _mm256_load_ps(row + 2 * kLanes), 1);
  };
  const auto both = [](const float* two) __attribute__((always_inline)) {
    return _mm512_mask_broadcastss_ps(_mm512_set1_ps(two[0]), kSecond,
                                      _mm_load_ss(two + 1));
  };
  __m512 whole[16];
  alignas(64) float top[16], scale[16];
  if (safe) {
    const __m512 lowest = _mm512_set1_ps(-1e30f);
    for (int q = 0; q < 16; q++) {
      const float* row = scores + q * 2 * kLanes;
      const __mmask16 here = present[q], rest = present[q] >> 16 & kFirst;
      const __m512 most = _mm512_mask_max_ps(lowest, here, lowest,
                                             _mm512_load_ps(row));
      whole[q] = _mm512_mask_max_ps(most, rest, most,
                                    _mm512_load_ps(row + kLanes));
    }
    _mm512_store_ps(top, Reduce(whole, Max()));
  }
  const auto power = [&](__m512 x, __mmask16 mask)
      __attribute__((always_inline)) {
    x = _mm512_mul_ps(x, unit);
    // 2^x = 2^floor(x) (a polynomial in what is left)
    const __m512 rest = _mm512_reduce_ps(x, 1);
    __m512 y = _mm512_set1_ps(7.802452e-2f);
    y = _mm512_fmadd_ps(y, rest, _mm512_set1_ps(2.2606718e-1f));
    y = _mm512_fmadd_ps(y, rest, _mm512_set1_ps(6.9583352e-1f));
    y = _mm512_fmadd_ps(y, rest, _mm512_set1_ps(9.9992522e-1f));
    return _mm512_maskz_scalef_ps(mask, y, x);
  };
  __m512 low[16], high[8];
  for (int i = 0; i < 8; i++) {
    __m512 a = _mm512_load_ps(scores + i * 4 * kLanes);
    __m512 b = _mm512_load_ps(scores + i * 4 * kLanes + 2 * kLanes);
    __m512 c = last_keys(i);
    if (safe) {
      a = _mm512_sub_ps(a, _mm512_set1_ps(top[2 * i]));
      b = _mm512_sub_ps(b, _mm512_set1_ps(top[2 * i + 1]));
      c = _mm512_sub_ps(c, both(top + 2 * i));
    }
    const __mmask16 here = present[2 * i];
    const __mmask16 rest = (present[2 * i] >> 16 & 0xff) * 0x101;
    low[2 * i] = a = power(a, here);
    low[2 * i + 1] = b = power(b, here);
    high[i] = c = power(c, rest);
    whole[2 * i] = _mm512_mask_add_ps(a, kFirst, a, c);
    whole[2 * i + 1] = _mm512_mask_add_ps(b, kSecond, b, c);
  }
  const __m512 total = Reduce(whole, Add());
  if (!safe) {
    const __mmask16 fine = _mm512_mask_cmp_ps_mask(
        _mm512_cmp_ps_mask(total, _mm512_set1_ps(1e-30f), _CMP_GT_OQ), total,
        _mm512_set1_ps(1e36f), _CMP_LT_OQ);
    if (fine != 0xffff) return false;
  }
  _mm512_store_ps(scale, _mm512_mul_ps(_mm512_rcp14_ps(total),
                                       _mm512_set1_ps(kCutOff * kCutOff)));
  constexpr __mmask32 kPaired = kSecondOfPairs & 0xffff;
  for (int i = 0; i < 8; i++) {
    const __m512 a = _mm512_set1_ps(scale[2 * i]);
    const __m512 b = _mm512_set1_ps(scale[2 * i + 1]);
    const __m512 last = _mm512_mul_ps(high[i], b);
    _mm512_store_si512(out + 2 * i * kPairs,
                       Pairs(_mm512_mul_ps(low[2 * i], a),
                             _mm512_mul_ps(high[i], a), kPaired));
    _mm512_store_si512(out + (2 * i + 1) * kPairs,
                       Pairs(_mm512_mul_ps(low[2 * i + 1], b),
                             _mm512_shuffle_f32x4(last, last, 0xee), kPaired));
  }
  return true;
}

INLINE void Softmax(const float* scores, const uint32_t* present, Half* out) {
  if (__builtin_expect(!Shares<false>(scores, present, out), 0)) {
    Shares<true>(scores, present, out);
  }
}

}  // namespace

struct EntityPolicy::Network {
  struct Norm {
    float *weight = nullptr, *bias = nullptr;
    void Place(Arena& arena, int size) {
      weight = arena.Take<float>(size);
      bias = arena.Take<float>(size);
    }
  };
  struct Layer {
    Linear project, output, widen, narrow;
    Norm attention_norm, forward_norm;
  };

  Network(int layers, int hidden, int directions, int buttons)
      : layers(layers), hidden(hidden), directions(directions),
        buttons(buttons), blocks(layers) {
    const auto expect = [this](const std::string& name, int size) {
      parameters[name].resize(size);
      missing[name] = true;
    };
    const auto matrix = [&](const std::string& name, int in, int out) {
      expect(name + ".weight", in * out);
      expect(name + ".bias", out);
    };
    matrix("encoder.context", kContextInputs, kWidth);
    matrix("encoder.ball", kBallInputs, kWidth);
    matrix("encoder.player", kPlayerInputs - kRoles, kWidth);
    expect("encoder.role_embedding.weight", kRoles * kWidth);
    for (int i = 0; i < layers; i++) {
      const std::string block = Block(i);
      expect(block + "self_attn.in_proj_weight", 3 * kWidth * kWidth);
      expect(block + "self_attn.in_proj_bias", 3 * kWidth);
      matrix(block + "self_attn.out_proj", kWidth, kWidth);
      matrix(block + "linear1", kWidth, kForward);
      matrix(block + "linear2", kForward, kWidth);
      matrix(block + "norm1", 1, kWidth);
      matrix(block + "norm2", 1, kWidth);
    }
    matrix("encoder.norm", 1, kWidth);
    matrix("encoder.output.0", kPooled, hidden);
    matrix("encoder.output.2", 1, hidden);
    expect("rnn.weight_ih_l0", 4 * hidden * hidden);
    expect("rnn.weight_hh_l0", 4 * hidden * hidden);
    expect("rnn.bias_ih_l0", 4 * hidden);
    expect("rnn.bias_hh_l0", 4 * hidden);
    matrix("actor_direction", hidden, directions);
    matrix("actor_button", hidden, buttons);
    matrix("critic", hidden, 1);
    weights_size = Place(nullptr);
  }

  static std::string Block(int layer) {
    return "encoder.blocks." + std::to_string(layer) + ".";
  }

  // Points every part of the network at packed weights starting at `base`;
  // returns how many bytes they take.
  size_t Place(char* base) {
    Arena arena(base);
    context.Place(arena, kContextInputs, kWidth);
    ball.Place(arena, kBallInputs, kWidth);
    player.Place(arena, kPlayerInputs, kWidth);
    for (Layer& layer : blocks) {
      layer.project.Place(arena, kWidth, 3 * kWidth);
      layer.output.Place(arena, kWidth, kWidth);
      layer.widen.Place(arena, kWidth, kForward);
      layer.narrow.Place(arena, kForward, kWidth);
      layer.attention_norm.Place(arena, kWidth);
      layer.forward_norm.Place(arena, kWidth);
    }
    final_norm.Place(arena, kWidth);
    pooled.Place(arena, kPooled, hidden);
    output_norm.Place(arena, hidden);
    gates.Place(arena, 2 * hidden, 4 * hidden);
    direction_head.Place(arena, hidden, directions);
    button_head.Place(arena, hidden, buttons);
    critic.Place(arena, hidden, 1);
    return arena.used();
  }

  // Writes the loaded parameters to where the network points.
  void Pack() const {
    const auto values = [this](const std::string& name) {
      return parameters.at(name).data();
    };
    const auto pack = [&](const Linear& linear, const std::string& name,
                          int in) {
      linear.Pack({{values(name + ".weight"), in, in, 1}},
                  values(name + ".bias"));
    };
    const auto norm = [&](const Norm& target, const std::string& name,
                          int size) {
      std::copy_n(values(name + ".weight"), size, target.weight);
      std::copy_n(values(name + ".bias"), size, target.bias);
    };
    pack(context, "encoder.context", kContextInputs);
    pack(ball, "encoder.ball", kBallInputs);
    // The role embedding as one-hot inputs of the player projection.
    constexpr int plain = kPlayerInputs - kRoles;
    player.Pack({{values("encoder.player.weight"), plain, plain, 1},
                 {values("encoder.role_embedding.weight"), kRoles, 1, kWidth}},
                values("encoder.player.bias"));
    for (int i = 0; i < layers; i++) {
      const std::string name = Block(i);
      const Layer& layer = blocks[i];
      layer.project.Pack(
          {{values(name + "self_attn.in_proj_weight"), kWidth, kWidth, 1}},
          values(name + "self_attn.in_proj_bias"));
      pack(layer.output, name + "self_attn.out_proj", kWidth);
      pack(layer.widen, name + "linear1", kWidth);
      pack(layer.narrow, name + "linear2", kForward);
      norm(layer.attention_norm, name + "norm1", kWidth);
      norm(layer.forward_norm, name + "norm2", kWidth);
    }
    norm(final_norm, "encoder.norm", kWidth);
    pack(pooled, "encoder.output.0", kPooled);
    norm(output_norm, "encoder.output.2", hidden);
    // The LSTM's two projections as one, of (encoded row, memory).
    std::vector<float> bias(4 * hidden);
    for (int o = 0; o < 4 * hidden; o++) {
      bias[o] = values("rnn.bias_ih_l0")[o] + values("rnn.bias_hh_l0")[o];
    }
    gates.Pack({{values("rnn.weight_ih_l0"), hidden, hidden, 1},
                {values("rnn.weight_hh_l0"), hidden, hidden, 1}}, bias.data());
    pack(direction_head, "actor_direction", hidden);
    pack(button_head, "actor_button", hidden);
    pack(critic, "critic", hidden);
  }

  void Reserve(int rows) {
    const size_t few = RoundUp(rows, 16);
    inputs.Resize(few * std::max(kPooled, 2 * hidden));
    sums.Resize(few * std::max({4 * hidden, 2 * kWidth, pooled.out_stride(),
                                direction_head.out_stride(),
                                button_head.out_stride(),
                                critic.out_stride()}));
    encoded.Resize(few * hidden);
    globals.Resize(few * 2 * kWidth);
    work.Resize(1);
  }

  // Embeds the context and the ball of every row (EntityEncoderV2.
  // _build_features and the projections of _attend).
  void EmbedGlobals(const float* observations) {
    const int rows = active.size();
    Half* context_in = inputs.get();
    Half* ball_in = context_in + RoundUp(rows, 16) * kPairs;
    alignas(64) float c[kPairs], b[kPairs];
    for (int r = 0; r < rows; r++) {
      GlobalInputs(observations + active[r] * kObservation, c, b);
      _mm512_store_si512(context_in + r * kPairs,
                         Halves(_mm512_load_ps(c), _mm512_load_ps(c + 16)));
      _mm512_store_si512(ball_in + r * kPairs,
                         Halves(_mm512_load_ps(b), _mm512_load_ps(b + 16)));
    }
    context.Multiply(context_in, rows, globals.get());
    ball.Multiply(ball_in, rows, globals.get() + RoundUp(rows, 16) * kWidth);
  }

  // The players of one row, by bit: all that are there, the agent itself, the
  // others.
  struct Players {
    uint32_t present, self, mates, opponents;
  };

  // Writes the inputs of the player projection.
  static Players PlayerInputs(const float* row, Half* in) {
    uint32_t here = 0, mate = 0, self = 0;
    const __m128 pitch = _mm_setr_ps(kPitchX, kPitchY, kPitchX, kPitchY);
    const __m128 tiny = _mm_set1_ps(1e-8f);
    for (int p = 0; p < kPlayers; p++, row += entity_rows::kPlayerFeatures) {
      if (!(row[kPresent] > 0.5f)) {
        _mm512_store_si512(in + p * kPairs, _mm512_setzero_si512());
        continue;
      }
      const bool is_mate = row[kTeammate] > 0.5f;
      const bool is_self = row[kIsSelf] > 0.5f;
      const bool keeper = row[kGoalkeeper] > 0.5f;
      here |= 1u << p;
      mate |= static_cast<uint32_t>(is_mate) << p;
      self |= static_cast<uint32_t>(is_self) << p;
      const int role = is_self ? 0 : is_mate ? (keeper ? 1 : 2)
                                             : (keeper ? 3 : 4);
      // Bearings to the player and from the player to the ball.
      static_assert(kPlayerBallOffset == kPlayerOffset + 2, "one register");
      const __m128 offsets =
          _mm_mul_ps(_mm_loadu_ps(row + kPlayerOffset), pitch);
      const __m128 squares = _mm_mul_ps(offsets, offsets);
      const __m128 both = _mm_add_ps(
          _mm_add_ps(squares, _mm_shuffle_ps(squares, squares, 0xb1)), tiny);
      const __m128 bearings = _mm_div_ps(offsets, _mm_sqrt_ps(both));
      const __mmask16 mask = (1 << entity_rows::kPlayerFeatures) - 1;
      // The register is full with the first bearing; the rest and the role go
      // to the next one.
      static_assert(entity_rows::kPlayerFeatures == 15, "one bearing fits");
      const __m512 low = _mm512_mask_broadcastss_ps(
          Limit(_mm512_maskz_loadu_ps(mask, row)), 0x8000, bearings);
      const __m512 high = _mm512_mask_mov_ps(
          _mm512_maskz_permutexvar_ps(
              0x7, _mm512_setr_epi32(1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                     0), _mm512_castps128_ps512(bearings)),
          static_cast<__mmask16>(1 << (3 + role)), _mm512_set1_ps(1.0f));
      _mm512_store_si512(in + p * kPairs, Halves(low, high));
    }
    return {here, here & self, here & mate & ~self, here & ~mate};
  }

  // Working memory of one batch of agents.  Tiles are read and written 16 rows
  // at a time, which can reach past the last token.
  struct Work {
    static constexpr int kRows = kBatchTokens + 16;
    alignas(64) float tokens[kRows][kWidth];
    alignas(64) Half inputs[kRows][kWidth];
    alignas(64) float change[kRows][kWidth];
    alignas(64) Half forward[kRows][kForward];
    alignas(64) float attended[kHeads][kRows][kLanes];
    // The rest is used over and over, to stay in the first-level cache.
    // Products on their way to the next step, 16 numbers per token:
    alignas(64) float columns[3][kRows][kLanes];
    // Of one head:
    alignas(64) Half queries[kRows][kLanes];
    // Pairs of eight rows, then zeros to fill the tile.
    alignas(64) Half keys[kBatch][2][16][kPairs];
    alignas(64) Half values[kBatch][16][kPairs];
    alignas(64) float scores[kRows][2 * kLanes];
    alignas(64) Half shares[kRows][kPairs];
  };

  // The queries, keys and values of one head, to `columns`.
  template <int chunks>
  INLINE void Project(const Layer& layer, int head, Work& w) {
    for (int part = 0; part < 3; part++) {
      layer.project.Columns<chunks, true>(w.inputs[0], part * kHeads + head,
                                          w.columns[part][0], kLanes);
    }
  }

  // Lays out `columns` for the products of the attention.
  template <int agents>
  INLINE void Arrange(Work& w) {
    for (int t = 0; t < agents * kTokens; t += 2) {
      _mm512_store_si512(w.queries[t],
                         Halves(_mm512_load_ps(w.columns[0][t]),
                                _mm512_load_ps(w.columns[0][t + 1])));
    }
    for (int a = 0; a < agents; a++) {
      __m512i pairs[2][8];
      for (int i = 0; i < 16; i++) {
        const float* two = w.columns[1][a * kTokens + 2 * i];
        pairs[i / 8][i % 8] =
            i < kTokens / 2
                ? Halves(_mm512_load_ps(two), _mm512_load_ps(two + kLanes))
                : _mm512_setzero_si512();
      }
      TransposePairs(pairs[0], w.keys[a][0][0]);
      TransposePairs(pairs[1], w.keys[a][1][0]);
      // In the pairs of Shares().
      for (int i = 0; i < 16; i++) {
        const float* value = w.columns[2][a * kTokens + i];
        const __m512 first = _mm512_load_ps(value);
        _mm512_store_si512(
            w.values[a][i],
            i < kTokens - 16
                ? Pairs(first, _mm512_load_ps(value + 16 * kLanes))
                : Pairs(first, _mm512_setzero_ps()));
      }
    }
  }

  // Self-attention of a batch; the result, all but the bias of its last
  // projection, is the `change` of the tokens.
  template <int agents>
  static void Attend(const Layer& layer, const Players* players, Work& w) {
    constexpr int chunks = agents == 2 ? 3 : 2;
    constexpr int count = agents * kTokens;
    uint32_t present[chunks * 16];
    for (int t = 0; t < chunks * 16; t++) {
      present[t] = players[std::min(t / kTokens, agents - 1)].present << 2 | 3;
    }
    Project<chunks>(layer, 0, w);
    for (int head = 0; head < kHeads; head++) {
      Arrange<agents>(w);
      for (int a = 0; a < agents; a++) {
        // A tile row of queries reaches into the next token's: those meet the
        // zeros after the keys.
        const Half* query = w.queries[a * kTokens];
        float* scores = w.scores[a * kTokens];
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        _tile_loadd(4, query, kLanes * sizeof(Half));
        _tile_loadd(6, w.keys[a][0], 64);
        _tile_dpbf16ps(0, 4, 6);
        _tile_loadd(7, w.keys[a][1], 64);
        _tile_dpbf16ps(1, 4, 7);
        _tile_loadd(5, query + 16 * kLanes, kLanes * sizeof(Half));
        _tile_dpbf16ps(2, 5, 6);
        _tile_dpbf16ps(3, 5, 7);
        _tile_stored(0, scores, 128);
        _tile_stored(1, scores + kLanes, 128);
        _tile_stored(2, scores + 32 * kLanes, 128);
        _tile_stored(3, scores + 33 * kLanes, 128);
      }
      // What tiles store takes a while to arrive.  So the products of the next
      // head go first: they keep the matrix unit busy during the softmax.
      if (head + 1 < kHeads) Project<chunks>(layer, head + 1, w);
      for (int t = 0; t < chunks * 16; t += 16) {
        Softmax(w.scores[t], present + t, w.shares[t]);
      }
      for (int a = 0; a < agents; a++) {
        const Half* shares = w.shares[a * kTokens];
        float* out = w.attended[head][a * kTokens];
        _tile_zero(0);
        _tile_zero(1);
        _tile_loadd(6, w.values[a], 64);
        _tile_loadd(4, shares, 64);
        _tile_dpbf16ps(0, 4, 6);
        _tile_loadd(5, shares + 16 * kPairs, 64);
        _tile_dpbf16ps(1, 5, 6);
        _tile_stored(0, out, 64);
        _tile_stored(1, out + 16 * kLanes, 64);
      }
    }
    for (int t = 0; t < count; t++) {
      static_assert(kHeads == 4, "two registers of two heads");
      for (int i = 0; i < 2; i++) {
        _mm512_store_si512(w.inputs[t] + i * kPairs,
                           Halves(_mm512_load_ps(w.attended[2 * i][t]),
                                  _mm512_load_ps(w.attended[2 * i + 1][t])));
      }
    }
    for (int o = 0; o < kWidth / kLanes; o++) {
      layer.output.Columns<chunks, false>(w.inputs[0], o,
                                          w.change[0] + o * kLanes, kWidth);
    }
  }

  // The feed-forward half of a layer, likewise without the last bias.
  template <int agents>
  static void Forward(const Layer& layer, Work& w) {
    constexpr int chunks = agents == 2 ? 3 : 2;
    const __m512 zero = _mm512_setzero_ps();
    for (int o = 0; o < kForward / kLanes; o += 2) {
      layer.widen.Columns<chunks, true>(w.inputs[0], o, w.columns[0][0], kLanes);
      layer.widen.Columns<chunks, true>(w.inputs[0], o + 1, w.columns[1][0],
                                        kLanes);
      for (int t = 0; t < agents * kTokens; t++) {
        _mm512_store_si512(
            w.forward[t] + o * kLanes,
            Halves(_mm512_max_ps(_mm512_load_ps(w.columns[0][t]), zero),
                   _mm512_max_ps(_mm512_load_ps(w.columns[1][t]), zero)));
      }
    }
    for (int o = 0; o < kWidth / kLanes; o++) {
      layer.narrow.Columns<chunks, false>(w.forward[0], o,
                                          w.change[0] + o * kLanes, kWidth);
    }
  }

  // Mean and maximum of the players in `mask`; zero if there are none.
  static void Pool(const float* players, uint32_t mask, __m512* mean,
                   __m512* top) {
    for (int i = 0; i < 4; i++) {
      mean[i] = _mm512_setzero_ps();
      top[i] = _mm512_set1_ps(mask ? -1e30f : 0.0f);
    }
    const int count = __builtin_popcount(mask);
    for (; mask; mask &= mask - 1) {
      const float* token = players + __builtin_ctz(mask) * kWidth;
      for (int i = 0; i < 4; i++) {
        const __m512 x = _mm512_load_ps(token + i * kLanes);
        mean[i] = _mm512_add_ps(mean[i], x);
        top[i] = _mm512_max_ps(top[i], x);
      }
    }
    const __m512 scale = _mm512_set1_ps(1.0f / std::max(count, 1));
    for (int i = 0; i < 4; i++) mean[i] = _mm512_mul_ps(mean[i], scale);
  }

  // Encodes the active rows from `first` on into inputs of the last projection.
  template <int agents>
  void EncodeBatch(const float* observations, int first) {
    constexpr int chunks = agents == 2 ? 3 : 2;
    Work& w = *work.get();
    const int padded = RoundUp(active.size(), 16);
    Players players[agents];
    for (int a = 0; a < agents; a++) {
      players[a] = PlayerInputs(
          observations + active[first + a] * kObservation +
              entity_rows::kContext + entity_rows::kBallFeatures,
          w.forward[0] + a * kPlayers * kPairs);
    }
    // Absent players get tokens too, but nobody looks at them.
    for (int o = 0; o < kWidth / kLanes; o++) {
      float* embedded = w.columns[0][0];
      player.Columns<chunks, true>(w.forward[0], o, embedded, kLanes);
      for (int a = 0; a < agents; a++) {
        const float* global = globals.get() + (first + a) * kWidth + o * kLanes;
        float* token = w.tokens[a * kTokens] + o * kLanes;
        _mm512_store_ps(token, _mm512_load_ps(global));
        _mm512_store_ps(token + kWidth,
                        _mm512_load_ps(global + padded * kWidth));
        for (int p = 0; p < kPlayers; p++) {
          _mm512_store_ps(
              token + (2 + p) * kWidth,
              _mm512_load_ps(embedded + (a * kPlayers + p) * kLanes));
        }
      }
    }

    // The bias of the last change to the tokens; null before the first.
    const float* shift = nullptr;
    const auto normalize = [&](const Norm& norm, Half* out)
        __attribute__((always_inline)) {
      for (int t = 0; t < chunks * 16; t += 16) {
        Normalize(w.tokens[t], shift == nullptr ? nullptr : w.change[t], shift,
                  norm.weight, norm.bias,
                  out == nullptr ? nullptr : out + t * kWidth);
      }
    };
    for (const Layer& layer : blocks) {
      normalize(layer.attention_norm, w.inputs[0]);
      Attend<agents>(layer, players, w);
      shift = layer.output.bias();
      normalize(layer.forward_norm, w.inputs[0]);
      Forward<agents>(layer, w);
      shift = layer.narrow.bias();
    }
    normalize(final_norm, nullptr);

    for (int a = 0; a < agents; a++) {
      const float* row = w.tokens[a * kTokens];
      __m512 pools[7][4], unused[4];
      for (int i = 0; i < 4; i++) {
        pools[0][i] = _mm512_load_ps(row + i * kLanes);
        pools[1][i] = _mm512_load_ps(row + kWidth + i * kLanes);
      }
      row += 2 * kWidth;
      Pool(row, players[a].self, pools[2], unused);
      Pool(row, players[a].mates, pools[3], pools[4]);
      Pool(row, players[a].opponents, pools[5], pools[6]);
      Half* out = inputs.get() + (first + a) * pooled.in_stride();
      for (int p = 0; p < 7; p++) {
        _mm512_store_si512(out + p * kWidth, Halves(pools[p][0], pools[p][1]));
        _mm512_store_si512(out + p * kWidth + kPairs,
                           Halves(pools[p][2], pools[p][3]));
      }
    }
  }

  void Encode(const float* observations) {
    const int rows = active.size();
    EmbedGlobals(observations);
    int first = 0;
    for (; first + kBatch <= rows; first += kBatch) {
      EncodeBatch<kBatch>(observations, first);
    }
    if (first < rows) EncodeBatch<1>(observations, first);

    pooled.Multiply(inputs.get(), rows, sums.get());
    const int registers = hidden / kLanes;
    const __m512 zero = _mm512_setzero_ps();
    for (int r = 0; r < rows; r++) {
      const float* sum = sums.get() + r * hidden;
      float* out = encoded.get() + r * hidden;
      __m512 total = zero, squares = zero;
      for (int i = 0; i < registers; i++) {
        const __m512 x = _mm512_max_ps(_mm512_load_ps(sum + i * kLanes), zero);
        _mm512_store_ps(out + i * kLanes, x);
        total = _mm512_add_ps(total, x);
      }
      const __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(total) / hidden);
      for (int i = 0; i < registers; i++) {
        const __m512 x = _mm512_sub_ps(_mm512_load_ps(out + i * kLanes), mean);
        squares = _mm512_fmadd_ps(x, x, squares);
      }
      const __m512 scale = _mm512_set1_ps(
          1.0f / std::sqrt(_mm512_reduce_add_ps(squares) / hidden + 1e-5f));
      for (int i = 0; i < hidden; i += kLanes) {
        const __m512 x = _mm512_mul_ps(
            _mm512_sub_ps(_mm512_load_ps(out + i), mean), scale);
        _mm512_store_ps(out + i, _mm512_fmadd_ps(
            x, _mm512_load_ps(output_norm.weight + i),
            _mm512_load_ps(output_norm.bias + i)));
      }
    }
  }

  void Remember(float* memory, float* cells) {
    const int rows = active.size();
    for (int r = 0; r < rows; r++) {
      Half* in = inputs.get() + r * 2 * hidden;
      for (int i = 0; i < hidden; i += kPairs) {
        const float* x = encoded.get() + r * hidden + i;
        const float* h = memory + active[r] * hidden + i;
        _mm512_store_si512(in + i, Halves(_mm512_load_ps(x),
                                          _mm512_load_ps(x + 16)));
        _mm512_store_si512(in + hidden + i, Halves(_mm512_loadu_ps(h),
                                                   _mm512_loadu_ps(h + 16)));
      }
    }
    gates.Multiply(inputs.get(), rows, sums.get());
    for (int r = 0; r < rows; r++) {
      const float* sum = sums.get() + r * 4 * hidden;
      for (int i = 0; i < hidden; i += kLanes) {
        const auto gate = [&](int g) __attribute__((always_inline)) {
          return _mm512_load_ps(sum + g * hidden + i);
        };
        float* c = cells + active[r] * hidden + i;
        const __m512 next = _mm512_fmadd_ps(
            Sigmoid(gate(1)), _mm512_loadu_ps(c),
            _mm512_mul_ps(Sigmoid(gate(0)), Tanh(gate(2))));
        _mm512_storeu_ps(c, next);
        _mm512_storeu_ps(memory + active[r] * hidden + i,
                         _mm512_mul_ps(Sigmoid(gate(3)), Tanh(next)));
      }
    }
  }

  // Writes the log-softmax of a head's `count` scores for every row, draws a
  // choice from it with uniform[2 * row] and adds that choice's
  // log-probability to `chosen`.
  void Choose(const Linear& head, int rows, int count, const double* uniform,
              float* log_probabilities, int stride, float* chosen) {
    head.Multiply(inputs.get(), rows, sums.get());
    alignas(64) float share[kMaxChoices];
    const int padded = head.out_stride();
    const __mmask16 last = 0xffff >> (padded - count);
    for (int r = 0; r < rows; r++) {
      const float* sum = sums.get() + r * padded;
      float* out = log_probabilities + r * stride;
      __m512 top = _mm512_set1_ps(-1e30f), total = _mm512_setzero_ps();
      for (int i = 0; i < padded; i += kLanes) {
        const __mmask16 mask = i + kLanes < padded ? 0xffff : last;
        top = _mm512_mask_max_ps(top, mask, top, _mm512_load_ps(sum + i));
      }
      top = _mm512_set1_ps(_mm512_reduce_max_ps(top));
      for (int i = 0; i < padded; i += kLanes) {
        const __mmask16 mask = i + kLanes < padded ? 0xffff : last;
        const __m512 score = _mm512_sub_ps(_mm512_load_ps(sum + i), top);
        const __m512 raised = _mm512_maskz_mov_ps(mask, Exp(score));
        _mm512_mask_storeu_ps(out + i, mask, score);
        _mm512_store_ps(share + i, raised);
        total = _mm512_add_ps(total, raised);
      }
      const float whole = _mm512_reduce_add_ps(total);
      const float log_whole = std::log(whole);
      for (int i = 0; i < count; i++) out[i] -= log_whole;
      constexpr double kErrorOfWhole = 1e-6;
      double left = std::min(uniform[2 * r], 1.0 - kErrorOfWhole) * whole;
      int choice = 0;
      while (choice < count && (left -= share[choice]) >= 0.0) choice++;
      assert(choice < count);
      choices[r] = choice;
      chosen[r] += out[choice];
    }
  }

  void Act(const float* observations, int rows, const bool* restart,
           float* memory, float* cells, const double* uniform, int* actions,
           float* log_probabilities, float* chosen, float* values) {
    Reserve(rows);
    active.clear();
    for (int r = 0; r < rows; r++) {
      if (restart != nullptr && restart[r]) {
        std::fill_n(memory + r * hidden, hidden, 0.0f);
        std::fill_n(cells + r * hidden, hidden, 0.0f);
      }
      const float* row = observations + r * kObservation;
      if (!std::all_of(row, row + kObservation,
                       [](float x) { return x == 0.0f; })) {
        active.push_back(r);
      }
    }
    Tiles tiles;
    if (!active.empty()) {
      Encode(observations);
      Remember(memory, cells);
    }
    for (int i = 0; i < rows * hidden; i += kPairs) {
      _mm512_store_si512(inputs.get() + i,
                         Halves(_mm512_loadu_ps(memory + i),
                                _mm512_loadu_ps(memory + i + 16)));
    }
    const int stride = directions + buttons;
    std::fill_n(chosen, rows, 0.0f);
    choices.resize(rows);
    Choose(direction_head, rows, directions, uniform, log_probabilities, stride,
           chosen);
    for (int r = 0; r < rows; r++) actions[r] = choices[r] * buttons;
    Choose(button_head, rows, buttons, uniform + 1,
           log_probabilities + directions, stride, chosen);
    for (int r = 0; r < rows; r++) actions[r] += choices[r];
    critic.Multiply(inputs.get(), rows, sums.get());
    for (int r = 0; r < rows; r++) {
      values[r] = sums.get()[r * critic.out_stride()];
    }
  }

  const int layers, hidden, directions, buttons;
  std::map<std::string, std::vector<float>> parameters;
  std::map<std::string, bool> missing;
  Linear context, ball, player, pooled, gates, direction_head, button_head,
      critic;
  std::vector<Layer> blocks;
  Norm final_norm, output_norm;

  size_t weights_size = 0;
  Buffer<char> own_weights;
  bool ready = false;

  // Work space.  Results of a product are `sums`; `inputs` those of the next.
  // `globals` are the embedded contexts, then the embedded balls.
  Buffer<float> sums, encoded, globals;
  Buffer<Half> inputs;
  Buffer<Work> work;
  // The rows that are not all zero.
  std::vector<int> active, choices;
};

#pragma GCC pop_options

bool Supported() { return entity_network::Supported(); }

EntityPolicy::EntityPolicy(int layers, int hidden, int directions,
                           int buttons) {
  if (!Supported()) {
    throw std::runtime_error("this CPU has no AMX bfloat16 matrix unit");
  }
  if (layers < 1 || hidden < kPairs || hidden % kPairs || directions < 1 ||
      buttons < 1 || std::max(directions, buttons) > kMaxChoices) {
    throw std::invalid_argument("unsupported entity policy sizes");
  }
  network_.reset(new Network(layers, hidden, directions, buttons));
}

bool EntityPolicy::Load(const std::string& name, const float* values,
                        size_t size) {
  const auto found = network_->parameters.find(name);
  if (found == network_->parameters.end() || found->second.size() != size) {
    return false;
  }
  std::copy(values, values + size, found->second.begin());
  network_->missing.erase(name);
  return true;
}

size_t EntityPolicy::WeightsSize() const { return network_->weights_size; }

namespace {

void NeedCacheLines(const char* weights) {
  if (reinterpret_cast<uintptr_t>(weights) % 64 != 0) {
    throw std::invalid_argument("the weights must start on a cache line");
  }
}

}  // namespace

bool EntityPolicy::Pack(char* weights) {
  NeedCacheLines(weights);
  if (!network_->missing.empty()) return false;
  network_->Place(weights);
  network_->Pack();
  network_->ready = true;
  return true;
}

bool EntityPolicy::Finish() {
  network_->own_weights.Resize(network_->weights_size);
  if (!Pack(network_->own_weights.get())) return false;
  network_->parameters.clear();
  return true;
}

void EntityPolicy::Use(const char* weights) {
  NeedCacheLines(weights);
  network_->Place(const_cast<char*>(weights));
  network_->ready = true;
}

void EntityPolicy::Act(const float* observations, int rows,
                       const bool* restart, float* hidden, float* cell,
                       const double* uniform, int* actions,
                       float* log_probabilities, float* chosen,
                       float* values) {
  if (!network_->ready) {
    throw std::logic_error("the entity policy has no weights yet");
  }
  network_->Act(observations, rows, restart, hidden, cell, uniform, actions,
                log_probabilities, chosen, values);
}

int EntityPolicy::hidden() const { return network_->hidden; }
int EntityPolicy::directions() const { return network_->directions; }
int EntityPolicy::buttons() const { return network_->buttons; }

#else  // ENTITY_NETWORK_AMX

struct EntityPolicy::Network {};

bool Supported() { return false; }

EntityPolicy::EntityPolicy(int, int, int, int) {
  throw std::runtime_error("built without AMX support");
}
bool EntityPolicy::Load(const std::string&, const float*, size_t) {
  return false;
}
size_t EntityPolicy::WeightsSize() const { return 0; }
bool EntityPolicy::Pack(char*) { return false; }
bool EntityPolicy::Finish() { return false; }
void EntityPolicy::Use(const char*) {}
void EntityPolicy::Act(const float*, int, const bool*, float*, float*,
                       const double*, int*, float*, float*, float*) {}
int EntityPolicy::hidden() const { return 0; }
int EntityPolicy::directions() const { return 0; }
int EntityPolicy::buttons() const { return 0; }

#endif  // ENTITY_NETWORK_AMX

EntityPolicy::~EntityPolicy() {}

}  // namespace entity_policy
