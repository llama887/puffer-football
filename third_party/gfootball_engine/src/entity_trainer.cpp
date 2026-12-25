#include "entity_trainer.hpp"

#include <stdexcept>

#include "entity_network.hpp"

#ifdef ENTITY_NETWORK_AMX
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>
#endif

namespace entity_trainer {

#ifdef ENTITY_NETWORK_AMX

using namespace entity_network;

#pragma GCC push_options
#pragma GCC target( \
    "avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,fma,prfchw,amx-tile," \
    "amx-bf16")

namespace {

// How numbers are laid out.  Activations and gradients are matrices with a row
// per feature and a column (a lane of the registers) per token, so that sums
// over a token's features are plain sums of registers.  The matrix unit adds
// up pairs of bfloat16 values: its left operand has the pairs side by side,
// its right operand has them on top of each other, in one 32-bit lane.
//
// Two agents are encoded at a time.  Their 48 tokens fill three registers: the
// first 16 tokens of the one, the first 16 of the other, and the last eight of
// each.
constexpr int kBatch = 2;
constexpr int kLast = kTokens - kLanes;
constexpr int kTokenLanes = kBatch * kTokens;
constexpr int kRegisters = kTokenLanes / kLanes;
static_assert(kRegisters == 3 && kLast == 8, "the layout described above");
constexpr __mmask16 kOne = 0x00ff, kOther = 0xff00;  // whose last tokens
typedef float Lanes[kTokenLanes];

// Rows of a segment encoded one after the other, and batches whose weight
// gradients are added up in one go.
constexpr int kRows = 32;
constexpr int kTogether = 4;
constexpr int kInner = kTogether * kTokenLanes;

// Steps of a segment: a multiple of kRows, at most this.
constexpr int kMaxHorizon = 256;

// The inputs of a player token, rounded up for the gradient's operands.
constexpr int kPlayerRows = RoundUp(kPlayerInputs, kPairs);
static_assert(kContextInputs == kPairs && kBallInputs == kLanes,
              "gradients of these weights are added up in place");

INLINE __m512 Load(const float* x) { return _mm512_load_ps(x); }
INLINE __m512 Zero() { return _mm512_setzero_ps(); }
INLINE __m512 All(float x) { return _mm512_set1_ps(x); }

// The first `count` lanes.
INLINE __mmask16 UpTo(int count) {
  return count >= 16 ? 0xffff : count <= 0 ? 0 : (1 << count) - 1;
}

// Two registers as pairs of bfloat16 values, one pair per lane.
constexpr __mmask32 kSecondOfPairs = 0xaaaaaaaa;
INLINE __m512i Rounded(__m512 x) {
  return _mm512_add_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(0x8000));
}
INLINE __m512i First(__m512 x) { return _mm512_srli_epi32(Rounded(x), 16); }
INLINE __m512i WithSecond(__m512i first, __m512 second) {
  return _mm512_mask_blend_epi16(kSecondOfPairs, first, Rounded(second));
}
INLINE __m512i Pairs(__m512 first, __m512 second) {
  return WithSecond(First(first), second);
}

INLINE void Transpose(__m512i* x) {
  __m512i a[16], b[16];
#pragma GCC unroll 8
  for (int i = 0; i < 16; i += 2) {
    a[i] = _mm512_unpacklo_epi32(x[i], x[i + 1]);
    a[i + 1] = _mm512_unpackhi_epi32(x[i], x[i + 1]);
  }
#pragma GCC unroll 4
  for (int i = 0; i < 16; i += 4) {
    b[i] = _mm512_unpacklo_epi64(a[i], a[i + 2]);
    b[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 2]);
    b[i + 2] = _mm512_unpacklo_epi64(a[i + 1], a[i + 3]);
    b[i + 3] = _mm512_unpackhi_epi64(a[i + 1], a[i + 3]);
  }
#pragma GCC unroll 4
  for (int i = 0; i < 4; i++) {
    const __m512i p = _mm512_shuffle_i32x4(b[i], b[4 + i], 0x88);
    const __m512i q = _mm512_shuffle_i32x4(b[i], b[4 + i], 0xdd);
    const __m512i r = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0x88);
    const __m512i s = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0xdd);
    x[i] = _mm512_shuffle_i32x4(p, r, 0x88);
    x[8 + i] = _mm512_shuffle_i32x4(p, r, 0xdd);
    x[4 + i] = _mm512_shuffle_i32x4(q, s, 0x88);
    x[12 + i] = _mm512_shuffle_i32x4(q, s, 0xdd);
  }
}

INLINE void Transpose(__m512* x) {
  __m512i y[16];
#pragma GCC unroll 16
  for (int i = 0; i < 16; i++) y[i] = _mm512_castps_si512(x[i]);
  Transpose(y);
#pragma GCC unroll 16
  for (int i = 0; i < 16; i++) x[i] = _mm512_castsi512_ps(y[i]);
}

// Eight registers to 16 rows of eight lanes, each followed by zeros.
INLINE void TransposeEight(const __m512i* x, Half* out) {
  __m512i a[8], b[8];
#pragma GCC unroll 4
  for (int i = 0; i < 8; i += 2) {
    a[i] = _mm512_unpacklo_epi32(x[i], x[i + 1]);
    a[i + 1] = _mm512_unpackhi_epi32(x[i], x[i + 1]);
  }
#pragma GCC unroll 2
  for (int i = 0; i < 8; i += 4) {
    b[i] = _mm512_unpacklo_epi64(a[i], a[i + 2]);
    b[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 2]);
    b[i + 2] = _mm512_unpacklo_epi64(a[i + 1], a[i + 3]);
    b[i + 3] = _mm512_unpackhi_epi64(a[i + 1], a[i + 3]);
  }
  const __m512i low = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
  const __m512i high = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
#pragma GCC unroll 4
  for (int i = 0; i < 4; i++) {
    const __m512i p = _mm512_permutex2var_epi64(b[i], low, b[4 + i]);
    const __m512i q = _mm512_permutex2var_epi64(b[i], high, b[4 + i]);
    const __m512i rows[4] = {
        _mm512_zextsi256_si512(_mm512_castsi512_si256(p)),
        _mm512_zextsi256_si512(_mm512_extracti64x4_epi64(p, 1)),
        _mm512_zextsi256_si512(_mm512_castsi512_si256(q)),
        _mm512_zextsi256_si512(_mm512_extracti64x4_epi64(q, 1))};
    for (int j = 0; j < 4; j++) {
      _mm512_store_si512(out + (i + 4 * j) * kPairs, rows[j]);
    }
  }
}

// ln(x) for positive x.
INLINE __m512 Log(__m512 x) {
  const __m512 part = _mm512_getmant_ps(x, _MM_MANT_NORM_p75_1p5,
                                        _MM_MANT_SIGN_src);
  const __m512 power = _mm512_sub_ps(_mm512_getexp_ps(x),
                                     _mm512_getexp_ps(part));
  const __m512 r = _mm512_sub_ps(part, All(1.0f));
  const float terms[] = {-1.1514610310e-1f, 1.1676998740e-1f,
                         -1.2420140846e-1f, 1.4249322787e-1f,
                         -1.6668057665e-1f, 2.0000714765e-1f,
                         -2.4999993993e-1f, 3.3333331174e-1f, -0.5f};
  __m512 y = All(7.0376836292e-2f);
  for (float term : terms) y = _mm512_fmadd_ps(y, r, All(term));
  y = _mm512_fmadd_ps(_mm512_mul_ps(r, r), y, r);
  return _mm512_fmadd_ps(power, All(0.693147181f), y);
}

// An operand of the matrix unit: where its tiles are, in values from a tile to
// the one below it, to the one beside it, and from one of its rows to the next.
struct Operand {
  const Half* data;
  long below, beside, row;
  Operand() {}
  Operand(const Half* data, long below, long beside, long row)
      : data(data), below(below), beside(beside), row(row) {}
  // Plain rows in memory, `row` values apart.
  Operand(const Half* data, long row)
      : data(data), below(16 * row), beside(kPairs), row(row) {}
  // What is left below its first `tiles`.
  INLINE_MEMBER Operand Down(int tiles) const {
    return Operand(data + tiles * below, below, beside, row);
  }
};

template <int tall, int wide, bool add>
INLINE void Block(const Operand& a, const Operand& b, int depth, float* out,
                  long stride) {
  const long bytes = stride * sizeof(float);
  if (add) {
    _tile_loadd(0, out, bytes);
    if (wide > 1) _tile_loadd(1, out + kLanes, bytes);
    if (tall > 1) _tile_loadd(2, out + 16 * stride, bytes);
    if (tall > 1 && wide > 1) _tile_loadd(3, out + 16 * stride + kLanes, bytes);
  } else {
    _tile_zero(0);
    if (wide > 1) _tile_zero(1);
    if (tall > 1) _tile_zero(2);
    if (tall > 1 && wide > 1) _tile_zero(3);
  }
  const long a_bytes = a.row * sizeof(Half), b_bytes = b.row * sizeof(Half);
  const Half *x = a.data, *y = b.data;
  for (int k = 0; k < depth; k++, x += a.beside, y += b.below) {
    _tile_loadd(4, x, a_bytes);
    _tile_loadd(6, y, b_bytes);
    _tile_dpbf16ps(0, 4, 6);
    if (wide > 1) {
      _tile_loadd(7, y + b.beside, b_bytes);
      _tile_dpbf16ps(1, 4, 7);
    }
    if (tall > 1) {
      _tile_loadd(5, x + a.below, a_bytes);
      _tile_dpbf16ps(2, 5, 6);
      if (wide > 1) _tile_dpbf16ps(3, 5, 7);
    }
  }
  _tile_stored(0, out, bytes);
  if (wide > 1) _tile_stored(1, out + kLanes, bytes);
  if (tall > 1) _tile_stored(2, out + 16 * stride, bytes);
  if (tall > 1 && wide > 1) _tile_stored(3, out + 16 * stride + kLanes, bytes);
}

// out = a b, or with `add` out += a b.  In tiles: `rows` x `depth` times
// `depth` x `columns`; the rows of `out` are `stride` numbers apart.
template <bool add>
__attribute__((noinline)) void Multiply(Operand a, Operand b, int rows,
                                        int columns, int depth, float* out,
                                        long stride) {
  Operand left = a, right = b;
  for (int m = 0; m < rows; m += 2) {
    left.data = a.data + m * a.below;
    for (int n = 0; n < columns; n += 2) {
      right.data = b.data + n * b.beside;
      float* to = out + m * 16 * stride + n * kLanes;
      if (m + 1 < rows) {
        n + 1 < columns ? Block<2, 2, add>(left, right, depth, to, stride)
                        : Block<2, 1, add>(left, right, depth, to, stride);
      } else {
        n + 1 < columns ? Block<1, 2, add>(left, right, depth, to, stride)
                        : Block<1, 1, add>(left, right, depth, to, stride);
      }
    }
  }
}

// One tile row of a weight matrix to be packed for the matrix unit: as a left
// operand that turns inputs into outputs, transposed (`back`) for the
// gradients' way, or as right operands that do the same to rows.
struct Piece {
  const float* from;
  long stride;  // from an output's weights to the next's
  int out, in;
  bool back, right;
  Operand to;
  int row;
};

void Pack(const Piece& piece) {
  const int depth = RoundUp(piece.back ? piece.out : piece.in, 32) / 32;
  for (int k = 0; k < depth; k++) {
    __m512i rows[16];
    if (!piece.back) {
      const int left = piece.in - 32 * k;
      for (int r = 0; r < 16; r++) {
        const int o = 16 * piece.row + r;
        if (o >= piece.out) {
          rows[r] = _mm512_setzero_si512();
          continue;
        }
        const float* w = piece.from + o * piece.stride + 32 * k;
        rows[r] = Halves(_mm512_maskz_loadu_ps(UpTo(left), w),
                         _mm512_maskz_loadu_ps(UpTo(left - 16), w + 16));
      }
    } else {
      __m512 low[16], high[16];
      const __mmask16 inputs = UpTo(piece.in - 16 * piece.row);
      const float* w = piece.from + 16 * piece.row;
      for (int r = 0; r < 16; r++) {
        const int o = 32 * k + r;
        low[r] = o < piece.out
            ? _mm512_maskz_loadu_ps(inputs, w + o * piece.stride) : Zero();
        high[r] = o + 16 < piece.out
            ? _mm512_maskz_loadu_ps(inputs, w + (o + 16) * piece.stride)
            : Zero();
      }
      Transpose(low);
      Transpose(high);
      for (int r = 0; r < 16; r++) rows[r] = Halves(low[r], high[r]);
    }
    if (piece.right) Transpose(rows);
    Half* to = const_cast<Half*>(piece.to.data) +
        (piece.right ? k * piece.to.below + piece.row * piece.to.beside
                     : piece.row * piece.to.below + k * piece.to.beside);
    for (int r = 0; r < 16; r++) {
      _mm512_store_si512(to + r * piece.to.row, rows[r]);
    }
  }
}

// The players of one agent, by token.
struct Players {
  uint32_t present, self, mates, opponents;
};

// The inputs of the player tokens of two agents (`rows`, observations), by
// lane; those of the other tokens and of absent players are zero.
INLINE void PlayerInputs(const float* const* rows, Lanes* x,
                         Players* players) {
  constexpr __mmask16 kFeatures = (1 << entity_rows::kPlayerFeatures) - 1;
  constexpr int kFirst = entity_rows::kContext + entity_rows::kBallFeatures;
  __mmask16 present[3], mate[3], self[3];
  const auto player = [&](int agent, int token)
      __attribute__((always_inline)) {
    return _mm512_maskz_loadu_ps(
        kFeatures, rows[agent] + kFirst +
                       (token - 2) * entity_rows::kPlayerFeatures);
  };
  for (int part = 0; part < kRegisters; part++) {
    __m512 feature[16];
    if (part < 2) {
      feature[0] = feature[1] = Zero();
      for (int t = 2; t < 16; t++) feature[t] = player(part, t);
    } else {
      for (int t = 0; t < kLast; t++) {
        feature[t] = player(0, kLanes + t);
        feature[kLast + t] = player(1, kLanes + t);
      }
    }
    Transpose(feature);
    const auto flag = [&](int i) __attribute__((always_inline)) {
      return _mm512_cmp_ps_mask(feature[i], All(0.5f), _CMP_GT_OQ);
    };
    const __mmask16 here = present[part] = flag(kPresent);
    mate[part] = flag(kTeammate) & here;
    self[part] = flag(kIsSelf) & here;
    const __mmask16 keeper = flag(kGoalkeeper);
    const auto put = [&](int i, __m512 value) __attribute__((always_inline)) {
      _mm512_store_ps(x[i] + part * kLanes, _mm512_maskz_mov_ps(here, value));
    };
    for (int i = 0; i < entity_rows::kPlayerFeatures; i++) {
      put(i, Limit(feature[i]));
    }
    int next = entity_rows::kPlayerFeatures;
    for (int offset : {kPlayerOffset, kPlayerBallOffset}) {
      const __m512 dx = _mm512_mul_ps(feature[offset], All(kPitchX));
      const __m512 dy = _mm512_mul_ps(feature[offset + 1], All(kPitchY));
      const __m512 shorter = InverseRoot(_mm512_fmadd_ps(
          dx, dx, _mm512_fmadd_ps(dy, dy, All(1e-8f))));
      put(next++, _mm512_mul_ps(dx, shorter));
      put(next++, _mm512_mul_ps(dy, shorter));
    }
    const __mmask16 others = here & ~self[part];
    const __mmask16 roles[kRoles] = {
        self[part], static_cast<__mmask16>(others & mate[part] & keeper),
        static_cast<__mmask16>(others & mate[part] & ~keeper),
        static_cast<__mmask16>(others & ~mate[part] & keeper),
        static_cast<__mmask16>(others & ~mate[part] & ~keeper)};
    for (__mmask16 role : roles) {
      put(next++, _mm512_maskz_mov_ps(role, All(1.0f)));
    }
  }
  for (int a = 0; a < kBatch; a++) {
    const auto tokens = [&](const __mmask16* mask)
        __attribute__((always_inline)) {
      return mask[a] | (mask[2] >> (a * kLast) & 0xffu) << 16;
    };
    const uint32_t here = tokens(present), mates = tokens(mate),
        selves = tokens(self);
    players[a] = {here | 3u, selves, mates & ~selves, here & ~mates};
  }
}

// The lane of a token of one of the two agents.
INLINE int Lane(int agent, int token) {
  return token < kLanes ? agent * kLanes + token
                        : 2 * kLanes + agent * kLast + token - kLanes;
}

// A layer norm over the features of each token: x becomes
// (x scale - less) gain + bias.
struct Norm {
  alignas(64) Lanes scale, less;
};

// next = x + change + bias (without a change: x, which must be next), and what
// the layer norm of that needs.
INLINE void Advance(const Lanes* x, const Lanes* change, const float* bias,
                    Lanes* next, Norm* norm) {
  __m512 sum[3] = {Zero(), Zero(), Zero()};
  __m512 square[3] = {Zero(), Zero(), Zero()};
  for (int f = 0; f < kWidth; f++) {
    const __m512 shift = change ? All(bias[f]) : Zero();
#pragma GCC unroll 3
    for (int r = 0; r < kRegisters; r++) {
      __m512 value = Load(x[f] + r * kLanes);
      if (change) {
        value = _mm512_add_ps(
            _mm512_add_ps(value, Load(change[f] + r * kLanes)), shift);
        _mm512_store_ps(next[f] + r * kLanes, value);
      }
      sum[r] = _mm512_add_ps(sum[r], value);
      square[r] = _mm512_fmadd_ps(value, value, square[r]);
    }
  }
  const __m512 share = All(1.0f / kWidth);
  for (int r = 0; r < kRegisters; r++) {
    const __m512 mean = _mm512_mul_ps(sum[r], share);
    const __m512 variance = _mm512_max_ps(
        _mm512_fnmadd_ps(mean, mean, _mm512_mul_ps(square[r], share)), Zero());
    const __m512 scale = InverseRoot(_mm512_add_ps(variance, All(1e-5f)));
    _mm512_store_ps(norm->scale + r * kLanes, scale);
    _mm512_store_ps(norm->less + r * kLanes, _mm512_mul_ps(scale, mean));
  }
}

INLINE __m512 Standard(const Lanes* x, const Norm& norm, int f, int r) {
  return _mm512_fmsub_ps(Load(x[f] + r * kLanes), Load(norm.scale + r * kLanes),
                         Load(norm.less + r * kLanes));
}

typedef Half PairedRows[2 * kTokenLanes];
INLINE void PutPairs(const __m512 (*value)[kRegisters], Half* row) {
#pragma GCC unroll 3
  for (int r = 0; r < kRegisters; r++) {
    _mm512_store_si512(row + r * kPairs, Pairs(value[0][r], value[1][r]));
  }
}

// Has the cache line at `p` ready for writing soon.  Whatever is kept for later
// is out of the first-level cache by the time it is written again, and stores
// wait for one another.
INLINE void WillWrite(const void* p) { _mm_prefetch(p, _MM_HINT_ET0); }

// The gradient of a weight is a product over tokens, and what the matrix unit
// pairs are tokens a register apart.  The last registers of two batches make
// the pairs of a block between those of their first two.  These are the
// operands for kTogether batches, tile after tile.
constexpr int kBlocks = kInner / kPairs;
template <int height>
struct LeftRows {
  alignas(64) Half tiles[kBlocks][height][kPairs];
  Operand operand() const {
    return Operand(tiles[0][0], 16 * kPairs, height * kPairs, kPairs);
  }
};
template <int width>
struct RightRows {
  alignas(64) Half tiles[kBlocks][width / 16][16][kPairs];
  alignas(64) __m512i half[width];
  Operand operand() const {
    return Operand(tiles[0][0][0], width * kPairs, 16 * kPairs, kPairs);
  }
};

class LeftOperand {
 public:
  template <int height>
  LeftOperand(LeftRows<height>* to, int batch)
      : first_(to->tiles[batch / 2 * 3 + (batch % 2 ? 2 : 0)][0]),
        last_(to->tiles[batch / 2 * 3 + 1][0]), second_(batch % 2) {}
  INLINE_MEMBER void Put(int f, __m512 a, __m512 b, __m512 last) const {
    Half* const row = first_ + f * kPairs;
    Half* const last_row = last_ + f * kPairs;
    WillWrite(row + kAhead);
    WillWrite(last_row + kAhead);
    _mm512_store_si512(row, Pairs(a, b));
    _mm512_store_si512(
        last_row, second_ ? WithSecond(_mm512_load_si512(last_row), last)
                          : First(last));
  }

 private:
  static constexpr int kAhead = 12 * kPairs;
  Half *const first_, *const last_;
  const bool second_;
};

template <int width>
class RightOperand {
 public:
  RightOperand(RightRows<width>* to, int batch) : to_(to), batch_(batch) {}
  // Features come in order.
  INLINE_MEMBER void Put(int f, __m512 a, __m512 b, __m512 last) {
    const int i = f % 16, block = batch_ / 2 * 3;
    Half (*const first)[kPairs] =
        to_->tiles[block + (batch_ % 2 ? 2 : 0)][f / 16];
    WillWrite(first[i]);
    first_[i] = Pairs(a, b);
    if (batch_ % 2) {
      WillWrite(to_->tiles[block + 1][f / 16][i]);
      last_[i] = WithSecond(to_->half[f], last);
    } else {
      to_->half[f] = First(last);
    }
    if (i < 15) return;
    Flush(first_, first);
    if (batch_ % 2) Flush(last_, to_->tiles[block + 1][f / 16]);
  }

 private:
  static INLINE_MEMBER void Flush(__m512i* x, Half (*to)[kPairs]) {
    Transpose(x);
    for (int i = 0; i < 16; i++) _mm512_store_si512(to[i], x[i]);
  }
  RightRows<width>* const to_;
  const int batch_;
  __m512i first_[16], last_[16];
};

// For inputs whose gradient is not wanted.
struct Nowhere {
  template <typename To>
  Nowhere(To*, int) {}
  INLINE_MEMBER void Put(int, __m512, __m512, __m512) {}
};
template <bool keep, int width>
using Kept =
    typename std::conditional<keep, RightOperand<width>, Nowhere>::type;

// The layer norm of x as a right operand and, unless `kept` is Nowhere, for the
// gradient of the weights that it is multiplied with.
template <typename Kept>
INLINE void Normalize(const Lanes* x, const Norm& norm, const float* gain,
                      const float* bias, PairedRows* out, Kept&& kept) {
  for (int f = 0; f < kWidth; f += 2) {
    __m512 value[2][kRegisters];
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
      const __m512 g = All(gain[f + i]), b = All(bias[f + i]);
#pragma GCC unroll 3
      for (int r = 0; r < kRegisters; r++) {
        value[i][r] = _mm512_fmadd_ps(Standard(x, norm, f + i, r), g, b);
      }
      kept.Put(f + i, value[i][0], value[i][1], value[i][2]);
    }
    PutPairs(value, out[f / 2]);
  }
}

// Rows as a right operand and, unless `kept` is Nowhere, for a gradient too.
template <typename Kept>
INLINE void PairRows(const Lanes* x, int rows, PairedRows* out, Kept&& kept) {
  for (int f = 0; f < rows; f += 2) {
    __m512 value[2][kRegisters];
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
#pragma GCC unroll 3
      for (int r = 0; r < kRegisters; r++) {
        value[i][r] = Load(x[f + i] + r * kLanes);
      }
      kept.Put(f + i, value[i][0], value[i][1], value[i][2]);
    }
    PutPairs(value, out[f / 2]);
  }
}

// The same of max(x + bias, 0), rows `first` and on of what it is part of;
// `on` notes where that is x + bias.
template <typename Kept>
INLINE void PairRectified(const Lanes* x, const float* bias, int rows,
                          int first, PairedRows* out,
                          __mmask16 (*on)[kRegisters], Kept&& kept) {
  for (int f = 0; f < rows; f += 2) {
    __m512 value[2][kRegisters];
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
      const int row = first + f + i;
      const __m512 shift = All(bias[row]);
#pragma GCC unroll 3
      for (int r = 0; r < kRegisters; r++) {
        const __m512 y = _mm512_add_ps(Load(x[f + i] + r * kLanes), shift);
        if (on) on[row][r] = _mm512_cmp_ps_mask(y, Zero(), _CMP_GT_OQ);
        value[i][r] = _mm512_max_ps(y, Zero());
      }
      kept.Put(row, value[i][0], value[i][1], value[i][2]);
    }
    PutPairs(value, out[(first + f) / 2]);
  }
}

// Reads `rows` of the gradient of a linear layer's outputs, starting with
// output `first`; where the outputs were rectified, only what is `on`.  Adds
// them up over the tokens for the bias, keeps them for the weights' gradient
// (`left`) and writes them as a right operand.
INLINE void TakeGradient(const Lanes* x, const __mmask16 (*on)[kRegisters],
                         int rows, int first, __m512* sums,
                         const LeftOperand& left, PairedRows* out) {
  for (int f = 0; f < rows; f += 2) {
    __m512 value[2][kRegisters];
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
      __m512* v = value[i];
#pragma GCC unroll 3
      for (int r = 0; r < kRegisters; r++) {
        const float* from = x[f + i] + r * kLanes;
        v[r] = on ? _mm512_maskz_load_ps(on[first + f + i][r], from) : Load(from);
      }
      const int row = first + f + i;
      sums[row] = _mm512_add_ps(_mm512_add_ps(sums[row], v[0]),
                                _mm512_add_ps(v[1], v[2]));
      left.Put(row, v[0], v[1], v[2]);
    }
    PutPairs(value, out[(first + f) / 2]);
  }
}

// Turns `grad`, the gradient of a layer norm's outputs, into that of its
// inputs `x`, plus `skip`, what reaches them past it (null: nothing).  Adds to
// the gradients of the gain and the bias.
INLINE void NormBackward(const Lanes* x, const Norm& norm, const float* gain,
                         Lanes* grad, const Lanes* skip, __m512* gain_sum,
                         __m512* bias_sum) {
  __m512 plain[3] = {Zero(), Zero(), Zero()};
  __m512 along[3] = {Zero(), Zero(), Zero()};
  for (int f = 0; f < kWidth; f++) {
    const __m512 g = All(gain[f]);
    __m512 to_gain = gain_sum[f], to_bias = bias_sum[f];
#pragma GCC unroll 3
    for (int r = 0; r < kRegisters; r++) {
      const __m512 z = Standard(x, norm, f, r);
      __m512 d = Load(grad[f] + r * kLanes);
      to_gain = _mm512_fmadd_ps(d, z, to_gain);
      to_bias = _mm512_add_ps(d, to_bias);
      d = _mm512_mul_ps(d, g);
      _mm512_store_ps(grad[f] + r * kLanes, d);
      plain[r] = _mm512_add_ps(plain[r], d);
      along[r] = _mm512_fmadd_ps(d, z, along[r]);
    }
    gain_sum[f] = to_gain;
    bias_sum[f] = to_bias;
  }
  // scale (d - mean(d) - z mean(d z)), with z = x scale - less.
  __m512 constant[3], slope[3], scale[3];
  for (int r = 0; r < kRegisters; r++) {
    scale[r] = Load(norm.scale + r * kLanes);
    const __m512 share = _mm512_mul_ps(scale[r], All(1.0f / kWidth));
    const __m512 a = _mm512_mul_ps(along[r], share);
    slope[r] = _mm512_mul_ps(a, scale[r]);
    constant[r] = _mm512_fmsub_ps(a, Load(norm.less + r * kLanes),
                                  _mm512_mul_ps(plain[r], share));
  }
  for (int f = 0; f < kWidth; f++) {
#pragma GCC unroll 3
    for (int r = 0; r < kRegisters; r++) {
      __m512 d = _mm512_fmadd_ps(Load(grad[f] + r * kLanes), scale[r],
                                 constant[r]);
      d = _mm512_fnmadd_ps(Load(x[f] + r * kLanes), slope[r], d);
      if (skip) d = _mm512_add_ps(d, Load(skip[f] + r * kLanes));
      _mm512_store_ps(grad[f] + r * kLanes, d);
    }
  }
}

// The products of the attention.  Each is made of two agents' products, with
// what belongs to the last tokens of both in one register.  Operands with
// tokens in their columns have four tiles: the first tokens of the one agent,
// those of the other, and the last tokens of each with zeros for the other's.
typedef Half Wide[4 * kPairs];
typedef Half Narrow[kPairs];

INLINE void PutWide(Half* row, __m512i a, __m512i b, __m512i last) {
  _mm512_store_si512(row, a);
  _mm512_store_si512(row + kPairs, b);
  _mm512_store_si512(row + 2 * kPairs, _mm512_maskz_mov_epi32(kOne, last));
  _mm512_store_si512(row + 3 * kPairs, _mm512_maskz_mov_epi32(kOther, last));
}

// The tokens of each agent as pairs, t and t + 16, side by side.
INLINE void AgentPairs(__m512 a, __m512 b, __m512 last, __m512i* one,
                       __m512i* other) {
  *one = Pairs(a, _mm512_maskz_mov_ps(kOne, last));
  *other = Pairs(b, _mm512_maskz_shuffle_f32x4(kOne, last, last, 0xee));
}

// A head's 16 features (plus `bias`) in the arrangements that are asked for:
// features d and d + 8 as pairs, in eight rows with a column per token
// (by_feature) or side by side with a row per token (by_token); and tokens t
// and t + 16 as pairs side by side, a row per feature (by_agent).
INLINE void Arrange(const Lanes* x, const float* bias, Wide* by_feature,
                    Narrow* by_token, Narrow (*by_agent)[16]) {
  __m512i pairs[kRegisters][8];
  for (int d = 0; d < 8; d++) {
    __m512 value[2][kRegisters];
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
      const int f = d + 8 * i;
#pragma GCC unroll 3
      for (int r = 0; r < kRegisters; r++) {
        value[i][r] = Load(x[f] + r * kLanes);
        if (bias) value[i][r] = _mm512_add_ps(value[i][r], All(bias[f]));
      }
      if (by_agent) {
        __m512i one, other;
        AgentPairs(value[i][0], value[i][1], value[i][2], &one, &other);
        _mm512_store_si512(by_agent[0][f], one);
        _mm512_store_si512(by_agent[1][f], other);
      }
    }
    if (by_feature || by_token) {
#pragma GCC unroll 3
      for (int r = 0; r < kRegisters; r++) {
        pairs[r][d] = Pairs(value[0][r], value[1][r]);
      }
    }
    if (by_feature) {
      PutWide(by_feature[d], pairs[0][d], pairs[1][d], pairs[2][d]);
    }
  }
  if (by_token) {
    for (int r = 0; r < kRegisters; r++) {
      TransposeEight(pairs[r], by_token[r * kLanes]);
    }
  }
}

// A row per pair of queries, q and q + 16, and a column per key, from rows
// that come by key.
class ByQuery {
 public:
  INLINE_MEMBER void Put(int key, __m512 a, __m512 b, __m512 last) {
    if (key < kLanes) {
      AgentPairs(a, b, last, first_[0] + key, first_[1] + key);
    } else {
      const int k = key - kLanes;
      AgentPairs(a, b, last, last_ + k, last_ + k + kLast);
    }
  }
  INLINE_MEMBER void Write(Wide* out) {
    Transpose(first_[0]);
    Transpose(first_[1]);
    Transpose(last_);
    for (int q = 0; q < 16; q++) {
      PutWide(out[q], first_[0][q], first_[1][q], last_[q]);
    }
  }

 private:
  __m512i first_[2][16], last_[16];
};

constexpr long kWideBytes = sizeof(Wide), kLaneBytes = sizeof(Lanes);

// A row per key (and eight without meaning), a column per query: the keys
// by_token times the queries by_feature.
INLINE void KeysTimesQueries(const Narrow* keys, const Wide* queries,
                             Lanes* out) {
  for (int part = 0; part < 2; part++) {
    const Half* one = keys[part ? 2 * kLanes : 0];
    const Half* other = keys[part ? 2 * kLanes + kLast : kLanes];
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_loadd(3, one, 64);
    _tile_loadd(4, queries[0], kWideBytes);
    _tile_dpbf16ps(0, 3, 4);
    _tile_loadd(5, queries[0] + 2 * kPairs, kWideBytes);
    _tile_dpbf16ps(2, 3, 5);
    _tile_loadd(6, other, 64);
    _tile_loadd(7, queries[0] + kPairs, kWideBytes);
    _tile_dpbf16ps(1, 6, 7);
    _tile_loadd(4, queries[0] + 3 * kPairs, kWideBytes);
    _tile_dpbf16ps(2, 6, 4);
    float* to = out[part * 16];
    _tile_stored(0, to, kLaneBytes);
    _tile_stored(1, to + kLanes, kLaneBytes);
    _tile_stored(2, to + 2 * kLanes, kLaneBytes);
  }
}

// A row per feature, a column per token: each agent's own rows (by_agent)
// times its columns, a row per pair of keys or of queries.
INLINE void AgentTimesTokens(const Narrow (*rows)[16], const Wide* columns,
                             Lanes* out) {
  _tile_zero(0);
  _tile_zero(1);
  _tile_zero(2);
  _tile_loadd(3, rows[0][0], 64);
  _tile_loadd(4, columns[0], kWideBytes);
  _tile_dpbf16ps(0, 3, 4);
  _tile_loadd(5, columns[0] + 2 * kPairs, kWideBytes);
  _tile_dpbf16ps(2, 3, 5);
  _tile_loadd(6, rows[1][0], 64);
  _tile_loadd(7, columns[0] + kPairs, kWideBytes);
  _tile_dpbf16ps(1, 6, 7);
  _tile_loadd(4, columns[0] + 3 * kPairs, kWideBytes);
  _tile_dpbf16ps(2, 6, 4);
  _tile_stored(0, out[0], kLaneBytes);
  _tile_stored(1, out[0] + kLanes, kLaneBytes);
  _tile_stored(2, out[0] + 2 * kLanes, kLaneBytes);
}

// Turns the scores of every key (rows) for every query into shares that add up
// to one, among the keys that are there; `by_key` gets rows of keys k and
// k + 16 as pairs.  Without `safe` it returns false if the scores of a query
// are so large, or all so small, that their powers leave the range of a float.
template <bool safe>
INLINE bool Shares(const Lanes* scores, const Players* players, Lanes* shares,
                   Wide* by_key) {
  // As powers of two, over sqrt(head width) = 4.
  const __m512 unit = All(1.44269504f * 0.25f);
  __mmask16 here[kTokens][3];
  for (int k = 0; k < kTokens; k++) {
    const bool one = players[0].present >> k & 1;
    const bool other = players[1].present >> k & 1;
    here[k][0] = one ? 0xffff : 0;
    here[k][1] = other ? 0xffff : 0;
    here[k][2] = (one ? kOne : 0) | (other ? kOther : 0);
  }
  __m512 top[3] = {All(-1e30f), All(-1e30f), All(-1e30f)};
  if (safe) {
    for (int k = 0; k < kTokens; k++) {
      for (int r = 0; r < kRegisters; r++) {
        top[r] = _mm512_mask_max_ps(top[r], here[k][r], top[r],
                                    Load(scores[k] + r * kLanes));
      }
    }
  }
  __m512 total[3] = {Zero(), Zero(), Zero()};
  for (int k = 0; k < kTokens; k++) {
#pragma GCC unroll 3
    for (int r = 0; r < kRegisters; r++) {
      __m512 x = Load(scores[k] + r * kLanes);
      if (safe) x = _mm512_sub_ps(x, top[r]);
      x = _mm512_mul_ps(x, unit);
      // 2^x = 2^floor(x) (a polynomial in what is left)
      const __m512 rest = _mm512_reduce_ps(x, 1);
      __m512 y = All(1.3534167e-2f);
      y = _mm512_fmadd_ps(y, rest, All(5.2011464e-2f));
      y = _mm512_fmadd_ps(y, rest, All(2.4144275e-1f));
      y = _mm512_fmadd_ps(y, rest, All(6.9300383e-1f));
      y = _mm512_fmadd_ps(y, rest, All(1.0000026f));
      y = _mm512_maskz_scalef_ps(here[k][r], y, x);
      _mm512_store_ps(shares[k] + r * kLanes, y);
      total[r] = _mm512_add_ps(total[r], y);
    }
  }
  for (__m512& value : total) {
    if (!safe) {
      const __mmask16 fine = _mm512_mask_cmp_ps_mask(
          _mm512_cmp_ps_mask(value, All(1e-30f), _CMP_GT_OQ), value,
          All(1e36f), _CMP_LT_OQ);
      if (fine != 0xffff) return false;
    }
    value = Inverse(value);
  }
  for (int k = 0; k < 16; k++) {
    __m512i pairs[3];
#pragma GCC unroll 3
    for (int r = 0; r < kRegisters; r++) {
      const auto share = [&](int key) __attribute__((always_inline)) {
        float* at = shares[key] + r * kLanes;
        const __m512 x = _mm512_mul_ps(Load(at), total[r]);
        _mm512_store_ps(at, x);
        return x;
      };
      pairs[r] = First(share(k));
      if (k < kLast) pairs[r] = WithSecond(pairs[r], share(k + 16));
    }
    PutWide(by_key[k], pairs[0], pairs[1], pairs[2]);
  }
  return true;
}

// From the gradient of the shares, `grad`, that of the scores, in the two
// arrangements it is needed in, and the shares in the second one.
INLINE void SharesBackward(const Lanes* shares, const Lanes* grad, Wide* by_key,
                           Wide* by_query, Wide* shares_by_query) {
  __m512 mean[3] = {Zero(), Zero(), Zero()};
  for (int k = 0; k < kTokens; k++) {
#pragma GCC unroll 3
    for (int r = 0; r < kRegisters; r++) {
      mean[r] = _mm512_fmadd_ps(Load(shares[k] + r * kLanes),
                                Load(grad[k] + r * kLanes), mean[r]);
    }
  }
  const __m512 quarter = All(0.25f);
  ByQuery turned, turned_shares;
  for (int first = 0; first < 16; first++) {
    __m512i pairs[3];
    for (int key = first; key < kTokens; key += 16) {
      __m512 share[3], change[3];
#pragma GCC unroll 3
      for (int r = 0; r < kRegisters; r++) {
        share[r] = Load(shares[key] + r * kLanes);
        change[r] = _mm512_mul_ps(
            _mm512_mul_ps(share[r], quarter),
            _mm512_sub_ps(Load(grad[key] + r * kLanes), mean[r]));
        pairs[r] = key < 16 ? First(change[r]) : WithSecond(pairs[r], change[r]);
      }
      turned.Put(key, change[0], change[1], change[2]);
      turned_shares.Put(key, share[0], share[1], share[2]);
    }
    PutWide(by_key[first], pairs[0], pairs[1], pairs[2]);
  }
  turned.Write(by_query);
  turned_shares.Write(shares_by_query);
}

// The pooled tokens of one agent, kWidth / kLanes registers each: context,
// ball, self, then mean and maximum of the teammates and the opponents.
typedef __m512 Pools[7][kWidth / kLanes];

template <typename Visit>
INLINE void ForEach(uint32_t mask, Visit visit) {
  for (; mask; mask &= mask - 1) visit(__builtin_ctz(mask));
}

INLINE void Pool(const float (*tokens)[kWidth], int agent,
                 const Players& players, Pools pools) {
  const auto part = [&](int token, int i) __attribute__((always_inline)) {
    return Load(tokens[Lane(agent, token)] + i * kLanes);
  };
  const auto pool = [&](uint32_t mask, __m512* mean, __m512* top)
      __attribute__((always_inline)) {
    const __m512 share = All(1.0f / std::max(__builtin_popcount(mask), 1));
    for (int i = 0; i < 4; i++) {
      __m512 sum = Zero(), most = All(mask ? -1e30f : 0.0f);
      ForEach(mask, [&](int token) __attribute__((always_inline)) {
        const __m512 x = part(token, i);
        sum = _mm512_add_ps(sum, x);
        most = _mm512_max_ps(most, x);
      });
      mean[i] = _mm512_mul_ps(sum, share);
      if (top) top[i] = most;
    }
  };
  for (int i = 0; i < 4; i++) {
    pools[0][i] = part(0, i);
    pools[1][i] = part(1, i);
  }
  pool(players.self, pools[2], nullptr);
  pool(players.mates, pools[3], pools[4]);
  pool(players.opponents, pools[5], pools[6]);
}

// The gradient of one agent's tokens from that of its pools (7 x kWidth).
INLINE void PoolBackward(const float (*tokens)[kWidth], int agent,
                         const Players& players, const float* grad,
                         float (*tokens_grad)[kWidth]) {
  const auto to = [&](int token, int i) __attribute__((always_inline)) {
    return tokens_grad[Lane(agent, token)] + i * kLanes;
  };
  const auto pooled = [&](int pool, int i) __attribute__((always_inline)) {
    return _mm512_loadu_ps(grad + pool * kWidth + i * kLanes);
  };
  for (int t = 0; t < kTokens; t++) {
    for (int i = 0; i < 4; i++) {
      _mm512_store_ps(to(t, i), t < 2 ? pooled(t, i) : Zero());
    }
  }
  const auto spread = [&](uint32_t mask, int mean, int top)
      __attribute__((always_inline)) {
    const __m512 share = All(1.0f / std::max(__builtin_popcount(mask), 1));
    for (int i = 0; i < 4; i++) {
      const __m512 each = _mm512_mul_ps(pooled(mean, i), share);
      __m512 most = All(-1e30f);
      const auto part = [&](int token) __attribute__((always_inline)) {
        return Load(tokens[Lane(agent, token)] + i * kLanes);
      };
      if (top) {
        ForEach(mask, [&](int token) __attribute__((always_inline)) {
          most = _mm512_max_ps(most, part(token));
        });
      }
      __mmask16 left = 0xffff;
      ForEach(mask, [&](int token) __attribute__((always_inline)) {
        __m512 d = _mm512_add_ps(each, Load(to(token, i)));
        if (top) {
          // The maximum's gradient goes to the first that has it.
          const __mmask16 mine =
              _mm512_mask_cmp_ps_mask(left, part(token), most, _CMP_EQ_OQ);
          left &= ~mine;
          d = _mm512_mask_add_ps(d, mine, d, pooled(top, i));
        }
        _mm512_store_ps(to(token, i), d);
      });
    }
  };
  spread(players.self, 2, 0);
  spread(players.mates, 3, 4);
  spread(players.opponents, 5, 6);
}

// Where the parameters are in the flat arrays: a linear layer's weight and
// bias, or a layer norm's gain and bias.
struct Place {
  size_t weight, bias;
};
struct Places {
  struct Layer {
    Place project, mix, widen, narrow, norms[2];
  };
  Place context, ball, player, last_norm, output, output_norm, input_gates,
      memory_gates, directions, buttons, critic;
  size_t role;
  std::vector<Layer> layers;
};

// The weights as operands (see Piece).
struct Weights {
  struct Layer {
    Operand project, mix, widen, narrow;
    Operand project_back, mix_back, widen_back, narrow_back;
  };
  std::vector<Layer> layers;
  Operand context, ball, player;
  Operand output, output_back;  // right operands
  // The LSTM's gates of (encoded row, memory).
  Operand gates, gates_back;
  // The scores of directions and buttons, then the value.
  Operand heads, heads_back;
};

// What two agents leave behind on their way through the encoder, for the way
// back.
struct Passed {
  struct Layer {
    // Before the attention and before the feed-forward part.
    alignas(64) Lanes tokens[2][kWidth];
    Norm norms[2];
    alignas(64) Lanes shares[kHeads][kTokens];
    // Arrange's; the rows past the last token's stay zero, tiles reach there.
    alignas(64) Narrow queries[kHeads][2][16], keys[kHeads][2][16];
    alignas(64) Narrow values[kHeads][kTokenLanes + kLast];
    // Which numbers the feed-forward part let pass.
    __mmask16 on[kForward][kRegisters];
  };
  alignas(64) Lanes inputs[kPlayerRows];
  Players players[kBatch];
  alignas(64) Lanes last[kWidth];
  Norm last_norm;
  // The layer norm of `last`, a row per token.
  alignas(64) float normal[kTokenLanes][kWidth];
};

// The operands of the encoder's weight gradients, kTogether batches of them.
struct Products {
  struct Layer {
    LeftRows<3 * kWidth> project;
    LeftRows<kWidth> mix, narrow;
    LeftRows<kForward> widen;
    RightRows<kWidth> project_in, mix_in, widen_in;
    RightRows<kForward> narrow_in;
  };
  LeftRows<kWidth> player;
  RightRows<kPlayerRows> player_in;
};

// Sums over tokens, 16 at a time.
struct Sums {
  struct Layer {
    __m512 project[3 * kWidth], mix[kWidth], widen[kForward], narrow[kWidth];
    __m512 gain[2][kWidth], bias[2][kWidth];
  };
  // Of the embedded tokens, the first 16 of an agent and the others.
  __m512 first[kWidth], others[kWidth];
  __m512 gain[kWidth], bias[kWidth];
};

// Work space of a thread for the encoder.
struct Bench {
  // Of kRows rows: the inputs of their context and ball tokens, the tokens and
  // their gradients.
  alignas(64) float inputs[2][kRows][kPairs];
  alignas(64) float globals[2][kWidth][kRows];
  alignas(64) float globals_grad[2][kWidth][kRows];
  alignas(64) Half rows_left[kWidth][kPairs];
  alignas(64) Half rows_right[16][2 * kPairs];
  // Of a batch.
  Passed passed;
  Products products;
  Sums sums;
  alignas(64) float normal_grad[kTokenLanes][kWidth];
  alignas(64) Lanes grad[2][kWidth];
  alignas(64) float player_weight_grad[kWidth][kPlayerRows];
  // What comes out of one product and goes into the next: it stays in the
  // first-level cache, so what is kept for later goes elsewhere at once.
  alignas(64) Lanes made[kWidth];
  alignas(64) PairedRows pairs[RoundUp(3 * kWidth / 2, 16)];
  alignas(64) PairedRows more_pairs[kForward / 2];
  // Of the attention, whose heads go through it two by two.
  alignas(64) Narrow by_token[kHeads][kTokenLanes + kLast];
  alignas(64) Wide by_feature[kHeads][16];
  alignas(64) Narrow by_agent[kHeads][2][16];
  alignas(64) Lanes scores[2][32], shares[kTokens];
  alignas(64) Wide columns[3][16];
  alignas(64) Lanes branch[2][3][16];
};

// Spins for a moment, then lets others have the core.
class Patience {
 public:
  void Wait() {
    if (++rounds_ < 2000) {
      _mm_pause();
    } else {
      sched_yield();
    }
  }

 private:
  int rounds_ = 0;
};

// Tells waiting threads that something changed.  They spin for a moment, as it
// mostly is about to, and then sleep, so that others can have the core.
class Bell {
 public:
  int rings() const { return rings_.load(std::memory_order_acquire); }

  // Until it has not rung just `heard` times.
  void Wait(int heard) {
    for (int i = 0; i < 1000; i++) {
      if (rings() != heard) return;
      _mm_pause();
    }
    sleepers_.fetch_add(1);
    while (rings_.load() == heard) {
      syscall(SYS_futex, &rings_, FUTEX_WAIT_PRIVATE, heard, nullptr, nullptr,
              0);
    }
    sleepers_.fetch_sub(1);
  }

  void Ring() {
    rings_.fetch_add(1);
    if (sleepers_.load() > 0) {
      syscall(SYS_futex, &rings_, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr,
              nullptr, 0);
    }
  }

 private:
  // On a cache line of its own.
  char before_[64];
  std::atomic<int> rings_{0}, sleepers_{0};
  char after_[64];
};

// Has each of a team's threads stay on a core of its own, if there are as many
// as the process may use: whatever else runs there then goes on elsewhere, and
// no two threads get in each other's way.
class Cores {
 public:
  explicit Cores(int threads) {
    CPU_ZERO(&all_);
    if (sched_getaffinity(0, sizeof(all_), &all_) != 0 ||
        CPU_COUNT(&all_) != threads) {
      return;
    }
    for (int core = 0; core < CPU_SETSIZE; core++) {
      if (CPU_ISSET(core, &all_)) cores_.push_back(core);
    }
  }
  void Hold(int thread) const {
    if (cores_.empty()) return;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cores_[thread], &one);
    sched_setaffinity(0, sizeof(one), &one);
  }
  void Release() const {
    if (!cores_.empty()) sched_setaffinity(0, sizeof(all_), &all_);
  }

 private:
  cpu_set_t all_;
  std::vector<int> cores_;
};

// Threads that work on the same thing; the caller is the first of them.
class Team {
 public:
  explicit Team(int threads) : size_(threads), cores_(threads) {
    for (int i = 1; i < threads; i++) {
      threads_.emplace_back([this, i] { Serve(i); });
    }
  }
  ~Team() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closing_ = true;
      round_++;
    }
    wake_.notify_all();
    for (std::thread& thread : threads_) thread.join();
  }

  int size() const { return size_; }

  // Runs work(thread) on every thread.
  void Run(const std::function<void(int)>& work) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      work_ = &work;
      busy_ = size_ - 1;
      next_.store(0, std::memory_order_relaxed);
      round_++;
    }
    wake_.notify_all();
    cores_.Hold(0);
    work(0);
    cores_.Release();
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return busy_ == 0; });
  }

  // Waits until every thread is here.
  void Meet() {
    const int meeting = met_.rings();
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == size_) {
      arrived_.store(0, std::memory_order_relaxed);
      next_.store(0, std::memory_order_relaxed);
      met_.Ring();
    } else {
      met_.Wait(meeting);
    }
  }

  // Numbers from zero on, each to one thread; every Meet and Run starts over.
  int Next() { return next_.fetch_add(1, std::memory_order_relaxed); }

 private:
  void Serve(int thread) {
    cores_.Hold(thread);
    int seen = 0;
    while (true) {
      const std::function<void(int)>* work;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return round_ != seen; });
        seen = round_;
        if (closing_) return;
        work = work_;
      }
      (*work)(thread);
      std::lock_guard<std::mutex> lock(mutex_);
      if (--busy_ == 0) done_.notify_one();
    }
  }

  const int size_;
  const Cores cores_;
  std::mutex mutex_;
  std::condition_variable wake_, done_;
  const std::function<void(int)>* work_ = nullptr;
  int busy_ = 0, round_ = 0;
  bool closing_ = false;
  // On cache lines of their own.
  char before_[64];
  std::atomic<int> next_{0};
  char between_[64];
  std::atomic<int> arrived_{0};
  Bell met_;
  std::vector<std::thread> threads_;
};

// Who does what of a minibatch.  Segments are encoded one by one.  Once the 16
// of a group are, the LSTM runs over them and back; then each goes back
// through the encoder.
class Schedule {
 public:
  enum Task { kEncode, kRecur, kReturn, kDone };

  void Start(int segments, bool back) {
    segments_ = segments;
    groups_ = RoundUp(segments, kLanes) / kLanes;
    back_ = back;
    encoding_ = finished_ = 0;
    ready_.clear();
    returns_.clear();
    left_.assign(groups_, kLanes);
    left_.back() = segments - (groups_ - 1) * kLanes;
  }

  Task Take(int* which) {
    while (true) {
      const int heard = news_.rings();
      Lock();
      Task task = kDone;
      bool wait = false;
      // The longest first.
      if (!ready_.empty()) {
        task = kRecur;
        *which = ready_.back();
        ready_.pop_back();
      } else if (encoding_ < segments_) {
        task = kEncode;
        *which = encoding_++;
      } else if (!returns_.empty()) {
        task = kReturn;
        *which = returns_.back();
        returns_.pop_back();
      } else {
        wait = finished_ < groups_;
      }
      Unlock();
      if (!wait) return task;
      news_.Wait(heard);
    }
  }

  void Finish(Task task, int which) {
    bool news = false;
    Lock();
    if (task == kEncode) {
      if (--left_[which / kLanes] == 0) {
        ready_.push_back(which / kLanes);
        news = true;
      }
    } else if (task == kRecur) {
      news = true;
      finished_++;
      const int end = std::min((which + 1) * kLanes, segments_);
      for (int i = which * kLanes; back_ && i < end; i++) returns_.push_back(i);
    }
    Unlock();
    if (news) news_.Ring();
  }

 private:
  void Lock() {
    Patience patience;
    while (lock_.exchange(true, std::memory_order_acquire)) patience.Wait();
  }
  void Unlock() { lock_.store(false, std::memory_order_release); }

  int segments_ = 0, groups_ = 0, encoding_ = 0, finished_ = 0;
  bool back_ = false;
  std::vector<int> ready_, returns_, left_;
  std::atomic<bool> lock_{false};
  Bell news_;
};

INLINE float Sum(__m512 x) { return _mm512_reduce_add_ps(x); }

INLINE __m512* Registers(const Buffer<float>& numbers) {
  return reinterpret_cast<__m512*>(numbers.get());
}

// A number of each of 16 segments.
typedef float Group[kLanes];

}  // namespace

struct EntityTrainer::Network {
  Network(int layers, int hidden, int directions, int buttons, int horizon,
          int threads)
      : layers(layers), hidden(hidden), directions(directions),
        choices(directions + buttons), buttons(buttons), horizon(horizon),
        head_rows(RoundUp(choices + 1, 32)), team(threads), workers(threads) {
    const auto place = [this](const std::string& name, size_t count) {
      const size_t offset = size;
      parameters.push_back({name, offset, count});
      size += (count + kLanes - 1) / kLanes * kLanes;
      return offset;
    };
    const auto linear = [&](const std::string& name, int in, int out) {
      const size_t weight = place(name + ".weight", in * out);
      return Place{weight, place(name + ".bias", out)};
    };
    places.context = linear("encoder.context", kContextInputs, kWidth);
    places.ball = linear("encoder.ball", kBallInputs, kWidth);
    places.player = linear("encoder.player", kPlayerInputs - kRoles, kWidth);
    places.role = place("encoder.role_embedding.weight", kRoles * kWidth);
    for (int i = 0; i < layers; i++) {
      const std::string block = "encoder.blocks." + std::to_string(i) + ".";
      Places::Layer layer;
      layer.project.weight =
          place(block + "self_attn.in_proj_weight", 3 * kWidth * kWidth);
      layer.project.bias = place(block + "self_attn.in_proj_bias", 3 * kWidth);
      layer.mix = linear(block + "self_attn.out_proj", kWidth, kWidth);
      layer.widen = linear(block + "linear1", kWidth, kForward);
      layer.narrow = linear(block + "linear2", kForward, kWidth);
      layer.norms[0] = linear(block + "norm1", 1, kWidth);
      layer.norms[1] = linear(block + "norm2", 1, kWidth);
      places.layers.push_back(layer);
    }
    places.last_norm = linear("encoder.norm", 1, kWidth);
    places.output = linear("encoder.output.0", kPooled, hidden);
    places.output_norm = linear("encoder.output.2", 1, hidden);
    places.input_gates.weight = place("rnn.weight_ih_l0", 4 * hidden * hidden);
    places.memory_gates.weight = place("rnn.weight_hh_l0", 4 * hidden * hidden);
    places.input_gates.bias = place("rnn.bias_ih_l0", 4 * hidden);
    places.memory_gates.bias = place("rnn.bias_hh_l0", 4 * hidden);
    places.directions = linear("actor_direction", hidden, directions);
    places.buttons = linear("actor_button", hidden, buttons);
    places.critic = linear("critic", hidden, 1);
    gate_bias.Resize(4 * hidden);
    head_weight.Resize(head_rows * hidden);
    head_bias.Resize(head_rows);
    player_weight.Resize(kWidth * kPlayerRows);
    PlaceWeights();

    for (Worker& worker : workers) {
      worker.bench.Resize(1);
      worker.passed.Resize(layers);
      worker.products.Resize(layers);
      worker.sums.Resize(layers);
      worker.gradient.Resize(size);
      worker.Reserve(*this);
    }
  }

  // --- The weights ---

  // Decides where every weight matrix goes when it is packed.
  void PlaceWeights() {
    size_t used = 0;
    std::vector<std::pair<Operand*, size_t>> operands;
    const auto add = [&](Operand* operand, const float* const* from,
                         size_t offset, long stride, int out, int in, bool back,
                         bool right) {
      const int rows = RoundUp(back ? in : out, 16) / 16;
      const int depth = RoundUp(back ? out : in, 32) / 32;
      constexpr long kTile = 16 * kPairs;
      *operand = right ? Operand(nullptr, rows * kTile, kTile, kPairs)
                       : Operand(nullptr, depth * kTile, kTile, kPairs);
      operands.push_back({operand, used});
      sources.push_back({from, offset, stride, out, in, back, right, operand,
                         rows, 0, 0});
      used += rows * depth * kTile;
    };
    const auto both = [&](Operand* operand, Operand* back,
                          const Place& place, int out, int in, bool right) {
      add(operand, &current, place.weight, in, out, in, false, right);
      if (back) add(back, &current, place.weight, in, out, in, true, right);
    };
    weights.layers.resize(layers);
    both(&weights.context, nullptr, places.context, kWidth, kContextInputs,
         false);
    both(&weights.ball, nullptr, places.ball, kWidth, kBallInputs, false);
    add(&weights.player, &player_weights, 0, kPlayerRows, kWidth, kPlayerInputs,
        false, false);
    for (int i = 0; i < layers; i++) {
      Weights::Layer& w = weights.layers[i];
      const Places::Layer& at = places.layers[i];
      both(&w.project, &w.project_back, at.project, 3 * kWidth, kWidth, false);
      both(&w.mix, &w.mix_back, at.mix, kWidth, kWidth, false);
      both(&w.widen, &w.widen_back, at.widen, kForward, kWidth, false);
      both(&w.narrow, &w.narrow_back, at.narrow, kWidth, kForward, false);
    }
    both(&weights.output, &weights.output_back, places.output, hidden, kPooled,
         true);
    add(&weights.heads, &head_weights, 0, hidden, choices + 1, hidden, false,
        false);
    add(&weights.heads_back, &head_weights, 0, hidden, choices + 1, hidden,
        true, false);
    // Both matrices of the LSTM as one of twice as many inputs.
    const auto gates = [&](Operand* operand, bool back) {
      const int out = 4 * hidden, in = 2 * hidden;
      const int rows = (back ? in : out) / 16, depth = (back ? out : in) / 32;
      constexpr long kTile = 16 * kPairs;
      *operand = Operand(nullptr, depth * kTile, kTile, kPairs);
      operands.push_back({operand, used});
      for (int half = 0; half < 2; half++) {
        sources.push_back({&current,
                           (half ? places.memory_gates : places.input_gates)
                               .weight,
                           hidden, out, hidden, back, false, operand,
                           back ? rows / 2 : rows, half && back ? rows / 2 : 0,
                           half && !back ? depth / 2 : 0});
      }
      used += rows * depth * kTile;
    };
    gates(&weights.gates, false);
    gates(&weights.gates_back, true);
    packed.Resize(used);
    for (const auto& operand : operands) {
      operand.first->data = packed.get() + operand.second;
    }
    for (const Source& source : sources) {
      for (int row = 0; row < source.rows; row++) {
        Operand to = *source.operand;
        to.data += source.first_row * to.below + source.first_depth * to.beside;
        pieces.push_back({nullptr, source.stride, source.out, source.in,
                          source.back, source.right, to, row});
        piece_sources.push_back(&source - sources.data());
      }
    }
  }

  // Takes the weights from flat parameters; then each of `pieces` is to be
  // packed.
  void UseParameters(const float* flat) {
    current = flat;
    // The role embedding as one-hot inputs of the player projection.
    constexpr int plain = kPlayerInputs - kRoles;
    for (int o = 0; o < kWidth; o++) {
      float* row = player_weight.get() + o * kPlayerRows;
      std::copy_n(flat + places.player.weight + o * plain, plain, row);
      for (int i = 0; i < kRoles; i++) {
        row[plain + i] = flat[places.role + i * kWidth + o];
      }
    }
    player_weights = player_weight.get();
    float* head = head_weight.get();
    float* bias = head_bias.get();
    for (const auto& part : Heads()) {
      std::copy_n(flat + part.first.weight, part.second * hidden, head);
      std::copy_n(flat + part.first.bias, part.second, bias);
      head += part.second * hidden;
      bias += part.second;
    }
    head_weights = head_weight.get();
    for (int i = 0; i < 4 * hidden; i++) {
      gate_bias.get()[i] =
          flat[places.input_gates.bias + i] + flat[places.memory_gates.bias + i];
    }
    for (size_t i = 0; i < pieces.size(); i++) {
      const Source& source = sources[piece_sources[i]];
      pieces[i].from = *source.from + source.offset;
    }
  }

  const float* Parameter(size_t offset) const { return current + offset; }

  // What each thread works with.
  struct Worker {
    Buffer<Bench> bench;
    Buffer<Passed::Layer> passed;
    Buffer<Products::Layer> products;
    Buffer<Sums::Layer> sums;
    // The gradient of every parameter, and of the heads as one matrix.
    Buffer<float> gradient, head_weight_grad;
    // Sums over tokens or segments, a register each (Registers).
    Buffer<float> head_sums, gate_sums, output_sums;
    double statistics[kStatistics];

    // The output layer's gradients on the way back, of kRows rows.
    Buffer<float> output_grad, pooled_grad;
    Buffer<Half> output_left, output_rows, pooled_pairs;

    // Of a group's segments in the LSTM.  By step, then by feature:
    Buffer<Group> gates, cells, squashed, scores_grad;
    // Of one step or two, by feature:
    Buffer<Group> memories, outputs, theirs, gates_grad, back, from_scores,
        cell_grad;
    Buffer<float> logs;  // registers too
    Buffer<Half> inputs, output_pairs, score_pairs, gate_pairs;
    // The operands of the weights' gradients.
    Buffer<Half> gates_left, inputs_right, scores_left, outputs_right;

    void Reserve(const Network& network) {
      const int hidden = network.hidden, horizon = network.horizon;
      const int heads = network.head_rows, couples = horizon / 2;
      head_weight_grad.Resize(heads * hidden);
      head_sums.Resize(heads * kLanes);
      gate_sums.Resize(4 * hidden * kLanes);
      output_sums.Resize(3 * hidden);
      output_grad.Resize(kRows * hidden);
      pooled_grad.Resize(kRows * kPooled);
      output_left.Resize(hidden * kPairs);
      output_rows.Resize(kRows * hidden);
      pooled_pairs.Resize(16 * 2 * kPooled);
      gates.Resize(horizon * 4 * hidden);
      cells.Resize(horizon * hidden);
      squashed.Resize(horizon * hidden);
      scores_grad.Resize(horizon * heads);
      memories.Resize(2 * hidden);
      outputs.Resize(2 * hidden);
      theirs.Resize(heads);
      gates_grad.Resize(2 * 4 * hidden);
      back.Resize(2 * hidden);
      from_scores.Resize(hidden);
      cell_grad.Resize(hidden);
      logs.Resize(2 * heads * kLanes);
      inputs.Resize(hidden * kPairs);
      output_pairs.Resize(hidden / 2 * kPairs);
      score_pairs.Resize(heads / 2 * kPairs);
      gate_pairs.Resize(2 * hidden * kPairs);
      gates_left.Resize(static_cast<size_t>(4 * hidden) * couples * kPairs);
      inputs_right.Resize(static_cast<size_t>(couples) * 16 * 4 * hidden);
      scores_left.Resize(heads * couples * kPairs);
      outputs_right.Resize(static_cast<size_t>(couples) * 16 * 2 * hidden);
    }
  };

  // --- The encoder ---

  // The context and ball tokens of kRows observations.
  void EmbedGlobals(Bench& bench, const float* observations) {
    for (int r = 0; r < kRows; r++) {
      GlobalInputs(observations + r * kObservation, bench.inputs[0][r],
                   bench.inputs[1][r]);
    }
    for (int kind = 0; kind < 2; kind++) {
      for (int part = 0; part < 2; part++) {
        __m512i rows[16];
        for (int r = 0; r < 16; r++) {
          const float* in = bench.inputs[kind][part * 16 + r];
          rows[r] = Halves(Load(in), Load(in + kLanes));
        }
        Transpose(rows);
        for (int i = 0; i < 16; i++) {
          _mm512_store_si512(bench.rows_right[i] + part * kPairs, rows[i]);
        }
      }
      float* tokens = bench.globals[kind][0];
      Multiply<false>(kind ? weights.ball : weights.context,
                      Operand(bench.rows_right[0], 2 * kPairs), kWidth / 16, 2,
                      1, tokens, kRows);
      const float* bias =
          Parameter((kind ? places.ball : places.context).bias);
      for (int f = 0; f < kWidth; f++) {
        for (int i = 0; i < kRows; i += kLanes) {
          float* to = tokens + f * kRows + i;
          _mm512_store_ps(to, _mm512_add_ps(Load(to), All(bias[f])));
        }
      }
    }
  }

  // Encodes rows 2 * batch and the next, up to the last layer norm.  With
  // `keep` what Return needs is left in the worker's `passed`, and the inputs
  // of all weights in its `products`.
  template <bool keep>
  void Encode(Worker& worker, const float* observations, int batch) {
    Bench& bench = *worker.bench.get();
    Passed& passed = bench.passed;
    Passed::Layer* const passed_layers = worker.passed.get();
    const int row = kBatch * batch, part = batch % kTogether;
    const float* const rows[kBatch] = {
        observations + row * kObservation,
        observations + (row + 1) * kObservation};
    PlayerInputs(rows, passed.inputs, passed.players);
    PairRows(passed.inputs, kPlayerRows, bench.pairs,
             Kept<keep, kPlayerRows>(&bench.products.player_in, part));
    const Operand pairs(bench.pairs[0], 2 * kTokenLanes);
    const Operand more_pairs(bench.more_pairs[0], 2 * kTokenLanes);
    Lanes* const made = bench.made;
    Lanes* tokens = passed_layers[0].tokens[0];
    Multiply<false>(weights.player, pairs, kWidth / 16, kRegisters, 1,
                    tokens[0], kTokenLanes);
    const float* player_bias = Parameter(places.player.bias);
    for (int f = 0; f < kWidth; f++) {
      const __m512 bias = All(player_bias[f]);
      const float* context = bench.globals[0][f] + row;
      const float* ball = bench.globals[1][f] + row;
      for (int a = 0; a < kBatch; a++) {
        __m512 x = _mm512_add_ps(Load(tokens[f] + a * kLanes), bias);
        x = _mm512_mask_broadcastss_ps(x, 1, _mm_load_ss(context + a));
        x = _mm512_mask_broadcastss_ps(x, 2, _mm_load_ss(ball + a));
        _mm512_store_ps(tokens[f] + a * kLanes, x);
      }
      float* last = tokens[f] + 2 * kLanes;
      _mm512_store_ps(last, _mm512_add_ps(Load(last), bias));
    }
    Advance(tokens, nullptr, nullptr, tokens, &passed_layers[0].norms[0]);

    for (int i = 0; i < layers; i++) {
      // Unless they are kept, all layers use the same places.
      Passed::Layer& layer = passed_layers[keep ? i : 0];
      Products::Layer& products = worker.products.get()[i];
      const Weights::Layer& w = weights.layers[i];
      const Places::Layer& at = places.layers[i];
      Normalize(layer.tokens[0], layer.norms[0], Parameter(at.norms[0].weight),
                Parameter(at.norms[0].bias), bench.pairs,
                Kept<keep, kWidth>(&products.project_in, part));
      Attend<keep>(bench, layer, w.project, Parameter(at.project.bias));
      PairRows(made, kWidth, bench.pairs,
               Kept<keep, kWidth>(&products.mix_in, part));
      Multiply<false>(w.mix, pairs, kWidth / 16, kRegisters, kWidth / 32,
                      made[0], kTokenLanes);
      Advance(layer.tokens[0], made, Parameter(at.mix.bias), layer.tokens[1],
              &layer.norms[1]);
      Normalize(layer.tokens[1], layer.norms[1], Parameter(at.norms[1].weight),
                Parameter(at.norms[1].bias), bench.pairs,
                Kept<keep, kWidth>(&products.widen_in, part));
      Kept<keep, kForward> widened(&products.narrow_in, part);
      for (int f = 0; f < kForward; f += kWidth) {
        Multiply<false>(w.widen.Down(f / 16), pairs, kWidth / 16, kRegisters,
                        kWidth / 32, made[0], kTokenLanes);
        PairRectified(made, Parameter(at.widen.bias), kWidth, f,
                      bench.more_pairs, keep ? layer.on : nullptr, widened);
      }
      Multiply<false>(w.narrow, more_pairs, kWidth / 16, kRegisters,
                      kForward / 32, made[0], kTokenLanes);
      const bool more = i + 1 < layers;
      Passed::Layer& next = passed_layers[keep && more ? i + 1 : 0];
      Advance(layer.tokens[1], made, Parameter(at.narrow.bias),
              more ? next.tokens[0] : passed.last,
              more ? next.norms : &passed.last_norm);
    }

    const float* gain = Parameter(places.last_norm.weight);
    const float* bias = Parameter(places.last_norm.bias);
    for (int f = 0; f < kWidth; f += 16) {
      for (int r = 0; r < kRegisters; r++) {
        __m512 x[16];
        for (int i = 0; i < 16; i++) {
          x[i] = _mm512_fmadd_ps(
              Standard(passed.last, passed.last_norm, f + i, r),
              All(gain[f + i]), All(bias[f + i]));
        }
        Transpose(x);
        for (int i = 0; i < 16; i++) {
          _mm512_store_ps(passed.normal[r * kLanes + i] + f, x[i]);
        }
      }
    }
  }

  // The attention, from the normalized tokens (bench.pairs) to the values each
  // token gets of the others (bench.made).
  template <bool keep>
  static void Attend(Bench& bench, Passed::Layer& layer,
                     const Operand& project, const float* bias) {
    const Operand pairs(bench.pairs[0], 2 * kTokenLanes);
    Lanes* const made = bench.made;
    enum { kQueries, kKeys, kValues };
    for (int kind : {kQueries, kKeys, kValues}) {
      Multiply<false>(project.Down(kind * kWidth / 16), pairs, kWidth / 16,
                      kRegisters, kWidth / 32, made[0], kTokenLanes);
      for (int h = 0; h < kHeads; h++, bias += kLanes) {
        const Lanes* x = made + h * kLanes;
        if (kind == kQueries) {
          Arrange(x, bias, bench.by_feature[h], nullptr,
                  keep ? layer.queries[h] : nullptr);
        } else if (kind == kKeys) {
          Arrange(x, bias, nullptr, bench.by_token[h],
                  keep ? layer.keys[h] : nullptr);
        } else {
          Arrange(x, bias, nullptr, keep ? layer.values[h] : nullptr,
                  bench.by_agent[h]);
        }
      }
    }
    // What the matrix unit stores takes a while to arrive: meanwhile it is the
    // other head's turn.
    const Players* players = bench.passed.players;
    for (int h = 0; h < kHeads; h += 2) {
      for (int i = 0; i < 2; i++) {
        KeysTimesQueries(bench.by_token[h + i], bench.by_feature[h + i],
                         bench.scores[i]);
      }
      for (int i = 0; i < 2; i++) {
        Lanes* const shares = keep ? layer.shares[h + i] : bench.shares;
        if (__builtin_expect(!Shares<false>(bench.scores[i], players, shares,
                                            bench.columns[0]), 0)) {
          Shares<true>(bench.scores[i], players, shares, bench.columns[0]);
        }
        AgentTimesTokens(bench.by_agent[h + i], bench.columns[0],
                         made + (h + i) * kLanes);
      }
    }
  }

  // And back: from the gradient of `made` to that of the queries, keys and
  // values, which goes to `sums`, `left` and bench.pairs (TakeGradient).
  static void AttendBackward(Bench& bench, const Passed::Layer& layer,
                             __m512* sums, const LeftOperand& left) {
    for (int h = 0; h < kHeads; h++) {
      Arrange(bench.made + h * kLanes, nullptr, bench.by_feature[h], nullptr,
              bench.by_agent[h]);
    }
    for (int h = 0; h < kHeads; h += 2) {
      for (int i = 0; i < 2; i++) {
        KeysTimesQueries(layer.values[h + i], bench.by_feature[h + i],
                         bench.scores[i]);
      }
      for (int i = 0; i < 2; i++) {
        SharesBackward(layer.shares[h + i], bench.scores[i], bench.columns[0],
                       bench.columns[1], bench.columns[2]);
        AgentTimesTokens(layer.keys[h + i], bench.columns[0],
                         bench.branch[i][0]);
        AgentTimesTokens(layer.queries[h + i], bench.columns[1],
                         bench.branch[i][1]);
        AgentTimesTokens(bench.by_agent[h + i], bench.columns[2],
                         bench.branch[i][2]);
      }
      for (int i = 0; i < 2; i++) {
        for (int kind = 0; kind < 3; kind++) {
          TakeGradient(bench.branch[i][kind], nullptr, kLanes,
                       kind * kWidth + (h + i) * kLanes, sums, left,
                       bench.pairs);
        }
      }
    }
  }

  // Whether the learner played any of `count` rows; what the others would add
  // to the loss and to its gradient is zero.
  static bool Played(const float* weight, int count) {
    return std::any_of(weight, weight + count,
                       [](float x) { return x != 0.0f; });
  }

  // Encodes kRows rows (with `weight`, only those that it is not zero for, and
  // perhaps some of the others): `pooled` gets their pooled tokens, `rectified` what
  // the output layer makes of those and `encoded` its layer norm.
  void EncodeRows(Worker& worker, const float* observations,
                  const float* weight, Half* pooled, float* rectified,
                  float* encoded) {
    Bench& bench = *worker.bench.get();
    EmbedGlobals(bench, observations);
    for (int batch = 0; batch < kRows / kBatch; batch++) {
      if (weight && !Played(weight + batch * kBatch, kBatch)) {
        Zeros(pooled + batch * kBatch * kPooled, kBatch * kPooled);
        continue;
      }
      Encode<false>(worker, observations, batch);
      for (int a = 0; a < kBatch; a++) {
        Pools pools;
        Pool(bench.passed.normal, a, bench.passed.players[a], pools);
        Half* to = pooled + (kBatch * batch + a) * kPooled;
        for (int p = 0; p < 7; p++) {
          for (int i = 0; i < 2; i++) {
            _mm512_store_si512(to + p * kWidth + i * kPairs,
                               Halves(pools[p][2 * i], pools[p][2 * i + 1]));
          }
        }
      }
    }
    Multiply<false>(Operand(pooled, kPooled), weights.output, kRows / 16,
                    hidden / 16, kPooled / 32, rectified, hidden);
    const float* bias = Parameter(places.output.bias);
    const float* gain = Parameter(places.output_norm.weight);
    const float* shift = Parameter(places.output_norm.bias);
    for (int r = 0; r < kRows; r++, rectified += hidden, encoded += hidden) {
      for (int i = 0; i < hidden; i += kLanes) {
        _mm512_store_ps(
            rectified + i,
            _mm512_max_ps(_mm512_add_ps(Load(rectified + i),
                                        _mm512_loadu_ps(bias + i)), Zero()));
      }
      float mean, scale;
      RowNorm(rectified, &mean, &scale);
      for (int i = 0; i < hidden; i += kLanes) {
        const __m512 z = _mm512_mul_ps(
            _mm512_sub_ps(Load(rectified + i), All(mean)), All(scale));
        _mm512_store_ps(encoded + i,
                        _mm512_fmadd_ps(z, _mm512_loadu_ps(gain + i),
                                        _mm512_loadu_ps(shift + i)));
      }
    }
  }

  // The mean of a row of the output layer and one over its deviation.
  void RowNorm(const float* row, float* mean, float* scale) const {
    __m512 sum = Zero(), squares = Zero();
    for (int i = 0; i < hidden; i += kLanes) {
      sum = _mm512_add_ps(sum, Load(row + i));
    }
    *mean = Sum(sum) / hidden;
    for (int i = 0; i < hidden; i += kLanes) {
      const __m512 x = _mm512_sub_ps(Load(row + i), All(*mean));
      squares = _mm512_fmadd_ps(x, x, squares);
    }
    *scale = 1.0f / std::sqrt(Sum(squares) / hidden + 1e-5f);
  }

  // The gradients of kRows rows from that of `encoded`; the arrays are
  // EncodeRows's.
  void ReturnRows(Worker& worker, const float* observations,
                  const float* weight, const Half* pooled,
                  const float* rectified, const float* encoded_grad) {
    Bench& bench = *worker.bench.get();
    const float* gain = Parameter(places.output_norm.weight);
    const int registers = hidden / kLanes;
    __m512* bias_sum = Registers(worker.output_sums);
    __m512* gain_sum = bias_sum + registers;
    __m512* shift_sum = gain_sum + registers;
    float* grad = worker.output_grad.get();
    for (int r = 0; r < kRows; r++) {
      const float* x = rectified + r * hidden;
      const float* from = encoded_grad + r * hidden;
      float* to = grad + r * hidden;
      float mean, scale;
      RowNorm(x, &mean, &scale);
      __m512 plain = Zero(), along = Zero();
      const auto standard = [&](int i) __attribute__((always_inline)) {
        return _mm512_mul_ps(_mm512_sub_ps(Load(x + i), All(mean)), All(scale));
      };
      for (int i = 0; i < hidden; i += kLanes) {
        const int k = i / kLanes;
        const __m512 z = standard(i);
        __m512 d = Load(from + i);
        gain_sum[k] = _mm512_fmadd_ps(d, z, gain_sum[k]);
        shift_sum[k] = _mm512_add_ps(d, shift_sum[k]);
        d = _mm512_mul_ps(d, _mm512_loadu_ps(gain + i));
        _mm512_store_ps(to + i, d);
        plain = _mm512_add_ps(plain, d);
        along = _mm512_fmadd_ps(d, z, along);
      }
      const __m512 constant = All(Sum(plain) / hidden);
      const __m512 slope = All(Sum(along) / hidden);
      for (int i = 0; i < hidden; i += kLanes) {
        const __m512 d = _mm512_maskz_mul_ps(
            _mm512_cmp_ps_mask(Load(x + i), Zero(), _CMP_GT_OQ), All(scale),
            _mm512_fnmadd_ps(standard(i), slope,
                             _mm512_sub_ps(Load(to + i), constant)));
        _mm512_store_ps(to + i, d);
        bias_sum[i / kLanes] = _mm512_add_ps(bias_sum[i / kLanes], d);
      }
      for (int i = 0; i < hidden; i += kPairs) {
        _mm512_store_si512(worker.output_rows.get() + r * hidden + i,
                           Halves(Load(to + i), Load(to + i + kLanes)));
      }
    }
    // The gradient of the output layer's weights, rows r and r + 16 as pairs.
    for (int i = 0; i < hidden; i += 16) {
      __m512i pairs[16];
      for (int r = 0; r < 16; r++) {
        pairs[r] = Pairs(Load(grad + r * hidden + i),
                         Load(grad + (r + 16) * hidden + i));
      }
      Transpose(pairs);
      for (int k = 0; k < 16; k++) {
        _mm512_store_si512(worker.output_left.get() + (i + k) * kPairs,
                           pairs[k]);
      }
    }
    const __m512i low = _mm512_setr_epi32(
        0x00200000, 0x00210001, 0x00220002, 0x00230003, 0x00240004, 0x00250005,
        0x00260006, 0x00270007, 0x00280008, 0x00290009, 0x002a000a, 0x002b000b,
        0x002c000c, 0x002d000d, 0x002e000e, 0x002f000f);
    const __m512i high = _mm512_add_epi16(low, _mm512_set1_epi16(16));
    for (int r = 0; r < 16; r++) {
      const Half* a = pooled + r * kPooled;
      const Half* b = a + 16 * kPooled;
      Half* to = worker.pooled_pairs.get() + r * 2 * kPooled;
      for (int i = 0; i < kPooled; i += kPairs) {
        const __m512i x = _mm512_load_si512(a + i), y = _mm512_load_si512(b + i);
        _mm512_store_si512(to + 2 * i, _mm512_permutex2var_epi16(x, low, y));
        _mm512_store_si512(to + 2 * i + kPairs,
                           _mm512_permutex2var_epi16(x, high, y));
      }
    }
    Multiply<true>(Operand(worker.output_left.get(), kPairs),
                   Operand(worker.pooled_pairs.get(), 2 * kPooled), hidden / 16,
                   kPooled / 16, 1,
                   worker.gradient.get() + places.output.weight, kPooled);
    Multiply<false>(Operand(worker.output_rows.get(), hidden),
                    weights.output_back, kRows / 16, kPooled / 16, hidden / 32,
                    worker.pooled_grad.get(), kPooled);

    EmbedGlobals(bench, observations);
    constexpr int kRowsTogether = kTogether * kBatch;
    for (int first = 0; first < kRows; first += kRowsTogether) {
      if (!Played(weight + first, kRowsTogether)) {
        for (auto& grad : bench.globals_grad) {
          for (float (&row)[kRows] : grad) {
            std::fill_n(row + first, kRowsTogether, 0.0f);
          }
        }
        continue;
      }
      for (int row = first; row < first + kRowsTogether; row += kBatch) {
        Encode<true>(worker, observations, row / kBatch);
        Return(worker, worker.pooled_grad.get() + row * kPooled, row / kBatch);
      }
      AddProducts(worker);
    }
    // The context and ball weights' gradient, over the rows.
    for (int kind = 0; kind < 2; kind++) {
      for (int f = 0; f < kWidth; f++) {
        const float* from = bench.globals_grad[kind][f];
        _mm512_store_si512(bench.rows_left[f],
                           Pairs(Load(from), Load(from + kLanes)));
      }
      for (int r = 0; r < 16; r++) {
        for (int i = 0; i < 2; i++) {
          _mm512_store_si512(
              bench.rows_right[r] + i * kPairs,
              Pairs(Load(bench.inputs[kind][r] + i * kLanes),
                    Load(bench.inputs[kind][r + 16] + i * kLanes)));
        }
      }
      const int inputs = kind ? kBallInputs : kContextInputs;
      Multiply<true>(
          Operand(bench.rows_left[0], kPairs),
          Operand(bench.rows_right[0], 2 * kPairs), kWidth / 16, inputs / 16, 1,
          worker.gradient.get() + (kind ? places.ball : places.context).weight,
          inputs);
    }
  }

  // The way back of what Encode<true> passed last, from the gradient of its
  // pools.
  void Return(Worker& worker, const float* pooled_grad, int batch) {
    Bench& bench = *worker.bench.get();
    const Passed& passed = bench.passed;
    const int part = batch % kTogether;
    for (int a = 0; a < kBatch; a++) {
      PoolBackward(passed.normal, a, passed.players[a],
                   pooled_grad + a * kPooled, bench.normal_grad);
    }
    Lanes* grad = bench.grad[0];
    Lanes* other = bench.grad[1];
    for (int f = 0; f < kWidth; f += 16) {
      for (int r = 0; r < kRegisters; r++) {
        __m512 x[16];
        for (int i = 0; i < 16; i++) {
          x[i] = Load(bench.normal_grad[r * kLanes + i] + f);
        }
        Transpose(x);
        for (int i = 0; i < 16; i++) {
          _mm512_store_ps(grad[f + i] + r * kLanes, x[i]);
        }
      }
    }
    NormBackward(passed.last, passed.last_norm,
                 Parameter(places.last_norm.weight), grad, nullptr,
                 bench.sums.gain, bench.sums.bias);

    const Operand pairs(bench.pairs[0], 2 * kTokenLanes);
    const Operand more_pairs(bench.more_pairs[0], 2 * kTokenLanes);
    for (int i = layers - 1; i >= 0; i--) {
      const Passed::Layer& layer = worker.passed.get()[i];
      const Weights::Layer& w = weights.layers[i];
      const Places::Layer& at = places.layers[i];
      Products::Layer& products = worker.products.get()[i];
      Sums::Layer& sums = worker.sums.get()[i];

      TakeGradient(grad, nullptr, kWidth, 0, sums.narrow,
                   LeftOperand(&products.narrow, part), bench.pairs);
      const LeftOperand widened(&products.widen, part);
      for (int f = 0; f < kForward; f += kWidth) {
        Multiply<false>(w.narrow_back.Down(f / 16), pairs, kWidth / 16,
                        kRegisters, kWidth / 32, bench.made[0], kTokenLanes);
        TakeGradient(bench.made, layer.on, kWidth, f, sums.widen, widened,
                     bench.more_pairs);
      }
      Multiply<false>(w.widen_back, more_pairs, kWidth / 16, kRegisters,
                      kForward / 32, other[0], kTokenLanes);
      NormBackward(layer.tokens[1], layer.norms[1],
                   Parameter(at.norms[1].weight), other, grad, sums.gain[1],
                   sums.bias[1]);
      std::swap(grad, other);

      TakeGradient(grad, nullptr, kWidth, 0, sums.mix,
                   LeftOperand(&products.mix, part), bench.pairs);
      Multiply<false>(w.mix_back, pairs, kWidth / 16, kRegisters, kWidth / 32,
                      bench.made[0], kTokenLanes);
      AttendBackward(bench, layer, sums.project,
                     LeftOperand(&products.project, part));
      Multiply<false>(w.project_back, pairs, kWidth / 16, kRegisters,
                      3 * kWidth / 32, other[0], kTokenLanes);
      NormBackward(layer.tokens[0], layer.norms[0],
                   Parameter(at.norms[0].weight), other, grad, sums.gain[0],
                   sums.bias[0]);
      std::swap(grad, other);
    }

    const LeftOperand player(&bench.products.player, part);
    const int row = kBatch * batch;
    for (int f = 0; f < kWidth; f++) {
      const __m512 a = Load(grad[f]), b = Load(grad[f] + kLanes);
      const __m512 last = Load(grad[f] + 2 * kLanes);
      for (int i = 0; i < kBatch; i++) {
        bench.globals_grad[0][f][row + i] = grad[f][i * kLanes];
        bench.globals_grad[1][f][row + i] = grad[f][i * kLanes + 1];
      }
      bench.sums.first[f] =
          _mm512_add_ps(bench.sums.first[f], _mm512_add_ps(a, b));
      bench.sums.others[f] = _mm512_add_ps(bench.sums.others[f], last);
      player.Put(f, a, b, last);
    }
  }

  // Adds the products of kTogether batches to the weights' gradients.
  void AddProducts(Worker& worker) {
    float* gradient = worker.gradient.get();
    for (int i = 0; i < layers; i++) {
      const Products::Layer& products = worker.products.get()[i];
      const Places::Layer& at = places.layers[i];
      const auto add = [&](const Operand& left, const Operand& right, int out,
                           int in, size_t weight) {
        Multiply<true>(left, right, out / 16, in / 16, kBlocks,
                       gradient + weight, in);
      };
      add(products.project.operand(), products.project_in.operand(),
          3 * kWidth, kWidth, at.project.weight);
      add(products.mix.operand(), products.mix_in.operand(), kWidth, kWidth,
          at.mix.weight);
      add(products.widen.operand(), products.widen_in.operand(), kForward,
          kWidth, at.widen.weight);
      add(products.narrow.operand(), products.narrow_in.operand(), kWidth,
          kForward, at.narrow.weight);
    }
    Bench& bench = *worker.bench.get();
    Multiply<true>(bench.products.player.operand(),
                   bench.products.player_in.operand(), kWidth / 16,
                   kPlayerRows / 16, kBlocks, bench.player_weight_grad[0],
                   kPlayerRows);
  }

  // --- The LSTM, the heads and the loss ---

  // Where a segment of the epoch is.
  struct Segment {
    const float *observations, *log_probabilities, *logprobs, *start_hidden,
        *start_cell;
    const int* actions;
  };
  Segment Find(int64_t index) const {
    const float* block = blocks.data + blocks.taken[index / blocks.agents] *
                                           blocks.size;
    const size_t agent = index % blocks.agents;
    return {block + blocks.observations + agent * horizon * kObservation,
            block + blocks.log_probabilities + agent * horizon * choices,
            block + blocks.logprobs + agent * horizon,
            block + blocks.start_hidden + agent * hidden,
            block + blocks.start_cell + agent * hidden,
            reinterpret_cast<const int*>(block + blocks.actions +
                                         agent * horizon)};
  }

  // A group: up to 16 of the minibatch's segments, a lane each.
  struct Members {
    int first, count;
    Segment segments[kLanes];
    float* encoded[kLanes] = {};
    // By step, the segments whose memory starts from zero there.
    __mmask16 fresh[kMaxHorizon + 1] = {};
  };

  // Their rows, `offset` numbers on, as a row per number.
  static INLINE_MEMBER void Gather(const Members& members,
                                   const float* Segment::*field, long offset,
                                   int size, Group* out) {
    for (int i = 0; i < size; i += 16) {
      const int left = std::min(16, size - i);
      __m512 x[16];
      for (int s = 0; s < kLanes; s++) {
        x[s] = s < members.count
            ? _mm512_maskz_loadu_ps(
                  UpTo(left), members.segments[s].*field + offset + i)
            : Zero();
      }
      Transpose(x);
      for (int k = 0; k < left; k++) _mm512_store_ps(out[i + k], x[k]);
    }
  }

  // Rows of two steps as a right operand that has a row per segment.
  static INLINE_MEMBER void PairSteps(const Group* one, const Group* next,
                                      int size, Half* out, long stride) {
    for (int i = 0; i < size; i += 16) {
      __m512i x[16];
      for (int k = 0; k < 16; k++) {
        x[k] = Pairs(Load(one[i + k]), Load(next[i + k]));
      }
      Transpose(x);
      for (int s = 0; s < kLanes; s++) {
        _mm512_store_si512(out + s * stride + 2 * i, x[s]);
      }
    }
  }

  // The LSTM and the heads over a group's encoded segments; then, unless only
  // the scores are wanted, the loss and all that way back: `encoded` becomes
  // its own gradient.
  void Recur(Worker& worker, int group) {
    Members members;
    members.first = group * kLanes;
    members.count = std::min(count - members.first, +kLanes);
    for (int s = 0; s < members.count; s++) {
      const int64_t segment = index[members.first + s];
      members.segments[s] = Find(segment);
      members.encoded[s] = encoded.get() +
          static_cast<size_t>(members.first + s) * horizon * hidden;
      for (int t = 0; t < horizon; t++) {
        members.fresh[t] |= epoch.starts[segment * horizon + t] << s;
      }
    }
    // Nothing comes back from beyond the last step.
    members.fresh[horizon] = 0xffff;
    GoForward(worker, members);
    if (scores == nullptr) GoBack(worker, members);
  }

  void GoForward(Worker& worker, const Members& members) {
    // The memory a step starts from, of this step and the next, and what the
    // LSTM puts out, of this step and the last.
    Group* const memories = worker.memories.get();
    Group* const outputs = worker.outputs.get();
    Group* const cells = worker.cells.get();
    Gather(members, &Segment::start_hidden, 0, hidden, memories);
    Gather(members, &Segment::start_cell, 0, hidden, cells);
    const __mmask16 kept = ~members.fresh[0];
    for (int i = 0; i < hidden; i++) {
      _mm512_store_ps(memories[i], _mm512_maskz_load_ps(kept, memories[i]));
      _mm512_store_ps(cells[i], _mm512_maskz_load_ps(kept, cells[i]));
    }
    for (int t = 0; t < horizon; t++) {
      Group* output = outputs + t % 2 * hidden;
      if (t % 2 && scores == nullptr) {
        // The right operands of the weights' gradients.
        Half* right = worker.inputs_right.get() +
                      static_cast<size_t>(t / 2) * 16 * 4 * hidden;
        for (int s = 0; s < members.count; s++) {
          const float* row = members.encoded[s] + (t - 1) * hidden;
          for (int i = 0; i < hidden; i += kLanes) {
            _mm512_store_si512(right + s * 4 * hidden + 2 * i,
                               Pairs(Load(row + i), Load(row + hidden + i)));
          }
        }
        for (int s = members.count; s < kLanes; s++) {
          std::fill_n(right + s * 4 * hidden, 2 * hidden, 0);
        }
        PairSteps(memories, memories + hidden, hidden, right + 2 * hidden,
                  4 * hidden);
      }
      Step(worker, members, t, memories + t % 2 * hidden, output,
           memories + (t + 1) % 2 * hidden);
      Group* graded = worker.scores_grad.get() + t * head_rows;
      Score(worker, output, graded);
      if (scores == nullptr) {
        Lose(worker, members, t, graded);
        if (t % 2) {
          PairSteps(outputs, outputs + hidden, hidden,
                    worker.outputs_right.get() +
                        static_cast<size_t>(t / 2) * 16 * 2 * hidden,
                    2 * hidden);
        }
        continue;
      }
      for (int s = 0; s < members.count; s++) {
        float* to = scores + (static_cast<size_t>(members.first + s) * horizon +
                              t) * (choices + 1);
        for (int i = 0; i <= choices; i++) to[i] = graded[i][s];
      }
    }
  }

  // One step of the LSTM, from `memory` to `output` and the `next` memory.
  void Step(Worker& worker, const Members& members, int t, const Group* memory,
            Group* output, Group* next) {
    Half* inputs = worker.inputs.get();
    for (int i = 0; i < hidden; i += kPairs) {
      __m512i x[16];
      for (int s = 0; s < kLanes; s++) {
        if (s < members.count) {
          const float* row = members.encoded[s] + t * hidden + i;
          x[s] = Halves(Load(row), Load(row + kLanes));
        } else {
          x[s] = _mm512_setzero_si512();
        }
      }
      Transpose(x);
      for (int k = 0; k < 16; k++) {
        _mm512_store_si512(inputs + (i / 2 + k) * kPairs, x[k]);
      }
    }
    for (int i = 0; i < hidden; i += 2) {
      _mm512_store_si512(inputs + (hidden + i) / 2 * kPairs,
                         Pairs(Load(memory[i]), Load(memory[i + 1])));
    }
    Group* gates = worker.gates.get() + t * 4 * hidden;
    Multiply<false>(weights.gates, Operand(inputs, kPairs), 4 * hidden / 16, 1,
                    2 * hidden / 32, gates[0], kLanes);
    Group* cells = worker.cells.get() + t * hidden;
    Group* squashed = worker.squashed.get() + t * hidden;
    const float* bias = gate_bias.get();
    const __mmask16 kept = ~members.fresh[t + 1];
    const bool more = t + 1 < horizon;
    for (int i = 0; i < hidden; i++) {
      const auto gate = [&](int g) __attribute__((always_inline)) {
        return _mm512_add_ps(Load(gates[g * hidden + i]),
                             All(bias[g * hidden + i]));
      };
      const __m512 in = Sigmoid(gate(0)), keep = Sigmoid(gate(1));
      const __m512 change = Tanh(gate(2)), out = Sigmoid(gate(3));
      const __m512 cell = _mm512_fmadd_ps(keep, Load(cells[i]),
                                          _mm512_mul_ps(in, change));
      const __m512 bounded = Tanh(cell);
      const __m512 shown = _mm512_mul_ps(out, bounded);
      _mm512_store_ps(gates[i], in);
      _mm512_store_ps(gates[hidden + i], keep);
      _mm512_store_ps(gates[2 * hidden + i], change);
      _mm512_store_ps(gates[3 * hidden + i], out);
      _mm512_store_ps(squashed[i], bounded);
      _mm512_store_ps(output[i], shown);
      if (more) {
        _mm512_store_ps(cells[hidden + i], _mm512_maskz_mov_ps(kept, cell));
        _mm512_store_ps(next[i], _mm512_maskz_mov_ps(kept, shown));
      }
    }
  }

  // The scores of the choices and the value.
  void Score(Worker& worker, const Group* output, Group* out) {
    Half* pairs = worker.output_pairs.get();
    for (int i = 0; i < hidden; i += 2) {
      _mm512_store_si512(pairs + i / 2 * kPairs,
                         Pairs(Load(output[i]), Load(output[i + 1])));
    }
    Multiply<false>(weights.heads, Operand(pairs, kPairs), head_rows / 16, 1,
                    hidden / 32, out[0], kLanes);
    for (int i = 0; i <= choices; i++) {
      _mm512_store_ps(out[i],
                      _mm512_add_ps(Load(out[i]), All(head_bias.get()[i])));
    }
  }

  static INLINE_MEMBER __mmask16 Taken(const int* taken, int choice) {
    return _mm512_cmpeq_epi32_mask(_mm512_load_si512(taken),
                                   _mm512_set1_epi32(choice));
  }

  // PpoUpdate's loss at step t: its gradient replaces the scores.  The same
  // as ppo_loss in ppo_kernels.cu.
  void Lose(Worker& worker, const Members& members, int t, Group* out) {
    alignas(64) Group logprobs = {}, olds = {}, advantages = {}, targets = {},
        counts = {};
    alignas(64) int taken[2][kLanes] = {};
    for (int s = 0; s < members.count; s++) {
      const size_t at = index[members.first + s] * horizon + t;
      logprobs[s] = members.segments[s].logprobs[t];
      olds[s] = epoch.values[at];
      advantages[s] = epoch.advantages[at];
      targets[s] = epoch.returns[at];
      counts[s] = epoch.weight[at];
      const int action = members.segments[s].actions[t];
      taken[0][s] = action / buttons;
      taken[1][s] = directions + action % buttons;
    }
    Group* theirs = worker.theirs.get();
    Gather(members, &Segment::log_probabilities, t * choices, choices, theirs);

    const __m512 zero = Zero(), one = All(1.0f);
    const __m512 w = _mm512_mul_ps(Load(counts), All(1.0f / shown));
    // Every choice's log-probability and probability.
    __m512* logs = Registers(worker.logs);
    __m512* shares = logs + choices;
    __m512 logprob = zero, entropies[2], kls[2];
    for (int part = 0; part < 2; part++) {
      const int begin = part ? directions : 0;
      const int end = part ? choices : directions;
      __m512 top = Load(out[begin]), total = zero, entropy = zero, kl = zero;
      for (int i = begin + 1; i < end; i++) {
        top = _mm512_max_ps(top, Load(out[i]));
      }
      for (int i = begin; i < end; i++) {
        logs[i] = _mm512_sub_ps(Load(out[i]), top);
        shares[i] = Exp(logs[i]);
        total = _mm512_add_ps(total, shares[i]);
      }
      const __m512 log_total = Log(total), inverse = Inverse(total);
      for (int i = begin; i < end; i++) {
        logs[i] = _mm512_sub_ps(logs[i], log_total);
        shares[i] = _mm512_mul_ps(shares[i], inverse);
        entropy = _mm512_fnmadd_ps(shares[i], logs[i], entropy);
        kl = _mm512_fmadd_ps(shares[i], _mm512_sub_ps(logs[i], Load(theirs[i])),
                             kl);
        logprob = _mm512_mask_add_ps(logprob, Taken(taken[part], i), logprob,
                                     logs[i]);
      }
      entropies[part] = entropy;
      kls[part] = kl;
    }

    const __m512 log_ratio = _mm512_sub_ps(logprob, Load(logprobs));
    const __m512 ratio = Exp(log_ratio);
    const __m512 advantage = _mm512_mul_ps(
        _mm512_sub_ps(Load(advantages), All(advantage_mean)),
        All(1.0f / advantage_deviation));
    const __m512 least = All(1.0f - loss.clip), most = All(1.0f + loss.clip);
    const __m512 minus = _mm512_sub_ps(zero, advantage);
    const __m512 plain = _mm512_mul_ps(minus, ratio);
    const __m512 clipped = _mm512_mul_ps(
        minus, _mm512_min_ps(_mm512_max_ps(ratio, least), most));
    const __mmask16 inside = _mm512_cmp_ps_mask(ratio, least, _CMP_GE_OQ) &
                             _mm512_cmp_ps_mask(ratio, most, _CMP_LE_OQ);
    // How much of max(a, b)'s gradient is a's: half where they are equal.
    const auto side = [&](__m512 a, __m512 b) __attribute__((always_inline)) {
      const __m512 half = _mm512_mask_mov_ps(
          All(0.5f), _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ), one);
      return _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a, b, _CMP_GE_OQ), half);
    };
    const __m512 by_logprob = _mm512_mul_ps(
        plain, _mm512_mask_mov_ps(side(plain, clipped), inside, one));
    const __m512 value = Load(out[choices]), old = Load(olds);
    const __m512 target = Load(targets), limit = All(loss.value_clip);
    const __m512 moved = _mm512_sub_ps(value, old);
    const __m512 bounded = _mm512_min_ps(
        _mm512_max_ps(moved, _mm512_sub_ps(zero, limit)), limit);
    const __m512 error = _mm512_sub_ps(value, target);
    const __m512 bounded_error =
        _mm512_sub_ps(_mm512_add_ps(old, bounded), target);
    const __m512 square = _mm512_mul_ps(error, error);
    const __m512 bounded_square = _mm512_mul_ps(bounded_error, bounded_error);
    const __m512 mine = side(square, bounded_square);
    const __mmask16 free =
        _mm512_cmp_ps_mask(_mm512_abs_ps(moved), limit, _CMP_LE_OQ);
    const __m512 by_value = _mm512_fmadd_ps(
        mine, error,
        _mm512_maskz_mul_ps(free, _mm512_sub_ps(one, mine), bounded_error));

    const __m512 uniform = All(loss.entropy + loss.uniform_kl);
    const __m512 past = All(loss.past_kl);
    for (int part = 0; part < 2; part++) {
      const int begin = part ? directions : 0;
      const int end = part ? choices : directions;
      for (int i = begin; i < end; i++) {
        // By way of the action's probability, the entropy and the past KL.
        const __m512 p = shares[i];
        const __m512 hit = _mm512_maskz_mov_ps(Taken(taken[part], i), one);
        __m512 d = _mm512_mul_ps(by_logprob, _mm512_sub_ps(hit, p));
        d = _mm512_fmadd_ps(_mm512_mul_ps(uniform, p),
                            _mm512_add_ps(logs[i], entropies[part]), d);
        d = _mm512_fmadd_ps(
            _mm512_mul_ps(past, p),
            _mm512_sub_ps(_mm512_sub_ps(logs[i], Load(theirs[i])), kls[part]),
            d);
        _mm512_store_ps(out[i], _mm512_mul_ps(w, d));
      }
    }
    _mm512_store_ps(out[choices],
                    _mm512_mul_ps(w, _mm512_mul_ps(All(loss.value), by_value)));

    // PpoUpdate.LOSS_NAMES; the gradient's norm comes later.
    const auto add = [&](int i, __m512 x) __attribute__((always_inline)) {
      worker.statistics[i] += Sum(_mm512_mul_ps(w, x));
    };
    const __m512 entropy = _mm512_add_ps(entropies[0], entropies[1]);
    const __m512 beyond = _mm512_sub_ps(ratio, one);
    add(0, _mm512_max_ps(plain, clipped));
    add(1, _mm512_mul_ps(All(0.5f), _mm512_max_ps(square, bounded_square)));
    add(2, entropy);
    add(4, _mm512_sub_ps(zero, log_ratio));
    add(5, _mm512_sub_ps(beyond, log_ratio));
    add(6, _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_abs_ps(beyond),
                                                  All(loss.clip), _CMP_GT_OQ),
                               one));
    add(7, ratio);
    worker.statistics[8] += Sum(Load(counts));
    add(9, _mm512_add_ps(kls[0], kls[1]));
    add(10, _mm512_sub_ps(
                All(std::log(static_cast<float>(directions * buttons))),
                entropy));
  }

  // Back through time.  The gradients of the gates' inputs are the left
  // operands of the weights' gradients, two steps a pair.
  void GoBack(Worker& worker, const Members& members) {
    const int couples = horizon / 2;
    Group* const back = worker.back.get();
    Group* const from_scores = worker.from_scores.get();
    Group* const cell_grad = worker.cell_grad.get();
    const __m512 one = All(1.0f);
    for (int t = horizon - 1; t >= 0; t--) {
      Group* const graded = worker.scores_grad.get() + t * head_rows;
      Half* pairs = worker.score_pairs.get();
      for (int i = 0; i < head_rows; i += 2) {
        const __m512 a = Load(graded[i]), b = Load(graded[i + 1]);
        _mm512_store_si512(pairs + i / 2 * kPairs, Pairs(a, b));
        __m512* sums = Registers(worker.head_sums) + i;
        sums[0] = _mm512_add_ps(sums[0], a);
        sums[1] = _mm512_add_ps(sums[1], b);
      }
      Multiply<false>(weights.heads_back, Operand(pairs, kPairs), hidden / 16,
                      1, head_rows / 32, from_scores[0], kLanes);

      Group* const grad = worker.gates_grad.get() + t % 2 * 4 * hidden;
      const Group* gates = worker.gates.get() + t * 4 * hidden;
      const Group* cells = worker.cells.get() + t * hidden;
      const Group* squashed = worker.squashed.get() + t * hidden;
      const __mmask16 kept = ~members.fresh[t + 1];
      const auto slope = [](__m512 x) __attribute__((always_inline)) {
        return _mm512_fnmadd_ps(x, x, x);
      };
      for (int i = 0; i < hidden; i++) {
        const __m512 in = Load(gates[i]), keep = Load(gates[hidden + i]);
        const __m512 change = Load(gates[2 * hidden + i]);
        const __m512 out = Load(gates[3 * hidden + i]);
        const __m512 bounded = Load(squashed[i]);
        const __m512 here = Load(from_scores[i]);
        const __m512 dh =
            _mm512_mask_add_ps(here, kept, here, Load(back[hidden + i]));
        const __m512 dc = _mm512_fmadd_ps(
            _mm512_mul_ps(dh, out), _mm512_fnmadd_ps(bounded, bounded, one),
            _mm512_maskz_load_ps(kept, cell_grad[i]));
        _mm512_store_ps(cell_grad[i], _mm512_mul_ps(dc, keep));
        _mm512_store_ps(grad[i],
                        _mm512_mul_ps(_mm512_mul_ps(dc, change), slope(in)));
        _mm512_store_ps(grad[hidden + i],
                        _mm512_mul_ps(_mm512_mul_ps(dc, Load(cells[i])),
                                      slope(keep)));
        _mm512_store_ps(grad[2 * hidden + i],
                        _mm512_mul_ps(_mm512_mul_ps(dc, in),
                                      _mm512_fnmadd_ps(change, change, one)));
        _mm512_store_ps(grad[3 * hidden + i],
                        _mm512_mul_ps(_mm512_mul_ps(dh, bounded), slope(out)));
      }
      pairs = worker.gate_pairs.get();
      for (int i = 0; i < 4 * hidden; i += 2) {
        const __m512 a = Load(grad[i]), b = Load(grad[i + 1]);
        _mm512_store_si512(pairs + i / 2 * kPairs, Pairs(a, b));
        __m512* sums = Registers(worker.gate_sums) + i;
        sums[0] = _mm512_add_ps(sums[0], a);
        sums[1] = _mm512_add_ps(sums[1], b);
      }
      Multiply<false>(weights.gates_back, Operand(pairs, kPairs),
                      2 * hidden / 16, 1, 4 * hidden / 32, back[0], kLanes);
      for (int i = 0; i < hidden; i += 16) {
        __m512 x[16];
        for (int k = 0; k < 16; k++) x[k] = Load(back[i + k]);
        Transpose(x);
        for (int s = 0; s < members.count; s++) {
          _mm512_store_ps(members.encoded[s] + t * hidden + i, x[s]);
        }
      }
      if (t % 2) continue;
      const auto pair_up = [&](const Group* now, const Group* next, int size,
                               Half* to) __attribute__((always_inline)) {
        for (int i = 0; i < size; i++) {
          _mm512_store_si512(to + static_cast<long>(i * couples + t / 2) *
                                      kPairs,
                             Pairs(Load(now[i]), Load(next[i])));
        }
      };
      pair_up(grad, grad + 4 * hidden, 4 * hidden, worker.gates_left.get());
      pair_up(graded, graded + head_rows, head_rows, worker.scores_left.get());
    }
    const Operand left(worker.gates_left.get(), couples * kPairs);
    const Operand right(worker.inputs_right.get(), 4 * hidden);
    Operand right_memory = right;
    right_memory.data += 2 * hidden;
    float* gradient = worker.gradient.get();
    Multiply<true>(left, right, 4 * hidden / 16, hidden / 16, couples,
                   gradient + places.input_gates.weight, hidden);
    Multiply<true>(left, right_memory, 4 * hidden / 16, hidden / 16, couples,
                   gradient + places.memory_gates.weight, hidden);
    Multiply<true>(Operand(worker.scores_left.get(), couples * kPairs),
                   Operand(worker.outputs_right.get(), 2 * hidden),
                   head_rows / 16, hidden / 16, couples,
                   worker.head_weight_grad.get(), hidden);
  }

  // --- A minibatch ---

  void Reserve(int segments) {
    const size_t rows = static_cast<size_t>(segments) * horizon;
    encoded.Resize(rows * hidden);
    rectified.Resize(rows * hidden);
    pooled.Resize(rows * kPooled);
  }

  // Leaves out the segments that the learner played nothing of.
  void SkipOthers() {
    played.clear();
    for (int i = 0; i < count; i++) {
      if (Played(epoch.weight + index[i] * horizon, horizon)) {
        played.push_back(index[i]);
      }
    }
    if (played.empty()) played.push_back(index[0]);
    index = played.data();
    count = played.size();
  }

  // What the loss needs to know of all steps of the minibatch.
  void Measure() {
    double steps = 0, sum = 0, squares = 0;
    for (int pass = 0; pass < 2; pass++) {
      const double mean = sum / std::max(steps, 1.0);
      for (int i = 0; i < count; i++) {
        for (int t = 0; t < horizon; t++) {
          const size_t at = index[i] * horizon + t;
          const double weight = epoch.weight[at];
          const double advantage = epoch.advantages[at];
          if (pass == 0) {
            steps += weight;
            sum += weight * advantage;
          } else {
            squares += weight * (advantage - mean) * (advantage - mean);
          }
        }
      }
    }
    shown = std::max(steps, 1.0);
    advantage_mean = sum / shown;
    advantage_deviation = std::max(std::sqrt(squares / shown), 1e-8);
  }

  // Every thread's part of a minibatch.  If a gradient is wanted, it ends up
  // in the first worker's.
  void Work(int thread) {
    Worker& worker = workers[thread];
    team.Meet();
    const bool back = scores == nullptr;
    if (thread == 0) {
      UseParameters(flat);
      if (back) {
        SkipOthers();
        Measure();
      }
      schedule.Start(count, back);
    }
    if (back) Clear(worker);
    team.Meet();
    for (size_t i; (i = team.Next()) < pieces.size();) Pack(pieces[i]);
    team.Meet();
    int which;
    for (Schedule::Task task;
         (task = schedule.Take(&which)) != Schedule::kDone;) {
      if (task == Schedule::kRecur) {
        Recur(worker, which);
      } else {
        const float* observations = Find(index[which]).observations;
        const float* weight = epoch.weight + index[which] * horizon;
        for (int row = 0; row < horizon; row += kRows) {
          const size_t at = static_cast<size_t>(which) * horizon + row;
          const float* from = observations + row * kObservation;
          Half* const pools = pooled.get() + at * kPooled;
          float* const bends = rectified.get() + at * hidden;
          float* const rows = encoded.get() + at * hidden;
          if (task == Schedule::kEncode) {
            EncodeRows(worker, from, back ? weight + row : nullptr, pools,
                       bends, rows);
          } else {
            ReturnRows(worker, from, weight + row, pools, bends, rows);
          }
        }
      }
      schedule.Finish(task, which);
    }
    if (back) Settle(worker);
    team.Meet();
    if (!back) return;
    float* total = workers[0].gradient.get();
    for (size_t start; (start = team.Next() * kPart) < size;) {
      const size_t end = std::min(start + kPart, size);
      for (size_t i = start; i < end; i += kLanes) {
        __m512 sum = Load(total + i);
        for (size_t w = 1; w < workers.size(); w++) {
          sum = _mm512_add_ps(sum, Load(workers[w].gradient.get() + i));
        }
        _mm512_store_ps(total + i, sum);
      }
    }
    team.Meet();
  }

  template <typename T>
  static void Zeros(T* numbers, size_t size) {
    std::memset(static_cast<void*>(numbers), 0, size * sizeof(T));
  }

  void Clear(Worker& worker) {
    Bench& bench = *worker.bench.get();
    Zeros(worker.gradient.get(), size);
    Zeros(worker.head_weight_grad.get(), head_rows * hidden);
    Zeros(worker.head_sums.get(), head_rows * kLanes);
    Zeros(worker.gate_sums.get(), 4 * hidden * kLanes);
    Zeros(worker.output_sums.get(), 3 * hidden);
    Zeros(worker.sums.get(), layers);
    Zeros(&bench.sums, 1);
    Zeros(&bench.player_weight_grad, 1);
    Zeros(worker.statistics, kStatistics);
  }

  // The heads as parts of one matrix: how many outputs each has.
  std::array<std::pair<Place, int>, 3> Heads() const {
    return {{{places.directions, directions}, {places.buttons, buttons},
             {places.critic, 1}}};
  }

  // Puts what a worker added up elsewhere where it belongs in its gradient.
  void Settle(Worker& worker) {
    float* gradient = worker.gradient.get();
    const auto settle = [&](size_t offset, const __m512* sums, int count) {
      for (int i = 0; i < count; i++) gradient[offset + i] = Sum(sums[i]);
    };
    const Bench& bench = *worker.bench.get();
    constexpr int plain = kPlayerInputs - kRoles;
    for (int f = 0; f < kWidth; f++) {
      const __m512 first = bench.sums.first[f];
      gradient[places.context.bias + f] = Sum(_mm512_maskz_mov_ps(1, first));
      gradient[places.ball.bias + f] = Sum(_mm512_maskz_mov_ps(2, first));
      gradient[places.player.bias + f] =
          Sum(_mm512_maskz_mov_ps(0xfffc, first)) + Sum(bench.sums.others[f]);
      const float* row = bench.player_weight_grad[f];
      std::copy_n(row, plain, gradient + places.player.weight + f * plain);
      for (int i = 0; i < kRoles; i++) {
        gradient[places.role + i * kWidth + f] = row[plain + i];
      }
    }
    for (int i = 0; i < layers; i++) {
      const Sums::Layer& sums = worker.sums.get()[i];
      const Places::Layer& at = places.layers[i];
      settle(at.project.bias, sums.project, 3 * kWidth);
      settle(at.mix.bias, sums.mix, kWidth);
      settle(at.widen.bias, sums.widen, kForward);
      settle(at.narrow.bias, sums.narrow, kWidth);
      for (int n = 0; n < 2; n++) {
        settle(at.norms[n].weight, sums.gain[n], kWidth);
        settle(at.norms[n].bias, sums.bias[n], kWidth);
      }
    }
    settle(places.last_norm.weight, bench.sums.gain, kWidth);
    settle(places.last_norm.bias, bench.sums.bias, kWidth);
    // These have a lane per output.
    const int registers = hidden / kLanes;
    const __m512* sums = Registers(worker.output_sums);
    for (size_t offset : {places.output.bias, places.output_norm.weight,
                          places.output_norm.bias}) {
      for (int i = 0; i < registers; i++) {
        _mm512_store_ps(gradient + offset + i * kLanes, *sums++);
      }
    }
    settle(places.input_gates.bias, Registers(worker.gate_sums), 4 * hidden);
    settle(places.memory_gates.bias, Registers(worker.gate_sums), 4 * hidden);
    int row = 0;
    for (const auto& head : Heads()) {
      std::copy_n(worker.head_weight_grad.get() + row * hidden,
                  head.second * hidden, gradient + head.first.weight);
      settle(head.first.bias, Registers(worker.head_sums) + row, head.second);
      row += head.second;
    }
  }

  void AddStatistics(double* statistics) const {
    for (const Worker& worker : workers) {
      for (int i = 0; i < kStatistics; i++) {
        statistics[i] += worker.statistics[i];
      }
    }
  }

  // Every thread's part of clipping the gradient and taking Adam's step number
  // `number` (from one).  Returns the gradient's norm.
  double Descend(const Adam& adam, int64_t number, float* parameters,
                 float* averages, float* squares) {
    const float* gradient = workers[0].gradient.get();
    for (size_t part; (part = team.Next()) < part_squares.size();) {
      const size_t end = std::min((part + 1) * kPart, size);
      __m512d sum = _mm512_setzero_pd();
      for (size_t i = part * kPart; i < end; i += 8) {
        const __m512d x = _mm512_cvtps_pd(_mm256_load_ps(gradient + i));
        sum = _mm512_fmadd_pd(x, x, sum);
      }
      part_squares[part] = _mm512_reduce_add_pd(sum);
    }
    team.Meet();
    double norm = 0;
    for (double part : part_squares) norm += part;
    norm = std::sqrt(norm);
    const __m512 scale = All(std::min(adam.max_norm / (norm + 1e-6), 1.0));
    const __m512 beta1 = All(adam.beta1), rest1 = All(1.0 - adam.beta1);
    const __m512 beta2 = All(adam.beta2), rest2 = All(1.0 - adam.beta2);
    const __m512 rate = All(-adam.rate / (1.0 - std::pow(adam.beta1, number)));
    const __m512 root =
        All(1.0 / std::sqrt(1.0 - std::pow(adam.beta2, number)));
    const __m512 epsilon = All(adam.epsilon);
    for (size_t start; (start = team.Next() * kPart) < size;) {
      const size_t end = std::min(start + kPart, size);
      for (size_t i = start; i < end; i += kLanes) {
        const __m512 g = _mm512_mul_ps(Load(gradient + i), scale);
        const __m512 m = _mm512_fmadd_ps(beta1, _mm512_loadu_ps(averages + i),
                                         _mm512_mul_ps(rest1, g));
        const __m512 v = _mm512_fmadd_ps(
            beta2, _mm512_loadu_ps(squares + i),
            _mm512_mul_ps(_mm512_mul_ps(rest2, g), g));
        _mm512_storeu_ps(averages + i, m);
        _mm512_storeu_ps(squares + i, v);
        const __m512 below = _mm512_fmadd_ps(_mm512_sqrt_ps(v), root, epsilon);
        _mm512_storeu_ps(parameters + i,
                         _mm512_fmadd_ps(rate, _mm512_div_ps(m, below),
                                         _mm512_loadu_ps(parameters + i)));
      }
    }
    team.Meet();
    return norm;
  }

  // Prepares segment i of the epoch (EntityTrainer::Read).
  int64_t Read(int64_t i, float gamma, float lambda, const float* mean,
               double* sums, double* squares) const {
    constexpr int kSpan = RoundUp(kObservation, kLanes) / kLanes;
    const auto load = [](const float* row, int k)
        __attribute__((always_inline)) {
      return _mm512_maskz_loadu_ps(UpTo(kObservation - k * kLanes),
                                   row + k * kLanes);
    };
    const float* observations = Find(i).observations;
    const float* block =
        blocks.data + blocks.taken[i / blocks.agents] * blocks.size;
    const size_t agent = i % blocks.agents, at = i * horizon;
    const float* values = block + blocks.values + agent * horizon;
    const float* rewards = block + blocks.rewards + agent * horizon;
    const float* terminals = block + blocks.terminals + agent * horizon;
    __m512 sum[kSpan], square[kSpan];
    for (int k = 0; k < kSpan; k++) sum[k] = square[k] = Zero();
    int64_t played = 0;
    for (int t = 0; t < horizon; t++) {
      const float* row = observations + t * kObservation;
      __mmask16 any = 0;
      for (int k = 0; k < kSpan; k++) {
        any |= _mm512_cmp_ps_mask(load(row, k), Zero(), _CMP_NEQ_UQ);
      }
      for (int k = 0; any && k < kSpan; k++) {
        const __m512 apart = _mm512_sub_ps(load(row, k), load(mean, k));
        sum[k] = _mm512_add_ps(sum[k], apart);
        square[k] = _mm512_fmadd_ps(apart, apart, square[k]);
      }
      played += any != 0;
      epoch.weight[at + t] = any != 0;
      epoch.starts[at + t] = terminals[t] != 0.0f ||
                             (t > 0 && epoch.weight[at + t - 1] == 0.0f);
    }
    for (int k = 0; k < kSpan; k++) {
      alignas(64) Group parts[2];
      _mm512_store_ps(parts[0], sum[k]);
      _mm512_store_ps(parts[1], square[k]);
      for (int l = 0; l < kLanes && k * kLanes + l < kObservation; l++) {
        sums[k * kLanes + l] += parts[0][l];
        squares[k * kLanes + l] += parts[1][l];
      }
    }
    // What came after the last step, then step by step.
    float next = block[blocks.bootstrap_values + agent];
    float reward = block[blocks.bootstrap_rewards + agent];
    bool on = block[blocks.bootstrap_terminals + agent] == 0.0f;
    float running = 0.0f;
    for (int t = horizon - 1; t >= 0; t--) {
      running = reward - values[t] +
                (on ? gamma * next + gamma * lambda * running : 0.0f);
      epoch.values[at + t] = values[t];
      epoch.advantages[at + t] = running;
      epoch.returns[at + t] = running + values[t];
      next = values[t];
      reward = rewards[t];
      on = terminals[t] == 0.0f;
    }
    return played;
  }

  const int layers, hidden, directions, choices, buttons, horizon;
  const int head_rows;  // choices and value, rounded up

  // The parameters and where they are.
  std::vector<entity_trainer::Parameter> parameters;
  size_t size = 0;
  Places places;

  // The weights in use, and what is packed from where for them.
  struct Source {
    const float* const* from;
    size_t offset;
    long stride;
    int out, in;
    bool back, right;
    const Operand* operand;
    int rows, first_row, first_depth;
  };
  Weights weights;
  std::vector<Source> sources;
  std::vector<Piece> pieces;
  std::vector<int> piece_sources;
  const float *current = nullptr, *player_weights = nullptr,
              *head_weights = nullptr;
  Buffer<Half> packed;
  Buffer<float> gate_bias, head_weight, head_bias, player_weight;

  // The epoch, and the minibatch of it that is worked on.
  Blocks blocks = {};
  std::vector<int64_t> taken;
  Epoch epoch = {};
  const float* flat = nullptr;
  const int64_t* index = nullptr;
  int count = 0;
  std::vector<int64_t> played;  // what index points to after SkipOthers
  Loss loss = {};
  float* scores = nullptr;  // null: a gradient is wanted
  float shown = 1, advantage_mean = 0, advantage_deviation = 1;
  // By row of the minibatch (EncodeRows).
  Buffer<float> encoded, rectified;
  Buffer<Half> pooled;

  // The flat arrays are worked on in parts of this size.
  static constexpr size_t kPart = 8192;
  std::vector<double> part_squares;
  Team team;
  std::vector<Worker> workers;
  Schedule schedule;
};

#pragma GCC pop_options

EntityTrainer::EntityTrainer(int layers, int hidden, int directions,
                             int buttons, int horizon, int threads) {
  if (layers < 1 || directions < 1 || buttons < 1 || threads < 1 ||
      !Supports(hidden, horizon)) {
    throw std::invalid_argument(
        "the entity trainer does not support these sizes, or this CPU");
  }
  network_.reset(
      new Network(layers, hidden, directions, buttons, horizon, threads));
}

EntityTrainer::~EntityTrainer() {}

bool EntityTrainer::Supports(int hidden, int horizon) {
  return entity_network::Supported() && hidden >= kPairs &&
         hidden % kPairs == 0 && horizon >= kRows && horizon % kRows == 0 &&
         horizon <= kMaxHorizon;
}

const std::vector<Parameter>& EntityTrainer::parameters() const {
  return network_->parameters;
}

size_t EntityTrainer::size() const { return network_->size; }

int64_t EntityTrainer::Read(const Blocks& blocks, double gamma, double lambda,
                            const float* mean, const Epoch& epoch, double* sums,
                            double* squares) {
  Network& network = *network_;
  network.blocks = blocks;
  network.taken.assign(blocks.taken, blocks.taken + blocks.count);
  network.blocks.taken = network.taken.data();
  network.epoch = epoch;
  std::fill_n(sums, kObservation, 0.0);
  std::fill_n(squares, kObservation, 0.0);
  int64_t played = 0;
  std::mutex mutex;
  const int segments = blocks.count * blocks.agents;
  network.team.Run([&](int) {
    std::vector<double> parts(2 * kObservation);
    int64_t steps = 0;
    for (int i; (i = network.team.Next()) < segments;) {
      steps += network.Read(i, gamma, lambda, mean, parts.data(),
                            parts.data() + kObservation);
    }
    std::lock_guard<std::mutex> lock(mutex);
    played += steps;
    for (int i = 0; i < kObservation; i++) {
      sums[i] += parts[i];
      squares[i] += parts[kObservation + i];
    }
  });
  return played;
}

void EntityTrainer::Update(const int64_t* segments, int steps, int count,
                           const Loss& loss, const Adam& adam, int64_t taken,
                           float* parameters, float* averages, float* squares,
                           double* statistics) {
  Network& network = *network_;
  network.Reserve(count);
  network.flat = parameters;
  network.count = count;
  network.loss = loss;
  network.scores = nullptr;
  network.part_squares.assign(
      (network.size + Network::kPart - 1) / Network::kPart, 0.0);
  network.team.Run([&](int thread) {
    Tiles tiles;
    for (int step = 0; step < steps; step++) {
      if (thread == 0) {
        network.index = segments + step * count;
        network.count = count;
      }
      network.Work(thread);
      if (thread == 0) network.AddStatistics(statistics);
      const double norm = network.Descend(adam, taken + step + 1, parameters,
                                          averages, squares);
      if (thread == 0) statistics[3] += norm;
    }
  });
}

void EntityTrainer::Gradient(const int64_t* segments, int count,
                             const Loss& loss, const float* parameters,
                             float* gradient, double* statistics) {
  Network& network = *network_;
  network.Reserve(count);
  network.flat = parameters;
  network.index = segments;
  network.count = count;
  network.loss = loss;
  network.scores = nullptr;
  network.team.Run([&](int thread) {
    Tiles tiles;
    network.Work(thread);
  });
  std::copy_n(network.workers[0].gradient.get(), network.size, gradient);
  network.AddStatistics(statistics);
}

void EntityTrainer::Scores(const int64_t* segments, int count,
                           const float* parameters, float* scores) {
  Network& network = *network_;
  network.Reserve(count);
  network.flat = parameters;
  network.index = segments;
  network.count = count;
  network.scores = scores;
  network.team.Run([&](int thread) {
    Tiles tiles;
    network.Work(thread);
  });
}

#else  // ENTITY_NETWORK_AMX

struct EntityTrainer::Network {
  std::vector<Parameter> parameters;
};

EntityTrainer::EntityTrainer(int, int, int, int, int, int) {
  throw std::runtime_error("built without AMX support");
}
EntityTrainer::~EntityTrainer() {}
bool EntityTrainer::Supports(int, int) { return false; }
const std::vector<Parameter>& EntityTrainer::parameters() const {
  return network_->parameters;
}
size_t EntityTrainer::size() const { return 0; }
int64_t EntityTrainer::Read(const Blocks&, double, double, const float*,
                            const Epoch&, double*, double*) {
  return 0;
}
void EntityTrainer::Update(const int64_t*, int, int, const Loss&, const Adam&,
                           int64_t, float*, float*, float*, double*) {}
void EntityTrainer::Gradient(const int64_t*, int, const Loss&, const float*,
                             float*, double*) {}
void EntityTrainer::Scores(const int64_t*, int, const float*, float*) {}

#endif  // ENTITY_NETWORK_AMX

}  // namespace entity_trainer
