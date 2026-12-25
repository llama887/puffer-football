// What EntityPolicy (acting) and EntityTrainer (training) share: the sizes of
// the entity network, and arithmetic for the CPU's matrix unit (AMX) and its
// 512-bit registers.  Internal to those two; empty where they are not built.

#ifndef _ENTITY_NETWORK
#define _ENTITY_NETWORK

#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && \
    !defined(__clang__) && __GNUC__ >= 13
#define ENTITY_NETWORK_AMX 1

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include "entity_rows.hpp"

namespace entity_network {

// Floats per vector register, and the bfloat16 values in a tile row.
constexpr int kLanes = 16;
constexpr int kPairs = 32;

constexpr int kObservation = entity_rows::kSize;
constexpr int kPlayers = 2 * match_state::kPlayers;
constexpr int kTokens = 2 + kPlayers;
constexpr int kWidth = 64;
constexpr int kHeads = 4;
constexpr int kForward = 2 * kWidth;
constexpr int kPooled = 7 * kWidth;
constexpr int kRoles = 5;
constexpr int kContextInputs = entity_rows::kContext + 8;
constexpr int kBallInputs = entity_rows::kBallFeatures + 6;
constexpr int kPlayerInputs = entity_rows::kPlayerFeatures + 4 + kRoles;
static_assert(kWidth / kHeads == kLanes, "a head fills one register");
static_assert(kContextInputs <= kPairs && kBallInputs <= kPairs &&
                  kPlayerInputs <= kPairs,
              "every token's inputs fit one tile row");

// entity_observation.py: CONTEXT_FEATURE_INDEX, BALL_FEATURE_INDEX,
// PLAYER_FEATURE_INDEX and PITCH_SIZE.
constexpr int kStepsLeft = entity_rows::kSticky + entity_rows::kGameModes;
constexpr int kAttackedGoal = kStepsLeft + 1;
constexpr int kBallOffset = 4;
constexpr int kPlayerOffset = 2;
constexpr int kPlayerBallOffset = 4;
constexpr int kTeammate = 8, kIsSelf = 9, kGoalkeeper = 10, kPresent = 14;
constexpr float kPitchX = 2.0f, kPitchY = 0.84f, kPostY = 0.044f;

constexpr int RoundUp(int value, int multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

// Zeroed memory for `size` values, aligned for the registers; grows only.
template <typename T>
class Buffer {
 public:
  void Resize(size_t size) {
    if (size <= size_) return;
    size_ = (size * sizeof(T) + 63) / 64 * 64 / sizeof(T);
    data_.reset(static_cast<T*>(aligned_alloc(64, size_ * sizeof(T))));
    if (!data_) throw std::bad_alloc();
    std::memset(static_cast<void*>(data_.get()), 0, size_ * sizeof(T));
  }
  T* get() const { return data_.get(); }
  size_t size() const { return size_; }

 private:
  struct Free {
    void operator()(T* data) const { std::free(data); }
  };
  std::unique_ptr<T, Free> data_;
  size_t size_ = 0;
};

typedef uint16_t Half;  // a bfloat16 value

// Whether this CPU has the matrix unit and the operating system lets this
// process use it.
bool Supported();

}  // namespace entity_network

#pragma GCC push_options
#pragma GCC target( \
    "avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,fma,amx-tile," \
    "amx-bf16")

namespace entity_network {

#define INLINE static inline __attribute__((always_inline))
#define INLINE_MEMBER inline __attribute__((always_inline))

INLINE __m512i Halves(__m512 low, __m512 high) {
  return (__m512i)_mm512_cvtne2ps_pbh(high, low);
}

// Sets up the matrix unit.  All tiles are 16 rows of 64 bytes; what there is
// less of is padded: other shapes take as long to set up as a dozen products.
// Also treats numbers below 1e-38 as zero, like the matrix unit does anyway;
// calculating with them is very slow.
class Tiles {
 public:
  __attribute__((noinline)) Tiles() : control_(_mm_getcsr()) {
    constexpr unsigned kFlushToZero = 0x8000, kDenormalsAreZero = 0x0040;
    _mm_setcsr(control_ | kFlushToZero | kDenormalsAreZero);
    alignas(64) struct {
      uint8_t palette = 1, start_row = 0, reserved[14] = {};
      uint16_t bytes[16] = {};
      uint8_t rows[16] = {};
    } config;
    static_assert(sizeof(config) == 64, "the size of a tile configuration");
    for (int i = 0; i < 8; i++) {
      config.bytes[i] = 64;
      config.rows[i] = 16;
    }
    _tile_loadconfig(&config);
  }
  __attribute__((noinline)) ~Tiles() {
    _tile_release();
    _mm_setcsr(control_);
  }

 private:
  const unsigned control_;
};

INLINE __m512 Limit(__m512 x) {
  return _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-10.0f)),
                       _mm512_set1_ps(10.0f));
}

// e^x to within a few units in the last place; 0 far below zero.
INLINE __m512 Exp(__m512 x) {
  const __m512 power = _mm512_max_ps(
      _mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _mm512_set1_ps(-126.0f));
  const __m512 whole = _mm512_roundscale_ps(power, 0);
  const __m512 rest = _mm512_sub_ps(power, whole);
  __m512 result = _mm512_set1_ps(1.54035304e-4f);
  result = _mm512_fmadd_ps(result, rest, _mm512_set1_ps(1.33335581e-3f));
  result = _mm512_fmadd_ps(result, rest, _mm512_set1_ps(9.61812911e-3f));
  result = _mm512_fmadd_ps(result, rest, _mm512_set1_ps(5.55041087e-2f));
  result = _mm512_fmadd_ps(result, rest, _mm512_set1_ps(2.40226507e-1f));
  result = _mm512_fmadd_ps(result, rest, _mm512_set1_ps(6.93147181e-1f));
  result = _mm512_fmadd_ps(result, rest, _mm512_set1_ps(1.0f));
  return _mm512_scalef_ps(result, whole);
}

// 1 / x to within a unit in the last place or two.
INLINE __m512 Inverse(__m512 x) {
  const __m512 guess = _mm512_rcp14_ps(x);
  return _mm512_mul_ps(
      guess, _mm512_fnmadd_ps(x, guess, _mm512_set1_ps(2.0f)));
}

// 1 / sqrt(x), as exact.
INLINE __m512 InverseRoot(__m512 x) {
  const __m512 guess = _mm512_rsqrt14_ps(x);
  const __m512 half = _mm512_mul_ps(x, _mm512_set1_ps(0.5f));
  return _mm512_mul_ps(
      guess, _mm512_fnmadd_ps(_mm512_mul_ps(guess, guess), half,
                              _mm512_set1_ps(1.5f)));
}

INLINE __m512 Sigmoid(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 limit = _mm512_set1_ps(80.0f);
  x = _mm512_min_ps(_mm512_max_ps(x, _mm512_sub_ps(_mm512_setzero_ps(), limit)),
                    limit);
  return Inverse(
      _mm512_add_ps(one, Exp(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

INLINE __m512 Tanh(__m512 x) {
  // 2 sigmoid(2x) - 1
  const __m512 twice = _mm512_add_ps(x, x);
  return _mm512_fmsub_ps(_mm512_set1_ps(2.0f), Sigmoid(twice),
                         _mm512_set1_ps(1.0f));
}

// x / |(x, y)| and y / |(x, y)|, and the length.
struct Bearing {
  float length, x, y;
  Bearing(float dx, float dy)
      : length(std::sqrt(dx * dx + dy * dy + 1e-8f)),
        x(dx / length), y(dy / length) {}
};

INLINE float Clamp(float value, float low, float high) {
  return std::min(std::max(value, low), high);
}

// The inputs of an observation's context token and ball token
// (EntityEncoderV2._build_features), kPairs numbers each.
INLINE void GlobalInputs(const float* row, float* context, float* ball) {
  const float* ball_row = row + entity_rows::kContext;
  const __mmask16 context_rest = (1 << (entity_rows::kContext - 16)) - 1;
  _mm512_store_ps(context, Limit(_mm512_loadu_ps(row)));
  _mm512_store_ps(context + 16,
                  Limit(_mm512_maskz_loadu_ps(context_rest, row + 16)));
  context[kStepsLeft] *= 1.0f / 3.0f;
  const float gx = row[kAttackedGoal] * kPitchX;
  const float gy = row[kAttackedGoal + 1] * kPitchY;
  const Bearing goal(gx, gy), top(gx, gy + kPostY), bottom(gx, gy - kPostY);
  const float goal_features[8] = {
      std::min(goal.length, 3.0f), goal.x, goal.y, top.x, top.y, bottom.x,
      bottom.y, Clamp(bottom.x * top.y - bottom.y * top.x, -1.0f, 1.0f)};
  std::copy_n(goal_features, 8, context + entity_rows::kContext);
  const __mmask16 ball_mask = (1 << entity_rows::kBallFeatures) - 1;
  _mm512_store_ps(ball, Limit(_mm512_maskz_loadu_ps(ball_mask, ball_row)));
  _mm512_store_ps(ball + 16, _mm512_setzero_ps());
  const float bx = ball_row[kBallOffset] * kPitchX;
  const float by = ball_row[kBallOffset + 1] * kPitchY;
  const Bearing to_ball(bx, by), ball_to_goal(gx - bx, gy - by);
  const float ball_features[6] = {
      std::min(to_ball.length, 3.0f), to_ball.x, to_ball.y,
      std::min(ball_to_goal.length, 3.0f), ball_to_goal.x, ball_to_goal.y};
  std::copy_n(ball_features, 6, ball + entity_rows::kBallFeatures);
}

}  // namespace entity_network

#pragma GCC pop_options

#endif  // ENTITY_NETWORK_AMX

#endif
