#include "entity_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace entity_rows {
namespace {

using match_state::kPlayers;

constexpr float kPlayerVelocityScale = 0.02f;
constexpr float kBallVelocityScale = 0.05f;
constexpr double kStepsLeftScale = 100.0;
constexpr float kPitchLength = 2.0f;
constexpr float kPitchWidth = 0.84f;

// PLAYER_FEATURE_NAMES.
enum PlayerFeature {
  kVelocityX, kVelocityY, kOffsetX, kOffsetY, kBallOffsetX, kBallOffsetY,
  kDistanceToSelf, kDistanceToBall, kTeammate, kIsSelf, kGoalkeeper, kHasBall,
  kOffside, kTiredness, kPresent
};
// BALL_FEATURE_NAMES.
enum BallFeature {
  kHeight, kBallVelocityX, kBallVelocityY, kBallVelocityZ, kSelfOffsetX,
  kSelfOffsetY, kBallDistance, kOwnerNone
};

float Norm(float x, float y) { return std::sqrt(x * x + y * y); }

// One team as `side` (0 left, 1 right) sees the pitch: each side attacks +x.
struct TeamView {
  TeamView(const double* state, int team, float sign)
      : count(static_cast<int>(state[match_state::kLeftCount + team])),
        block(state + match_state::kHeaderSize +
              team * match_state::kTeamSize) {
    for (int player = 0; player < count; ++player) {
      x[player] = sign * static_cast<float>(
          block[match_state::kPosition + 2 * player]);
      y[player] = sign * static_cast<float>(
          block[match_state::kPosition + 2 * player + 1]);
    }
  }
  const int count;
  const double* const block;
  float x[kPlayers];
  float y[kPlayers];
};

void WriteSide(const double* state, int side, const float* sticky,
               double length, double width, float* rows) {
  const float sign = side ? -1.0f : 1.0f;
  const TeamView teams[2] = {TeamView(state, side, sign),
                             TeamView(state, 1 - side, sign)};
  const float ball_x = sign * static_cast<float>(state[match_state::kBall]);
  const float ball_y = sign * static_cast<float>(state[match_state::kBall + 1]);
  int owner_team = static_cast<int>(state[match_state::kBallOwnedTeam]);
  if (owner_team >= 0 && side) owner_team = 1 - owner_team;
  const int owner = static_cast<int>(state[match_state::kBallOwnedPlayer]);

  // Offside position: in the opponents' half, beyond the ball and beyond the
  // second-deepest opponent.
  float offside_line[2] = {INFINITY, -INFINITY};
  for (int team = 0; team < 2; ++team) {
    const TeamView& other = teams[1 - team];
    if (other.count < 2) continue;
    // The own team attacks +x, the other one -x.
    const float forward = team ? -1.0f : 1.0f;
    float deepest = -INFINITY, second = -INFINITY;
    for (int player = 0; player < other.count; ++player) {
      const float depth = forward * other.x[player];
      if (depth > deepest) {
        second = deepest;
        deepest = depth;
      } else if (depth > second) {
        second = depth;
      }
    }
    offside_line[team] =
        forward * std::max(std::max(second, forward * ball_x), 0.0f);
  }

  // What every agent of the side sees alike; the offsets from the agent and
  // is_self are filled in per agent.
  float shared[2][kPlayers][kPlayerFeatures] = {};
  for (int team = 0; team < 2; ++team) {
    const TeamView& view = teams[team];
    for (int player = 0; player < view.count; ++player) {
      float* features = shared[team][player];
      const double* direction =
          view.block + match_state::kDirection + 2 * player;
      features[kVelocityX] =
          sign * static_cast<float>(direction[0]) / kPlayerVelocityScale;
      features[kVelocityY] =
          sign * static_cast<float>(direction[1]) / kPlayerVelocityScale;
      features[kBallOffsetX] = (view.x[player] - ball_x) / kPitchLength;
      features[kBallOffsetY] = (view.y[player] - ball_y) / kPitchWidth;
      features[kDistanceToBall] =
          Norm(features[kBallOffsetX], features[kBallOffsetY]);
      features[kTeammate] = team == 0;
      features[kGoalkeeper] = view.block[match_state::kRole + player] == 0;
      features[kHasBall] = owner_team == team && owner == player;
      features[kOffside] = team ? view.x[player] < offside_line[1]
                                : view.x[player] > offside_line[0];
      features[kTiredness] =
          static_cast<float>(view.block[match_state::kTired + player]);
      features[kPresent] = 1.0f;
    }
  }

  const double* controlled = teams[0].block + match_state::kControlled;
  for (int agent = 0; agent < kPlayers; ++agent) {
    const int self = static_cast<int>(controlled[agent]);
    if (self < 0) continue;
    const float self_x = teams[0].x[self];
    const float self_y = teams[0].y[self];
    float* row = rows + agent * kSize;

    std::memcpy(row, sticky + agent * kSticky, kSticky * sizeof(float));
    float* context = row + kSticky;
    context[static_cast<int>(state[match_state::kGameMode])] = 1.0f;
    context += kGameModes;
    context[0] = static_cast<float>(
        state[match_state::kStepsLeft] / kStepsLeftScale);
    context[1] = (static_cast<float>(length) - self_x) / kPitchLength;
    context[2] = (0.0f - self_y) / kPitchWidth;
    context[3] = (static_cast<float>(-length) - self_x) / kPitchLength;
    context[4] = (0.0f - self_y) / kPitchWidth;
    const float half_width = static_cast<float>(
        static_cast<double>(kPitchWidth) / 2 * width);
    context[5] = (half_width - self_y) / kPitchWidth;
    context[6] = (-half_width - self_y) / kPitchWidth;

    float* ball = row + kContext;
    const double* velocity = state + match_state::kBallDirection;
    ball[kHeight] = static_cast<float>(state[match_state::kBall + 2]);
    ball[kBallVelocityX] =
        sign * static_cast<float>(velocity[0]) / kBallVelocityScale;
    ball[kBallVelocityY] =
        sign * static_cast<float>(velocity[1]) / kBallVelocityScale;
    ball[kBallVelocityZ] =
        static_cast<float>(velocity[2]) / kBallVelocityScale;
    ball[kSelfOffsetX] = (ball_x - self_x) / kPitchLength;
    ball[kSelfOffsetY] = (ball_y - self_y) / kPitchWidth;
    ball[kBallDistance] = Norm(ball[kSelfOffsetX], ball[kSelfOffsetY]);
    ball[kOwnerNone + owner_team + 1] = 1.0f;

    float* players = ball + kBallFeatures;
    for (int team = 0; team < 2; ++team) {
      const TeamView& view = teams[team];
      // The agent first, then the team nearest first (equally near players
      // in slot order).
      float offset_x[kPlayers], offset_y[kPlayers], distance[kPlayers];
      int order[kPlayers];
      for (int player = 0; player < view.count; ++player) {
        offset_x[player] = (view.x[player] - self_x) / kPitchLength;
        offset_y[player] = (view.y[player] - self_y) / kPitchWidth;
        distance[player] = Norm(offset_x[player], offset_y[player]);
        const float key =
            team == 0 && player == self ? -1.0f : distance[player];
        int place = player;
        while (place > 0) {
          const int before = order[place - 1];
          if (team == 0 && before == self) break;
          if (!(distance[before] > key)) break;
          order[place] = before;
          --place;
        }
        order[place] = player;
      }
      for (int place = 0; place < view.count; ++place) {
        const int player = order[place];
        float* features = players + place * kPlayerFeatures;
        std::memcpy(features, shared[team][player],
                    kPlayerFeatures * sizeof(float));
        features[kOffsetX] = offset_x[player];
        features[kOffsetY] = offset_y[player];
        features[kDistanceToSelf] = distance[player];
        features[kIsSelf] = team == 0 && player == self;
      }
      players += kPlayers * kPlayerFeatures;
    }
  }
}

}  // namespace

void Write(const double* state, const float* sticky, double length,
           double width, float* rows) {
  std::memset(rows, 0, sizeof(float) * kAgents * kSize);
  for (int side = 0; side < 2; ++side) {
    WriteSide(state, side, sticky + side * kPlayers * kSticky, length, width,
              rows + side * kPlayers * kSize);
  }
}

}  // namespace entity_rows
