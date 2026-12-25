#ifndef _ENTITY_ROWS
#define _ENTITY_ROWS

#include <cstddef>

namespace match_state {
constexpr int kPlayers = 11;
enum HeaderField {
  kIsInPlay,
  kStep,
  kStepsLeft,
  kGameMode,
  kLeftGoals,
  kRightGoals,
  kBallOwnedTeam,
  kBallOwnedPlayer,
  kLeftCount,
  kRightCount,
  kLeftDesignated,
  kRightDesignated,
  kBall,
  kBallDirection = kBall + 3,
  kBallRotation = kBallDirection + 3,
  kHeaderSize = kBallRotation + 3,
};
enum TeamField {
  kPosition = 0,
  kDirection = 2 * kPlayers,
  kTired = 4 * kPlayers,
  kActive = 5 * kPlayers,
  kCard = 6 * kPlayers,
  kRole = 7 * kPlayers,
  kControlled = 8 * kPlayers,
  kTeamSize = 9 * kPlayers,
};
constexpr int kSize = kHeaderSize + 2 * kTeamSize;
}

namespace entity_rows {
constexpr int kAgents = 2 * match_state::kPlayers;
constexpr int kSticky = 10;
constexpr int kGameModes = 7;
constexpr int kContext = kSticky + kGameModes + 7;
constexpr int kBallFeatures = 10;
constexpr int kPlayerFeatures = 15;
constexpr int kSize =
    kContext + kBallFeatures + 2 * match_state::kPlayers * kPlayerFeatures;

void Write(const double* state, const float* sticky, double length,
           double width, float* rows);
}

#endif
