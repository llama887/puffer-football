// The match state as a flat array of numbers, and the entity observation rows
// (gfootball/env/entity_observation.py) computed from it.

#ifndef _ENTITY_ROWS
#define _ENTITY_ROWS

#include <cstddef>

namespace match_state {

// GameEnv::observe writes SIZE doubles: a header, then one block per team,
// left first, in the units of the Python observations.  Players a team does
// not have are zero, and its agents without a player control -1.
// gfootball/env/football_env_core.py reads the same layout.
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
  kPosition = 0,                         // x, y per player
  kDirection = 2 * kPlayers,             // x, y per player
  kTired = 4 * kPlayers,
  kActive = 5 * kPlayers,
  kCard = 6 * kPlayers,
  kRole = 7 * kPlayers,
  kControlled = 8 * kPlayers,            // per agent, not per player
  kTeamSize = 9 * kPlayers,
};
constexpr int kSize = kHeaderSize + 2 * kTeamSize;

}  // namespace match_state

namespace entity_rows {

constexpr int kAgents = 2 * match_state::kPlayers;
constexpr int kSticky = 10;
constexpr int kGameModes = 7;
constexpr int kContext = kSticky + kGameModes + 7;
constexpr int kBallFeatures = 10;
constexpr int kPlayerFeatures = 15;
constexpr int kSize =
    kContext + kBallFeatures + 2 * match_state::kPlayers * kPlayerFeatures;

// Writes the kAgents x kSize rows of `state` (match_state::kSize doubles)
// with the kAgents x kSticky buttons the agents hold, on a pitch of the given
// length and width (fractions of full size).  The same numbers, to the last
// bit, as entity_observation.build, which documents them.
void Write(const double* state, const float* sticky, double length,
           double width, float* rows);

}  // namespace entity_rows

#endif
