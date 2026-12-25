// Copyright 2019 Google LLC & Bastiaan Konings
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// written by bastiaan konings schuiling 2008 - 2015
// this work is public domain. the code is undocumented, scruffy, untested, and should generally not be used for anything important.
// i do not offer support, so don't ask. to be used for inspiration :)

#include "player.hpp"

#ifdef __AVX512F__
#include <immintrin.h>
#endif

#include <cmath>

#include "../match.hpp"
#include "../shortcuts.hpp"
#include "../team.hpp"

#include "controller/elizacontroller.hpp"
#include "controller/strategies/strategy.hpp"

#include "../../main.hpp"
#include "../../utils.hpp"

#include "../../base/geometry/triangle.hpp"

Player::Player(Team *team, PlayerData *playerData)
    : PlayerBase(team->GetMatch(), playerData), team(team) {
  DO_VALIDATION;
  SetDesiredTimeToBall_ms(0);

  triggerControlledBallCollision = false;

  tacticalSituation.forwardSpaceRating = 0;
  tacticalSituation.toGoalSpaceRating = 0;
  tacticalSituation.spaceRating = 0;

  cards = 0;

  cardEffectiveTime_ms = 0;
  if (GetContext().headless) return;
  nameCaption = new Gui2Caption(GetMenuTask()->GetWindowManager(),
                                "game_player_name_" + int_to_str(stable_id), 0,
                                0, 1, 2.0, playerData->GetLastName());
  nameCaption->SetTransparency(0.3f);
  GetMenuTask()->GetWindowManager()->GetRoot()->AddView(nameCaption);
}

Player::~Player() {
  DO_VALIDATION;
  if (nameCaption) {
    nameCaption->Exit();
    delete nameCaption;
  }
}

Humanoid *Player::CastHumanoid() {
  DO_VALIDATION;
  return static_cast<Humanoid *>(humanoid.get());
}

ElizaController *Player::CastController() {
  DO_VALIDATION;
  return static_cast<ElizaController *>(controller.get());
}

int Player::GetTeamID() const {
  return team->GetID();
}

Vector3 Player::GetPitchPosition() {
  DO_VALIDATION;
  Vector3 pos = GetPosition();
  if (!team->onOriginalSide()) {
    pos.Mirror();
  }
  return pos;
}

Team *Player::GetTeam() {
  DO_VALIDATION;
  return team;
}

void Player::Activate(boost::intrusive_ptr<Node> humanoidSourceNode,
                      boost::intrusive_ptr<Node> fullbodySourceNode,
                      std::map<Vector3, Vector3> &colorCoords,
                      boost::intrusive_ptr<Resource<Surface> > kit,
                      boost::shared_ptr<AnimCollection> animCollection,
                      bool lazyPlayer) {
  DO_VALIDATION;

  assert(!isActive);

  isActive = true;

  humanoid.reset(new Humanoid(
      this, humanoidSourceNode, fullbodySourceNode, colorCoords, animCollection,
      GetTeam()->GetSceneNode(), kit));

  controller.reset(new ElizaController(match, lazyPlayer));
  CastController()->SetPlayer(this);
  buf_nameCaptionShowCondition = false;
  if (nameCaption) nameCaption->Show();
  CastHumanoid()->ResetPosition(
      GetFormationEntry().position * GetPitch().R(25.0f) *
          Vector3(-team->GetDynamicSide(), -team->GetDynamicSide(), 0),
      Vector3(0));
  SetDynamicFormationEntry(GetFormationEntry());
}

void Player::Deactivate() {
  DO_VALIDATION;
  ResetSituation(GetPosition());
  if (nameCaption) nameCaption->Hide();
  if (ExternalController()) {
    DO_VALIDATION;
    team->DeselectPlayer(this); // don't want any humangamer to have control of this player anymore
  }

  PlayerBase::Deactivate();
  GetTeam()->UpdateDesignatedTeamPossessionPlayer();
}

FormationEntry Player::GetFormationEntry() {
  DO_VALIDATION;
  return team->GetFormationEntry(this);
}

bool Player::HasPossession() const {
  return hasPossession;
}

bool Player::HasBestPossession() const {
  return hasBestPossession;
}

bool Player::HasUniquePossession() const {
  return hasUniquePossession;
}

bool Player::AllowLastDitch(bool includingPossessionAmount) const {
  if (includingPossessionAmount && team->GetTeamPossessionAmount() < 1.0f) return true; // why team possession amount and not player's? answer: because we don't have that info here (todo: fix that)
  return (GetTimeNeededToGetToBall_optimistic_ms() * 1.7f + 800 < GetTimeNeededToGetToBall_ms());
}

float Player::GetAverageVelocity(float timePeriod_sec) {
  DO_VALIDATION;
  assert((int)timePeriod_sec > 0);
  unsigned int logSize = positionHistoryPerSecond.size();
  if (logSize == 0) return 0;
  Vector3 prevPos;
  float totalDistance = 0;
  unsigned int count = 0;
  while (count <= (unsigned int)timePeriod_sec) {
    DO_VALIDATION;
    Vector3 pos = positionHistoryPerSecond.at(logSize - 1 - count);
    if (count > 0) totalDistance += (pos - prevPos).GetLength();
    count++;
    if (logSize - count == 0) break;
    prevPos = pos;
  }
  return totalDistance / timePeriod_sec; // don't divide by count, since lack of entries should not influence average
}

// Answers "is the ball at `target` within reach by `time_ms`?" the way
// AI_GetTimeNeededForDistance_ms(position, movement, target, maxVelocity,
// precise, time_ms) does, for the many balls one player is asked about.  That
// function walks 70 steps of 10 ms, in which momentum fades and the player's
// own steps take over; how far each gets him by step k is the same for every
// player up to a factor, so all steps can be looked at together.  Answers too
// close to call within rounding are left to the original.
class BallReach {
 public:
  BallReach(const Vector3 &position, const Vector3 &movement, float maxVelocity,
            bool precise)
      : position(position), movement(movement), maxVelocity(maxVelocity),
        stepVelocity(maxVelocity * 0.94f), speed(movement.GetLength()),
        precise(precise), moving(speed > idleDribbleSwitch),
        flat(position.coords[2] == 0.0f && movement.coords[2] == 0.0f) {
    if (moving) {
      const Vector3 lead = movement.GetNormalized() * footOffset + movement * 0.01f;
      start[0] = position.coords[0] + lead.coords[0];
      start[1] = position.coords[1] + lead.coords[1];
    }
  }

  // Beyond this the original uses a rougher estimate.
  static float DetailedDistance(bool precise) { return precise ? 48.0f : 16.0f; }
  float DetailedDistance() const { return DetailedDistance(precise); }

  // Upper bound for how far from his position he can reach within time_ms.
  float Maximum(unsigned int time_ms) const {
    const Table &table = GetTable();
    const int step = std::min(time_ms / 10, steps - 1u);
    const float sprint = std::max(0, (int)time_ms - steps * 10) * 0.001f;
    // reach of a leg, offset in front of the foot, momentum, own steps; and
    // some slack for rounding
    return 0.9f + footOffset + speed * (0.01f + table.drift[step]) +
           maxVelocity * (table.stride[step] + sprint) + 0.05f;
  }

  // Sets whether he gets there by time_ms, usually and optimistically.
  void Query(const Vector3 &target, float distance, unsigned int time_ms,
             bool &usual, bool &optimistic) const {
    float x, y;
    if (time_ms < 10 || !flat || distance > DetailedDistance() - 0.01f ||
        !Offset(target, distance, x, y) ||
        !(Obvious(x, y, time_ms, usual, optimistic) ||
          Estimate(x, y, time_ms, usual, optimistic))) {
      Simulate(target, time_ms, usual, optimistic);
    } else if (checkShortcuts) {
      bool simulatedUsual, simulatedOptimistic;
      Simulate(target, time_ms, simulatedUsual, simulatedOptimistic);
      assert(usual == simulatedUsual && optimistic == simulatedOptimistic);
    }
  }

  void Simulate(const Vector3 &target, unsigned int time_ms, bool &usual,
                bool &optimistic) const {
    const TimeNeeded result = AI_GetTimeNeededForDistance_ms(
        position, movement, target, maxVelocity, precise, time_ms);
    usual = result.usual_ms <= time_ms;
    optimistic = result.optimistic_ms <= time_ms;
  }

 private:
  static constexpr int steps = 70;  // see changeTime_ms in the original
  // floats per vector register; wider vectors would be split up badly
#if defined(__AVX512F__)
  static constexpr int lanes = 16;
#elif defined(__AVX2__)
  static constexpr int lanes = 8;
#else
  static constexpr int lanes = 4;
#endif
  static constexpr int blocks = (steps + lanes - 1) / lanes;
  static constexpr float footOffset = 0.1f;
  static constexpr float usualLeg = 0.28f, optimisticLeg = 0.9f;
  typedef float Floats __attribute__((vector_size(lanes * sizeof(float))));
  typedef int Ints __attribute__((vector_size(lanes * sizeof(int))));

  struct Table {
    // meters gained by the end of a step per m/s of momentum and of own steps
    alignas(64) float drift[blocks * lanes], stride[blocks * lanes];
    alignas(64) int index[blocks * lanes];
    Table() {
      double driftSum = 0, strideSum = 0;
      for (int i = 0; i < blocks * lanes; i++) {
        if (i < steps) {
          driftSum += (1.0 - i / (double)steps) * 0.01;
          strideSum += i / (double)steps * 0.01;
        }
        drift[i] = driftSum;
        stride[i] = strideSum;
        index[i] = i < steps ? i : 1 << 30;
      }
    }
  };
  static const Table &GetTable() {
    static const Table table;
    return table;
  }

  static bool Any(const Ints &mask) {
    typedef long long Longs __attribute__((vector_size(sizeof(Ints))));
    const Longs wide = (Longs)mask;
    long long any = 0;
    for (int i = 0; i < lanes / 2; i++) any |= wide[i];
    return any != 0;
  }

  // Position errors stay below 2e-4 m: 70 additions at up to 60 m.
  static constexpr float slack = 2e-4f;

  // From where the foot starts to the target; false if it is there already.
  bool Offset(const Vector3 &target, float distance, float &x, float &y) const {
    if (moving) {
      x = target.coords[0] - start[0];
      y = target.coords[1] - start[1];
    } else {
      if (distance < 0.001f) return false;
      const float left = 1.0f - footOffset / distance;
      x = (target.coords[0] - position.coords[0]) * left;
      y = (target.coords[1] - position.coords[1]) * left;
    }
    return true;
  }

  // What a look at the last step tells: there he is `reach` away from where
  // momentum took him, and before that he was nowhere closer to the target
  // than the nearest point on the way there.  False if that is not enough.
  bool Obvious(float x, float y, unsigned int time_ms, bool &usual,
               bool &optimistic) const {
    const Table &table = GetTable();
    const int last = std::min(time_ms / 10, steps - 1u);
    float reach = stepVelocity * table.stride[last];
    if (time_ms >= steps * 10) {
      reach += stepVelocity * (time_ms - steps * 10 + 1) * 0.001f;
    }
    const float wayX = movement.coords[0] * table.drift[last];
    const float wayY = movement.coords[1] * table.drift[last];
    const float endX = x - wayX, endY = y - wayY;
    const float end = endX * endX + endY * endY;
    const auto within = [](float squared, float radius) {
      return squared < radius * radius;
    };
    if (within(end, reach + usualLeg - 2 * slack)) {
      usual = optimistic = true;
      return true;
    }
    const float way = wayX * wayX + wayY * wayY;
    const float along = x * wayX + y * wayY;
    const float across = x * wayY - y * wayX;
    // Squared distance to the nearest point, times `scale`.
    const bool between = along > 0.0f && along < way;
    const float nearest = between ? across * across
                                  : along <= 0.0f ? x * x + y * y : end;
    const float scale = between ? way : 1.0f;
    const auto beyond = [&](float radius) {
      return nearest > radius * radius * scale * 1.0001f;
    };
    if (!beyond(reach + usualLeg + 2 * slack)) return false;
    usual = false;
    optimistic = within(end, reach + optimisticLeg - 2 * slack);
    return optimistic || beyond(reach + optimisticLeg + 2 * slack);
  }

  // False if rounding could decide the answer.
  bool Estimate(float x, float y, unsigned int time_ms, bool &usual,
                bool &optimistic) const {
    const Table &table = GetTable();
    const int last = std::min(time_ms / 10, steps - 1u);
    Ints usualSure = {}, usualMaybe = {}, optimisticSure = {}, optimisticMaybe = {};
    for (int block = 0; block <= last / lanes; block++) {
      const Floats &drift = *(const Floats *)(table.drift + block * lanes);
      const Floats &stride = *(const Floats *)(table.stride + block * lanes);
      const Ints inTime = *(const Ints *)(table.index + block * lanes) <= last;
      const Floats dx = x - movement.coords[0] * drift;
      const Floats dy = y - movement.coords[1] * drift;
      const Floats squared = dx * dx + dy * dy;
      const Floats stepped = stepVelocity * stride;
      const Floats usualLow = stepped + (usualLeg - slack);
      const Floats usualHigh = stepped + (usualLeg + slack);
      const Floats optimisticLow = stepped + (optimisticLeg - slack);
      const Floats optimisticHigh = stepped + (optimisticLeg + slack);
      usualSure |= (squared < usualLow * usualLow) & inTime;
      usualMaybe |= (squared < usualHigh * usualHigh) & inTime;
      optimisticSure |= (squared < optimisticLow * optimisticLow) & inTime;
      optimisticMaybe |= (squared < optimisticHigh * optimisticHigh) & inTime;
    }
    usual = Any(usualSure);
    optimistic = Any(optimisticSure);
    bool usualUnsure = !usual && Any(usualMaybe);
    bool optimisticUnsure = !optimistic && Any(optimisticMaybe);
    if (time_ms >= steps * 10) {
      // from here on he runs straight at the ball
      const float dx = x - movement.coords[0] * table.drift[steps - 1];
      const float dy = y - movement.coords[1] * table.drift[steps - 1];
      const float remaining = std::sqrt(dx * dx + dy * dy) -
                              stepVelocity * table.stride[steps - 1];
      // arrival times are cut off to whole milliseconds
      const float reach = stepVelocity * (time_ms - steps * 10 + 1) * 0.001f;
      if (!usual) {
        usual = remaining - usualLeg < reach - slack;
        usualUnsure = !usual && remaining - usualLeg < reach + slack;
      }
      if (!optimistic) {
        optimistic = remaining - optimisticLeg < reach - slack;
        optimisticUnsure =
            !optimistic && remaining - optimisticLeg < reach + slack;
      }
    }
    return !usualUnsure && !optimisticUnsure;
  }

  const Vector3 position, movement;
  const float maxVelocity, stepVelocity, speed;
  const bool precise, moving, flat;
  float start[2] = {0.0f, 0.0f};
};

void BallSearch::Add(const Vector3 &position, const Vector3 &movement,
                     float maxVelocity, bool precise, unsigned int start_ms) {
  assert(count < capacity && start_ms % 10 == 0);
  this->position[count] = position;
  this->movement[count] = movement;
  this->maxVelocity[count] = maxVelocity;
  this->precise[count] = precise;
  this->start_ms[count] = start_ms;
  usual_ms[count] = optimistic_ms[count] = never;
  count++;
}

void BallSearch::Run(const Ball &ball) {
#ifdef __AVX512F__
  if (checkShortcuts) {
    BallSearch alone = *this;
    for (int i = 0; i < count; i++) alone.Search(ball, i);
    SearchTogether(ball);
    for (int i = 0; i < count; i++) {
      assert(usual_ms[i] == alone.usual_ms[i]);
      assert(optimistic_ms[i] == alone.optimistic_ms[i]);
    }
    return;
  }
  SearchTogether(ball);
#else
  for (int i = 0; i < count; i++) Search(ball, i);
#endif
}

void BallSearch::Search(const Ball &ball, int number) {
  const Vector3 position = this->position[number];
  const BallReach reach(position, movement[number], maxVelocity[number], precise[number]);
  bool refine = false;
  unsigned int timeStep_ms = 10;
  unsigned int previous_ms = 0;
  for (unsigned int ms = start_ms[number]; ms < ballPredictionSize_ms;
       ms += timeStep_ms) {
    DO_VALIDATION;
    const Vector3 ballPos = ball.Predict(ms);
    const Vector3 toBall = position - ballPos.Get2D();
    const float ballDist = std::sqrt(toBall.coords[0] * toBall.coords[0] +
                                     toBall.coords[1] * toBall.coords[1] +
                                     toBall.coords[2] * toBall.coords[2]);
    // Most balls are obviously out of reach; no need to work out by how much.
    if (ballPos.coords[2] < 1.5f &&
        (ballDist > reach.DetailedDistance() - 0.01f ||
         ballDist <= reach.Maximum(ms))) {
      DO_VALIDATION;
      bool usual, optimistic;
      reach.Query(ballPos.Get2D(), ballDist, ms, usual, optimistic);
      if (optimistic) optimistic_ms[number] = std::min(optimistic_ms[number], ms);
      if (usual) {
        DO_VALIDATION;
        // refinement round!
        if (!refine) {
          DO_VALIDATION;
          ms = previous_ms;
          refine = true;
          // found!
        } else {
          usual_ms[number] = ms;
          break;
        }
      }
    } else if (checkShortcuts && ballPos.coords[2] < 1.5f) {
      bool usual, optimistic;
      reach.Simulate(ballPos.Get2D(), ms, usual, optimistic);
      assert(!usual && !optimistic);
    }

    // refine timestep (optimisation)
    if (!refine) {
      DO_VALIDATION;
      float balldist = ballDist + 0.2f; // add a little buffer
      float maxBallVelo = 50;
      // how long does it take for the ball at max velo to travel balldist?
      unsigned int timeToGo_ms =
          int(std::round((balldist / maxBallVelo) * 1000.0f));
      timeStep_ms = clamp(timeToGo_ms, 10, 500);
      // round to 10s
      timeStep_ms = (timeStep_ms / 10) * 10;
    } else
      timeStep_ms = 10;

    previous_ms = ms;
  }
}

#ifdef __AVX512F__
// Search for every player at once, with BallReach's quick answers; where those
// are not good enough, BallReach is asked.
void BallSearch::SearchTogether(const Ball &ball) {
  if (count == 0) return;
  typedef __m512 Floats;
  typedef __m512i Ints;
  typedef __mmask16 Mask;
  const auto all = [](float value) { return _mm512_set1_ps(value); };
  const auto whole = [](int value) { return _mm512_set1_epi32(value); };
  const auto square = [](Floats value) { return _mm512_mul_ps(value, value); };
  const auto dot = [](Floats a, Floats b, Floats c, Floats d) {
    return _mm512_add_ps(_mm512_mul_ps(a, b), _mm512_mul_ps(c, d));
  };
  const auto less = [](Mask among, Floats a, Floats b) -> Mask {
    return _mm512_mask_cmp_ps_mask(among, a, b, _CMP_LT_OQ);
  };

  alignas(64) float columns[7][capacity] = {};
  alignas(64) int start[capacity] = {};
  Mask flat = 0;  // on the ground
  for (int i = 0; i < count; i++) {
    const Vector3 lead = movement[i].GetNormalized(Vector3(0)) * 0.1f + movement[i] * 0.01f;
    const float values[] = {position[i].coords[0], position[i].coords[1],
                            movement[i].coords[0], movement[i].coords[1],
                            lead.coords[0], lead.coords[1], maxVelocity[i]};
    for (int k = 0; k < 7; k++) columns[k][i] = values[k];
    start[i] = start_ms[i] / 10;
    if (position[i].coords[2] == 0.0f && movement[i].coords[2] == 0.0f) {
      flat |= 1u << i;
    } else {
      Search(ball, i);
    }
  }
  static_assert(sizeof(Vector3) == 3 * sizeof(float), "positions are packed");
  bool mirrored;
  const Vector3 *path = ball.GetPredictions(mirrored);
  // Looking for the mirrored ball, everybody has to be mirrored.
  const Floats sign = all(mirrored ? -1.0f : 1.0f);
  const auto column = [&](int k) { return _mm512_mul_ps(_mm512_load_ps(columns[k]), sign); };
  const Floats positionX = column(0), positionY = column(1);
  const Floats movementX = column(2), movementY = column(3);
  const Floats leadX = column(4), leadY = column(5);
  const Floats velocity = _mm512_load_ps(columns[6]);
  const Floats stepVelocity = _mm512_mul_ps(velocity, all(0.94f));
  const Floats speed = _mm512_sqrt_ps(dot(movementX, movementX, movementY, movementY));
  const Mask moving = _mm512_cmp_ps_mask(speed, all(idleDribbleSwitch), _CMP_GT_OQ);
  Mask detailed = 0;
  for (int i = 0; i < count; i++) detailed |= precise[i] << i;
  const Floats detailedDistance = _mm512_mask_blend_ps(
      detailed, all(BallReach::DetailedDistance(false) - 0.01f),
      all(BallReach::DetailedDistance(true) - 0.01f));

  const Floats none = _mm512_setzero_ps();
  Ints time = _mm512_load_si512(start), previous = _mm512_setzero_si512();  // in 10 ms
  Ints usualTime = whole(-1), optimisticTime = whole(-1);
  Mask searching = flat, refining = 0;
  while (true) {
    searching = _mm512_mask_cmplt_epi32_mask(searching, time, whole(ballPredictionSize_ms / 10));
    if (!searching) break;
    const Ints index = _mm512_add_epi32(time, _mm512_add_epi32(time, time));
    const auto gather = [&](int k) {
      return _mm512_mask_i32gather_ps(none, searching, index, path->coords + k, 4);
    };
    const Floats ballX = gather(0), ballY = gather(1), ballZ = gather(2);
    const Floats toX = _mm512_sub_ps(ballX, positionX), toY = _mm512_sub_ps(ballY, positionY);
    const Floats distance = _mm512_sqrt_ps(dot(toX, toX, toY, toY));

    // What BallReach has in a table, and what comes after the last step in it.
    const Floats step = _mm512_cvtepi32_ps(_mm512_min_epi32(time, whole(69)));
    const Floats stride = _mm512_mul_ps(_mm512_mul_ps(step, _mm512_add_ps(step, all(1.0f))),
                                        all(0.01f / 140.0f));
    const Floats drift = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(step, all(1.0f)), all(0.01f)), stride);
    const Floats seconds = _mm512_mul_ps(_mm512_cvtepi32_ps(time), all(0.01f));
    const Floats sprint = _mm512_maskz_add_ps(
        _mm512_cmpge_epi32_mask(time, whole(70)), _mm512_sub_ps(seconds, all(0.7f)), all(0.001f));

    const Floats maximum = _mm512_add_ps(
        _mm512_add_ps(all(1.05f), _mm512_mul_ps(speed, _mm512_add_ps(drift, all(0.01f)))),
        _mm512_mul_ps(velocity, _mm512_add_ps(stride, sprint)));
    const Mask low = less(searching, ballZ, all(1.5f));
    const Mask close = _mm512_mask_cmp_ps_mask(low, distance, maximum, _CMP_LE_OQ);
    const Mask far = _mm512_mask_cmp_ps_mask(low, distance, detailedDistance, _CMP_GT_OQ);
    // From far away he is taken to need that long at 3/4 of his speed,
    // optimistically 200 ms less.
    const Floats roughX = _mm512_sub_ps(toX, _mm512_mul_ps(movementX, all(0.2f)));
    const Floats roughY = _mm512_sub_ps(toY, _mm512_mul_ps(movementY, all(0.2f)));
    const Floats roughReach = _mm512_mul_ps(_mm512_add_ps(seconds, all(0.202f)),
                                            _mm512_mul_ps(velocity, all(0.7501f)));
    const Mask farReached = less(far, dot(roughX, roughX, roughY, roughY), square(roughReach));

    // As in BallReach::Offset and Obvious.
    const Floats left = _mm512_sub_ps(all(1.0f), _mm512_div_ps(all(0.1f), distance));
    const Floats x = _mm512_mask_sub_ps(_mm512_mul_ps(toX, left), moving, toX, leadX);
    const Floats y = _mm512_mask_sub_ps(_mm512_mul_ps(toY, left), moving, toY, leadY);
    // Right at the border either may apply; BallReach knows.
    const Mask border = less(far & close, distance, _mm512_add_ps(detailedDistance, all(0.02f)));
    const Mask asked = (close & ~far) | farReached | border;
    const Mask plain = _mm512_mask_cmp_epi32_mask(
        asked & ~far & (moving | _mm512_cmp_ps_mask(distance, all(0.001f), _CMP_GE_OQ)),
        time, whole(0), _MM_CMPINT_GT);
    Mask usual = 0, optimistic = 0;
    // Answers for some players by looking at a few of the steps, the last among
    // them: at each he is `reach` away from where momentum took him, and since
    // the one before he was nowhere closer to the ball than the nearest point
    // on the way.  Returns those for whom that is not enough.
    const auto look = [&](Mask players, int parts) -> Mask {
      Mask usualMissed = players, optimisticMissed = players;
      Floats fromX = x, fromY = y, fromDrift = none;  // to the ball from there
      for (int part = 1; part <= parts; part++) {
        Floats partStride = stride, partDrift = drift, reach = _mm512_add_ps(stride, sprint);
        if (part < parts) {
          const Floats partStep = _mm512_floor_ps(_mm512_mul_ps(step, all(part / (float)parts)));
          partStride = _mm512_mul_ps(_mm512_mul_ps(partStep, _mm512_add_ps(partStep, all(1.0f))),
                                     all(0.01f / 140.0f));
          partDrift = _mm512_sub_ps(_mm512_mul_ps(_mm512_add_ps(partStep, all(1.0f)), all(0.01f)), partStride);
          reach = partStride;
        }
        reach = _mm512_mul_ps(stepVelocity, reach);
        const Floats taken = _mm512_sub_ps(partDrift, fromDrift);
        const Floats wayX = _mm512_mul_ps(movementX, taken), wayY = _mm512_mul_ps(movementY, taken);
        const Floats endX = _mm512_sub_ps(fromX, wayX), endY = _mm512_sub_ps(fromY, wayY);
        const Floats end = dot(endX, endX, endY, endY);
        const Floats way = dot(wayX, wayX, wayY, wayY);
        const Floats along = dot(fromX, wayX, fromY, wayY);
        const Floats across = _mm512_sub_ps(_mm512_mul_ps(fromX, wayY), _mm512_mul_ps(fromY, wayX));
        const Mask ahead = _mm512_cmp_ps_mask(along, none, _CMP_GT_OQ);
        const Mask between = less(ahead, along, way);
        // Squared distance to the nearest point, times `scale`.
        const Floats nearest = _mm512_mask_blend_ps(
            between, _mm512_mask_blend_ps(ahead, dot(fromX, fromX, fromY, fromY), end), square(across));
        const Floats scale = _mm512_mask_blend_ps(between, all(1.0001f), _mm512_mul_ps(way, all(1.0001f)));
        const auto within = [&](float leg) {
          return less(players, end, square(_mm512_add_ps(reach, all(leg - 4e-4f))));
        };
        const auto beyond = [&](float leg) {
          return less(players, _mm512_mul_ps(square(_mm512_add_ps(reach, all(leg + 4e-4f))), scale), nearest);
        };
        usual |= within(0.28f);
        optimistic |= within(0.9f);
        usualMissed &= beyond(0.28f);
        optimisticMissed &= beyond(0.9f);
        fromX = endX;
        fromY = endY;
        fromDrift = partDrift;
      }
      return players & ~(usual | (usualMissed & (optimistic | optimisticMissed)));
    };
    Mask unsure = look(plain, 1);
    if (unsure) unsure = look(unsure, 4);
    unsure |= asked & ~plain;
    if (unsure) {
      alignas(64) int at[capacity];
      _mm512_store_si512(at, time);
      for (; unsure; unsure &= unsure - 1) {
        const int i = __builtin_ctz(unsure);
        const BallReach detail(position[i], movement[i], maxVelocity[i], precise[i]);
        const Vector3 target = ball.Predict(at[i] * 10).Get2D();
        bool itsUsual, itsOptimistic;
        detail.Query(target, (position[i] - target).GetLength(), at[i] * 10, itsUsual, itsOptimistic);
        usual |= itsUsual << i;
        optimistic |= itsOptimistic << i;
      }
    }

    optimisticTime = _mm512_mask_min_epu32(optimisticTime, optimistic, optimisticTime, time);
    const Mask found = usual & refining;
    usualTime = _mm512_mask_mov_epi32(usualTime, found, time);
    searching &= ~found;
    // Refining starts from the time before this one.
    const Mask back = usual & ~refining;
    refining |= usual;
    time = _mm512_mask_mov_epi32(time, back, previous);

    const Floats toGo = _mm512_mul_ps(
        _mm512_div_ps(_mm512_add_ps(distance, all(0.2f)), all(50.0f)), all(1000.0f));
    Ints pause = _mm512_cvttps_epi32(toGo);
    const Mask up = _mm512_cmp_ps_mask(_mm512_sub_ps(toGo, _mm512_cvtepi32_ps(pause)), all(0.5f), _CMP_GE_OQ);
    pause = _mm512_mask_add_epi32(pause, up, pause, whole(1));
    pause = _mm512_min_epi32(_mm512_max_epi32(pause, whole(10)), whole(500));
    pause = _mm512_srli_epi32(_mm512_mullo_epi32(pause, whole(6554)), 16);  // a tenth
    pause = _mm512_mask_mov_epi32(pause, refining, whole(1));
    previous = time;
    time = _mm512_add_epi32(time, pause);
  }
  alignas(64) int usually[capacity], optimistically[capacity];
  _mm512_store_si512(usually, usualTime);
  _mm512_store_si512(optimistically, optimisticTime);
  for (int i = 0; i < count; i++) {
    if (usually[i] >= 0) usual_ms[i] = usually[i] * 10;
    if (optimistically[i] >= 0) optimistic_ms[i] = optimistically[i] * 10;
  }
}
#endif

void Player::LookForBall(BallSearch &search) {
  const bool precise = team->GetDesignatedTeamPossessionPlayer() == this;
  search.Add(GetPosition(), GetMovement(), GetMaxVelocity(),
             precise, KicksBall() ? 500 : 0);
}

bool Player::KicksBall() {
  const e_FunctionType type = CastHumanoid()->GetCurrentFunctionType();
  return (type == e_FunctionType_ShortPass || type == e_FunctionType_LongPass ||
          type == e_FunctionType_HighPass || type == e_FunctionType_Shot) &&
         !TouchPending();
}

void Player::UpdatePossessionStats(const BallSearch &search, int number) {
  DO_VALIDATION;
  timeNeededToGetToBall_previous_ms = timeNeededToGetToBall_ms;

  // default
  timeNeededToGetToBall_ms = std::max(
      ballPredictionSize_ms,
      (unsigned int)(std::round(
          (match->GetBall()->Predict(ballPredictionSize_ms - 10).Get2D() -
           (GetPosition() + GetMovement() * 0.2f))
              .GetLength() /
          (GetMaxVelocity() * 0.75f) * 1000)));
  timeNeededToGetToBall_optimistic_ms = timeNeededToGetToBall_ms;

  timeNeededToGetToBall_ms = std::min(timeNeededToGetToBall_ms, search.GetUsual_ms(number));
  timeNeededToGetToBall_optimistic_ms = std::min(timeNeededToGetToBall_optimistic_ms, search.GetOptimistic_ms(number));

  if (TouchAnim() && TouchPending()) {
    DO_VALIDATION;
    unsigned int animTimeToBall_ms = (CastHumanoid()->GetTouchFrame() - GetCurrentFrame()) * 10;
    timeNeededToGetToBall_ms = std::min(timeNeededToGetToBall_ms, animTimeToBall_ms);
    timeNeededToGetToBall_optimistic_ms = timeNeededToGetToBall_ms;
  }

  if (timeNeededToGetToBall_ms < defaultTouchOffset_ms) {
    DO_VALIDATION;
    // apply quantum mechanics on the scale of the very small ;)
    timeNeededToGetToBall_ms = NormalizedClamp(((GetPosition() + GetMovement() * (defaultTouchOffset_ms * 0.001)) - match->GetBall()->Predict(defaultTouchOffset_ms).Get2D()).GetLength(), 0.0f, 0.6f) * defaultTouchOffset_ms;
    timeNeededToGetToBall_optimistic_ms = timeNeededToGetToBall_ms;
  }

  if (KicksBall()) {
    DO_VALIDATION;
    hasPossession = false;
  } else {
    hasPossession = AI_HasPossession(match->GetBall(), this);
  }

  this->hasBestPossession = hasPossession && match->GetTeam(abs(team->GetID() - 1))->GetTimeNeededToGetToBall_ms() > this->GetTimeNeededToGetToBall_ms();
  this->hasUniquePossession = hasPossession && !match->GetTeam(abs(team->GetID() - 1))->HasPossession();

  if (match->GetBallRetainer() == this) {
    DO_VALIDATION;
    timeNeededToGetToBall_ms = 1;
    timeNeededToGetToBall_optimistic_ms = 1;
    SetDesiredTimeToBall_ms(timeNeededToGetToBall_ms);
    hasPossession = true;
    hasBestPossession = true;
    hasUniquePossession = true;
  } else if (match->GetBallRetainer() != 0) {
    DO_VALIDATION;
    hasPossession = false;
    hasBestPossession = false;
    hasUniquePossession = false;
  }
}

float Player::GetClosestOpponentDistance() const {
  Player *opp = AI_GetClosestPlayer(match->GetTeam(abs(team->GetID() - 1)), GetPosition(), false);
  return opp->GetPosition().GetDistance(GetPosition());
}

void Player::Process() {
  DO_VALIDATION;

  if (isActive) {
    DO_VALIDATION;

    desiredTimeToBall_ms = std::max(desiredTimeToBall_ms - 10, 0);

    if (ExternalControllerActive()) externalController->GetHumanController()->Process();
    CastController()->Process();

    if (match->IsInPlay()) {
      DO_VALIDATION;
      if (match->GetActualTime_ms() % 1000 == 0) {
        DO_VALIDATION;
        positionHistoryPerSecond.push_back(GetPosition());
        DO_VALIDATION;
      }
      DO_VALIDATION;
      if (hasPossession) possessionDuration_ms += 10; else possessionDuration_ms = 0;
      if ((match->GetUseMagnet() || !ExternalControllerActive()) &&
          (match->GetActualTime_ms() + GetStableID() * 10) % 100 == 0) {
        DO_VALIDATION;
        _CalculateTacticalSituation();
      }
    }

    Vector3 posBefore = CastHumanoid()->GetPosition();

    CastHumanoid()->Process();

    if (match->IsInPlay()) {
      Vector3 posAfter = CastHumanoid()->GetPosition();
      float distance = (posAfter - posBefore).GetLength();
      fatigueFactorInv -= distance * 0.00003f * (2.0f - GetStaminaStat()) * (1.0f / match->GetMatchDurationFactor());
      fatigueFactorInv = clamp(fatigueFactorInv, 0.01f, 1.0f);
    }
    // Don't send off the last player on the team.
    if (cards > 1 && cardEffectiveTime_ms <= match->GetActualTime_ms() &&
        GetTeam()->GetActivePlayersCount() > 1) {
      DO_VALIDATION;
      SendOff();
    }
  }
}

void Player::PreparePutBuffers() {
  DO_VALIDATION;
  PlayerBase::PreparePutBuffers();
  buf_nameCaptionShowCondition = ExternalControllerActive();
  if (team->GetHumanGamerCount() == 0) buf_nameCaptionShowCondition = team->GetDesignatedTeamPossessionPlayer() == this;
  e_PlayerColor playerColor = team->GetPlayerColor(this);
    switch (playerColor) {
      case e_PlayerColor_Green:
        buf_playerColor = Vector3(100, 255, 140);
        break;
      case e_PlayerColor_Red:
        buf_playerColor = Vector3(255, 110, 110);
        break;
      case e_PlayerColor_Blue:
        buf_playerColor = Vector3(100, 140, 255);
        break;
      case e_PlayerColor_Yellow:
        buf_playerColor = Vector3(255, 255, 60);
        break;
      case e_PlayerColor_Purple:
        buf_playerColor = Vector3(200, 80, 200);
        break;
      case e_PlayerColor_Default:
        buf_playerColor = Vector3(200, 200, 200);
        break;
    };

  if (ExternalControllerActive()) {
    DO_VALIDATION;
    if (ExternalController()->GetActionMode() == 1) {
      DO_VALIDATION;
    } else if (ExternalController()->GetActionMode() == 2) {
      DO_VALIDATION;
      buf_playerColor =
          buf_playerColor *
          (std::sin(match->GetActualTime_ms() * 0.02f) * 0.3f + 0.7f);
    }
  }
}

void Player::FetchPutBuffers() {
  DO_VALIDATION;

  PlayerBase::FetchPutBuffers();
}

void Player::Put2D(bool mirror) {
  DO_VALIDATION;
  if (buf_nameCaptionShowCondition) {
    DO_VALIDATION;
    Vector3 captionPos3D = GetGeomPosition();
    if (mirror) {
      DO_VALIDATION;
      captionPos3D *= Vector3(-1, -1, 0);
    }
    captionPos3D = GetProjectedCoord(captionPos3D + Vector3(0, 0.5f, 2.4f), match->GetCamera()); // geom pos because in Put2D, we cannot access normal class vars (because multithreading)
    float w, h;
    nameCaption->GetSize(w, h);
    nameCaption->SetColor(buf_playerColor);
    nameCaption->SetOutlineColor(buf_playerColor * 0.4f);
    nameCaption->SetPosition(captionPos3D.coords[0] - w * 0.5f, captionPos3D.coords[1] - h);

    nameCaption->SetCaption(playerData->GetLastName());
    nameCaption->Show();
  } else {
    nameCaption->Hide();
  }
}

void Player::Hide2D() {
  DO_VALIDATION;
  if (buf_nameCaptionShowCondition && nameCaption) {
    DO_VALIDATION;
    nameCaption->Hide();
  }
}

void Player::SendOff() {
  DO_VALIDATION;
  float x = boostrandom(0, 3);
  std::string message;
  if (x < 1.0) {
    DO_VALIDATION;
    message = "an early shower for " + playerData->GetLastName() + "!";
  } else if (x < 2.0) {
    DO_VALIDATION;
    message = playerData->GetLastName() + " is sent off!";
  } else {
    message = "it's all over for " + playerData->GetLastName() + "!";
  }
  match->SpamMessage(message);

  Deactivate();

  if (GetFormationEntry().role == e_PlayerRole_GK) {
    DO_VALIDATION;
    FormationEntry entry = GetFormationEntry();
    std::vector<Player*> activePlayers;
    team->GetActivePlayers(activePlayers);
    assert(activePlayers.size() > 0);
    team->SetFormationEntry(*activePlayers.begin(), entry);
  }
  std::vector<Player*> activePlayers;
  team->GetActivePlayers(activePlayers);
}

float Player::GetStaminaStat() const {
  return playerData->GetStat(physical_stamina);
}

float Player::GetStat(PlayerStat name) const {
  float multiplier = 0.3f + 0.7f * team->GetAiDifficulty();
  multiplier *= 0.7f + 0.3f * GetFatigueFactorInv();

  return playerData->GetStat(name) * multiplier;
}

void Player::ProcessState(EnvState *state) {
  DO_VALIDATION;
  ProcessStateBase(state);
  state->process(manMarking);
  dynamicFormationEntry.ProcessState(state);
  state->process(hasPossession);
  state->process(hasBestPossession);
  state->process(hasUniquePossession);
  state->process(possessionDuration_ms);
  state->process(timeNeededToGetToBall_ms);
  state->process(timeNeededToGetToBall_optimistic_ms);
  state->process(timeNeededToGetToBall_previous_ms);
  state->process(triggerControlledBallCollision);
  tacticalSituation.ProcessState(state);
  state->process(buf_nameCaptionShowCondition);
  state->setValidate(false);
  state->process(buf_playerColor);
  state->setValidate(true);
  state->process(desiredTimeToBall_ms);
  state->process(cards);
  state->process(cardEffectiveTime_ms);
}

void Player::ResetSituation(const Vector3 &focusPos) {
  DO_VALIDATION;
  PlayerBase::ResetSituation(focusPos);

  hasPossession = false;
  hasBestPossession = false;
  hasUniquePossession = false;
  possessionDuration_ms = 0;
  timeNeededToGetToBall_ms = 1000;
  timeNeededToGetToBall_optimistic_ms = 1000;
  SetDesiredTimeToBall_ms(0);
  manMarking = 0;

  triggerControlledBallCollision = false;

  tacticalSituation.forwardSpaceRating = 0;
  tacticalSituation.toGoalSpaceRating = 0;
  tacticalSituation.spaceRating = 0;
}

void Player::_CalculateTacticalSituation() {
  DO_VALIDATION;
  const Pitch &pitch = GetPitch();
  const MentalImage *mentalImage = static_cast<PlayerController*>(GetController())->GetMentalImage();
  assert(mentalImage);
  assert(IsActive());

  // calculate how free the path forward is
  float time_sec = 0.5f;
  Vector3 checkPos = GetPosition() + Vector3(-team->GetDynamicSide(), 0, 0) *
                                         sprintVelocity * time_sec;
  tacticalSituation.forwardSpaceRating = AI_CalculateFreeSpace(match, mentalImage, team->GetID(), checkPos, 5.0f, time_sec); // FREESPACE :D :D

  // calculate the amount of space this player has
  //tacticalSituation.spaceRating = AI_CalculatePersonalFreeSpace(match, mentalImage, this, 8.0f, 8.0f, 0.2f);
  time_sec = 0.1f;
  checkPos = GetPosition() + GetMovement() * time_sec;
  tacticalSituation.spaceRating = AI_CalculateFreeSpace(match, mentalImage, team->GetID(), checkPos, 5.0f, time_sec); // FREESPACE :D :D

  // distance to opponent goal 0 .. 1 == farthest .. closest
  tacticalSituation.forwardRating =
      1.0f - clamp((Vector3(pitch.halfW * -team->GetDynamicSide(), 0, 0) -
                    GetPosition())
                           .GetLength() /
                       (pitch.halfW * 2.0f),
                   0.0f, 1.0f);
  tacticalSituation.forwardRating =
      std::pow(tacticalSituation.forwardRating,
               1.5f);  // more important when close to goal
}
