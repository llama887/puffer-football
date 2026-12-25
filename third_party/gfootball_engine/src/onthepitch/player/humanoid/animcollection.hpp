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

#ifndef _HPP_FOOTBALL_ONTHEPITCH_ANIMCOLLECTION
#define _HPP_FOOTBALL_ONTHEPITCH_ANIMCOLLECTION

#include <unordered_map>

#include "../../../utils/animation.hpp"
#include "../../ball.hpp"

#include "../../../scene/objects/geometry.hpp"
#include "../../../utils/objectloader.hpp"

#include "../../../gamedefines.hpp"

using namespace blunted;

inline radian FixAngle(radian angle);
inline float RangeVelocity(float velocity);
inline float ClampVelocity(float velocity);
inline float EnumToFloatVelocity(e_Velocity velocity);
inline e_Velocity FloatToEnumVelocity(float velocity);

radian FixAngle(radian angle) { DO_VALIDATION;
  // convert engine angle into football angle (different base orientation: 'down' on y instead of 'right' on x)
  angle += 0.5f * pi;
  return ModulateIntoRange(-pi, pi, angle);
}

float RangeVelocity(float velocity) { DO_VALIDATION;
  float retVelocity = idleVelocity;
  if (velocity >= idleDribbleSwitch && velocity < dribbleWalkSwitch) retVelocity = dribbleVelocity;
  else if (velocity >= dribbleWalkSwitch && velocity < walkSprintSwitch) retVelocity = walkVelocity;
  else if (velocity >= walkSprintSwitch) retVelocity = sprintVelocity;
  return retVelocity;
}

float ClampVelocity(float velocity) { DO_VALIDATION;
  if (velocity < 0) return 0;
  if (velocity > sprintVelocity) return sprintVelocity;
  return velocity;
}

float EnumToFloatVelocity(e_Velocity velocity) { DO_VALIDATION;
  switch (velocity) { DO_VALIDATION;
    case e_Velocity_Idle:
      return idleVelocity;
      break;
    case e_Velocity_Dribble:
      return dribbleVelocity;
      break;
    case e_Velocity_Walk:
      return walkVelocity;
      break;
    case e_Velocity_Sprint:
      return sprintVelocity;
      break;
  }
  return 0;
}

e_Velocity FloatToEnumVelocity(float velocity) { DO_VALIDATION;
  float rangedVelocity = RangeVelocity(velocity);
  if (rangedVelocity == idleVelocity) return e_Velocity_Idle;
  else if (rangedVelocity == dribbleVelocity) return e_Velocity_Dribble;
  else if (rangedVelocity == walkVelocity) return e_Velocity_Walk;
  else if (rangedVelocity == sprintVelocity) return e_Velocity_Sprint;
  else return e_Velocity_Idle;
}

struct CrudeSelectionQuery {
  CrudeSelectionQuery() { DO_VALIDATION;
    byFunctionType = false;
    byFoot = false; foot = e_Foot_Left;
    heedForcedFoot = false; strongFoot = e_Foot_Right;
    bySide = false;
    allowLastDitchAnims = false;
    byIncomingVelocity = false; incomingVelocity_Strict = false; incomingVelocity_NoDribbleToIdle = false; incomingVelocity_NoDribbleToSprint = false; incomingVelocity_ForceLinearity = false;
    byOutgoingVelocity = false;
    byPickupBall = false; pickupBall = true;
    byIncomingBodyDirection = false; incomingBodyDirection_Strict = false; incomingBodyDirection_ForceLinearity = false;
    byIncomingBallDirection = false;
    byOutgoingBallDirection = false;
    byTripType = false;
  }

  bool byFunctionType = false;
  e_FunctionType functionType;

  bool byFoot = false;
  e_Foot foot;

  bool heedForcedFoot = false;
  e_Foot strongFoot;

  bool bySide = false;
  Vector3 lookAtVecRel;

  bool allowLastDitchAnims = false;

  bool byIncomingVelocity = false;
  bool incomingVelocity_Strict = false; // if true, allow no difference in velocity
  bool incomingVelocity_NoDribbleToIdle = false;
  bool incomingVelocity_NoDribbleToSprint = false;
  bool incomingVelocity_ForceLinearity = false;
  e_Velocity incomingVelocity;

  bool byOutgoingVelocity = false;
  e_Velocity outgoingVelocity;

  bool byPickupBall = false;
  bool pickupBall = false;

  bool byIncomingBodyDirection = false;
  Vector3 incomingBodyDirection;
  bool incomingBodyDirection_Strict = false;
  bool incomingBodyDirection_ForceLinearity = false;

  bool byIncomingBallDirection = false;
  Vector3 incomingBallDirection;

  bool byOutgoingBallDirection = false;
  Vector3 outgoingBallDirection;

  bool byTripType = false;
  int tripType = 0;

  VariableCache properties;
};

struct Quadrant {
  int id = 0;
  Vector3 position;
  e_Velocity velocity;
  radian angle;
  void ProcessState(EnvState* state) {
    state->process(id);
    state->process(position);
    state->process(velocity);
    state->process(angle);
  }
};

// What animation selection wants to know about an animation. All of it is
// constant after loading, so it is worked out (and parsed) once.
// Where the ball is, seen from the body, when an animation touches it. Rules out
// touches that are out of reach without simulating the movement up to them.
struct TouchBound {
  int frame = 0;
  float nearest = 0.0f;                    // distance between body and ball
  float farthest = 0.0f;
};

struct AnimTraits {
  e_Velocity incomingVelocity;
  e_Velocity outgoingVelocity;
  int incomingVelocityID;
  int outgoingVelocityID;
  // Ranged velocities, where dribble counts as walk.
  float incomingVelocityLinear;
  float outgoingVelocityLinear;

  Vector3 incomingBodyDirection;
  float incomingBodyAngleSize;             // away from straight ahead
  Vector3 allowedIncomingBodyDirection;    // quantized
  radian incomingToOutgoingBodyAngle;      // absolute outgoing body direction
  Vector3 lookDirection;                   // outgoing direction + body angle
  radian turnAngle;                        // incoming body to lookDirection
  Vector3 outgoingDirection;
  Vector3 outgoingBodyDirection;
  float outgoingBodyAnglePenalty;
  Vector3 translation;
  Vector3 preferredOutgoingDirection;      // quantized
  Vector3 preferredOutgoingMovement;       // quantized
  radian preferredLookAngle;               // quantized

  Vector3 incomingBallDirection;           // flattened and normalized
  bool hasIncomingBallDirection;
  radian incomingBallDirectionMaxDeviation;
  Vector3 outgoingBallDirection;
  radian outgoingBallDirectionMaxDeviation;

  int tripType;
  bool tripTypeOne;
  Vector3 bumpDirection;
  bool outgoingRetain;
  bool special;                            // has some special state
  float priority;
  float difficultyFactor;
  int touchFrame;
  e_FunctionType functionType;
  std::vector<std::pair<int, Vector3>> touches; // frame, ball position
  bool touchBounded = false;               // has one touch, before the last frames
  Vector3 touchOffset;                     // body to ball at that touch
  std::vector<Vector3> movements;          // smoothed movement at every frame
};

void FillNodeMap(boost::intrusive_ptr<Node> targetNode, NodeMap &nodeMap);

class AnimCollection {

  public:
    // scene3D for debugging pilon
    AnimCollection();
    virtual ~AnimCollection();

    void Clear();
    void Load();

    const std::vector < Animation* > &GetAnimations() const;

    void CrudeSelection(DataSet &dataSet, const CrudeSelectionQuery &query);

    inline Animation* GetAnim(int index) { DO_VALIDATION;
      return animations.at(index);
    }

    inline const AnimTraits &GetTraits(int index) const {
      return traits[index];
    }
    const AnimTraits &GetTraits(const Animation *anim) const {
      return traits[anim->collectionIndex];
    }

    inline const Quadrant &GetQuadrant(int id) { DO_VALIDATION;
      return quadrants.at(id);
    }

    int GetQuadrantID(Animation *animation, const Vector3 &movement, radian angle) const;

    // The touches of all animations of one kind, one entry per frame; empty if
    // any of them can't be bounded.
    const std::vector<TouchBound> &GetTouchBounds(e_FunctionType functionType) const {
      return touchBounds[functionType];
    }

    void ProcessState(EnvState* state);

  protected:

    void _PrepareAnim(Animation *animation, boost::intrusive_ptr<Node> playerNode, const std::list < boost::intrusive_ptr<Object> > &bodyParts, const NodeMap &nodeMap, bool convertAngledDribbleToWalk = false);

    void _PrepareTraits();

    std::vector<Animation*> animations;
    std::vector<AnimTraits> traits;
    std::vector<int> animationsByType[e_DefString_Size];

    // CrudeSelection up to what depends on the ball or where to look.
    void SelectByKind(DataSet &dataSet, const CrudeSelectionQuery &query) const;
    // Everything SelectByKind reads of a query, unless it is a rare one.
    struct Kind {
      uint32_t bits;
      float direction[2];
      bool operator==(const Kind &other) const {
        return bits == other.bits && direction[0] == other.direction[0] &&
               direction[1] == other.direction[1];
      }
    };
    struct KindHash {
      size_t operator()(const Kind &kind) const {
        const float weighted = kind.direction[0] * 3.0f + kind.direction[1];
        return (kind.bits + std::hash<float>()(weighted)) * 0x9E3779B97F4A7C15u >> 20;
      }
    };
    static bool GetKind(const CrudeSelectionQuery &query, Kind &kind);
    // Players ask for the same few kinds all the time.
    std::unordered_map<Kind, DataSet, KindHash> selectionByKind;
    std::vector<TouchBound> touchBounds[e_FunctionType_Special + 1];
    std::vector<Quadrant> quadrants;

    radian maxIncomingBallDirectionDeviation;
    radian maxOutgoingBallDirectionDeviation;

};

#endif
