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

#ifndef _HPP_FOOTBALL_ONTHEPITCH_BALL
#define _HPP_FOOTBALL_ONTHEPITCH_BALL

#include "../defines.hpp"
#include "../scene/scene3d/scene3d.hpp"
#include "../scene/objects/geometry.hpp"

#include "../gamedefines.hpp"
#include "../utils.hpp"

using namespace blunted;

class Match;

struct BallSpatialInfo {
  BallSpatialInfo(const Vector3 &momentum, const Quaternion &rotation_ms) { DO_VALIDATION;
    this->momentum = momentum;
    this->rotation_ms = rotation_ms;
  }
  Vector3 momentum;
  Quaternion rotation_ms;
};

class Ball {

  public:
    Ball(Match *match);
    virtual ~Ball();

    void Mirror();
    boost::intrusive_ptr<Geometry> GetBallGeom() { DO_VALIDATION; return ball; }

    inline Vector3 Predict(int predictTime_ms) const {
      int index = predictTime_ms;
      if (index >= ballPredictionSize_ms) index = ballPredictionSize_ms - 10;
      index = index / 10;
      if (index < 0) index = 0;
      index += predictionBase;
      if (index >= predictionCount) ExtendPredictions(index + 1);
      Vector3 result = predictions[index];
      if (predictionsFlipped) result.Mirror();
      return result;
    }

    // Where the ball will be in 0, 10, 20... ms, ballPredictionSize_ms in all,
    // until it is touched or time goes on; mirrored tells whether x and y have
    // the wrong sign for the current frame of reference.
    const Vector3 *GetPredictions(bool &mirrored) const {
      ExtendPredictions(predictionBase + ballPredictionSize_ms / 10);
      mirrored = predictionsFlipped;
      return predictions + predictionBase;
    }

    // Fills target with the raw predictions and returns whether they have to be
    // mirrored to fit the current frame of reference.
    bool GetPredictionArray(std::vector<Vector3> &target);
    Vector3 GetMovement();
    Vector3 GetRotation();
    void Touch(const Vector3 &target);
    void SetPosition(const Vector3 &target);
    void SetMomentum(const Vector3 &target);
    void SetRotation(real x, real y, real z, float bias = 1.0);     // radians per second for each axis
    BallSpatialInfo CalculatePrediction();  // returns momentum in 10ms

    bool BallTouchesNet() { DO_VALIDATION; return ballTouchesNet; }
    Vector3 GetAveragePosition(unsigned int duration_ms) const;

    void Process();
    void Put();

    void ResetSituation(const Vector3 &focusPos);
    void ProcessState(EnvState *state);
  private:
    boost::intrusive_ptr<Node> ballNode;
    boost::intrusive_ptr<Geometry> ball;
    Vector3 momentum;
    Quaternion rotation_ms;

    // State of the ball at the end of a flight step.
    struct Flight {
      Vector3 position;
      Vector3 momentum;
      Quaternion rotation_ms;
    };
    // Advances the ball by 10ms. Goal frame and netting only touch the ball in
    // the first step of a prediction, which is also the only one to track its
    // orientation.
    template <bool first>
    void Step(Flight &flight, Quaternion *orientation);
    void ExtendPredictions(int count) const;
    // Brings the stored predictions and history into the current frame of
    // reference, with the prediction for "now" at index 0.
    void Normalize();
    static constexpr int historyCapacity = ballHistorySize + 1;
    const Vector3 &HistoryFromEnd(int age) const {
      return ballPosHistory[(historyEnd + historyCapacity - 1 - age) % historyCapacity];
    }

    // Predicted positions, 10ms apart, computed when somebody looks that far
    // ahead. While nothing disturbs the ball the same predictions stay valid,
    // so moving on by 10ms only moves predictionBase.
    static constexpr int predictionCapacity =
        ballPredictionSize_ms / 10 + cachedPredictions + 1;
    mutable Vector3 predictions[predictionCapacity];
    mutable int predictionCount = 0; // computed entries, counted from 0
    mutable Flight predictionTail;   // where predictions[predictionCount - 1] ended
    int predictionBase = 0;
    // Whether predictions (and predictionTail) are mirrored compared to the
    // current frame of reference.
    bool predictionsFlipped = false;
    int valid_predictions = 0;
    Quaternion orientPrediction;

    Vector3 ballPosHistory[historyCapacity];
    int historyEnd = 0;
    int historySize = 0;
    bool historyFlipped = false;

    Vector3 positionBuffer;
    Quaternion orientationBuffer;

    Match *match;

    bool ballTouchesNet = false;

};

#endif
