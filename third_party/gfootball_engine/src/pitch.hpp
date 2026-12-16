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

// The pitch of one environment.  Its size is chosen per scenario
// (ScenarioConfig::pitch_scale_x / pitch_scale_y) and fixed for an episode;
// everything in the engine that depends on where the lines are reads it from
// GetPitch().
//
// What changes with the size and what does not:
//   - the touchlines and goal lines (halfW, halfH) scale;
//   - the markings scale: penalty area, goal area, penalty spot, centre
//     circle, the distance a wall keeps at a free kick (X(), Y(), R() below);
//   - where a team stands as a team (formation spots, defensive line, the
//     zones of set pieces) scales, most of it by being a fraction of halfW /
//     halfH already;
//   - the goal (goalHalfWidth, goalHeight, goalDepth), the ball, the players
//     and every distance that belongs to a body or to the ball (reach, marking
//     gap, pressing and shooting range, kick power) stay in real metres;
//   - positions reported to Python stay in full-pitch units (X_FIELD_SCALE /
//     Y_FIELD_SCALE), so the lines of a smaller pitch are at smaller
//     coordinates.
//
// Full size is bit-identical to the engine before pitches could be scaled:
// halfW and halfH are then exactly the old constants, and X(), Y() and R()
// multiply by exactly 1, which changes no float or double.  For that to hold a
// scaled length has to keep the type the literal had (16.5 stays a double,
// 16.4f a float); the three helpers return their argument's type.

#ifndef _HPP_PITCH
#define _HPP_PITCH

#include <type_traits>

// Half the length (x) and half the width (y) of the full-size pitch, in
// metres, inside the lines.
const float fullPitchHalfW = 55;
const float fullPitchHalfH = 36;

// The scales a scenario may ask for.  The lower end keeps the goal mouth
// (7.4 m) and both penalty areas inside the lines with room to play between.
const float pitchScaleMin = 0.25f;
const float pitchScaleMax = 1.0f;

struct Pitch {
  Pitch() {}
  Pitch(float scale_x, float scale_y)
      : scaleX(scale_x),
        scaleY(scale_y),
        scaleR(scale_x < scale_y ? scale_x : scale_y),
        halfW(fullPitchHalfW * scale_x),
        halfH(fullPitchHalfH * scale_y) {}

  bool IsFullSize() const { return scaleX == 1.0f && scaleY == 1.0f; }

  // A length along the pitch (x), given as it is on the full-size pitch.
  template <typename T>
  T X(T fullSizeLength) const {
    static_assert(std::is_floating_point<T>::value,
                  "pass a float or double literal, not an integer");
    return fullSizeLength * scaleX;
  }
  // A length across the pitch (y), given as it is on the full-size pitch.
  template <typename T>
  T Y(T fullSizeLength) const {
    static_assert(std::is_floating_point<T>::value,
                  "pass a float or double literal, not an integer");
    return fullSizeLength * scaleY;
  }
  // A length with no direction (a radius, a distance kept from the ball),
  // given as it is on the full-size pitch: scaled by the smaller of the two.
  template <typename T>
  T R(T fullSizeLength) const {
    static_assert(std::is_floating_point<T>::value,
                  "pass a float or double literal, not an integer");
    return fullSizeLength * scaleR;
  }

  float scaleX = 1.0f;  // length (x) as a fraction of full size
  float scaleY = 1.0f;  // width (y) as a fraction of full size
  float scaleR = 1.0f;  // min(scaleX, scaleY)
  float halfW = fullPitchHalfW;  // goal line x, metres
  float halfH = fullPitchHalfH;  // touchline y, metres
};

// The pitch of the environment running on this thread (set at reset).
const Pitch& GetPitch();

#endif
