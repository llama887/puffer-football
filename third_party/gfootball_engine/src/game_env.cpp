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

#undef NDEBUG

#include "game_env.hpp"

#include <fenv.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iostream>
#include <ratio>

#include "ai/ai_keyboard.hpp"
#include "entity_rows.hpp"
#include "file.h"
#include "gametask.hpp"

using std::string;

void GameEnv::do_step(int count) {
  DO_VALIDATION;
  while (count--) {
    DO_VALIDATION;
    context->gameTask->ProcessPhase();
  }
  if (context->gameTask->GetMatch()->IsInPlay()) {
    DoValidation(__LINE__, __FILE__);
  }
}

float Position::env_coord(int index) const {
  switch (index) {
    DO_VALIDATION;
    case 0:
      return value[0] / X_FIELD_SCALE;
    case 1:
      return value[1] / Y_FIELD_SCALE;
    case 2:
      return value[2] / Z_FIELD_SCALE;
    default:
      Log(e_FatalError, "football", "main", "index out of range");
      return 0;
  }
}

std::string Position::debug() {
  DO_VALIDATION;
  return std::to_string(value[0]) + "," + std::to_string(value[1]) + "," +
         std::to_string(value[2]);
}

void GameEnv::setConfig(ScenarioConfig& scenario_config) {
  DO_VALIDATION;
  if (!(scenario_config.pitch_scale_x >= pitchScaleMin &&
        scenario_config.pitch_scale_x <= pitchScaleMax &&
        scenario_config.pitch_scale_y >= pitchScaleMin &&
        scenario_config.pitch_scale_y <= pitchScaleMax)) {
    Log(e_FatalError, "football", "setConfig",
        "pitch_scale_x and pitch_scale_y have to be in [" +
            std::to_string(pitchScaleMin) + ", " +
            std::to_string(pitchScaleMax) + "], got " +
            std::to_string(scenario_config.pitch_scale_x) + " and " +
            std::to_string(scenario_config.pitch_scale_y));
  }
  pitch = Pitch(scenario_config.pitch_scale_x, scenario_config.pitch_scale_y);
  // Scenario positions are relative to the pitch: (1, 0) is the middle of
  // the goal line whatever the size.  The players' start positions are
  // fractions of the pitch's half length and width already; the ball's is in
  // full-pitch units and scales here.
  scenario_config.ball_position.coords[0] =
      scenario_config.ball_position.coords[0] * X_FIELD_SCALE * pitch.scaleX;
  scenario_config.ball_position.coords[1] =
      scenario_config.ball_position.coords[1] * Y_FIELD_SCALE * pitch.scaleY;
  std::vector<SideSelection> setup = GetMenuTask()->GetControllerSetup();
  CHECK(setup.size() == 2 * MAX_PLAYERS);
  int controller = 0;
  for (int x = 0; x < scenario_config.left_agents; x++) {
    DO_VALIDATION;
    setup[controller++].side = -1;
  }
  while (controller < MAX_PLAYERS) {
    DO_VALIDATION;
    setup[controller++].side = 0;
  }
  for (int x = 0; x < scenario_config.right_agents; x++) {
    DO_VALIDATION;
    setup[controller++].side = 1;
  }
  while (controller < 2 * MAX_PLAYERS) {
    DO_VALIDATION;
    setup[controller++].side = 0;
  }
  this->scenario_config = scenario_config;
  GetMenuTask()->SetControllerSetup(setup);
}

void GameEnv::start_game() {
  assert(context == nullptr);
  install_stacktrace();
  std::cout.precision(17);
  context = new GameContext();
  ContextHolder c(this);
  // feenableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
  std::cout << std::unitbuf;

  char* data_dir = getenv("GFOOTBALL_DATA_DIR");
  if (data_dir) {
    DO_VALIDATION;
    GetGameConfig().data_dir = data_dir;
  }
  Properties* config = new Properties();
  config->Set("match_duration", 0.027);
  char* font_file = getenv("GFOOTBALL_FONT");
  if (font_file) {
    DO_VALIDATION;
    config->Set("font_filename", font_file);
  }
  config->Set("game", 0);
  run_game(config, game_config.render);
  auto scenario_config = ScenarioConfig::make();
  reset(*scenario_config, false);
  DO_VALIDATION;
}

SharedInfo GameEnv::get_info() {
  GetTracker()->setDisabled(true);
  SharedInfo info;
  GetGameTask()->GetMatch()->GetState(&info);
  info.step = context->step;
  GetTracker()->setDisabled(false);
  return info;
}

bool GameEnv::in_play() {
  SetGame(this);
  return context->gameTask->GetMatch()->IsReportedInPlay();
}

void GameEnv::observe(double* state) {
  using namespace match_state;
  SetGame(this);
  const SharedInfo info = get_info();
  std::fill(state, state + kSize, 0.0);
  state[kIsInPlay] = info.is_in_play;
  state[kStep] = info.step;
  state[kStepsLeft] = scenario_config.game_duration - info.step;
  state[kGameMode] = info.game_mode;
  state[kLeftGoals] = info.left_goals;
  state[kRightGoals] = info.right_goals;
  state[kBallOwnedTeam] = info.ball_owned_team;
  state[kBallOwnedPlayer] = info.ball_owned_player;
  state[kLeftCount] = info.left_team.size();
  state[kRightCount] = info.right_team.size();
  for (int axis = 0; axis < 3; ++axis) {
    state[kBall + axis] = info.ball_position.env_coord(axis);
    state[kBallDirection + axis] = info.ball_direction.env_coord(axis);
    state[kBallRotation + axis] = info.ball_rotation.env_coord(axis);
  }
  for (int side = 0; side < 2; ++side) {
    const auto& players = side ? info.right_team : info.left_team;
    const auto& controllers =
        side ? info.right_controllers : info.left_controllers;
    const int agents =
        side ? scenario_config.right_agents : scenario_config.left_agents;
    CHECK(players.size() <= kPlayers);
    double* team = state + kHeaderSize + side * kTeamSize;
    double& designated = state[kLeftDesignated + side];
    designated = -1;
    for (int player = 0; player < static_cast<int>(players.size()); ++player) {
      const PlayerInfo& from = players[player];
      for (int axis = 0; axis < 2; ++axis) {
        team[kPosition + 2 * player + axis] =
            from.player_position.env_coord(axis);
        team[kDirection + 2 * player + axis] =
            from.player_direction.env_coord(axis);
      }
      team[kTired + player] = from.tired_factor;
      team[kActive + player] = from.is_active;
      team[kCard + player] = from.has_card;
      team[kRole + player] = from.role;
      if (from.designated_player) designated = player;
    }
    for (int agent = 0; agent < kPlayers; ++agent) {
      team[kControlled + agent] =
          agent < agents && agent < static_cast<int>(controllers.size())
              ? controllers[agent].controlled_player
              : -1;
    }
  }
}

screenshoot GameEnv::get_frame() {
  SetGame(this);
  return GetGraphicsSystem()->GetScreen();
}

bool GameEnv::sticky_action_state(int action, bool left_team, int player) {
  SetGame(this);
  int controller_id = player + (left_team ? 0 : 11);
  auto controller =
      static_cast<AIControlledKeyboard*>(GetControllers()[controller_id]);
  switch (Action(action)) {
    case game_left:
      return controller->GetOriginalDirection() == Vector3(-1, 0, 0);
    case game_top_left:
      return controller->GetOriginalDirection() == Vector3(-1, 1, 0);
    case game_top:
      return controller->GetOriginalDirection() == Vector3(0, 1, 0);
    case game_top_right:
      return controller->GetOriginalDirection() == Vector3(1, 1, 0);
    case game_right:
      return controller->GetOriginalDirection() == Vector3(1, 0, 0);
    case game_bottom_right:
      return controller->GetOriginalDirection() == Vector3(1, -1, 0);
    case game_bottom:
      return controller->GetOriginalDirection() == Vector3(0, -1, 0);
    case game_bottom_left:
      return controller->GetOriginalDirection() == Vector3(-1, -1, 0);
    case game_right_top_right:
      return controller->GetOriginalDirection() == Vector3(0.92387953f, 0.38268343f, 0);
    case game_top_top_right:
      return controller->GetOriginalDirection() == Vector3(0.38268343f, 0.92387953f, 0);
    case game_top_top_left:
      return controller->GetOriginalDirection() == Vector3(-0.38268343f, 0.92387953f, 0);
    case game_left_top_left:
      return controller->GetOriginalDirection() == Vector3(-0.92387953f, 0.38268343f, 0);
    case game_left_bottom_left:
      return controller->GetOriginalDirection() == Vector3(-0.92387953f, -0.38268343f, 0);
    case game_bottom_bottom_left:
      return controller->GetOriginalDirection() == Vector3(-0.38268343f, -0.92387953f, 0);
    case game_bottom_bottom_right:
      return controller->GetOriginalDirection() == Vector3(0.38268343f, -0.92387953f, 0);
    case game_right_bottom_right:
      return controller->GetOriginalDirection() == Vector3(0.92387953f, -0.38268343f, 0);
    case game_keeper_rush:
      return controller->GetButton(e_ButtonFunction_KeeperRush);
    case game_pressure:
      return controller->GetButton(e_ButtonFunction_Pressure);
    case game_team_pressure:
      return controller->GetButton(e_ButtonFunction_TeamPressure);
    case game_sprint:
      return controller->GetButton(e_ButtonFunction_Sprint);
    case game_dribble:
      return controller->GetButton(e_ButtonFunction_Dribble);
    default:
      Log(e_FatalError, "football", "main", "invalid sticky action");
  }
  return false;
}

void GameEnv::action(int action, bool left_team, int player) {
  SetGame(this);
  GetTracker()->setDisabled(true);
  int controller_id = player + (left_team ? 0 : 11);
  auto controller = static_cast<AIControlledKeyboard*>(GetControllers()[controller_id]);
  controller->SetDisabled(false);
  switch (Action(action)) {
    case game_idle:
      break;
    case game_left:
      controller->SetDirection(Vector3(-1, 0, 0));
      break;
    case game_top_left:
      controller->SetDirection(Vector3(-1, 1, 0));
      break;
    case game_top:
      controller->SetDirection(Vector3(0, 1, 0));
      break;
    case game_top_right:
      controller->SetDirection(Vector3(1, 1, 0));
      break;
    case game_right:
      controller->SetDirection(Vector3(1, 0, 0));
      break;
    case game_bottom_right:
      controller->SetDirection(Vector3(1, -1, 0));
      break;
    case game_bottom:
      controller->SetDirection(Vector3(0, -1, 0));
      break;
    case game_bottom_left:
      controller->SetDirection(Vector3(-1, -1, 0));
      break;
    case game_right_top_right:
      controller->SetDirection(Vector3(0.92387953f, 0.38268343f, 0));
      break;
    case game_top_top_right:
      controller->SetDirection(Vector3(0.38268343f, 0.92387953f, 0));
      break;
    case game_top_top_left:
      controller->SetDirection(Vector3(-0.38268343f, 0.92387953f, 0));
      break;
    case game_left_top_left:
      controller->SetDirection(Vector3(-0.92387953f, 0.38268343f, 0));
      break;
    case game_left_bottom_left:
      controller->SetDirection(Vector3(-0.92387953f, -0.38268343f, 0));
      break;
    case game_bottom_bottom_left:
      controller->SetDirection(Vector3(-0.38268343f, -0.92387953f, 0));
      break;
    case game_bottom_bottom_right:
      controller->SetDirection(Vector3(0.38268343f, -0.92387953f, 0));
      break;
    case game_right_bottom_right:
      controller->SetDirection(Vector3(0.92387953f, -0.38268343f, 0));
      break;

    case game_long_pass:
      controller->SetButton(e_ButtonFunction_LongPass, true);
      break;
    case game_high_pass:
      controller->SetButton(e_ButtonFunction_HighPass, true);
      break;
    case game_short_pass:
      controller->SetButton(e_ButtonFunction_ShortPass, true);
      break;
    case game_shot:
      controller->SetButton(e_ButtonFunction_Shot, true);
      break;
    case game_keeper_rush:
      controller->SetButton(e_ButtonFunction_KeeperRush, true);
      break;
    case game_sliding:
      controller->SetButton(e_ButtonFunction_Sliding, true);
      break;
    case game_pressure:
      controller->SetButton(e_ButtonFunction_Pressure, true);
      break;
    case game_team_pressure:
      controller->SetButton(e_ButtonFunction_TeamPressure, true);
      break;
    case game_switch:
      controller->SetButton(e_ButtonFunction_Switch, true);
      break;
    case game_sprint:
      controller->SetButton(e_ButtonFunction_Sprint, true);
      break;
    case game_dribble:
      controller->SetButton(e_ButtonFunction_Dribble, true);
      break;
    case game_release_direction:
      controller->SetDirection(Vector3(0, 0, 0));
      break;
    case game_release_long_pass:
      controller->SetButton(e_ButtonFunction_LongPass, false);
      break;
    case game_release_high_pass:
      controller->SetButton(e_ButtonFunction_HighPass, false);
      break;
    case game_release_short_pass:
      controller->SetButton(e_ButtonFunction_ShortPass, false);
      break;
    case game_release_shot:
      controller->SetButton(e_ButtonFunction_Shot, false);
      break;
    case game_release_keeper_rush:
      controller->SetButton(e_ButtonFunction_KeeperRush, false);
      break;
    case game_release_sliding:
      controller->SetButton(e_ButtonFunction_Sliding, false);
      break;
    case game_release_pressure:
      controller->SetButton(e_ButtonFunction_Pressure, false);
      break;
    case game_release_team_pressure:
      controller->SetButton(e_ButtonFunction_TeamPressure, false);
      break;
    case game_release_switch:
      controller->SetButton(e_ButtonFunction_Switch, false);
      break;
    case game_release_sprint:
      controller->SetButton(e_ButtonFunction_Sprint, false);
      break;
    case game_release_dribble:
      controller->SetButton(e_ButtonFunction_Dribble, false);
      break;
    case game_builtin_ai:
      controller->SetDisabled(true);
      break;
    default:
      if (action >= game_direction_angle &&
          action < game_direction_angle + game_direction_angle_units) {
        double angle = 6.283185307179586 * (action - game_direction_angle) /
                       game_direction_angle_units;
        controller->SetDirection(Vector3(std::cos(angle), std::sin(angle), 0));
      }
      break;
  }
  GetTracker()->setDisabled(false);
}

void GameEnv::actions(const int* codes) {
  for (int agent = 0; agent < scenario_config.left_agents; ++agent, ++codes) {
    if (*codes >= 0) action(*codes, true, agent);
  }
  for (int agent = 0; agent < scenario_config.right_agents; ++agent, ++codes) {
    if (*codes >= 0) action(*codes, false, agent);
  }
}

std::string GameEnv::get_state(const std::string& pickle) {
  ContextHolder c(this);
  EnvState reader(this, "");
  string mutable_picke = pickle;
  reader.process(mutable_picke);
  ProcessState(&reader);
  return reader.GetState();
}

std::string GameEnv::set_state(const std::string& state) {
  SetGame(this);
  EnvState writer(this, state);
  string pickle;
  writer.process(pickle);
  ProcessState(&writer);
  if (!writer.eos()) {
    Log(e_FatalError, "football", "main", "corrupted state");
  }
  return pickle;
}

void GameEnv::step() {
  DO_VALIDATION;
  // We do 10 environment steps per second, while game does 100 frames of
  // physics animation.
  int steps_to_do = GetGameConfig().physics_steps_per_frame;
  if (GetScenarioConfig().real_time) {
    DO_VALIDATION;
    auto start = std::chrono::system_clock::now();
    for (int x = 1; x <= steps_to_do; x++) {
      DO_VALIDATION;
      do_step(1);
      bool render_current_step =
          x * last_step_rendered_frames_ / steps_to_do !=
          (x - 1) * last_step_rendered_frames_ / steps_to_do;
      if (render_current_step) {
        render();
      }
    }
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now() - start);
    if (elapsed.count() > 9 * (steps_to_do + 1) &&
        last_step_rendered_frames_ > 1) {
      DO_VALIDATION;
      last_step_rendered_frames_--;
    } else if (elapsed.count() < 9 * (steps_to_do - 1) &&
               last_step_rendered_frames_ < steps_to_do) {
      DO_VALIDATION;
      last_step_rendered_frames_++;
    }
  } else {
    do_step(steps_to_do);
    if (GetGameConfig().render) {
      render();
    }
  }
  if (context->gameTask->GetMatch()->IsInPlay()) {
    DO_VALIDATION;
    GetTracker()->setDisabled(true);
    context->step++;
    for (auto controller : GetControllers()) {
      DO_VALIDATION;
      controller->ResetNotSticky();
    }
    GetTracker()->setDisabled(false);
  }
}

void GameEnv::ProcessState(EnvState* state) {
  state->process(this->state);
  state->process(waiting_for_game_count);
  context->ProcessState(state);
  context->gameTask->GetMatch()->ProcessState(state);
  // The pitch size closes the state, and only for a pitch that is not full
  // size: a full-size state is byte for byte what it was before pitches
  // could be scaled, and loads in either engine.  A state is only valid on
  // the pitch it was saved on.
  if (state->Load()) {
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    if (!state->eos()) {
      state->process(scale_x);
      state->process(scale_y);
    }
    if (scale_x != pitch.scaleX || scale_y != pitch.scaleY) {
      Log(e_FatalError, "football", "set_state",
          "Current environment pitch size != pitch size in the state.");
    }
  } else if (!pitch.IsFullSize()) {
    float scale_x = pitch.scaleX;
    float scale_y = pitch.scaleY;
    state->process(scale_x);
    state->process(scale_y);
  }
}

void GameEnv::render(bool swap_buffer) {
  GetTracker()->setDisabled(true);
  context->gameTask->PrepareRender();
  context->graphicsSystem.GetTask()->Render(swap_buffer);
  GetTracker()->setDisabled(false);
}

void GameEnv::reset(ScenarioConfig& game_config, bool animations) {
  DO_VALIDATION;
  ContextHolder c(this);
  // Reset call disables tracker.
  GetTracker()->setDisabled(true);
  context->step = -1;
  waiting_for_game_count = 0;
  setConfig(game_config);
  for (auto controller : GetControllers()) {
    DO_VALIDATION;
    controller->SetDisabled(true);
  }
  context->geometry_manager.RemoveUnused();
  context->surface_manager.RemoveUnused();
  context->texture_manager.RemoveUnused();
  context->vertices_manager.RemoveUnused();
  GetMenuTask()->GetWindowManager()->GetRoot()->SetRecursiveZPriority(0);
  DO_VALIDATION;
  GetMenuTask()->GetWindowManager()->GetPagePath()->Clear();
  bool already_loaded = GetGameTask()->StopMatch();
  GetMenuTask()->SetMatchData(new MatchData());
  if (!already_loaded) {
    // We show loading page only the first time when env. is started.
    GetMenuTask()->GetWindowManager()->GetPageFactory()->CreatePage(1, 0);
  }
  if (GetGameConfig().render) {
    GetTracker()->setDisabled(true);
    context->graphicsSystem.GetTask()->Render(true);
    GetTracker()->setDisabled(false);
  }
  GetGameTask()->StartMatch(animations);
}
