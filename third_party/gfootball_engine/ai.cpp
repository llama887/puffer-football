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

#include "src/entity_policy.hpp"
#include "src/entity_rows.hpp"
#include "src/entity_trainer.hpp"
#include "src/game_env.hpp"
#include "src/onthepitch/shortcuts.hpp"
#include <Python.h>

#ifdef WIN32
#define BOOST_USE_WINDOWS_H
#endif
#include <boost/python.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/python/suite/indexing/vector_indexing_suite.hpp>
#include <type_traits>

namespace bp = boost::python;
using namespace boost::python;
using namespace boost::interprocess;
using std::string;

// The memory of a C-contiguous array (anything with the buffer protocol) of
// exactly `size` elements of type T.
template <typename T>
class ArrayMemory {
 public:
  ArrayMemory(const object& array, Py_ssize_t size, bool writable) {
    if (PyObject_GetBuffer(array.ptr(), &view_,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT |
                               (writable ? PyBUF_WRITABLE : 0)) != 0) {
      throw_error_already_set();
    }
    const char type = view_.format ? view_.format[0] : '\0';
    if (type != Type() || view_.itemsize != sizeof(T) ||
        view_.len != size * static_cast<Py_ssize_t>(sizeof(T))) {
      PyBuffer_Release(&view_);
      PyErr_Format(PyExc_ValueError,
                   "expected a contiguous array of %zd '%c' elements", size,
                   Type());
      throw_error_already_set();
    }
  }
  ~ArrayMemory() { PyBuffer_Release(&view_); }
  ArrayMemory(const ArrayMemory&) = delete;
  ArrayMemory& operator=(const ArrayMemory&) = delete;
  T* get() const { return static_cast<T*>(view_.buf); }

 private:
  static char Type() {
    return std::is_same<T, double>::value ? 'd'
           : std::is_same<T, float>::value ? 'f'
           : std::is_same<T, bool>::value ? '?'
           : std::is_same<T, long>::value ? 'l'
           : std::is_same<T, char>::value ? 'b' : 'i';
  }
  Py_buffer view_;
};

// entity_observation.press_buttons: what each agent holds after pressing
// `first` and then `second` (rows of the tables `keep` and `press`).
void press_buttons_python(const object& sticky, const object& keep,
                          const object& press, const object& first,
                          const object& second) {
  constexpr int buttons = entity_rows::kSticky;
  const int agents = len(first), codes = len(keep);
  const ArrayMemory<float> held(sticky, agents * buttons, true);
  const ArrayMemory<float> kept(keep, codes * buttons, false);
  const ArrayMemory<float> pressed(press, codes * buttons, false);
  const ArrayMemory<long> one(first, agents, false), two(second, agents, false);
  for (const long* chosen : {one.get(), two.get()}) {
    for (int agent = 0; agent < agents; agent++) {
      const long code = chosen[agent];
      if (code < 0 || code >= codes) {
        PyErr_SetString(PyExc_IndexError, "no such action");
        throw_error_already_set();
      }
      float* row = held.get() + agent * buttons;
      for (int i = 0; i < buttons; i++) {
        row[i] = std::max(row[i] * kept.get()[code * buttons + i],
                          pressed.get()[code * buttons + i]);
      }
    }
  }
}

void entity_rows_python(const object& state, const object& sticky,
                        double length, double width, const object& rows) {
  entity_rows::Write(
      ArrayMemory<double>(state, match_state::kSize, false).get(),
      ArrayMemory<float>(sticky, entity_rows::kAgents * entity_rows::kSticky,
                         false).get(),
      length, width,
      ArrayMemory<float>(rows, entity_rows::kAgents * entity_rows::kSize,
                         true).get());
}

// entity_policy::EntityPolicy on numpy arrays.
class EntityPolicy_Python : public entity_policy::EntityPolicy {
 public:
  using entity_policy::EntityPolicy::EntityPolicy;

  bool load_python(const std::string& name, const object& values) {
    const Py_ssize_t size = len(values);
    return Load(name, ArrayMemory<float>(values, size, false).get(), size);
  }

  bool pack_python(const object& weights) {
    const ArrayMemory<char> memory(weights, WeightsSize(), true);
    if (!Pack(memory.get())) return false;
    keep_ = weights;
    return true;
  }

  void use_python(const object& weights) {
    const ArrayMemory<char> memory(weights, WeightsSize(), false);
    Use(memory.get());
    keep_ = weights;
  }

  void act_python(const object& observations, int rows, const object& restart,
                  const object& hidden_, const object& cell,
                  const object& uniform, const object& actions,
                  const object& log_probabilities, const object& chosen,
                  const object& values) {
    const ArrayMemory<float> o(observations, rows * entity_rows::kSize, false);
    const ArrayMemory<bool> r(restart, rows, false);
    const ArrayMemory<float> h(hidden_, rows * hidden(), true);
    const ArrayMemory<float> c(cell, rows * hidden(), true);
    const ArrayMemory<double> u(uniform, 2 * rows, false);
    const ArrayMemory<int> a(actions, rows, true);
    const ArrayMemory<float> p(log_probabilities,
                               rows * (directions() + buttons()), true);
    const ArrayMemory<float> l(chosen, rows, true);
    const ArrayMemory<float> v(values, rows, true);
    Act(o.get(), rows, r.get(), h.get(), c.get(), u.get(), a.get(), p.get(),
        l.get(), v.get());
  }

 private:
  object keep_;
};

// Lets other Python threads run while it exists.
class WithoutPython {
 public:
  WithoutPython() : state_(PyEval_SaveThread()) {}
  ~WithoutPython() { PyEval_RestoreThread(state_); }
  WithoutPython(const WithoutPython&) = delete;
  WithoutPython& operator=(const WithoutPython&) = delete;

 private:
  PyThreadState* const state_;
};

// entity_trainer::EntityTrainer on numpy arrays.
class EntityTrainer_Python : public entity_trainer::EntityTrainer {
 public:
  EntityTrainer_Python(int layers, int hidden, int directions, int buttons,
                       int horizon, int threads)
      : EntityTrainer(layers, hidden, directions, buttons, horizon, threads),
        choices_(directions + buttons), horizon_(horizon) {}

  // (name, offset, size) of every parameter.
  list parameters_python() const {
    list result;
    for (const entity_trainer::Parameter& parameter : parameters()) {
      result.append(bp::make_tuple(parameter.name, parameter.offset,
                                   parameter.size));
    }
    return result;
  }

  // `offsets`: where the fields of match_actors.block_fields start in a block.
  // The arrays of the epoch are read until the next one: `keep_` holds them.
  long read_python(const object& blocks, const object& taken,
                   const object& offsets, int agents, double gamma,
                   double lambda, const object& mean, const object& values,
                   const object& advantages, const object& returns,
                   const object& weight, const object& starts,
                   const object& sums, const object& squares) {
    const long all = len(blocks), count = len(taken);
    const long block = len(blocks[0]), steps = count * agents * horizon_;
    const ArrayMemory<float> data(blocks, all * block, false);
    const ArrayMemory<long> rows(taken, count, false);
    const ArrayMemory<long> at(offsets, 12, false);
    for (int i = 0; i < count; i++) {
      if (rows.get()[i] < 0 || rows.get()[i] >= all) {
        PyErr_SetString(PyExc_IndexError, "no such block");
        throw_error_already_set();
      }
    }
    entity_trainer::Blocks from = {data.get(), static_cast<size_t>(block),
                                   rows.get(), static_cast<int>(count), agents};
    size_t* const fields[] = {
        &from.observations, &from.log_probabilities, &from.actions,
        &from.logprobs, &from.values, &from.rewards, &from.terminals,
        &from.bootstrap_rewards, &from.bootstrap_terminals,
        &from.bootstrap_values, &from.start_hidden, &from.start_cell};
    for (int i = 0; i < 12; i++) *fields[i] = at.get()[i];
    const entity_trainer::Epoch epoch = {
        ArrayMemory<float>(values, steps, true).get(),
        ArrayMemory<float>(advantages, steps, true).get(),
        ArrayMemory<float>(returns, steps, true).get(),
        ArrayMemory<float>(weight, steps, true).get(),
        ArrayMemory<bool>(starts, steps, true).get()};
    const ArrayMemory<float> center(mean, entity_rows::kSize, false);
    const ArrayMemory<double> sum(sums, entity_rows::kSize, true);
    const ArrayMemory<double> square(squares, entity_rows::kSize, true);
    keep_ = bp::make_tuple(blocks, values, advantages, returns, weight, starts);
    segments_ = count * agents;
    WithoutPython released;
    return Read(from, gamma, lambda, center.get(), epoch, sum.get(),
                square.get());
  }

  // `loss` is (clip, value clip, value, entropy, past KL, uniform KL), `adam`
  // (rate, beta 1, beta 2, epsilon, largest norm).
  void update_python(const object& segments, const object& loss,
                     const object& adam, long taken, const object& parameters,
                     const object& averages, const object& squares,
                     const object& statistics) {
    const int steps = len(segments), count = len(segments[0]);
    const ArrayMemory<long> index(segments, Py_ssize_t(steps) * count, false);
    CheckSegments(index.get(), Py_ssize_t(steps) * count);
    const ArrayMemory<float> flat(parameters, size(), true);
    const ArrayMemory<float> average(averages, size(), true);
    const ArrayMemory<float> square(squares, size(), true);
    const ArrayMemory<double> sums(statistics, entity_trainer::kStatistics,
                                   true);
    const ArrayMemory<double> a(adam, 5, false);
    const double* x = a.get();
    const entity_trainer::Adam settings = {x[0], x[1], x[2], x[3], x[4]};
    const entity_trainer::Loss coefficients = Coefficients(loss);
    WithoutPython released;
    Update(index.get(), steps, count, coefficients, settings, taken, flat.get(),
           average.get(), square.get(), sums.get());
  }

  void gradient_python(const object& segments, const object& loss,
                       const object& parameters, const object& gradient,
                       const object& statistics) {
    const int count = len(segments);
    const ArrayMemory<long> index(segments, count, false);
    CheckSegments(index.get(), count);
    const ArrayMemory<float> flat(parameters, size(), false);
    const ArrayMemory<float> to(gradient, size(), true);
    const ArrayMemory<double> sums(statistics, entity_trainer::kStatistics,
                                   true);
    const entity_trainer::Loss coefficients = Coefficients(loss);
    WithoutPython released;
    Gradient(index.get(), count, coefficients, flat.get(), to.get(),
             sums.get());
  }

  void scores_python(const object& segments, const object& parameters,
                     const object& scores) {
    const int count = len(segments);
    const ArrayMemory<long> index(segments, count, false);
    CheckSegments(index.get(), count);
    const ArrayMemory<float> flat(parameters, size(), false);
    const ArrayMemory<float> to(
        scores, Py_ssize_t(count) * horizon_ * (choices_ + 1), true);
    WithoutPython released;
    Scores(index.get(), count, flat.get(), to.get());
  }

 private:
  void CheckSegments(const long* index, Py_ssize_t count) const {
    for (Py_ssize_t i = 0; i < count; i++) {
      if (index[i] < 0 || index[i] >= segments_) {
        PyErr_SetString(PyExc_IndexError, "no such segment in the epoch");
        throw_error_already_set();
      }
    }
  }
  static entity_trainer::Loss Coefficients(const object& loss) {
    const ArrayMemory<double> a(loss, 6, false);
    const double* x = a.get();
    return {static_cast<float>(x[0]), static_cast<float>(x[1]),
            static_cast<float>(x[2]), static_cast<float>(x[3]),
            static_cast<float>(x[4]), static_cast<float>(x[5])};
  }

  const int choices_, horizon_;
  long segments_ = 0;
  object keep_;
};

class GameEnv_Python : public GameEnv {
 public:
  void observe_python(const object& state) {
    observe(ArrayMemory<double>(state, match_state::kSize, true).get());
  }

  void actions_python(const object& codes) {
    actions(ArrayMemory<int>(
        codes, scenario_config.left_agents + scenario_config.right_agents,
        false).get());
  }

  PyObject* get_frame_python() {
    ContextHolder c(this);
    screenshoot screen = get_frame();
    PyObject* str = PyBytes_FromStringAndSize(screen.data(), screen.size());
    return str;
  }

  PyObject* get_state_python(const std::string& to_pickle) {
    std::string state = get_state(to_pickle);
    PyObject* str = PyBytes_FromStringAndSize(state.data(), state.size());
    return str;
  }

  PyObject* set_state_python(const std::string& state) {
    std::string from_pickle = set_state(state);
    PyObject* str = PyBytes_FromStringAndSize(from_pickle.data(), from_pickle.size());
    return str;
  }

  void step_python() {
    ContextHolder c(this);
    PyThreadState* _save = NULL;
    Py_UNBLOCK_THREADS;
    step();
    Py_BLOCK_THREADS;
  }

  void render_python(bool swap_buffer) {
    ContextHolder c(this);
    PyThreadState* _save = NULL;
    Py_UNBLOCK_THREADS;
    render(swap_buffer);
    Py_BLOCK_THREADS;
  }

  void reset_python(ScenarioConfig& game_config, bool init_animation) {
    ContextHolder c(this);
    context->step = -1;
    PyThreadState* _save = NULL;
    Py_UNBLOCK_THREADS;
    GetTracker()->setDisabled(true);
    reset(game_config, init_animation);
    GetTracker()->setDisabled(false);
    Py_BLOCK_THREADS;
  }
};

BOOST_PYTHON_MODULE(_gameplayfootball) {
  // The pitch scales a scenario may set (ScenarioConfig.pitch_scale_x/y).
  bp::scope().attr("PITCH_SCALE_MIN") = pitchScaleMin;
  bp::scope().attr("PITCH_SCALE_MAX") = pitchScaleMax;
  // The length of the array GameEnv.observe fills.
  bp::scope().attr("MATCH_STATE_SIZE") = +match_state::kSize;
  bp::scope().attr("CHECKS_SHORTCUTS") = +checkShortcuts;
  bp::def("entity_rows", &entity_rows_python);
  bp::def("press_buttons", &press_buttons_python);

  bp::def("entity_policy_supported", &entity_policy::Supported);
  class_<EntityPolicy_Python, boost::noncopyable>(
      "EntityPolicy", init<int, int, int, int>())
      .def("load", &EntityPolicy_Python::load_python)
      .def("finish", &EntityPolicy_Python::Finish)
      .def("weights_size", &EntityPolicy_Python::WeightsSize)
      .def("pack", &EntityPolicy_Python::pack_python)
      .def("use", &EntityPolicy_Python::use_python)
      .def("act", &EntityPolicy_Python::act_python);

  bp::scope().attr("ENTITY_TRAINER_STATISTICS") = +entity_trainer::kStatistics;
  bp::def("entity_trainer_supports",
          &entity_trainer::EntityTrainer::Supports);
  class_<EntityTrainer_Python, boost::noncopyable>(
      "EntityTrainer", init<int, int, int, int, int, int>())
      .def("parameters", &EntityTrainer_Python::parameters_python)
      .def("size", &EntityTrainer_Python::size)
      .def("read", &EntityTrainer_Python::read_python)
      .def("update", &EntityTrainer_Python::update_python)
      .def("gradient", &EntityTrainer_Python::gradient_python)
      .def("scores", &EntityTrainer_Python::scores_python);

  class_<std::vector<float> >("FloatVec")
      .def(vector_indexing_suite<std::vector<float> >());

  class_<std::vector<int> >("IntVec")
      .def(vector_indexing_suite<std::vector<int> >());

  class_<std::vector<PlayerInfo> >("PlayerInfoVec")
      .def(vector_indexing_suite<std::vector<PlayerInfo> >());

  class_<StringVector>("StringVector")
      .def(boost::python::vector_indexing_suite<StringVector>());

  class_<Position>("Position")
      .def("__getitem__", &Position::env_coord)
      .def("__str__", &Position::debug);

  class_<PlayerInfo>("PlayerInfo")
      .def_readonly("position", &PlayerInfo::player_position)
      .def_readonly("direction", &PlayerInfo::player_direction)
      .def_readonly("tired_factor", &PlayerInfo::tired_factor)
      .def_readonly("has_card", &PlayerInfo::has_card)
      .def_readonly("is_active", &PlayerInfo::is_active)
      .def_readonly("role", &PlayerInfo::role)
      .def_readonly("designated_player", &PlayerInfo::designated_player);

  class_<ControllerInfo>("ControllerInfo", init<int>())
      .add_property("controlled_player", &ControllerInfo::controlled_player);

  class_<std::vector<ControllerInfo> >("ControllerInfoVec").def(
      vector_indexing_suite<std::vector<ControllerInfo> >());

  class_<SharedInfo>("SharedInfo")
      .def_readonly("ball_position", &SharedInfo::ball_position)
      .def_readonly("ball_rotation", &SharedInfo::ball_rotation)
      .def_readonly("ball_direction", &SharedInfo::ball_direction)
      .def_readonly("left_team", &SharedInfo::left_team)
      .def_readonly("right_team", &SharedInfo::right_team)
      .def_readonly("left_goals", &SharedInfo::left_goals)
      .def_readonly("right_goals", &SharedInfo::right_goals)
      .def_readonly("is_in_play", &SharedInfo::is_in_play)
      .def_readonly("ball_owned_team", &SharedInfo::ball_owned_team)
      .def_readonly("ball_owned_player", &SharedInfo::ball_owned_player)
      .add_property("left_controllers", &SharedInfo::left_controllers)
      .add_property("right_controllers", &SharedInfo::right_controllers)
      .def_readonly("game_mode", &SharedInfo::game_mode)
      .def_readonly("step", &SharedInfo::step);

  enum_<GameState>("GameState")
      .value("game_created", GameState::game_created)
      .value("game_initiated", GameState::game_initiated)
      .value("game_running", GameState::game_running)
      .value("game_done", GameState::game_done);

  class_<GameEnv_Python>("GameEnv")
      .def("start_game", &GameEnv_Python::start_game)
      .def("get_info", &GameEnv_Python::get_info)
      .def("observe", &GameEnv_Python::observe_python)
      .def("in_play", &GameEnv_Python::in_play)
      .def("get_frame", &GameEnv_Python::get_frame_python)
      .def("perform_action", &GameEnv_Python::action)
      .def("perform_actions", &GameEnv_Python::actions_python)
      .def("sticky_action_state", &GameEnv_Python::sticky_action_state)
      .def("step", &GameEnv_Python::step_python)
      .def("get_state", &GameEnv_Python::get_state_python)
      .def("set_state", &GameEnv_Python::set_state_python)
      .def("reset", &GameEnv_Python::reset_python)
      .def("render", &GameEnv_Python::render_python)
      .def_readwrite("config", &GameEnv_Python::scenario_config)
      .def_readwrite("game_config", &GameEnv_Python::game_config)
      .def_readwrite("state", &GameEnv_Python::state)
      .def_readwrite("waiting_for_game_count",
                     &GameEnv_Python::waiting_for_game_count)
      .def("tracker_setup", &GameEnv::tracker_setup);

  class_<Vector3>("Vector3", init<float, float, float>())
     .def("__getitem__", &Vector3::GetEnvCoord)
     .def("__setitem__", &Vector3::SetEnvCoord);

  class_<GameConfig, SHARED_PTR<GameConfig>, boost::noncopyable>("GameConfig", no_init)
      .def("make", &GameConfig::make)
      .staticmethod("make")
      .def_readwrite("render", &GameConfig::render)
      .def_readwrite("physics_steps_per_frame",
                     &GameConfig::physics_steps_per_frame)
      .def_readwrite("render_resolution_x",
                     &GameConfig::render_resolution_x)
      .def_readwrite("render_resolution_y",
                     &GameConfig::render_resolution_y);

  class_<ScenarioConfig, SHARED_PTR<ScenarioConfig>, boost::noncopyable>(
      "ScenarioConfig", no_init)
      .def("make", &ScenarioConfig::make)
      .staticmethod("make")
      .def_readwrite("ball_position", &ScenarioConfig::ball_position)
      .def_readwrite("pitch_scale_x", &ScenarioConfig::pitch_scale_x)
      .def_readwrite("pitch_scale_y", &ScenarioConfig::pitch_scale_y)
      .def_readwrite("left_team", &ScenarioConfig::left_team)
      .def_readwrite("right_team", &ScenarioConfig::right_team)
      .def_readwrite("left_agents", &ScenarioConfig::left_agents)
      .def_readwrite("right_agents", &ScenarioConfig::right_agents)
      .def_readwrite("use_magnet", &ScenarioConfig::use_magnet)
      .def_readwrite("game_engine_random_seed",
                     &ScenarioConfig::game_engine_random_seed)
      .def_readwrite("reverse_team_processing",
                     &ScenarioConfig::reverse_team_processing)
      .def_readwrite("offsides", &ScenarioConfig::offsides)
      .def_readwrite("real_time", &ScenarioConfig::real_time)
      .def_readwrite("left_team_difficulty",
                     &ScenarioConfig::left_team_difficulty)
      .def_readwrite("right_team_difficulty",
                     &ScenarioConfig::right_team_difficulty)
      .def_readwrite("deterministic", &ScenarioConfig::deterministic)
      .def_readwrite("end_episode_on_score",
                     &ScenarioConfig::end_episode_on_score)
      .def_readwrite("end_episode_on_possession_change",
                     &ScenarioConfig::end_episode_on_possession_change)
      .def_readwrite("end_episode_on_out_of_play",
                     &ScenarioConfig::end_episode_on_out_of_play)
      .def_readwrite("game_duration", &ScenarioConfig::game_duration)
      .def_readwrite("second_half", &ScenarioConfig::second_half)
      .def_readwrite("control_all_players",
                     &ScenarioConfig::control_all_players)
      .def_readonly("dynamic_player_selection",
                    &ScenarioConfig::DynamicPlayerSelection)
      .def_readonly("controllable_left_players",
                    &ScenarioConfig::ControllableLeftPlayers)
      .def_readonly("controllable_right_players",
                    &ScenarioConfig::ControllableRightPlayers);

  class_<std::vector<FormationEntry> >("FormationEntryVec").def(
      vector_indexing_suite<std::vector<FormationEntry> >());

  class_<FormationEntry>("FormationEntry",
                         init<float, float, e_PlayerRole, bool, bool>())
      .def_readonly("role", &FormationEntry::role)
      .add_property("position", &FormationEntry::position_env)
      .def_readwrite("lazy", &FormationEntry::lazy)
      .def_readwrite("controllable", &FormationEntry::controllable);

  enum_<e_PlayerRole>("e_PlayerRole")
      .value("e_PlayerRole_GK", e_PlayerRole::e_PlayerRole_GK)
      .value("e_PlayerRole_CB", e_PlayerRole::e_PlayerRole_CB)
      .value("e_PlayerRole_LB", e_PlayerRole::e_PlayerRole_LB)
      .value("e_PlayerRole_RB", e_PlayerRole::e_PlayerRole_RB)
      .value("e_PlayerRole_DM", e_PlayerRole::e_PlayerRole_DM)
      .value("e_PlayerRole_CM", e_PlayerRole::e_PlayerRole_CM)
      .value("e_PlayerRole_LM", e_PlayerRole::e_PlayerRole_LM)
      .value("e_PlayerRole_RM", e_PlayerRole::e_PlayerRole_RM)
      .value("e_PlayerRole_AM", e_PlayerRole::e_PlayerRole_AM)
      .value("e_PlayerRole_CF", e_PlayerRole::e_PlayerRole_CF);

  enum_<e_RenderingMode>("e_RenderingMode")
      .value("e_Disabled", e_RenderingMode::e_Disabled)
      .value("e_Onscreen", e_RenderingMode::e_Onscreen)
      .value("e_Offscreen", e_RenderingMode::e_Offscreen);

  enum_<e_GameMode>("e_GameMode")
      .value("e_GameMode_Normal", e_GameMode::e_GameMode_Normal)
      .value("e_GameMode_KickOff", e_GameMode::e_GameMode_KickOff)
      .value("e_GameMode_GoalKick", e_GameMode::e_GameMode_GoalKick)
      .value("e_GameMode_FreeKick", e_GameMode::e_GameMode_FreeKick)
      .value("e_GameMode_Corner", e_GameMode::e_GameMode_Corner)
      .value("e_GameMode_ThrowIn", e_GameMode::e_GameMode_ThrowIn)
      .value("e_GameMode_Penalty", e_GameMode::e_GameMode_Penalty);

  enum_<Action>("e_BackendAction")
    .value("idle", Action::game_idle)
    .value("left", Action::game_left)
    .value("top_left", Action::game_top_left)
    .value("top", Action::game_top)
    .value("top_right", Action::game_top_right)
    .value("right", Action::game_right)
    .value("bottom_right", Action::game_bottom_right)
    .value("bottom", Action::game_bottom)
    .value("bottom_left", Action::game_bottom_left)
    .value("long_pass", Action::game_long_pass)
    .value("high_pass", Action::game_high_pass)
    .value("short_pass", Action::game_short_pass)
    .value("shot", Action::game_shot)
    .value("keeper_rush", Action::game_keeper_rush)
    .value("sliding", Action::game_sliding)
    .value("pressure", Action::game_pressure)
    .value("team_pressure", Action::game_team_pressure)
    .value("switch", Action::game_switch)
    .value("sprint", Action::game_sprint)
    .value("dribble", Action::game_dribble)
    .value("release_direction", Action::game_release_direction)
    .value("release_long_pass", Action::game_release_long_pass)
    .value("release_high_pass", Action::game_release_high_pass)
    .value("release_short_pass", Action::game_release_short_pass)
    .value("release_shot", Action::game_release_shot)
    .value("release_keeper_rush", Action::game_release_keeper_rush)
    .value("release_sliding", Action::game_release_sliding)
    .value("release_pressure", Action::game_release_pressure)
    .value("release_team_pressure", Action::game_release_team_pressure)
    .value("release_switch", Action::game_release_switch)
    .value("release_sprint", Action::game_release_sprint)
    .value("release_dribble", Action::game_release_dribble)
    .value("builtin_ai", Action::game_builtin_ai)
    .value("right_top_right", Action::game_right_top_right)
    .value("top_top_right", Action::game_top_top_right)
    .value("top_top_left", Action::game_top_top_left)
    .value("left_top_left", Action::game_left_top_left)
    .value("left_bottom_left", Action::game_left_bottom_left)
    .value("bottom_bottom_left", Action::game_bottom_bottom_left)
    .value("bottom_bottom_right", Action::game_bottom_bottom_right)
    .value("right_bottom_right", Action::game_right_bottom_right)
    .value("direction_angle", Action::game_direction_angle);

  enum_<e_Team>("e_Team")
      .value("e_Left", e_Team::e_Left)
      .value("e_Right", e_Team::e_Right);
}
