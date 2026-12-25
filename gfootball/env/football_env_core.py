# coding=utf-8
# Copyright 2019 Google LLC
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Football environment as close as possible to a GYM environment."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from absl import logging

import copy

try:
  import gfootball_engine as libgame
  from gfootball_engine import GameState
except ImportError:
  print('Cannot import gfootball_engine. Package was not installed properly.')
from gfootball.env import config as cfg
from gfootball.env import constants
from gfootball.env import football_action_set
from gfootball.env import observation_processor
import numpy as np
import six.moves.cPickle
from six.moves import range
import timeit

_unused_engines = []
_unused_rendering_engine = None
_active_rendering = False

try:
  import cv2
except ImportError:
  import cv2



# Shared placeholder for matches that do not expose sticky actions.  Read-only
# by contract: every consumer either ignores it or only reads its length.
_NO_STICKY_ACTIONS = np.zeros(0, dtype=np.uint8)


# Layout of the array GameEnv.observe fills (third_party/gfootball_engine/
# src/entity_rows.hpp, namespace match_state): a header, then a block of 9 * 11
# numbers for each team.
_TEAM_STATE = 9 * 11
_HEADER_STATE = libgame.MATCH_STATE_SIZE - 2 * _TEAM_STATE
_BALL_STATE = _HEADER_STATE - 9


_NORMAL_GAME = int(libgame.e_GameMode.e_GameMode_Normal)


class LazyDict(dict):
  """A dict that works out each value when it is first read (a subclass's
  `_compute`); `_names` are its keys.  Whatever looks at all of it, such as
  iterating or copying, works out the rest."""

  def _names(self):
    raise NotImplementedError

  def _compute(self, key):
    raise KeyError(key)

  def __missing__(self, key):
    value = self[key] = self._compute(key)
    return value

  def _complete(self):
    for name in self._names():
      self[name]  # pylint: disable=pointless-statement
    return self

  def get(self, key, default=None):
    try:
      return self[key]
    except KeyError:
      return default

  def __contains__(self, key):
    return dict.__contains__(self, key) or key in self._names()

  def __iter__(self):
    return dict.__iter__(self._complete())

  def __len__(self):
    return dict.__len__(self._complete())

  def __eq__(self, other):
    return dict(self) == other

  __hash__ = None

  def keys(self):
    return dict.keys(self._complete())

  def values(self):
    return dict.values(self._complete())

  def items(self):
    return dict.items(self._complete())

  def copy(self):
    return dict(self.items())

  def __reduce__(self):
    return dict, (self.copy(),)


# Of the numbers the match state starts with.
_GAME_MODE, _LEFT_GOALS, _RIGHT_GOALS, _BALL_OWNED_TEAM = 3, 4, 5, 6


class MatchObservation(LazyDict):
  """What FootballEnvCore._retrieve_observation builds, from an engine match
  state and the numbers it starts with."""

  _HEADER = {'steps_left': 2, 'game_mode': _GAME_MODE,
             'ball_owned_team': _BALL_OWNED_TEAM, 'ball_owned_player': 7,
             'left_team_designated_player': 10,
             'right_team_designated_player': 11}
  _BALL = {'ball': slice(_BALL_STATE, _BALL_STATE + 3),
           # Its movement per step, and its rotation around each axis.
           'ball_direction': slice(_BALL_STATE + 3, _BALL_STATE + 6),
           'ball_rotation': slice(_BALL_STATE + 6, _HEADER_STATE)}
  # Where each part of a team's block starts, by the key's ending.
  _TEAM = {'team': 0, 'team_direction': 22, 'team_tired_factor': 44,
           'team_active': 55, 'team_yellow_card': 66, 'team_roles': 77,
           'agent_controlled_player': 88, 'agent_sticky_actions': None}
  _NAMES = frozenset((*_HEADER, *_BALL, 'score',
                      *map('left_{}'.format, _TEAM),
                      *map('right_{}'.format, _TEAM)))

  def __init__(self, state, header, agents):
    """`agents`: how many agents play on the left and on the right."""
    super().__init__()
    self.state, self.header, self.agents = state, header, agents

  def _names(self):
    return self._NAMES

  def _compute(self, key):
    if key in self._HEADER:
      return int(self.header[self._HEADER[key]])
    if key in self._BALL:
      return self.state[self._BALL[key]]
    if key == 'score':
      return [int(self.header[_LEFT_GOALS]), int(self.header[_RIGHT_GOALS])]
    side, _, name = key.partition('_')
    if side not in ('left', 'right') or name not in self._TEAM:
      raise KeyError(key)
    team = int(side == 'right')
    if name == 'agent_sticky_actions':
      return [_NO_STICKY_ACTIONS] * self.agents[team]
    count = int(self.header[8 + team])
    start = _HEADER_STATE + team * _TEAM_STATE + self._TEAM[name]
    if name in ('team', 'team_direction'):
      return self.state[start:start + 2 * count].reshape(-1, 2)
    if name == 'agent_controlled_player':
      return list(map(int, self.state[start:start + self.agents[team]].tolist()))
    values = self.state[start:start + count]
    if name == 'team_roles':
      return values.astype(np.int64)
    return values if name == 'team_tired_factor' else values != 0


class EnvState(object):

  def __init__(self):
    self.previous_score_diff = 0
    self.previous_game_mode = -1
    self.prev_ball_owned_team = -1


class FootballEnvCore(object):

  def __init__(self, config):
    global _unused_engines
    self._config = config
    self._fast_mode = bool(config['fast_mode'])
    # Outside fast mode the trace and video writers read the sticky-action
    # bits, so the flag only applies where nothing consumes them.  Write the
    # effective value back so observation_rotation agrees about whether there
    # is anything to rotate.
    if not self._fast_mode:
      config['needs_sticky_actions'] = True
    self._needs_sticky_actions = bool(config['needs_sticky_actions'])
    self._sticky_actions = football_action_set.get_sticky_actions(config)
    self._use_rendering_engine = False
    if _unused_engines:
      self._env = _unused_engines.pop()
    else:
      self._env = self._get_new_env()
    # Reset is needed here to make sure render() API call before reset() API
    # call works fine (get/setState makes sure env. config is the same).
    self.reset(inc=0)

  def _get_new_env(self):
    env = libgame.GameEnv()
    env.game_config.physics_steps_per_frame = self._config[
        'physics_steps_per_frame']
    env.game_config.render_resolution_x = self._config['render_resolution_x']
    env.game_config.render_resolution_y = self._config['render_resolution_y']
    return env

  def _reset(self, animations, inc):
    global _unused_engines
    global _unused_rendering_engine
    assert (self._env.state == GameState.game_created or
            self._env.state == GameState.game_running or
            self._env.state == GameState.game_done)
    # Variables that are part of the set_state/get_state snapshot.
    self._state = EnvState()
    # Variables being re-computed upon set_state call, no need to snapshot.
    self._observation = None
    # Not snapshoted variables.
    self._steps_time = 0
    self._step = 0
    self._config.NewScenario(inc=inc)
    if self._env.state == GameState.game_created:
      self._env.start_game()
    self._env.state = GameState.game_running
    scenario_config = self._config.ScenarioConfig()
    assert (
        not scenario_config.dynamic_player_selection or
        not scenario_config.control_all_players
    ), ('For this scenario you need to control either 0 or all players on the '
        'team ({} for left team, {} for right team).').format(
            scenario_config.controllable_left_players,
            scenario_config.controllable_right_players)
    self._env.reset(scenario_config, animations)
    self._read_rules()

  def _read_rules(self):
    """What of the engine's configuration every step needs, read once per
    episode: reading it costs as much as the rest of _fast_step."""
    config = self._env.config
    self._agents = config.left_agents, config.right_agents
    self._rules = (config.end_episode_on_score,
                   config.end_episode_on_out_of_play,
                   config.end_episode_on_possession_change,
                   config.game_duration)
    # Sticky actions and frames are not part of the match state.
    self._lazy = (self._fast_mode and not self._needs_sticky_actions and
                  not self._env.game_config.render)

  def reset(self, inc=1):
    """Reset environment for a new episode using a given config."""
    self._episode_start = timeit.default_timer()
    self._action_set = football_action_set.get_action_set(self._config)
    trace = (None if self._fast_mode else
             observation_processor.ObservationProcessor(self._config))
    self._cumulative_reward = 0
    self._step_count = 0
    self._trace = trace
    self._reset(self._env.game_config.render, inc=inc)
    if self._lazy:
      while not self._env.in_play():
        self._env.step()
    while not self._retrieve_observation():
      self._env.step()
    return True

  def _rendering_in_use(self):
    global _active_rendering
    if not self._use_rendering_engine:
      assert not _active_rendering, ('Environment does not support multiple '
                                     'rendering instances in the same process.')
      _active_rendering = True
      self._use_rendering_engine = True
    self._env.game_config.render = True

  def _release_engine(self):
    global _unused_engines
    global _unused_rendering_engine
    global _active_rendering
    if self._env:
      if self._use_rendering_engine:
        assert not _unused_rendering_engine
        _unused_rendering_engine = self._env
        _active_rendering = False
      else:
        _unused_engines.append(self._env)
      self._env = None

  def close(self):
    self._release_engine()
    if self._trace:
      del self._trace
      self._trace = None

  def __del__(self):
    self.close()

  def step(self, action, extra_data={}):
    assert self._env.state != GameState.game_done, (
        'Cant call step() once episode finished (call reset() instead)')
    assert self._env.state == GameState.game_running, (
        'reset() must be called before step()')
    action = [
        football_action_set.named_action_from_action_set(self._action_set, a)
        for a in action
    ]
    self._step_count += 1
    assert len(action) == (
        self._env.config.left_agents + self._env.config.right_agents)
    debug = None if self._fast_mode else {'action': action}
    return self._step_codes(
        np.array([int(a._backend_action) for a in action], dtype=np.int32),
        debug, extra_data)

  def step_codes(self, codes):
    """step() for a fast-mode caller that already has the engine's own action
    codes: an int32 array, one per agent, the left team's first."""
    assert self._fast_mode and self._env.state == GameState.game_running, (
        'step_codes() needs fast_mode and a running game')
    self._step_count += 1
    if self._lazy:
      return self._fast_step(codes)
    return self._step_codes(codes, None, {})

  def _fast_step(self, codes):
    """_step_codes for a match nobody records."""
    env, previous = self._env, self._state
    if env.waiting_for_game_count >= 20:
      codes = self._restart_codes()
    env.perform_actions(codes)
    env.step()
    while not env.in_play():
      env.step()
    self._retrieve_observation()
    header = self._observation.header
    on_score, on_out_of_play, on_possession_change, duration = self._rules
    game_mode, owner = int(header[_GAME_MODE]), int(header[_BALL_OWNED_TEAM])
    left, right = int(header[_LEFT_GOALS]), int(header[_RIGHT_GOALS])
    done = (
        (on_score and (left > 0 or right > 0)) or
        (on_out_of_play and game_mode != _NORMAL_GAME and
         previous.previous_game_mode == _NORMAL_GAME) or
        (on_possession_change and owner != -1 and
         previous.prev_ball_owned_team not in (-1, owner)) or
        self._step >= duration)
    previous.previous_game_mode = game_mode
    if owner != -1:
      previous.prev_ball_owned_team = owner
    reward = left - right - previous.previous_score_diff
    previous.previous_score_diff = left - right
    if game_mode != _NORMAL_GAME:
      env.waiting_for_game_count += 1
    elif env.waiting_for_game_count:
      env.waiting_for_game_count = 0
    if done:
      env.state = GameState.game_done
    self._cumulative_reward += reward
    return self._observation, reward, done, {}

  def press(self, codes):
    """Send each agent an engine action code (negative: none) ahead of the
    next step's own."""
    self._env.perform_actions(codes)

  def _restart_codes(self):
    """What the agents play instead when one of them has held up a restart
    for too long: just start it."""
    waited = self._env.waiting_for_game_count
    backend = football_action_set.e_BackendAction
    sides = ((0, 'left', self._env.config.left_agents),
             (1, 'right', self._env.config.right_agents))
    if waited == 20:
      return np.full(sum(agents for _, _, agents in sides),
                     int(backend.short_pass), dtype=np.int32)
    codes = []
    for team, name, agents in sides:
      controlled = self._observation[name + '_agent_controlled_player']
      for agent in range(agents):
        code = backend.idle
        if (self._observation['ball_owned_team'] == team and
            controlled[agent] == self._observation['ball_owned_player']):
          code = (backend.left if (waited < 30) != (team == 0) else
                  backend.right)
        codes.append(int(code))
    return np.array(codes, dtype=np.int32)

  def _step_codes(self, codes, debug, extra_data):
    if self._env.waiting_for_game_count >= 20:
      codes = self._restart_codes()
    self._env.perform_actions(codes)
    while True:
      enter_time = timeit.default_timer()
      self._env.step()
      self._steps_time += timeit.default_timer() - enter_time
      if self._retrieve_observation():
        break
      if self._trace is not None and 'frame' in self._observation:
        self._trace.add_frame(self._observation['frame'])
    if debug is not None:
      debug['frame_cnt'] = self._step

    # Finish the episode on score.
    if self._env.config.end_episode_on_score:
      if self._observation['score'][0] > 0 or self._observation['score'][1] > 0:
        self._env.state = GameState.game_done

    # Finish the episode if the game is out of play (e.g. foul, corner etc)
    if (self._env.config.end_episode_on_out_of_play and
        self._observation['game_mode'] != int(
            libgame.e_GameMode.e_GameMode_Normal) and
        self._state.previous_game_mode == int(
            libgame.e_GameMode.e_GameMode_Normal)):
      self._env.state = GameState.game_done
    self._state.previous_game_mode = self._observation['game_mode']

    # End episode when team possessing the ball changes.
    if (self._env.config.end_episode_on_possession_change and
        self._observation['ball_owned_team'] != -1 and
        self._state.prev_ball_owned_team != -1 and
        self._observation['ball_owned_team'] !=
        self._state.prev_ball_owned_team):
      self._env.state = GameState.game_done
    if self._observation['ball_owned_team'] != -1:
      self._state.prev_ball_owned_team = self._observation['ball_owned_team']

    # Compute reward.
    score_diff = self._observation['score'][0] - self._observation['score'][1]
    reward = score_diff - self._state.previous_score_diff
    self._state.previous_score_diff = score_diff
    if reward == 1 and self._trace is not None:
      self._trace.write_dump('score')
    elif reward == -1 and self._trace is not None:
      self._trace.write_dump('lost_score')
    if debug is not None:
      debug['reward'] = reward
    if self._observation['game_mode'] != int(
        libgame.e_GameMode.e_GameMode_Normal):
      self._env.waiting_for_game_count += 1
    else:
      self._env.waiting_for_game_count = 0
    if self._step >= self._env.config.game_duration:
      self._env.state = GameState.game_done

    episode_done = self._env.state == GameState.game_done
    self._cumulative_reward += reward
    info = {}
    if self._trace is not None:
      debug['time'] = timeit.default_timer()
      debug.update(extra_data)
      single_observation = copy.deepcopy(self._observation)
      self._trace.update({
          'debug': debug,
          'observation': single_observation,
          'reward': reward,
          'cumulative_reward': self._cumulative_reward
      })
      dumps = self._trace.process_pending_dumps(episode_done)
      if dumps:
        info['dumps'] = dumps
      if episode_done:
        del self._trace
        self._trace = None
        fps = self._step_count / (debug['time'] - self._episode_start)
        game_fps = self._step_count / self._steps_time
        logging.info(
            'Episode reward: %.2f score: [%d, %d], steps: %d, '
            'FPS: %.1f, gameFPS: %.1f', self._cumulative_reward,
            single_observation['score'][0], single_observation['score'][1],
            self._step_count, fps, game_fps)
      if self._step_count == 1:
        self.write_dump('episode_done')
    return self._observation, reward, episode_done, info

  def _retrieve_observation(self):
    """Constructs observations exposed by the environment.

    Returns whether game
       is on or not.
    """
    # A new array each time: the observation's arrays are views of it.
    state = np.empty(libgame.MATCH_STATE_SIZE)
    self._env.observe(state)
    if self._lazy:
      header = state[:_BALL_STATE].tolist()
      self._observation = MatchObservation(state, header, self._agents)
      self._match_state = state
      self._step = int(header[1])
      return bool(header[0])
    (is_in_play, step, steps_left, game_mode, left_goals, right_goals,
     ball_owned_team, ball_owned_player, left_count, right_count,
     left_designated, right_designated) = map(
         int, state[:_BALL_STATE].tolist())
    result = {}
    if self._env.game_config.render:
      frame = self._env.get_frame()
      frame = np.frombuffer(frame, dtype=np.uint8)
      frame = np.reshape(frame, [
          self._config['render_resolution_x'],
          self._config['render_resolution_y'], 3
      ])
      frame = np.reshape(
          np.concatenate([frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]]), [
              3, self._config['render_resolution_y'],
              self._config['render_resolution_x']
          ])
      frame = np.transpose(frame, [1, 2, 0])
      frame = np.flip(frame, 0)
      result['frame'] = frame
    result['ball'] = state[_BALL_STATE:_BALL_STATE + 3]
    # Ball's movement direction represented as [x, y] distance per step.
    result['ball_direction'] = state[_BALL_STATE + 3:_BALL_STATE + 6]
    # Ball's rotation represented as [x, y, z] rotation angle per step.
    result['ball_rotation'] = state[_BALL_STATE + 6:_HEADER_STATE]

    left, right = state[_HEADER_STATE:].reshape(2, _TEAM_STATE)
    for team, block, count, designated, agents in (
        ('left', left, left_count, left_designated,
         self._env.config.left_agents),
        ('right', right, right_count, right_designated,
         self._env.config.right_agents)):
      self._convert_players_observation(
          block, count, designated, team + '_team', result)
      result['{}_agent_controlled_player'.format(team)] = list(
          map(int, block[88:88 + agents].tolist()))
      # Each sticky_actions_state call queries the engine once per sticky
      # action, so this is 10 * 22 engine round trips per step for a 22-agent
      # match.  Keep the field shaped the same when it is switched off.
      result['{}_agent_sticky_actions'.format(team)] = (
          [self.sticky_actions_state(team == 'left', i) for i in range(agents)]
          if self._needs_sticky_actions else [_NO_STICKY_ACTIONS] * agents)
    result['game_mode'] = game_mode
    result['score'] = [left_goals, right_goals]
    result['ball_owned_team'] = ball_owned_team
    result['ball_owned_player'] = ball_owned_player
    result['steps_left'] = steps_left
    self._observation = result
    self._match_state = state
    self._step = step
    return bool(is_in_play)

  @staticmethod
  def _convert_players_observation(block, count, designated, name, result):
    """Adds one team's part of the public observation to `result`.

    Args:
      block: the team's block of the engine's match state.
      count: how many players the team has.
      designated: index of its designated player, -1 if none.
      name: name of the team being converted (left_team or right_team).
      result: collection where conversion result is added.
    """
    result[name] = block[:2 * count].reshape(-1, 2)
    # Players' movement direction represented as [x, y] distance per step.
    result[name + '_direction'] = block[22:22 + 2 * count].reshape(-1, 2)
    # Players' tired factor in the range [0, 1] (0 means not tired).
    result[name + '_tired_factor'] = block[44:44 + count]
    result[name + '_active'] = block[55:55 + count] != 0
    result[name + '_yellow_card'] = block[66:66 + count] != 0
    result[name + '_roles'] = block[77:77 + count].astype(np.int64)
    result[name + '_designated_player'] = designated

  @property
  def match_state(self):
    """The latest observation as the engine wrote it (GameEnv.observe)."""
    return self._match_state

  def observation(self):
    """Returns the current observation of the game."""
    assert (self._env.state == GameState.game_running or
            self._env.state == GameState.game_done), (
                'reset() must be called before observation()')
    if self._fast_mode:
      return self._observation
    return copy.deepcopy(self._observation)

  def sticky_actions_state(self, left_team, player_id):
    return np.fromiter(
        (self._env.sticky_action_state(a._backend_action, left_team, player_id)
         for a in self._sticky_actions),
        dtype=np.uint8, count=len(self._sticky_actions))

  def get_state(self, to_pickle):
    assert (self._env.state == GameState.game_running or
            self._env.state == GameState.game_done), (
                'reset() must be called before get_state()')
    to_pickle['FootballEnvCore'] = self._state
    pickle = six.moves.cPickle.dumps(to_pickle)
    return self._env.get_state(pickle)

  def set_state(self, state):
    assert (self._env.state == GameState.game_running or
            self._env.state == GameState.game_done), (
                'reset() must be called before set_state()')
    res = self._env.set_state(state)
    self._read_rules()
    assert self._retrieve_observation()
    from_picle = six.moves.cPickle.loads(res)
    self._state = from_picle['FootballEnvCore']
    if self._trace is None and not self._fast_mode:
      self._trace = observation_processor.ObservationProcessor(self._config)
    return from_picle

  def tracker_setup(self, start, end):
    self._env.tracker_setup(start, end)

  def write_dump(self, name):
    if self._trace is None:
      raise RuntimeError('Trace dumps are disabled in fast_mode')
    return self._trace.write_dump(name)

  def render(self, mode):
    global _unused_rendering_engine
    if self._env.state == GameState.game_created:
      self._rendering_in_use()
      return False
    if not self._env.game_config.render:
      if not self._use_rendering_engine:
        if self._env.state != GameState.game_created:
          state = self.get_state({})
          self._release_engine()
          if _unused_rendering_engine:
            self._env = _unused_rendering_engine
            _unused_rendering_engine = None
          else:
            self._env = self._get_new_env()
          self._rendering_in_use()
          self._reset(animations=False, inc=0)
          self.set_state(state)
          # We call render twice, as the first call has bad camera position.
          self._env.render(False)
      else:
        self._env.game_config.render = True
      self._env.render(True)
      self._lazy = False
      self._retrieve_observation()
    if mode == 'rgb_array':
      frame = self._observation['frame']
      b, g, r = cv2.split(frame)
      return cv2.merge((r, g, b))
    elif mode == 'human':
      return True
    return False

  def disable_render(self):
    self._env.game_config.render = False
