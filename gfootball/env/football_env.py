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


"""Allows different types of players to play against each other."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import collections.abc
import copy
import functools
import importlib
from absl import logging

from gfootball.env import config as cfg
from gfootball.env import constants
from gfootball.env import football_action_set
from gfootball.env import football_env_core
from gfootball.env import observation_rotation
import gym
import numpy as np


class AgentViews(collections.abc.Sequence):
  """A fast-mode match's raw per-agent observations, the left team's agents
  first, each side's built when one of its agents is first asked for."""

  def __init__(self, sides):
    """`sides`: for each side with agents, how many it has and a function
    that returns their observations."""
    self._sides = sides
    self._views = [None] * len(sides)
    self._length = sum(count for count, _ in sides)

  def __len__(self):
    return self._length

  def __getitem__(self, agent):
    if isinstance(agent, slice):
      return [self[i] for i in range(*agent.indices(len(self)))]
    if agent < 0:
      agent += len(self)
    if not 0 <= agent < len(self):
      raise IndexError('agent index out of range')
    side = 0
    while agent >= self._sides[side][0]:
      agent -= self._sides[side][0]
      side += 1
    if self._views[side] is None:
      self._views[side] = self._sides[side][1]()
    return self._views[side][agent]


class _LeftViews(dict):
  """The left team's agents' observations of a match nobody records, each
  built when first asked for."""

  def __init__(self, observation, position):
    super().__init__()
    self._observation, self._position = observation, position

  def __missing__(self, agent):
    view = self[agent] = _LeftView(self._observation, self._position + agent)
    return view


class _LeftView(football_env_core.LazyDict):
  """What _convert_side_observations gives one agent of the left team."""

  _OWN = frozenset(('designated', 'active', 'sticky_actions'))
  _NAMES = constants.EXPOSED_OBSERVATIONS | _OWN

  def __init__(self, observation, agent):
    super().__init__()
    self._observation, self._agent = observation, agent

  def _names(self):
    return self._NAMES

  def _compute(self, key):
    if key not in self._NAMES:
      raise KeyError(key)
    observation = self._observation
    if key == 'designated':
      return observation['left_team_designated_player']
    if key in self._OWN:
      controlled = observation['left_agent_controlled_player']
      if self._agent >= len(controlled):
        return -1 if key == 'active' else []
      if key == 'active':
        return controlled[self._agent]
      return observation['left_agent_sticky_actions'][self._agent]
    return observation[key]


class FootballEnv(gym.Env):
  """Allows multiple players to play in the same environment."""

  def __init__(self, config):
    self._config = config
    player_config = {'index': 0}
    # There can be at most one agent at a time. We need to remember its
    # team and the index on the team to generate observations appropriately.
    self._agent = None
    self._agent_index = -1
    self._agent_left_position = -1
    self._agent_right_position = -1
    self._players = self._construct_players(config['players'], player_config)
    self._env = football_env_core.FootballEnvCore(self._config)
    self._num_actions = len(football_action_set.get_action_set(self._config))
    self._cached_observation = None

  @property
  def action_space(self):
    if self._config.number_of_players_agent_controls() > 1:
      return gym.spaces.MultiDiscrete(
          [self._num_actions] * self._config.number_of_players_agent_controls())
    return gym.spaces.Discrete(self._num_actions)

  def _construct_players(self, definitions, config):
    result = []
    left_position = 0
    right_position = 0
    for definition in definitions:
      (name, d) = cfg.parse_player_definition(definition)
      config_name = 'player_{}'.format(name)
      if config_name in config:
        config[config_name] += 1
      else:
        config[config_name] = 0
      try:
        player_factory = importlib.import_module(
            'gfootball.env.players.{}'.format(name))
      except ImportError as e:
        logging.error('Failed loading player "%s"', name)
        logging.error(e)
        exit(1)
      player_config = copy.deepcopy(config)
      player_config.update(d)
      player = player_factory.Player(player_config, self._config)
      if name == 'agent':
        assert not self._agent, 'Only one \'agent\' player allowed'
        self._agent = player
        self._agent_index = len(result)
        self._agent_left_position = left_position
        self._agent_right_position = right_position
      result.append(player)
      left_position += player.num_controlled_left_players()
      right_position += player.num_controlled_right_players()
      config['index'] += 1
    return result

  def _convert_observations(self, original, player,
                            left_player_position, right_player_position):
    """Converts generic observations returned by the environment to
       the player specific observations.

    Args:
      original: original observations from the environment.
      player: player for which to generate observations.
      left_player_position: index into observation corresponding to the left
          player.
      right_player_position: index into observation corresponding to the right
          player.
    """
    observations = []
    for is_left in [True, False]:
      observations.extend(self._convert_side_observations(
          original, player, is_left,
          left_player_position if is_left else right_player_position))
    return observations

  def _convert_side_observations(self, original, player, is_left, position):
    """_convert_observations for the players of one side."""
    count = (player.num_controlled_left_players() if is_left
             else player.num_controlled_right_players())
    if not count:
      return []
    observations = []
    copy_observation = not self._config['fast_mode']
    adopted = original if is_left or player.can_play_right(
    ) else observation_rotation.flip_observation(original, self._config)
    prefix = 'left' if is_left or not player.can_play_right() else 'right'
    controlled = adopted[prefix + '_agent_controlled_player']
    sticky = adopted[prefix + '_agent_sticky_actions']
    assert len(controlled) == len(sticky)
    designated = adopted[prefix + '_team_designated_player']
    # Every player on this side shares the same view of the world and differs
    # only in 'designated'/'active'/'sticky_actions'.  In fast mode the values
    # are shared references anyway, so build the common part once and
    # shallow-copy it -- with 22 controlled players the old per-player loop
    # over EXPOSED_OBSERVATIONS was 440 dict inserts per step.  Outside fast
    # mode each player must keep its own deep copy, so the base is rebuilt.
    base = None
    if not copy_observation:
      base = {v: adopted[v] for v in constants.EXPOSED_OBSERVATIONS}
      base['designated'] = designated
      # There is no frame for players on the right ATM.
      if is_left and 'frame' in original:
        base['frame'] = original['frame']
    for x in range(count):
      if base is not None:
        o = base.copy()
      else:
        o = {v: copy.deepcopy(adopted[v])
             for v in constants.EXPOSED_OBSERVATIONS}
        o['designated'] = designated
        if is_left and 'frame' in original:
          o['frame'] = original['frame']
      if position + x >= len(controlled):
        o['active'] = -1
        o['sticky_actions'] = []
      else:
        o['active'] = controlled[position + x]
        sticky_actions = sticky[position + x]
        o['sticky_actions'] = np.array(
            copy.deepcopy(sticky_actions) if copy_observation else
            sticky_actions, copy=copy_observation)
      observations.append(o)
    return observations

  def _action_to_list(self, a):
    if isinstance(a, np.ndarray):
      return a.tolist()
    if not isinstance(a, list):
      return [a]
    return a

  def _get_actions(self):
    obs = self._env.observation()
    left_actions = []
    right_actions = []
    left_player_position = 0
    right_player_position = 0
    for player in self._players:
      # A player that ignores its observations (the training agent, whose
      # action was already handed to it by set_action) does not need the
      # conversion, which for a 22-player match is the most expensive thing in
      # the step and would otherwise run twice -- once here on the pre-step
      # observation and once in observation() on the post-step one.
      if player.needs_observations():
        adopted_obs = self._convert_observations(obs, player,
                                                 left_player_position,
                                                 right_player_position)
        expected = len(adopted_obs)
      else:
        adopted_obs = None
        expected = player.num_controlled_players()
      left_player_position += player.num_controlled_left_players()
      right_player_position += player.num_controlled_right_players()
      a = self._action_to_list(player.take_action(adopted_obs))
      assert expected == len(
          a), 'Player provided {} actions instead of {}.'.format(len(a),
                                                                 expected)
      if not player.can_play_right():
        for x in range(player.num_controlled_right_players()):
          index = x + player.num_controlled_left_players()
          a[index] = observation_rotation.flip_single_action(
              a[index], self._config)
      left_actions.extend(a[:player.num_controlled_left_players()])
      right_actions.extend(a[player.num_controlled_left_players():])
    actions = left_actions + right_actions
    return actions

  def step(self, action):
    action = self._action_to_list(action)
    if self._agent:
      self._agent.set_action(action)
    else:
      assert len(
          action
      ) == 0, 'step() received {} actions, but no agent is playing.'.format(
          len(action))

    _, reward, done, info = self._env.step(self._get_actions())
    score_reward = reward
    if self._agent:
      reward = ([reward] * self._agent.num_controlled_left_players() +
                [-reward] * self._agent.num_controlled_right_players())
    self._cached_observation = None
    info['score_reward'] = score_reward
    return (self.observation(), np.array(reward, dtype=np.float32), done, info)

  def step_codes(self, codes):
    """step() for a fast-mode match played by its agent alone, given and
    giving only what training reads: takes the engine's own action codes (an
    int32 array, one per agent, the left team's first; the right team's
    directions already turned) and returns (score reward, done).  agent_views
    and match_state have what the match looks like then."""
    assert len(self._players) == 1 and self._agent
    _, reward, done, _ = self._env.step_codes(codes)
    self._cached_observation = None
    return reward, done

  def agent_views(self):
    """What observation() returns, built only as far as it is read."""
    if self._cached_observation:
      return self._cached_observation
    original = self._env.observation()
    lazy = isinstance(original, football_env_core.MatchObservation)
    return AgentViews([
        (count, functools.partial(_LeftViews, original, position)
         if lazy and is_left else
         functools.partial(self._convert_side_observations, original,
                           self._agent, is_left, position))
        for is_left, position, count in (
            (True, self._agent_left_position,
             self._agent.num_controlled_left_players()),
            (False, self._agent_right_position,
             self._agent.num_controlled_right_players())) if count])

  @property
  def match_state(self):
    """The latest observation as the engine wrote it (GameEnv.observe)."""
    return self._env.match_state

  def press(self, codes):
    """Send each agent an engine action code (negative: none) ahead of the
    next step's own."""
    self._env.press(codes)

  def reset(self):
    self._env.reset()
    for player in self._players:
      player.reset()
    self._cached_observation = None
    return self.observation()

  def observation(self):
    if not self._cached_observation:
      self._cached_observation = self._env.observation()
      if self._agent:
        self._cached_observation = self._convert_observations(
            self._cached_observation, self._agent,
            self._agent_left_position, self._agent_right_position)
    return self._cached_observation

  def write_dump(self, name):
    return self._env.write_dump(name)

  def close(self):
    self._env.close()

  def get_state(self, to_pickle={}):
    return self._env.get_state(to_pickle)

  def set_state(self, state):
    self._cached_observation = None
    return self._env.set_state(state)

  def tracker_setup(self, start, end):
    self._env.tracker_setup(start, end)

  def render(self, mode='human'):
    self._cached_observation = None
    return self._env.render(mode=mode)

  def disable_render(self):
    self._cached_observation = None
    return self._env.disable_render()
