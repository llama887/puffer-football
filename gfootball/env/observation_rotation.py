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


"""Rotate observation by 180 degrees.

Context: Agents are trained to play left to right.
If one needs the same agent play right to left, a simple way
is to rotate the observation by 180 degrees and pass this representation
to the agent.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from gfootball.env import football_action_set

import numpy as np


def rotate_3d_point(point):
  """Rotate 3d point around the center of the field.

  Args:
    points:  [x, y, z] point.

  Returns:
    The rotated points.
  """
  # This assumes the center of the field is the origin: (0, 0)
  return np.array([-point[0], -point[1], point[2]])


def rotate_points(points):
  """Rotate the points around the center of the field.

  Args:
    points:  Numpy array holding one or several points.

  Returns:
    The rotated points.
  """
  # This assumes the center of the field is the origin: (0, 0)
  return -points


_sticky_rotation_cache = {}


def sticky_rotation_permutation(config):
  """Index permutation that rotates a sticky-action bit vector.

  The permutation depends only on the action set, which is fixed for the whole
  run, but rotate_sticky_actions used to rederive it for all 22 players on
  every environment step -- each rederivation running flip_single_action ten
  times, and each of those chaining CoreAction comparisons.  Compute it once.
  """
  action_set_name = config['action_set']
  permutation = _sticky_rotation_cache.get(action_set_name)
  if permutation is None:
    sticky_actions = football_action_set.get_sticky_actions(config)
    position = {action: i for i, action in enumerate(sticky_actions)}
    permutation = tuple(
        position[flip_single_action(action, config)]
        for action in sticky_actions)
    _sticky_rotation_cache[action_set_name] = permutation
  return permutation


def rotate_sticky_actions(sticky_actions_state, config):
  """Rotate the sticky bits of directional actions.

  This is used to make a policy believe it is playing from left to right
  although it is actually playing from right to left.

  Args:
    sticky_actions_state: Array of bits corresponding to the active actions.
    config: config used by the environment

  Returns:
    Array of bits corresponding to the same active actions for a player
    who would play from the opposite side.
  """
  permutation = sticky_rotation_permutation(config)
  assert len(permutation) == len(sticky_actions_state), len(permutation)
  return [sticky_actions_state[i] for i in permutation]


def flip_team_observation(observation, result, config, from_team, to_team):
  """Rotates team-specific observations."""
  result['{}_team'.format(to_team)] = rotate_points(
      observation['{}_team'.format(from_team)])
  result['{}_team_direction'.format(to_team)] = rotate_points(
      observation['{}_team_direction'.format(from_team)])
  result['{}_team_tired_factor'.format(to_team)] = observation[
      '{}_team_tired_factor'.format(from_team)]
  result['{}_team_active'.format(to_team)] = observation[
      '{}_team_active'.format(from_team)]
  result['{}_team_yellow_card'.format(to_team)] = observation[
      '{}_team_yellow_card'.format(from_team)]
  result['{}_team_roles'.format(to_team)] = observation['{}_team_roles'.format(
      from_team)]
  result['{}_team_active'.format(to_team)] = observation[
      '{}_team_active'.format(from_team)]
  result['{}_team_designated_player'.format(to_team)] = observation[
      '{}_team_designated_player'.format(from_team)]
  if '{}_agent_controlled_player'.format(from_team) in observation:
    result['{}_agent_controlled_player'.format(to_team)] = observation[
        '{}_agent_controlled_player'.format(from_team)]
  if '{}_agent_sticky_actions'.format(from_team) in observation:
    source = observation['{}_agent_sticky_actions'.format(from_team)]
    # When the representation does not consume sticky actions the environment
    # hands us empty placeholders; there is nothing to rotate.
    result['{}_agent_sticky_actions'.format(to_team)] = (
        [rotate_sticky_actions(sticky, config) for sticky in source]
        if config['needs_sticky_actions'] else list(source))


def flip_observation(observation, config):
  """Observation corresponding to the field rotated by 180 degrees."""
  flipped_observation = {}
  flipped_observation['ball'] = rotate_3d_point(observation['ball'])
  flipped_observation['ball_direction'] = rotate_3d_point(
      observation['ball_direction'])
  flipped_observation['ball_rotation'] = observation['ball_rotation']
  flipped_observation['ball_owned_team'] = 1 - observation[
      'ball_owned_team'] if observation['ball_owned_team'] > -1 else -1
  flipped_observation['ball_owned_player'] = observation['ball_owned_player']
  flipped_observation['score'] = [
      observation['score'][1], observation['score'][0]
  ]
  flipped_observation['game_mode'] = observation['game_mode']
  flipped_observation['steps_left'] = observation['steps_left']
  flip_team_observation(observation, flipped_observation, config, 'left',
                        'right')
  flip_team_observation(observation, flipped_observation, config, 'right',
                        'left')
  return flipped_observation


# Opposite direction for every directional action; everything else rotates to
# itself.  A dict lookup rather than a chain of comparisons, because this runs
# once per controlled player per step.
_FLIPPED_ACTION = {
    football_action_set.action_left: football_action_set.action_right,
    football_action_set.action_top_left:
        football_action_set.action_bottom_right,
    football_action_set.action_top: football_action_set.action_bottom,
    football_action_set.action_top_right:
        football_action_set.action_bottom_left,
    football_action_set.action_right: football_action_set.action_left,
    football_action_set.action_bottom_right:
        football_action_set.action_top_left,
    football_action_set.action_bottom: football_action_set.action_top,
    football_action_set.action_bottom_left:
        football_action_set.action_top_right,
}
if football_action_set.DIRECTION16_SUPPORTED:
  # DIRECTION16_NAMES goes once round the circle, so the opposite of each is
  # four places on.
  _DIRECTIONS16 = [getattr(football_action_set, 'action_' + name)
                   for name in football_action_set.DIRECTION16_NAMES]
  _FLIPPED_ACTION.update(
      (action, _DIRECTIONS16[(i + 4) % 8])
      for i, action in enumerate(_DIRECTIONS16))


def flip_single_action(action, config):
  """Actions corresponding to the field rotated by 180 degrees."""
  action = football_action_set.named_action_from_action_set(
      football_action_set.get_action_set(config), action)
  return _FLIPPED_ACTION.get(action, action)


def flip_action(action, config):
  if isinstance(action, np.ndarray) or isinstance(action, list):
    return [flip_single_action(a, config) for a in action]
  return flip_single_action(action, config)
