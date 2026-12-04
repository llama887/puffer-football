# coding=utf-8
"""A scene given by the config, for the pitch-size tests.

gfootball/env/pitch_scale_test.py describes each scene it needs (where the
ball and every player start, on which pitch size) in the config value SCENE,
a dict:

  ball      (x, y) for SetBallPosition
  left      the left team's players, each (x, y, role, lazy); role is the
            suffix of an e_PlayerRole name ('GK', 'CB', 'CM', ...)
  right     the right team's, in its own frame like every scenario
  duration  game_duration in steps (default 400)
  and the flags offsides (True), end_on_score (False), end_on_out (False),
  magnet (True), second_half (never) of the scenario config.

The pitch size itself comes from the config value 'pitch_scale' like for any
scenario (gfootball/env/pitch.py).  The match is deterministic: the same
scene and actions play out the same way.
"""

from . import *

SCENE = 'pitch_test_scene'


def build_scenario(builder):
  scene = builder._config._values[SCENE]
  config = builder.config()
  config.game_duration = int(scene.get('duration', 400))
  config.deterministic = True
  config.offsides = bool(scene.get('offsides', True))
  config.end_episode_on_score = bool(scene.get('end_on_score', False))
  config.end_episode_on_out_of_play = bool(scene.get('end_on_out', False))
  config.use_magnet = bool(scene.get('magnet', True))
  if 'second_half' in scene:
    config.second_half = int(scene['second_half'])
  builder.SetBallPosition(*scene['ball'])
  for team, name in ((Team.e_Left, 'left'), (Team.e_Right, 'right')):
    builder.SetTeam(team)
    for x, y, role, lazy in scene[name]:
      builder.AddPlayer(
          x, y, getattr(libgame.e_PlayerRole, 'e_PlayerRole_' + role), lazy)
