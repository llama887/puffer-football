"""Checks that a pitch of any size plays as it should (gfootball/env/pitch.py).

What is expected is worked out here from the laws of the game and the
dimensions of the full-size pitch (the constants below), never read back from
the engine: where the lines of a pitch of scale s are, when a ball is out,
when it is a goal, where play restarts, where the penalty area ends, what the
observations say.  Scenes are laid out in metres (`_Pitch`) so that the same
physical situation can be put anywhere on a pitch of any size.

The engine has to be one built with pitch scaling (ENGINE_DIR); with an older
one every test here is skipped.
"""

import multiprocessing
import os
import subprocess
import sys

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from gfootball.env import config
from gfootball.env import entity_observation
from gfootball.env import football_action_set
from gfootball.env import football_env
from gfootball.env import pitch
from gfootball.env import puffer_env
from gfootball.env import wrappers
from gfootball.examples import train_puffer
from gfootball.scenarios.tests import pitch_scene

# The full-size pitch, in metres: half its length and width inside the lines,
# the lines' half width, the ball's radius, the goal, and the markings.
HALF_LENGTH = 55.0
HALF_WIDTH = 36.0
LINE = 0.06
BALL = 0.11
GOAL_HALF_WIDTH = 3.7
POST = 0.07
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_HALF_WIDTH = 20.15
PENALTY_SPOT = 11.0
# The distance the other team keeps from a free kick and a penalty (the
# radius of the centre circle and of the penalty arc).
KEEP_OFF = 9.15
# A keeper may handle the ball in his penalty area; the engine lets him just
# short of its lines (16.4 m out, 20.05 m to each side).
HANDS_DEPTH = 16.4
HANDS_HALF_WIDTH = 20.05
# A goal kick is taken from 92% of the way to the goal line.
GOAL_KICK = 0.92
# Metres in one observation unit along x and y, and in one unit of a
# scenario's player y at full size (FORMATION_Y_SCALE times half the width).
X_UNIT = 54.4
Y_UNIT = 83.6
PLAYER_Y_UNIT = 2.36 * HALF_WIDTH

# e_GameMode.
NORMAL, KICK_OFF, GOAL_KICK_MODE, FREE_KICK, CORNER, THROW_IN, PENALTY = range(7)

# (length, width) scales the tests play on: the full-size pitch, the sizes a
# curriculum would use, the smallest the engine plays, and one with different
# length and width scales.
SCALES = ((1.0, 1.0), (0.75, 0.75), (0.5, 0.5), (0.35, 0.35), (0.25, 0.25),
          (0.5, 0.75))
SMALLER = SCALES[1:]

ACTIONS = {str(action): index for index, action in enumerate(
    football_action_set.action_set_dict['default'])}
IDLE = ACTIONS['idle']


class _Pitch:
  """The pitch of scale (length, width), from the full-size dimensions."""

  def __init__(self, scale):
    self.scale = scale
    self.sx, self.sy = scale
    # The goal lines are at x = +-half_length, the touchlines at y =
    # +-half_width (metres, the middle of the line).
    self.half_length = HALF_LENGTH * self.sx
    self.half_width = HALF_WIDTH * self.sy
    # The ball is out when all of it is over all of the line.
    self.out_x = self.half_length + LINE + BALL
    self.out_y = self.half_width + LINE + BALL
    # The markings scale with the pitch.
    self.box_depth = PENALTY_AREA_DEPTH * self.sx
    self.box_half_width = PENALTY_AREA_HALF_WIDTH * self.sy
    self.penalty_spot_x = self.half_length - PENALTY_SPOT * self.sx
    # A distance with no direction scales with the smaller of the two.
    self.keep_off = KEEP_OFF * min(self.sx, self.sy)

  # Scenario coordinates of a point given in metres (x towards the right
  # goal, y as observed).  Scenario positions are relative to the pitch.
  def ball(self, x, y):
    return (x / (X_UNIT * self.sx), y / (Y_UNIT * self.sy))

  def left(self, x, y, role='CM', lazy=True):
    return (x / (HALF_LENGTH * self.sx), y / (PLAYER_Y_UNIT * self.sy), role,
            lazy)

  def right(self, x, y, role='CM', lazy=True):
    # The right team's players are given in its own, turned frame.
    return (-x / (HALF_LENGTH * self.sx), -y / (PLAYER_Y_UNIT * self.sy),
            role, lazy)


def _metres(view):
  """The ball (x, y, z) and both teams' (x, y) of a raw view, in metres."""
  ball = np.asarray(view['ball'], dtype=np.float64) * (X_UNIT, Y_UNIT, 1.0)
  left = np.asarray(view['left_team'], dtype=np.float64) * (X_UNIT, Y_UNIT)
  right = np.asarray(view['right_team'], dtype=np.float64) * (X_UNIT, Y_UNIT)
  return ball, left, right


def _runs(values):
  """[value, count] for each run of equal consecutive values."""
  runs = []
  for value in values:
    if runs and runs[-1][0] == value:
      runs[-1][1] += 1
    else:
      runs.append([value, 1])
  return runs


def _name(scale):
  return 'scale_{}x{}'.format(*scale).replace('.', '_')


def _named(scales):
  return [(_name(scale), scale) for scale in scales]


class _PitchTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not pitch.SUPPORTED:
      self.skipTest('needs an engine built with pitch scaling (ENGINE_DIR)')

  def _match(self, scale, scene=None, players='agent:left_players=1',
             physics=10, level='tests.pitch_scene', **values):
    """A match on a pitch of `scale` (None: the pitch size is not set at
    all), reset; `physics` engine frames (10 ms each) per step."""
    settings = {'level': level, 'players': [players], 'fast_mode': True}
    if scene is not None:
      settings[pitch_scene.SCENE] = scene
    if scale is not None:
      settings[pitch.PITCH_SCALE] = scale
    settings.update(values)
    env = football_env.FootballEnv(config.Config(settings))
    self._engine(env).game_config.physics_steps_per_frame = physics
    self.addCleanup(self._close, env)
    return env

  @staticmethod
  def _engine(env):
    return env._env._env  # pylint: disable=protected-access

  def _close(self, env):
    # Engines are reused by later matches: leave the default step length.
    if env._env._env is not None:  # pylint: disable=protected-access
      self._engine(env).game_config.physics_steps_per_frame = 10
    env.close()

  def _static_scene(self, p, ball, duration=400, **flags):
    """A ball at `ball` (metres) and four players who never move: a keeper
    on each goal line and one outfield player a side, far from the ball."""
    scene = {
        'ball': p.ball(*ball),
        'left': [p.left(-p.half_length, 0.0, 'GK'),
                 p.left(-0.5 * p.half_length, -0.5 * p.half_width)],
        'right': [p.right(p.half_length, 0.0, 'GK'),
                  p.right(0.5 * p.half_length, -0.5 * p.half_width)],
        'duration': duration,
        # Without the magnet the agent's own player stands still too.
        'magnet': False,
    }
    scene.update(flags)
    return scene


class ScaleSettingTest(_PitchTest):

  def test_scales_accepts_what_the_engine_plays(self):
    self.assertEqual(pitch.scales(None), (1.0, 1.0))
    self.assertEqual(pitch.scales(1), (1.0, 1.0))
    self.assertEqual(pitch.scales(0.5), (0.5, 0.5))
    self.assertEqual(pitch.scales((0.5, 0.75)), (0.5, 0.75))
    self.assertEqual(pitch.scales([pitch.SCALE_MIN, 1.0]),
                     (pitch.SCALE_MIN, 1.0))
    self.assertEqual((pitch.SCALE_MIN, pitch.SCALE_MAX), (0.25, 1.0))

  @parameterized.parameters(0.0, 0.2, 1.01, 2.0, -0.5, float('nan'),
                            ((0.5, 1.5),), ((0.1, 0.5),))
  def test_scales_rejects_the_rest(self, scale):
    with self.assertRaisesRegex(ValueError, 'scale'):
      pitch.scales(scale)

  def test_a_scenario_outside_the_range_is_refused_before_the_engine(self):
    p = _Pitch((1.0, 1.0))
    with self.assertRaisesRegex(ValueError, 'scale'):
      config.Config({'level': 'tests.pitch_scene', 'pitch_scale': 0.1,
                     pitch_scene.SCENE: self._static_scene(p, (0.0, 0.0))})

  def test_the_lines_in_observation_units(self):
    self.assertAlmostEqual(pitch.goal_line_x(), 55.0 / 54.4)
    self.assertAlmostEqual(pitch.touchline_y(), 36.0 / 83.6)
    self.assertAlmostEqual(pitch.goal_line_x(0.35), 0.35 * 55.0 / 54.4)
    self.assertAlmostEqual(pitch.touchline_y(0.5), 0.5 * 36.0 / 83.6)

  @parameterized.named_parameters(*_named(SCALES))
  def test_the_scenario_config_carries_the_scale(self, scale):
    p = _Pitch(scale)
    env = self._match(scale, self._static_scene(p, (0.0, 0.0)))
    scenario = env._config.ScenarioConfig()  # pylint: disable=protected-access
    # The engine keeps the scales as 32-bit floats.
    np.testing.assert_allclose(pitch.of(scenario), scale, rtol=1e-7)
    self.assertEqual(scenario.pitch_scale_x, np.float32(scale[0]))
    self.assertEqual(scenario.pitch_scale_y, np.float32(scale[1]))

  def test_a_number_scales_length_and_width_alike(self):
    p = _Pitch((0.5, 0.5))
    env = self._match(0.5, self._static_scene(p, (0.0, 0.0)))
    self.assertEqual(
        pitch.of(env._config.ScenarioConfig()),  # pylint: disable=protected-access
        (0.5, 0.5))

  def test_without_a_scale_the_pitch_is_full_size(self):
    p = _Pitch((1.0, 1.0))
    env = self._match(None, self._static_scene(p, (0.0, 0.0)))
    self.assertEqual(
        pitch.of(env._config.ScenarioConfig()),  # pylint: disable=protected-access
        (1.0, 1.0))


class StartPositionTest(_PitchTest):

  @parameterized.named_parameters(*_named(SCALES))
  def test_a_scenario_is_relative_to_the_pitch(self, scale):
    """Scenario positions are fractions of the pitch: x = 1 is the goal
    line and y = 0.42 (almost) the touchline at every size, for the players
    and for the ball; the observation gives them in full-pitch units."""
    sx, sy = scale
    left = [(-1.0, 0.0), (-0.5, 0.2), (1.0, 0.42), (0.3, -0.1)]
    right = [(-1.0, 0.0), (-0.4, -0.1), (0.25, 0.3)]
    scene = {
        'ball': (0.3, 0.1),
        'left': [(x, y, 'GK' if i == 0 else 'CM', True)
                 for i, (x, y) in enumerate(left)],
        'right': [(x, y, 'GK' if i == 0 else 'CM', True)
                  for i, (x, y) in enumerate(right)],
        'magnet': False,
    }
    env = self._match(scale, scene)
    view = env.reset()[0]
    # A player at scenario (x, y) stands x of the way to the goal line and
    # 2.36 y of the way to the touchline (0.42 * 2.36 = 0.99).
    expected_left = [(x * HALF_LENGTH * sx / X_UNIT,
                      y * PLAYER_Y_UNIT * sy / Y_UNIT) for x, y in left]
    # The right team's own frame is the left's turned half a turn.
    expected_right = [(-x * HALF_LENGTH * sx / X_UNIT,
                       -y * PLAYER_Y_UNIT * sy / Y_UNIT) for x, y in right]
    for _ in range(2):
      np.testing.assert_allclose(view['left_team'], expected_left, atol=2e-7)
      np.testing.assert_allclose(view['right_team'], expected_right,
                                 atol=2e-7)
      # The ball's scenario position is in full-pitch units times the scale.
      np.testing.assert_allclose(view['ball'][:2], (0.3 * sx, 0.1 * sy),
                                 atol=2e-7)
      # Nobody moves in this scene: the same after three seconds.
      for _ in range(30):
        view = env.step([IDLE])[0][0]
      self.assertEqual(view['game_mode'], NORMAL)

  @parameterized.named_parameters(*_named(SCALES))
  def test_the_corners_of_the_pitch(self, scale):
    """Players put on the four corners of the scenario frame stand at the
    goal lines, 2.36 * 0.42 = 99.12% of the way to the touchlines."""
    p = _Pitch(scale)
    corners = [(1.0, 0.42), (1.0, -0.42), (-1.0, 0.42), (-1.0, -0.42)]
    scene = {'ball': (0.0, 0.0),
             'left': [(-1.0, 0.0, 'GK', True)] + [
                 (x, y, 'CM', True) for x, y in corners],
             'right': [(-1.0, 0.0, 'GK', True)],
             'magnet': False}
    env = self._match(scale, scene)
    _, left, _ = _metres(env.reset()[0])
    for (x, y), position in zip(corners, left[1:]):
      self.assertAlmostEqual(position[0], x * p.half_length, delta=1e-4)
      self.assertAlmostEqual(position[1], y / 0.42 * 0.9912 * p.half_width,
                             delta=1e-4)


class OutOfPlayTest(_PitchTest):
  """A ball at rest a few millimetres inside the scaled line stays in play;
  the same ball a few millimetres outside is out at once."""

  MARGIN = 0.004

  def _modes(self, env, frames=150):
    view = env.reset()[0]
    modes = [view['game_mode']]
    for _ in range(frames):
      view = env.step([IDLE])[0][0]
      modes.append(view['game_mode'])
    return modes

  def _restart(self, env, mode):
    """Step on (0.1 s steps) until the set piece `mode` is placed, and
    return the ball there, in metres."""
    self._engine(env).game_config.physics_steps_per_frame = 10
    view = env.observation()[0]
    for _ in range(40):
      if view['game_mode'] == mode:
        break
      view = env.step([IDLE])[0][0]
    self.assertEqual(view['game_mode'], mode)
    return _metres(view)[0]

  @parameterized.named_parameters(
      *[(_name(scale) + ('_far' if side > 0 else '_near'), scale, side)
        for scale in SCALES for side in (1, -1)])
  def test_touchline(self, scale, side):
    p = _Pitch(scale)
    x = 0.2 * p.half_length
    inside = self._match(scale, self._static_scene(
        p, (x, side * (p.out_y - self.MARGIN))), physics=1)
    self.assertEqual(_runs(self._modes(inside)), [[NORMAL, 151]])
    outside = self._match(scale, self._static_scene(
        p, (x, side * (p.out_y + self.MARGIN))), physics=1)
    modes = _runs(self._modes(outside))
    # Called within the 0.4 s the referee gives a restart to settle.
    self.assertEqual([mode for mode, _ in modes], [NORMAL, THROW_IN])
    self.assertLessEqual(modes[0][1], 42)

  @parameterized.named_parameters(
      *[(_name(scale) + ('_right' if side > 0 else '_left'), scale, side)
        for scale in SCALES for side in (1, -1)])
  def test_goal_line(self, scale, side):
    """Beside the goal: 2 m outside a post, which is where it is on the
    full-size pitch (the goal does not shrink)."""
    p = _Pitch(scale)
    y = GOAL_HALF_WIDTH + 2.0
    inside = self._match(scale, self._static_scene(
        p, (side * (p.out_x - self.MARGIN), y)), physics=1)
    self.assertEqual(_runs(self._modes(inside)), [[NORMAL, 151]])
    outside = self._match(scale, self._static_scene(
        p, (side * (p.out_x + self.MARGIN), y)), physics=1)
    modes = _runs(self._modes(outside))
    # Nobody has touched the ball, which counts as the left team's: over
    # the right goal line it is a goal kick, over its own a corner.
    restart = GOAL_KICK_MODE if side > 0 else CORNER
    self.assertEqual([mode for mode, _ in modes], [NORMAL, restart])
    self.assertLessEqual(modes[0][1], 3)
    ball = self._restart(outside, restart)
    if side > 0:
      # The goal kick: 92% of the way to the goal line, in the middle.
      np.testing.assert_allclose(
          ball[:2], (GOAL_KICK * p.half_length, 0.0), atol=1e-4)
    else:
      # The corner: where the goal line meets the touchline on the ball's
      # side.
      np.testing.assert_allclose(
          ball[:2], (-p.half_length, p.half_width), atol=1e-4)

  @parameterized.named_parameters(*_named(SCALES))
  def test_throw_in_is_taken_from_the_touchline(self, scale):
    p = _Pitch(scale)
    x = 0.3 * p.half_length
    env = self._match(scale, self._static_scene(
        p, (x, p.out_y + self.MARGIN)))
    view = env.reset()[0]
    for _ in range(12):
      if view['game_mode'] == THROW_IN:
        break
      view = env.step([IDLE])[0][0]
    self.assertEqual(view['game_mode'], THROW_IN)
    ball, left, right = _metres(view)
    # The ball is in the taker's hands, level with where it went out, and
    # the taker stands on the line.
    players = np.concatenate([left, right])
    taker = players[np.argmin(np.hypot(*(players - ball[:2]).T))]
    self.assertAlmostEqual(ball[0], x, delta=0.8)
    self.assertAlmostEqual(taker[1], p.half_width, delta=0.6)
    self.assertAlmostEqual(taker[0], x, delta=0.8)


class GoalTest(_PitchTest):
  """An attacker walks the ball straight into the goal from 4 m out."""

  def _attack(self, scale, y):
    p = _Pitch(scale)
    start = p.half_length - 4.0
    scene = {
        'ball': p.ball(start, y),
        'left': [p.left(-p.half_length, 0.0, 'GK'),
                 p.left(start - 1.2, y, 'CF', lazy=False)],
        # The other keeper is out of the way, at a corner.
        'right': [p.right(-p.half_length, -p.half_width, 'GK')],
        'duration': 4000,
    }
    env = self._match(scale, scene, physics=1)
    view = env.reset()[0]
    xs, ys, scores, modes = [], [], [], []
    for _ in range(400):
      view = env.step([ACTIONS['right']])[0][0]
      ball = _metres(view)[0]
      xs.append(ball[0])
      ys.append(ball[1])
      scores.append(view['score'][0])
      modes.append(view['game_mode'])
      if scores[-1] or modes[-1] != NORMAL:
        break
    return p, np.asarray(xs), np.asarray(ys), scores, modes

  @parameterized.named_parameters(
      *[('{}_y{}'.format(_name(scale), index), scale, y)
        for scale in SCALES for index, y in enumerate((0.0, 3.3, -3.3))])
  def test_goal_when_the_ball_is_over_the_goal_line(self, scale, y):
    """Between the posts (3.7 m either side of the middle, on every pitch):
    a goal, counted as the whole ball crosses the whole line."""
    p, xs, ys, scores, _ = self._attack(scale, y)
    self.assertEqual(scores[-1], 1)
    frame = len(scores) - 1
    # No goal while the ball was short of the line; the goal shows within
    # three frames (30 ms, ~15 cm of travel) of the ball being over it.
    self.assertLessEqual(xs[frame - 3], p.out_x)
    self.assertGreater(xs[frame], p.out_x)
    self.assertLess(xs[frame] - xs[frame - 3], 0.25)
    np.testing.assert_allclose(ys, y, atol=0.05)

  @parameterized.named_parameters(
      *[('{}_y{}'.format(_name(scale), index), scale, y)
        for scale in SCALES for index, y in enumerate((4.4, -4.4))])
  def test_no_goal_outside_the_posts(self, scale, y):
    """0.7 m outside a post: over the same line, but a goal kick."""
    p, xs, ys, scores, modes = self._attack(scale, y)
    self.assertEqual(scores[-1], 0)
    self.assertEqual(modes[-1], GOAL_KICK_MODE)
    self.assertGreater(xs[-2], p.out_x)
    np.testing.assert_allclose(ys[:-1], y, atol=0.05)

  def test_the_same_approach_is_the_same_play_on_every_pitch(self):
    """The goal, the ball and the players do not scale, so the last metres
    before the goal play out identically wherever the goal line is: the
    ball's path relative to the goal line is the same to a tenth of a
    millimetre, and the goal comes on the same frame."""
    reference = None
    for scale in SCALES:
      p, xs, _, scores, _ = self._attack(scale, 1.5)
      relative = xs - p.half_length
      if reference is None:
        reference = relative
        continue
      self.assertLen(relative, len(reference))
      np.testing.assert_allclose(relative, reference, atol=1e-4)

  @parameterized.named_parameters(*_named(SCALES))
  def test_kick_off_after_a_goal_is_from_the_centre(self, scale):
    p = _Pitch(scale)
    start = p.half_length - 4.0
    scene = {
        'ball': p.ball(start, 0.0),
        'left': [p.left(-p.half_length, 0.0, 'GK'),
                 p.left(start - 1.2, 0.0, 'CF', lazy=False)],
        'right': [p.right(-p.half_length, -p.half_width, 'GK'),
                  p.right(0.4 * p.half_length, 0.3 * p.half_width)],
        'duration': 400,
    }
    env = self._match(scale, scene)
    view = env.reset()[0]
    for _ in range(40):
      view = env.step([ACTIONS['right']])[0][0]
      if view['score'][0]:
        break
    self.assertEqual(view['score'], [1, 0])
    # The frame of the goal still has the ball in the net; within three
    # seconds it is back on the centre spot for the kick-off.
    self.assertGreater(_metres(view)[0][0], p.half_length)
    for _ in range(30):
      view = env.step([IDLE])[0][0]
      ball = _metres(view)[0]
      if abs(ball[0]) < 0.5 * p.half_length:
        break
    np.testing.assert_allclose(ball[:2], (0.0, 0.0), atol=0.05)
    self.assertEqual(view['score'], [1, 0])


class PenaltyAreaTest(_PitchTest):
  """A defender slides through an attacker standing between him and the
  ball.  Inside the defender's penalty area that is a penalty, taken from
  the penalty spot; outside it is a free kick where it happened.  The area
  and the spot scale with the pitch."""

  def _foul(self, scale, depth, lateral):
    """The foul `depth` metres from the left goal line and `lateral` from
    the middle; returns the pitch and the first view of the restart the
    referee gives (the last view of the episode if he gives none)."""
    p = _Pitch(scale)
    x = -p.half_length + depth
    scene = {
        'ball': p.ball(x - 0.67, lateral),
        # Their keeper waits by the far touchline, out of the play.
        'left': [p.left(-p.half_length,
                        (-0.9 if lateral >= 0 else 0.9) * p.half_width, 'GK'),
                 p.left(x + 0.55, lateral, 'RM')],
        'right': [p.right(p.half_length, 0.0, 'GK'),
                  p.right(x, lateral, 'RM')],
        'duration': 30,
    }
    env = self._match(scale, scene)
    view = env.reset()[0]
    done = False
    while not done and view['game_mode'] == NORMAL:
      views, _, done, _ = env.step([ACTIONS['sliding']])
      view = views[0]
    return p, view

  @parameterized.named_parameters(*_named(SCALES))
  def test_inside_the_area_it_is_a_penalty_from_the_spot(self, scale):
    p = _Pitch(scale)
    for depth, lateral in ((0.5 * p.box_depth, 0.0),
                           (p.box_depth - 2.0, 0.0),
                           (0.5 * p.box_depth, p.box_half_width - 2.0),
                           (0.5 * p.box_depth, -(p.box_half_width - 2.0))):
      _, view = self._foul(scale, depth, lateral)
      self.assertEqual(view['game_mode'], PENALTY, (depth, lateral))
      ball, left, right = _metres(view)
      np.testing.assert_allclose(ball[:2], (-p.penalty_spot_x, 0.0),
                                 atol=1e-3, err_msg=str((depth, lateral)))
      # The keeper on his line (2% of the half length off it), the taker
      # 3 m behind the ball, and the one who fouled outside the area (by
      # half a metre) and the penalty arc.
      np.testing.assert_allclose(left[0], (-0.98 * p.half_length, 0.0),
                                 atol=0.02)
      np.testing.assert_allclose(right[1], (-p.penalty_spot_x + 3.0, 0.0),
                                 atol=0.05)
      self.assertGreaterEqual(
          left[1][0], -(p.half_length - p.box_depth - 0.5) - 0.02)
      self.assertGreaterEqual(np.hypot(*(left[1] - ball[:2])),
                              p.keep_off + 0.5 - 0.02)

  @parameterized.named_parameters(*_named(SCALES))
  def test_outside_the_area_it_is_a_free_kick_on_the_spot(self, scale):
    p = _Pitch(scale)
    for depth, lateral in ((p.box_depth + 2.0, 0.0),
                           (0.5 * p.box_depth, p.box_half_width + 2.0),
                           (0.5 * p.box_depth, -(p.box_half_width + 2.0))):
      _, view = self._foul(scale, depth, lateral)
      self.assertEqual(view['game_mode'], FREE_KICK, (depth, lateral))
      ball = _metres(view)[0]
      # Where the attacker stood (the free kick is not moved to the spot).
      np.testing.assert_allclose(
          ball[:2], (-p.half_length + depth, lateral), atol=1.5,
          err_msg=str((depth, lateral)))
      # The defender is the wall: between the ball and the middle of his
      # goal, exactly the scaled 9.15 m from the ball.
      _, left, _ = _metres(view)
      wall = left[1] - ball[:2]
      self.assertAlmostEqual(np.hypot(*wall), p.keep_off, delta=0.05,
                             msg=str((depth, lateral)))
      to_goal = np.array([-p.half_length, 0.0]) - ball[:2]
      self.assertGreater(
          np.dot(wall, to_goal) / (np.hypot(*wall) * np.hypot(*to_goal)),
          0.98, (depth, lateral))


class OffsideTest(_PitchTest):
  """A long pass to a team-mate standing 2 m beyond the second-last
  defender is offside; to one 2 m short of him it is not.  The defenders'
  line is put the same share of the way down each pitch."""

  def _pass(self, scale, beyond):
    p = _Pitch(scale)
    line = 0.5 * p.half_length
    scene = {
        # As in tests/offside_test.py: the passer (the team's keeper, up
        # the pitch) a few steps behind the ball, one team-mate ahead.
        'ball': p.ball(0.0, 0.0),
        'left': [p.left(-2.75, 0.0, 'GK', lazy=False),
                 p.left(line + beyond, 0.0, 'RM', lazy=False)],
        # Their keeper is off his line, level with their one defender: the
        # two of them are the last two, both on `line`.
        'right': [p.right(line, 0.6 * p.half_width, 'GK'),
                  p.right(line, -0.6 * p.half_width, 'CB')],
        'duration': 80,
    }
    env = self._match(scale, scene, players='agent:left_players=1')
    view = env.reset()[0]
    views = [view]
    view = env.step([ACTIONS['long_pass']])[0][0]
    done = False
    while not done:
      views.append(view)
      result, _, done, _ = env.step([IDLE])
      view = result[0]
    views.append(view)
    return p, line, views

  @parameterized.named_parameters(*_named(SCALES))
  def test_beyond_the_second_last_defender_is_offside(self, scale):
    p, line, views = self._pass(scale, 2.0)
    modes = [view['game_mode'] for view in views]
    self.assertIn(FREE_KICK, modes, _runs(modes))
    view = views[modes.index(FREE_KICK)]
    ball = _metres(view)[0]
    # The free kick is where the offside player played the ball: he came
    # a few steps back from where he stood to meet the pass.
    self.assertAlmostEqual(ball[0], line + 2.0, delta=4.0)
    self.assertAlmostEqual(ball[1], 0.0, delta=2.5)
    # The team that was offside keeps its distance from the free kick.
    _, left, _ = _metres(view)
    distances = np.hypot(*(left - ball[:2]).T)
    self.assertGreaterEqual(distances.min(), p.keep_off - 0.05)

  @parameterized.named_parameters(*_named(SCALES))
  def test_level_with_the_defenders_is_onside(self, scale):
    _, line, views = self._pass(scale, -2.0)
    modes = [view['game_mode'] for view in views]
    self.assertNotIn(FREE_KICK, modes, _runs(modes))
    # The pass was made and reached him: he has the ball near the line.
    received = [view for view in views
                if view['ball_owned_team'] == 0 and
                view['ball_owned_player'] == 1]
    self.assertTrue(received)
    self.assertGreater(_metres(received[0])[0][0], line - 8.0)


class BuiltInAITest(_PitchTest):
  """Two teams of the engine's own AI play 80 seconds on each pitch."""

  STEPS = 800

  def _play(self, scale, level, seed):
    env = self._match(
        scale, level=level, action_set='v2', game_engine_random_seed=seed,
        players='agent:left_players=11,right_players=11')
    names = [str(action) for action in football_action_set.get_action_set(
        env._config)]  # pylint: disable=protected-access
    builtin = [names.index('builtin_ai')] * 22
    env.reset()
    frames = []
    for _ in range(self.STEPS):
      views, _, done, _ = env.step(builtin)
      frames.append(views[0])
      if done:
        env.reset()
    return frames

  @parameterized.named_parameters(
      *[('{}_{}'.format(_name(scale), level.split('_')[-2]), scale, level,
         seed)
        for scale in SCALES
        for level, seed in (('11_vs_11_easy_stochastic', 3),
                            ('11_vs_11_hard_stochastic', 4))])
  def test_teams_and_keepers_keep_their_shape(self, scale, level, seed):
    p = _Pitch(scale)
    frames = self._play(scale, level, seed)
    modes = np.asarray([view['game_mode'] for view in frames])
    in_play = [view for view in frames if view['game_mode'] == NORMAL]
    # The match is played, not stuck in restarts.
    self.assertGreater(len(in_play), 0.8 * self.STEPS)
    for mode in (GOAL_KICK_MODE, FREE_KICK, CORNER, THROW_IN, PENALTY):
      # No restart hangs: the longest wait for one is under 6 seconds.
      longest = max([count for value, count in _runs(modes) if value == mode],
                    default=0)
      self.assertLess(longest, 60, mode)

    beyond = []
    keeper_in_area = np.zeros(2)
    keeper_depth = [[], []]
    centroid = [[], []]
    held = held_in_area = 0
    for view in in_play:
      ball, left, right = _metres(view)
      owner = int(view['ball_owned_team'])
      if owner >= 0 and int(view['ball_owned_player']) == 0 and ball[2] > 0.7:
        # A keeper has the ball off the ground: in his hands.
        own = -1.0 if owner == 0 else 1.0
        held += 1
        held_in_area += (
            p.half_length - own * ball[0] < p.box_depth + 1.0 and
            abs(ball[1]) < p.box_half_width + 1.0)
      players = np.concatenate([left, right])
      beyond.append(max((np.abs(players[:, 0]) - p.half_length).max(),
                        (np.abs(players[:, 1]) - p.half_width).max()))
      for team, (players, own) in enumerate(((left, -1.0), (right, 1.0))):
        keeper = players[0]
        # How far the keeper is from his own goal line.
        depth = p.half_length - own * keeper[0]
        keeper_depth[team].append(depth)
        keeper_in_area[team] += (depth < p.box_depth + 0.5 and
                                 abs(keeper[1]) < p.box_half_width + 0.5)
        centroid[team].append(players[1:].mean(axis=0))
    # Players stay on the pitch: nobody more than a braking distance
    # beyond a line.
    self.assertLess(max(beyond), 3.0)
    # A keeper handles the ball in his own penalty area only.
    self.assertGreaterEqual(held_in_area, 0.95 * held)
    for team in (0, 1):
      # The keeper keeps to his penalty area, a tenth to a quarter of the
      # way up his half on average, as on the full-size pitch.
      self.assertGreater(keeper_in_area[team] / len(in_play), 0.95)
      share = np.mean(keeper_depth[team]) / p.half_length
      self.assertBetween(share, 0.05, 0.25)
      # The outfield players' centre is around the middle of the pitch on
      # average and never camped on a goal line or a touchline.
      centres = np.asarray(centroid[team])
      self.assertLess(abs(centres[:, 0].mean()), 0.5 * p.half_length)
      self.assertLess(abs(centres[:, 1].mean()), 0.3 * p.half_width)
      self.assertLess(np.percentile(np.abs(centres[:, 0]), 90),
                      0.8 * p.half_length)
      self.assertLess(np.percentile(np.abs(centres[:, 1]), 90),
                      0.6 * p.half_width)

  @parameterized.named_parameters(*_named(SCALES))
  def test_the_ball_in_play_is_inside_the_lines(self, scale):
    """A ball over a line is out of play by the next engine frame or two:
    in play it is never further out than it travels in 25 ms, except in
    the 0.4 s the referee gives a restart to settle."""
    p = _Pitch(scale)
    frames = self._play(scale, '11_vs_11_easy_stochastic', 5)
    since_restart = 100
    checked = 0
    for previous, view in zip(frames, frames[1:]):
      if view['game_mode'] != NORMAL:
        since_restart = 0
        continue
      since_restart += 1
      if since_restart <= 5 or previous['game_mode'] != NORMAL:
        continue
      ball = _metres(view)[0]
      before = _metres(previous)[0]
      travel = np.hypot(*(ball[:2] - before[:2]))
      allowed = 0.25 * travel + 0.02
      self.assertLessEqual(abs(ball[0]) - p.out_x, allowed)
      self.assertLessEqual(abs(ball[1]) - p.out_y, allowed)
      checked += 1
    self.assertGreater(checked, 0.6 * self.STEPS)

  @parameterized.named_parameters(*_named(SCALES))
  def test_random_play_is_the_same_twice_and_stays_on_the_pitch(self, scale):
    """22 agents pressing random buttons: the match runs, is the same when
    played again (the engine is deterministic on any pitch), and nobody
    ends far outside the lines."""
    p = _Pitch(scale)
    actions = np.random.RandomState(11).randint(0, 19, size=(300, 22))

    def play():
      env = self._match(
          scale, level='11_vs_11_stochastic', game_engine_random_seed=9,
          players='agent:left_players=11,right_players=11')
      env.reset()
      trace = []
      for step in actions:
        views, _, done, _ = env.step(list(step))
        view = views[0]
        trace.append(np.concatenate([
            view['ball'], np.ravel(view['left_team']),
            np.ravel(view['right_team']), [view['game_mode']],
            view['score']]))
        if done:
          env.reset()
      self._close(env)
      return np.asarray(trace)

    first = play()
    np.testing.assert_array_equal(play(), first)
    players = first[:, 3:47].reshape(len(first), 22, 2) * (X_UNIT, Y_UNIT)
    self.assertLess((np.abs(players[..., 0]) - p.half_length).max(), 6.0)
    self.assertLess((np.abs(players[..., 1]) - p.half_width).max(), 6.0)


class KeeperHandsTest(_PitchTest):
  """A still ball a step in front of a keeper, an opponent close by: the
  keeper picks it up if it lies in his penalty area (which scales with the
  pitch); outside it he may only use his feet, so he takes it up only
  once it is back inside."""

  def _fetch(self, scale, depth, lateral):
    """For a ball `depth` from the left keeper's goal line and `lateral`
    from the middle: where the ball is (depth, lateral) when the keeper
    first has it in his hands, or None if he never does."""
    p = _Pitch(scale)
    scene = {
        'ball': p.ball(-p.half_length + depth, lateral),
        # The keeper starts a metre behind the ball, wherever that is.
        'left': [p.left(-p.half_length + depth - 1.0, lateral, 'GK',
                        lazy=False)],
        # An opponent stands 2.5 m beyond the ball, so the keeper is not
        # alone with it (alone, he plays it with his feet anywhere).
        'right': [p.right(p.half_length, 0.0, 'GK'),
                  p.right(-p.half_length + depth + 2.5, lateral, 'CF')],
        'duration': 200,
        # The agent's player, that opponent, stands still.
        'magnet': False,
    }
    env = self._match(scale, scene, players='agent:right_players=1')
    view = env.reset()[0]
    for _ in range(200):
      view = env.step([IDLE])[0][0]
      if view['game_mode'] != NORMAL:
        # The ball went out: what follows is a restart (a throw-in is in
        # the hands too), not the keeper handling the ball in play.
        return None
      # The agent is on the right team: its view is turned half a turn,
      # and the other team is its 'right_team'.
      ball = _metres(view)[0]
      if (view['ball_owned_team'] == 1 and view['ball_owned_player'] == 0
          and ball[2] > 0.7):
        return p.half_length - ball[0], -ball[1]
    return None

  @parameterized.named_parameters(*_named(SCALES))
  def test_hands_inside_the_area_feet_outside(self, scale):
    p = _Pitch(scale)
    depth = HANDS_DEPTH * p.sx
    half_width = HANDS_HALF_WIDTH * p.sy
    def in_area(taken):
      return (taken[0] <= depth + 1.0 and abs(taken[1]) <= half_width + 1.0)

    # Inside his area he takes the ball up, about where it lay.
    for where in ((depth - 1.5, 0.0), (0.6 * depth, half_width - 1.5),
                  (0.6 * depth, -(half_width - 1.5))):
      taken = self._fetch(scale, *where)
      self.assertIsNotNone(taken, where)
      self.assertTrue(in_area(taken), (where, taken))
      self.assertLess(np.hypot(taken[0] - where[0], taken[1] - where[1]),
                      2.5, (where, taken))
    # Outside it he does not, unless he first brings it inside.
    for where in ((depth + 1.5, 0.0), (0.6 * depth, half_width + 1.5),
                  (0.6 * depth, -(half_width + 1.5))):
      taken = self._fetch(scale, *where)
      if taken is not None:
        self.assertTrue(in_area(taken), (where, taken))


class ObservationTest(_PitchTest):

  def test_entity_landmarks_follow_the_pitch(self):
    """The context block's goals and touchlines are the pitch's own, in the
    units of every other feature; nothing else in a row changes."""
    rng = np.random.RandomState(0)
    positions = np.stack([rng.uniform(-0.3, 0.3, 22),
                          rng.uniform(-0.1, 0.1, 22)], axis=1)
    views = []
    for agent in range(22):
      own = positions[:11] if agent < 11 else -positions[11:]
      other = positions[11:] if agent < 11 else -positions[:11]
      views.append({
          'left_team': own.astype(np.float32),
          'left_team_direction': np.zeros((11, 2), np.float32),
          'left_team_roles': np.array([0] + [1] * 10),
          'left_team_tired_factor': np.zeros(11),
          'right_team': other.astype(np.float32),
          'right_team_direction': np.zeros((11, 2), np.float32),
          'right_team_roles': np.array([0] + [1] * 10),
          'right_team_tired_factor': np.zeros(11),
          'ball': np.array([0.05, 0.02, 0.2], np.float32),
          'ball_direction': np.zeros(3, np.float32),
          'ball_owned_team': -1, 'ball_owned_player': -1,
          'game_mode': 0, 'steps_left': 100, 'active': agent % 11})
    sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)
    full = entity_observation.build(views, sticky)
    np.testing.assert_array_equal(
        full, entity_observation.build(views, sticky, pitch_scale=(1.0, 1.0)))
    context = entity_observation.CONTEXT_FEATURE_INDEX
    landmarks = np.zeros(entity_observation.SIZE, dtype=bool)
    landmarks[context['attacked_goal']:context['touchlines'] + 2] = True
    for scale in SMALLER:
      sx, sy = scale
      rows = entity_observation.build(views, sticky, pitch_scale=scale)
      np.testing.assert_array_equal(rows[:, ~landmarks], full[:, ~landmarks])
      for agent in range(22):
        x, y = views[agent]['left_team'][agent % 11]
        # Offsets are over the full pitch's length 2 and width 0.84; the
        # goals are at x = +-sx and the touchlines at y = +-0.42 sy.
        expected = [(sx - x) / 2.0, (0.0 - y) / 0.84,
                    (-sx - x) / 2.0, (0.0 - y) / 0.84,
                    (0.42 * sy - y) / 0.84, (-0.42 * sy - y) / 0.84]
        np.testing.assert_allclose(rows[agent, landmarks], expected,
                                   atol=1e-6)

  def test_ball_potential_measures_to_the_goal_of_the_pitch(self):
    ratio = Y_UNIT / X_UNIT
    self.assertAlmostEqual(puffer_env.ball_potential(0.2, 0.1, 2.0),
                           2.0 * (1.0 - np.hypot(0.8, 0.1 * ratio)))
    self.assertAlmostEqual(
        puffer_env.ball_potential(0.2, 0.1, 2.0, goal=0.5),
        2.0 * (1.0 - np.hypot(0.3, 0.1 * ratio)))
    # In the goal mouth of a half-length pitch: the highest potential.
    self.assertAlmostEqual(puffer_env.ball_potential(0.5, 0.0, 1.0, goal=0.5),
                           1.0)

  @parameterized.named_parameters(*_named(SMALLER))
  def test_simple115_keeps_the_raw_units(self, scale):
    p = _Pitch(scale)
    ball = (0.4 * p.half_length, -0.3 * p.half_width)
    env = self._match(scale, self._static_scene(p, ball))
    views = env.reset()
    frame = wrappers.Simple115StateWrapper.convert_observation(views, True)[0]
    np.testing.assert_allclose(frame[88:90], (ball[0] / X_UNIT,
                                              ball[1] / Y_UNIT), atol=1e-6)
    np.testing.assert_allclose(frame[0:2], (-p.half_length / X_UNIT, 0.0),
                               atol=1e-6)

  @parameterized.named_parameters(*_named(SMALLER))
  def test_puffer_env_rows_and_scene_on_a_smaller_pitch(self, scale):
    sx, sy = scale
    env = puffer_env.FootballPufferEnv(
        seed=3, observation='entities', frame_stack=1, pitch_scale=scale)
    self.addCleanup(env.close)
    env.reset(3)
    views = env._raw_views  # pylint: disable=protected-access
    scenario = env._engine.unwrapped._config.ScenarioConfig()  # pylint: disable=protected-access
    np.testing.assert_allclose(pitch.of(scenario), scale, rtol=1e-7)
    # The scene is on the pitch: everybody inside the lines.
    _, left, right = _metres(views[0])
    players = np.concatenate([left, right])
    self.assertLessEqual(np.abs(players[:, 0]).max(),
                         HALF_LENGTH * sx + 1e-3)
    self.assertLessEqual(np.abs(players[:, 1]).max(), HALF_WIDTH * sy + 1e-3)
    # No two outfield players start on top of each other: a body's width
    # (the scenario's 0.025 of the full pitch, 1.3 m) between any two.
    outfield = np.concatenate([left[1:], right[1:]])
    gaps = np.hypot(*(outfield[:, None] - outfield[None]).transpose(2, 0, 1))
    self.assertGreater(gaps[np.triu_indices(len(outfield), 1)].min(), 0.9)
    # The rows the policy reads: this pitch's goals and touchlines.
    context = entity_observation.CONTEXT_FEATURE_INDEX
    for agent in range(22):
      view = views[agent]
      row = env.observations[agent]
      if not row.any():
        continue
      x, y = view['left_team'][view['active']]
      np.testing.assert_allclose(
          row[context['attacked_goal']:context['touchlines'] + 2],
          [(sx - x) / 2.0, (0.0 - y) / 0.84, (-sx - x) / 2.0,
           (0.0 - y) / 0.84, (0.42 * sy - y) / 0.84,
           (-0.42 * sy - y) / 0.84], atol=1e-6)

  def test_puffer_env_scene_shrinks_with_the_pitch(self):
    """The ADR scene of a seed on a half-size pitch is the full-size scene
    at half the coordinates: ball, keepers, and every outfield player the
    wider gap between bodies did not move."""
    full = puffer_env.FootballPufferEnv(seed=5, observation='entities',
                                        frame_stack=1)
    self.addCleanup(full.close)
    small = puffer_env.FootballPufferEnv(seed=5, observation='entities',
                                         frame_stack=1, pitch_scale=0.5)
    self.addCleanup(small.close)
    full.reset(5)
    small.reset(5)
    a = full._raw_views[0]  # pylint: disable=protected-access
    b = small._raw_views[0]  # pylint: disable=protected-access
    np.testing.assert_allclose(np.asarray(b['ball'][:2]),
                               0.5 * np.asarray(a['ball'][:2]), atol=1e-6)
    same = 0
    for team in ('left_team', 'right_team'):
      np.testing.assert_allclose(b[team][0], 0.5 * a[team][0], atol=1e-6)
      same += int(np.isclose(b[team], 0.5 * a[team], atol=1e-6).all(
          axis=1).sum())
    self.assertGreaterEqual(same, 16)


class PufferEnvTest(_PitchTest):

  def _finish_episode(self, env, rng):
    for _ in range(800):
      _, _, terminals, _, infos = env.step(
          rng.randint(0, env.single_action_space.n, size=22))
      if terminals.any():
        return infos[0]
    self.fail('the episode did not end')

  def test_shared_scale_is_read_at_every_reset(self):
    """A curriculum writes the scale into shared memory; each episode is
    played on the size it found at its reset and reports it."""
    shared = multiprocessing.RawValue('d', 0.5)
    env = puffer_env.FootballPufferEnv(
        seed=1, observation='entities', frame_stack=1, pitch_scale=shared)
    self.addCleanup(env.close)
    rng = np.random.RandomState(0)
    env.reset(1)
    scenario = lambda: env._engine.unwrapped._config.ScenarioConfig()  # pylint: disable=protected-access
    self.assertEqual(pitch.of(scenario()), (0.5, 0.5))
    shared.value = 0.75
    info = self._finish_episode(env, rng)
    self.assertEqual((info['pitch_length_scale'], info['pitch_width_scale']),
                     (0.5, 0.5))
    self.assertEqual(pitch.of(scenario()), (0.75, 0.75))
    shared.value = 1.0
    info = self._finish_episode(env, rng)
    self.assertEqual(info['pitch_length_scale'], 0.75)
    self.assertEqual(pitch.of(scenario()), (1.0, 1.0))

  def test_env_workers_read_the_shared_scale(self):
    """The trainer's env workers are separate processes: a scale the
    trainer writes reaches them, and the episodes they start afterwards
    are played on it."""
    shared = multiprocessing.RawValue('d', 0.5)
    vecenv = puffer_env.make_vector_env(
        num_workers=2, envs_per_worker=1, seed=3, observation='entities',
        frame_stack=1, pitch_scale=shared)
    self.addCleanup(vecenv.close)
    rng = np.random.RandomState(0)
    vecenv.reset(seed=3)

    def finished(count):
      scales = []
      for _ in range(4000):
        actions = rng.randint(0, vecenv.single_action_space.n,
                              size=vecenv.num_agents)
        infos = vecenv.step(actions)[-1]
        scales.extend(info['pitch_length_scale'] for info in infos
                      if 'pitch_length_scale' in info)
        if len(scales) >= count:
          return scales
      self.fail('episodes did not end')

    self.assertEqual(set(finished(2)), {0.5})
    shared.value = 0.75
    # Episodes already under way finish on the old size; every worker's
    # later ones are on the new.
    later = finished(8)
    self.assertEqual(set(later[-4:]), {0.75})

  def test_without_the_option_nothing_about_the_pitch_is_reported(self):
    env = puffer_env.FootballPufferEnv(seed=1, observation='entities',
                                       frame_stack=1)
    self.addCleanup(env.close)
    env.reset(1)
    info = self._finish_episode(env, np.random.RandomState(0))
    self.assertNotIn('pitch_length_scale', info)

  def test_a_scale_outside_the_range_is_refused(self):
    with self.assertRaisesRegex(ValueError, 'scale'):
      puffer_env.FootballPufferEnv(pitch_scale=0.1)

  def test_the_bot_defends_on_the_same_pitch(self):
    """Bot episodes run in a second engine; it plays the same size."""
    env = puffer_env.FootballPufferEnv(
        seed=1, observation='entities', frame_stack=1, pitch_scale=0.5,
        frozen_defence_path='bot')
    self.addCleanup(env.close)
    env.reset(1)
    self.assertIs(env._engine, env._bot_env)  # pylint: disable=protected-access
    scenario = env._engine.unwrapped._config.ScenarioConfig()  # pylint: disable=protected-access
    self.assertEqual(pitch.of(scenario), (0.5, 0.5))
    _, left, right = _metres(env._raw_views[0])  # pylint: disable=protected-access
    players = np.concatenate([left, right])
    self.assertLessEqual(np.abs(players[:, 0]).max(), 0.5 * HALF_LENGTH + 1e-3)
    info = self._finish_episode(env, np.random.RandomState(0))
    self.assertEqual(info['pitch_length_scale'], 0.5)

  def test_scale_one_is_the_env_without_the_option(self):
    """pitch_scale=1 and no pitch_scale give the same rows and rewards."""
    plain = puffer_env.FootballPufferEnv(seed=2, observation='entities',
                                         frame_stack=1)
    self.addCleanup(plain.close)
    scaled = puffer_env.FootballPufferEnv(seed=2, observation='entities',
                                          frame_stack=1, pitch_scale=1.0)
    self.addCleanup(scaled.close)
    rng = np.random.RandomState(4)
    a, _ = plain.reset(2)
    b, _ = scaled.reset(2)
    np.testing.assert_array_equal(a, b)
    for _ in range(150):
      actions = rng.randint(0, plain.single_action_space.n, size=22)
      a, rewards_a, done_a, _, _ = plain.step(actions)
      b, rewards_b, done_b, _, _ = scaled.step(actions)
      np.testing.assert_array_equal(a, b)
      np.testing.assert_array_equal(rewards_a, rewards_b)
      np.testing.assert_array_equal(done_a, done_b)


class TimetableTest(parameterized.TestCase):
  """The trainer's pitch-size curriculum (train_puffer.pitch_scale_at)."""

  LADDER = (0.35, 0.55, 0.75, 1.0)

  def test_ladder_reaches_full_size_at_the_end_share(self):
    total = 1000
    at = lambda step: train_puffer.pitch_scale_at(step, total, self.LADDER)
    # Three equal stretches over the first 65% of the run, each blended
    # linearly into the next; full size from there on.
    self.assertAlmostEqual(at(0), 0.35)
    self.assertAlmostEqual(at(650 / 3), 0.55)
    self.assertAlmostEqual(at(2 * 650 / 3), 0.75)
    self.assertAlmostEqual(at(650 / 6), 0.45)
    self.assertAlmostEqual(at(650 * 5 / 6), 0.875)
    self.assertEqual(at(650), 1.0)
    self.assertEqual(at(651), 1.0)
    self.assertEqual(at(1000), 1.0)
    values = [at(step) for step in range(0, 1001, 10)]
    self.assertEqual(values, sorted(values))

  def test_ladder_between_a_start_and_an_end_share(self):
    """A run resumed part-way starts its ladder there."""
    at = lambda step: train_puffer.pitch_scale_at(
        step, 5000, self.LADDER, start=0.8, end=0.9)
    self.assertAlmostEqual(at(0), 0.35)
    self.assertAlmostEqual(at(4000), 0.35)
    self.assertAlmostEqual(at(4250), 0.65)
    self.assertEqual(at(4500), 1.0)
    self.assertEqual(at(5000), 1.0)

  def test_one_value_is_a_fixed_size(self):
    for step in (0, 300, 1000):
      self.assertEqual(train_puffer.pitch_scale_at(step, 1000, (0.5,)), 0.5)

  def test_flags(self):
    parser = train_puffer.build_parser()
    off = parser.parse_args([])
    self.assertEqual(off.pitch_scale_ladder, ())
    on = parser.parse_args(['--pitch-scale-ladder', '0.35,0.55,0.75,1',
                            '--pitch-scale-end', '0.5'])
    self.assertEqual(on.pitch_scale_ladder, self.LADDER)
    self.assertEqual((on.pitch_scale_start, on.pitch_scale_end), (0.0, 0.5))
    # Colons too: sbatch --export splits its list on commas.
    self.assertEqual(
        parser.parse_args(['--pitch-scale-ladder',
                           '0.35:0.55:0.75:1']).pitch_scale_ladder,
        self.LADDER)


class EngineStateTest(_PitchTest):

  def _scene(self, p):
    start = 0.3 * p.half_length
    return {
        'ball': p.ball(start, 2.0),
        'left': [p.left(-p.half_length, 0.0, 'GK'),
                 p.left(start - 1.2, 2.0, 'CF', lazy=False),
                 p.left(-0.2 * p.half_length, -0.3 * p.half_width)],
        'right': [p.right(p.half_length, 0.0, 'GK', lazy=False),
                  p.right(0.6 * p.half_length, 0.1 * p.half_width, 'CB',
                          lazy=False)],
        'duration': 300,
    }

  def _trace(self, env, actions):
    out = []
    for action in actions:
      view = env.step([int(action)])[0][0]
      out.append(np.concatenate([
          view['ball'], np.ravel(view['left_team']),
          np.ravel(view['right_team']), [view['game_mode']], view['score']]))
    return np.asarray(out)

  @parameterized.named_parameters(*_named(SMALLER))
  def test_a_saved_state_resumes_the_same_match(self, scale):
    p = _Pitch(scale)
    env = self._match(scale, self._scene(p))
    rng = np.random.RandomState(7)
    env.reset()
    self._trace(env, rng.randint(0, 19, size=15))
    state = env.get_state()
    actions = rng.randint(0, 19, size=40)
    first = self._trace(env, actions)
    env.set_state(state)
    np.testing.assert_array_equal(self._trace(env, actions), first)

  def test_a_full_size_state_is_as_long_as_before_scaling(self):
    """A full-size state carries no pitch size (it is byte for byte what
    the engine wrote before pitches could be scaled); a smaller pitch adds
    its two scales, 8 bytes."""
    sizes = {}
    for scale in ((1.0, 1.0), (0.5, 0.5), (0.5, 0.75)):
      # The same scenario text on every size: only the pitch differs.
      p = _Pitch((1.0, 1.0))
      env = self._match(None if scale == (1.0, 1.0) else scale,
                        self._scene(p))
      env.reset()
      sizes[scale] = len(env.get_state())
    self.assertEqual(sizes[(0.5, 0.5)], sizes[(1.0, 1.0)] + 8)
    self.assertEqual(sizes[(0.5, 0.75)], sizes[(1.0, 1.0)] + 8)

  def test_a_state_only_loads_on_its_own_pitch_size(self):
    """Loading a state saved on another pitch size is refused (the engine
    stops the process, as for a state of another scenario)."""
    code = '''
import sys
from gfootball.env import config, football_env
from gfootball.scenarios.tests import pitch_scene
scene = {'ball': (0.1, 0.0), 'left': [(-1.0, 0.0, 'GK', True)],
         'right': [(-1.0, 0.0, 'GK', True)]}
def match(scale):
  values = {'level': 'tests.pitch_scene', 'fast_mode': True,
            pitch_scene.SCENE: scene}
  if scale is not None:
    values['pitch_scale'] = scale
  env = football_env.FootballEnv(config.Config(values))
  env.reset()
  return env
saved = match(float(sys.argv[1])).get_state()
other = match(float(sys.argv[2]))
print('LOADING', flush=True)
other.set_state(saved)
print('LOADED', flush=True)
'''
    def load(saved, into):
      done = subprocess.run(
          [sys.executable, '-c', code, str(saved), str(into)],
          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=os.getcwd())
      return done.returncode, done.stdout.decode(errors='replace')
    code_same, out_same = load(0.5, 0.5)
    self.assertEqual(code_same, 0, out_same)
    self.assertIn('LOADED', out_same)
    for saved, into in ((0.5, 1.0), (1.0, 0.5), (0.5, 0.75)):
      status, out = load(saved, into)
      self.assertNotEqual(status, 0, out)
      self.assertIn('LOADING', out)
      self.assertNotIn('LOADED', out)

  def test_full_size_is_unchanged_after_a_smaller_pitch(self):
    """One engine plays a full-size match, then smaller pitches, then the
    same full-size match again: nothing of the smaller pitches is left."""
    p = _Pitch((1.0, 1.0))
    actions = np.random.RandomState(3).randint(0, 19, size=120)

    def full_size():
      env = self._match(None, self._scene(p))
      env.reset()
      trace = self._trace(env, actions)
      engine = self._engine(env)
      self._close(env)
      return trace, engine

    before, engine = full_size()
    for scale in ((0.35, 0.35), (0.5, 0.75)):
      small = self._match(scale, self._scene(_Pitch(scale)))
      # The engine the full-size match ran on.
      self.assertIs(self._engine(small), engine)
      small.reset()
      self._trace(small, actions[:60])
      self._close(small)
    after, again = full_size()
    self.assertIs(again, engine)
    np.testing.assert_array_equal(after, before)

  def test_the_size_can_change_between_episodes(self):
    """The config's pitch_scale is read at every reset."""
    p = _Pitch((1.0, 1.0))
    scene = self._static_scene(p, (0.0, 0.0), duration=5)
    scene['left'].append((1.0, 0.0, 'CF', True))
    env = self._match(0.5, scene)
    for scale in (0.5, 0.35, 1.0, 0.75):
      env._config[pitch.PITCH_SCALE] = scale  # pylint: disable=protected-access
      view = env.reset()[0]
      # The player the scenario puts on the right goal line.
      self.assertAlmostEqual(view['left_team'][2][0] * X_UNIT,
                             HALF_LENGTH * scale, delta=1e-4)


if __name__ == '__main__':
  absltest.main()
