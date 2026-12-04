"""The pitch size of a match, on the Python side.

The engine can play on a smaller pitch: its length and width are fractions of
the full-size pitch (ScenarioConfig.pitch_scale_x / pitch_scale_y), chosen per
scenario and fixed for an episode.  third_party/gfootball_engine/src/pitch.hpp
says what follows the size and what does not; in short the lines, the markings
and the teams' shape scale, the goal, the ball and the players do not.

Two ways to choose it:
  - a scenario calls builder.SetPitchScale(length, width=None);
  - any scenario gets it from the config value PITCH_SCALE (a number, or a
    (length, width) pair), e.g. create_environment(..., other_config_options=
    {'pitch_scale': 0.5}) or FootballPufferEnv(pitch_scale=0.5).  It is read
    at every reset, so it can change between episodes.

Coordinates:
  - positions in a scenario (AddPlayer, SetBallPosition) are relative to the
    pitch: x = 1 is the goal line and y = 0.42 the touchline at every size,
    so a scenario shrinks with its pitch;
  - observations keep the full-pitch units (x metres / 54.4, y metres /
    83.6): a point of the scenario at (x, y) is observed at about
    (x * length, y * width), and the lines of a smaller pitch are at smaller
    coordinates (goal_line_x, touchline_y below).

Full size (no scale set, or 1) is exactly the engine and the observations as
they were before pitches could be scaled.
"""

import gfootball_engine as libgame

# The config value that sets the pitch size of any scenario.
PITCH_SCALE = 'pitch_scale'

# Whether the engine on the path can scale its pitch (one built before it
# could plays full size only).
SUPPORTED = hasattr(libgame.ScenarioConfig, 'pitch_scale_x')
SCALE_MIN = float(getattr(libgame, 'PITCH_SCALE_MIN', 1.0))
SCALE_MAX = float(getattr(libgame, 'PITCH_SCALE_MAX', 1.0))

FULL_SIZE = (1.0, 1.0)

# The full-size pitch in metres (inside the lines) and the metres in one
# observation unit along each axis.
HALF_LENGTH_M = 55.0
HALF_WIDTH_M = 36.0
X_UNIT_M = 54.4
Y_UNIT_M = 83.6


def scales(scale):
  """(length, width) scales from None (full size), a number (both) or a
  (length, width) pair; raises ValueError outside what the engine plays."""
  if scale is None:
    return FULL_SIZE
  try:
    length, width = scale
  except TypeError:
    length = width = scale
  length, width = float(length), float(width)
  for name, value in (('length', length), ('width', width)):
    # Also rejects nan.
    if not SCALE_MIN <= value <= SCALE_MAX:
      if not SUPPORTED:
        raise ValueError(
            'pitch {} scale {}: this engine was built without pitch scaling '
            '(put one built with it first on the path, ENGINE_DIR)'.format(
                name, value))
      raise ValueError('pitch {} scale must be in [{}, {}], got {}'.format(
          name, SCALE_MIN, SCALE_MAX, value))
  return length, width


def of(scenario_config):
  """The (length, width) scales a libgame.ScenarioConfig asks for."""
  if not SUPPORTED:
    return FULL_SIZE
  return (float(scenario_config.pitch_scale_x),
          float(scenario_config.pitch_scale_y))


def goal_line_x(length=1.0):
  """Where the goal lines are, +-x in observation units."""
  return HALF_LENGTH_M * length / X_UNIT_M


def touchline_y(width=1.0):
  """Where the touchlines are, +-y in observation units."""
  return HALF_WIDTH_M * width / Y_UNIT_M
