"""Hold a pressed kick button for several steps, for kick power.

The engine sets a kick's power from how long its button is held (the gauge
in humancontroller.cpp grows 10 ms per physics frame, 100 ms per env step)
and fires the kick when the button is released.  An agent's kick press lasts
one env step (the engine releases non-sticky buttons after every step), so a
single press gives a gauge of about 100 ms: shot power ~0.15 of 1, passes
~0.11-0.13.  Pressing the same kick on following steps keeps the button
held, but trained policies almost never do (1.0-1.3 presses in a row,
2026-10-19 traces), so their kicks are weak.

Two ways to get stronger kicks, both through KickHold:

* `steps` > 1: every kick press counts as `steps` held steps.  The kick then
  always fires that much later, which cost more than it gained against
  trained defenders (2026-10-21 pr3-hold).
* `power_kicks`: four extra actions after the 19 default ones
  (POWER_ACTION_NAMES), each pressing its base kick for MAX_STEPS held steps,
  while the default kicks stay single quick presses.  The policy chooses.

While a hold runs, the agent's own choices are replaced by the held button
(its direction is sticky, so the aim stays put).  The engine fires a held
kick by itself once the gauge passes 500 ms and takes every step's press as
a new one, so a hold longer than MAX_STEPS would start a second kick; 5
steps gives a gauge of 500 ms, shot power ~0.63.  The engine only knows its
own actions: to_base maps power actions to their kick.

A match's actions are the engine's (the 19 default ones; with `directions`
16 or more, followed by football_action_set.DIRECTION16_NAMES, 27 in all),
then the power kicks when enabled.

More than 16 directions (32, 48 or 64, factored layouts only) puts more
directions between the 16 named ones, so a kick can be aimed finer than
22.5 degrees.  They have no engine action of their own: ActionLayout.split
gives each an angle code (ANGLE_CODES on, one per ANGLE_GRID step of a
turn), and puffer_env.press_engine_directions holds it on an engine built
with direction angles (football_action_set.direction_angle_action).

Factored actions (ActionLayout.factored) choose a direction and a button
together: each action is a pair, index direction * buttons + button, of a
direction choice (keep the held one, release it, or one of the directions,
in angle order: direction_choice_names) and a button choice (none, a kick,
sprint, dribble, sliding or a release: button_choice_names).  The engine
holds a direction until it is replaced and a kick goes along the held
direction, so a flat policy aims a kick with two decisions on two steps
(press the direction, then the kick); a factored one presses both in one
step.  ActionLayout.split turns a layout's actions into the engine action
pressed first (the direction; idle for keep and for every flat action) and
the action sent after it (in the flat action numbering, power kicks
included, for KickHold).
"""

import functools
import math
from typing import NamedTuple

import numpy as np

from gfootball.env import football_action_set

ACTION_NAMES = tuple(
    str(action) for action in football_action_set.action_set_dict['default'])
BASE_ACTION_COUNT = len(ACTION_NAMES)
DIRECTIONS = (8, 16, 32, 48, 64)
# Layouts with more directions than this are factored and need an engine
# with direction angles.
NAMED_DIRECTIONS = 16
# Angle codes: ANGLE_CODES + k is the direction k / ANGLE_GRID of a turn
# counter-clockwise from right.  They follow the 27 engine actions, so one
# table indexed by engine action or angle code covers both
# (entity_observation.press_buttons); ANGLE_GRID is a multiple of every
# DIRECTIONS.
ANGLE_CODES = BASE_ACTION_COUNT + len(football_action_set.DIRECTION16_NAMES)
ANGLE_GRID = 192
KICK_ACTIONS = frozenset(
    ACTION_NAMES.index(name)
    for name in ('long_pass', 'high_pass', 'short_pass', 'shot'))
POWER_ACTION_NAMES = ('power_long_pass', 'power_high_pass',
                      'power_short_pass', 'power_shot')
# The base kick of each power action, in POWER_ACTION_NAMES order.
_POWER_BASE = np.array([ACTION_NAMES.index(name[len('power_'):])
                        for name in POWER_ACTION_NAMES], dtype=np.int64)
MAX_STEPS = 5


def engine_action_names(directions=8):
  """The engine's actions: the 19 default ones, plus the 8 in-between
  directions with `directions` 16 or more."""
  if directions not in DIRECTIONS:
    raise ValueError('directions must be one of {}'.format(DIRECTIONS))
  return ACTION_NAMES + (football_action_set.DIRECTION16_NAMES
                         if directions >= NAMED_DIRECTIONS else ())


def angle_code(turns):
  """The angle code of the direction `turns` of a turn counter-clockwise
  from right (a whole number of ANGLE_GRID steps)."""
  return ANGLE_CODES + int(round(turns * ANGLE_GRID)) % ANGLE_GRID


def angle_code_turns(code):
  """The direction an angle code holds, in turns counter-clockwise from
  right."""
  return (int(code) - ANGLE_CODES) / ANGLE_GRID


def action_names(power_kicks=False, directions=8):
  """The action names a match exposes: the engine's, plus the power kicks
  when enabled."""
  return (engine_action_names(directions) +
          (POWER_ACTION_NAMES if power_kicks else ()))


def direction_angles(directions=8):
  """The engine directions' angles in radians, counter-clockwise from
  'right' (top is +90 degrees), in the order of direction_choice_names
  after its first two (keep, release_direction)."""
  return np.arange(directions) * (2 * math.pi / directions)


# Every engine direction by its angle in degrees (engine_action_names).
_DIRECTION_BY_DEGREES = {
    0.0: 'right', 22.5: 'right_top_right', 45.0: 'top_right',
    67.5: 'top_top_right', 90.0: 'top', 112.5: 'top_top_left',
    135.0: 'top_left', 157.5: 'left_top_left', 180.0: 'left',
    202.5: 'left_bottom_left', 225.0: 'bottom_left',
    247.5: 'bottom_bottom_left', 270.0: 'bottom',
    292.5: 'bottom_bottom_right', 315.0: 'bottom_right',
    337.5: 'right_bottom_right'}


def _direction_name(angle):
  """An engine direction's name, or 'angle_<degrees>' for one between the
  16 named ones."""
  degrees = round(math.degrees(angle), 4)
  return _DIRECTION_BY_DEGREES.get(degrees, 'angle_{:g}'.format(degrees))


def direction_choice_names(directions=8):
  """A factored action's direction choices: keep the held direction,
  release it, then every direction in angle order (direction_angles)."""
  return ('keep', 'release_direction') + tuple(
      _direction_name(angle) for angle in direction_angles(directions))


def button_choice_names(power_kicks=False):
  """A factored action's button choices: none, then every default action
  that is neither idle nor a direction (nor release_direction), then the
  power kicks when enabled."""
  directions = set(direction_choice_names(8))
  return ('none',) + tuple(
      name for name in ACTION_NAMES
      if name != 'idle' and name not in directions) + (
          POWER_ACTION_NAMES if power_kicks else ())


@functools.lru_cache(maxsize=None)
def _factored_tables(directions, power_kicks):
  """(engine action or angle code of each direction choice, flat action of
  each button choice) for a factored layout; keep and none map to idle."""
  engine = engine_action_names(directions)
  flat = action_names(power_kicks, directions)
  angles = dict(zip(direction_choice_names(directions)[2:],
                    direction_angles(directions) / (2 * math.pi)))
  first = np.array([engine.index({'keep': 'idle'}.get(name, name))
                    if name in engine or name == 'keep'
                    else angle_code(angles[name])
                    for name in direction_choice_names(directions)],
                   dtype=np.int64)
  second = np.array([flat.index({'none': 'idle'}.get(name, name))
                     for name in button_choice_names(power_kicks)],
                    dtype=np.int64)
  return first, second


@functools.lru_cache(maxsize=None)
def _split_tables(directions, power_kicks):
  """_factored_tables' two values for every (direction, button) pair."""
  first, second = _factored_tables(directions, power_kicks)
  return np.repeat(first, len(second)), np.tile(second, len(first))


def any_true(mask):
  """mask.any() for a small bool array, several times as fast."""
  return b'\x01' in mask.tobytes()


class ActionLayout(NamedTuple):
  """What a policy's actions mean: the directions it moves and aims in
  (DIRECTIONS; above 16 only factored), whether it has power kicks, and
  whether each action is a flat choice among action_names or a factored
  (direction, button) pair (see the module docstring).  Envs, defences, the
  trainer's logs and the scoring scripts all read actions through this."""

  directions: int = 8
  power_kicks: bool = False
  factored: bool = False

  @property
  def size(self):
    """How many actions the policy chooses among."""
    if self.factored:
      return (len(direction_choice_names(self.directions)) *
              len(button_choice_names(self.power_kicks)))
    return len(action_names(self.power_kicks, self.directions))

  def split(self, actions):
    """(engine action to press first, action to send after it) for each of
    `actions`: the first is the direction a factored action picks (idle for
    keep, and for every flat action; an angle code for one between the 16
    named ones), the second is in the flat numbering (action_names), power
    kicks included, ready for KickHold.  New arrays; `actions` is not
    changed."""
    actions = np.asarray(actions, dtype=np.int64)
    if not self.factored:
      return np.zeros_like(actions), actions.copy()
    first, second = _split_tables(self.directions, self.power_kicks)
    return first[actions], second[actions]

  @property
  def log_names(self):
    """Names of the counts `counts` returns: a flat policy's actions, or a
    factored policy's direction choices then its button choices (which
    never share a name)."""
    if self.factored:
      return (direction_choice_names(self.directions) +
              button_choice_names(self.power_kicks))
    return action_names(self.power_kicks, self.directions)

  def counts(self, actions):
    """How often each of log_names was chosen in `actions` (any shape): per
    action for a flat policy; per direction choice and per button choice
    for a factored one, so each part's counts add up to len(actions)."""
    actions = np.asarray(actions, dtype=np.int64).reshape(-1)
    if not self.factored:
      return np.bincount(actions, minlength=self.size)
    buttons = len(button_choice_names(self.power_kicks))
    direction, button = np.divmod(actions, buttons)
    return np.concatenate([
        np.bincount(direction,
                    minlength=len(direction_choice_names(self.directions))),
        np.bincount(button, minlength=buttons)])


@functools.lru_cache(maxsize=None)
def layout(action_count):
  """The ActionLayout of a policy choosing among `action_count` actions
  (no two layouts have the same count)."""
  for factored in (False, True):
    for directions in DIRECTIONS:
      if directions > NAMED_DIRECTIONS and not factored:
        continue
      for power_kicks in (False, True):
        candidate = ActionLayout(directions, power_kicks, factored)
        if candidate.size == action_count:
          return candidate
  raise ValueError('no action layout has {} actions'.format(action_count))


def to_base(actions, directions=8):
  """Map power-kick actions to their base kick, in place; returns actions."""
  base = len(engine_action_names(directions))
  power = actions >= base
  if any_true(power):
    actions[power] = _POWER_BASE[actions[power] - base]
  return actions


class KickHold:
  """Per-agent kick holds for one match (`agents` action rows)."""

  def __init__(self, agents, steps=1, power_kicks=False, directions=8):
    steps = int(steps)
    if not 1 <= steps <= MAX_STEPS:
      raise ValueError('kick hold steps must be in [1, {}]'.format(MAX_STEPS))
    self.steps = steps
    self.power_kicks = bool(power_kicks)
    self.directions = directions
    # Power actions come right after the engine's.
    self._base = len(engine_action_names(directions))
    self._button = np.zeros(agents, dtype=np.int64)
    self._left = np.zeros(agents, dtype=np.int64)

  def reset(self):
    """Drop every hold (a new episode)."""
    self._left.fill(0)

  def apply(self, actions, controlled=None):
    """Replace, in place, the actions of agents holding a kick, start a hold
    for every agent in `controlled` (default: all) that presses a kick (a
    power kick: MAX_STEPS; a default kick: `steps`), and map power kicks to
    their base kick.

    Returns a mask of the agents whose action was replaced by a hold.
    """
    held = self._left > 0
    if not self.power_kicks and self.steps == 1:
      # Nothing is ever held.
      to_base(actions, self.directions)
      return held
    if held.any():
      actions[held] = self._button[held]
      self._left[held] -= 1
    free = ~held if controlled is None else ~held & controlled
    if self.power_kicks:
      power = free & (actions >= self._base)
      if power.any():
        self._button[power] = _POWER_BASE[actions[power] - self._base]
        self._left[power] = MAX_STEPS - 1
    if self.steps > 1:
      starts = free & np.isin(actions, tuple(KICK_ACTIONS))
      self._button[starts] = actions[starts]
      self._left[starts] = self.steps - 1
    to_base(actions, self.directions)
    return held


def check_playable(layout, match_directions):
  """Raise ValueError unless a match of `match_directions` can play a
  policy of `layout`: its engine action set has the 16 named directions
  only when the match has 16 or more ('directions16'), and directions
  between those need an engine with direction angles."""
  if (layout.directions >= NAMED_DIRECTIONS and
      match_directions < NAMED_DIRECTIONS):
    raise ValueError(
        'a {}-direction policy cannot play in a {}-direction match: its '
        'engine has only the 8 default directions'.format(
            layout.directions, match_directions))
  if (layout.directions > NAMED_DIRECTIONS and
      not football_action_set.DIRECTION_ANGLES_SUPPORTED):
    raise ValueError(
        'a {}-direction policy needs an engine built with direction '
        'angles'.format(layout.directions))


class SideActions:
  """Turns one side's policy actions into what the engine is sent, read
  with that side's own ActionLayout and kick holds.

  A frozen defence (a pool snapshot, a fixed file) can have another
  layout than the match it plays in: its flat action 19 is power_long_pass
  for an 8-direction power-kick head but right_top_right in a 48-direction
  match, whose power kicks start at 27.  Decoding it with the match's
  layout sent its long passes as runs.  Each side also keeps its own
  KickHold, so a power kick is held MAX_STEPS steps for the defence as for
  the learner (`steps` applies to its default kicks).  Calling returns
  (direction to press first, flat engine action) per row, like
  ActionLayout.split followed by KickHold.apply.
  """

  def __init__(self, layout, agents=11, steps=1, match_directions=None):
    if match_directions is not None:
      check_playable(layout, match_directions)
    self.layout = layout
    self._hold = KickHold(agents, steps, layout.power_kicks,
                          layout.directions)

  def reset(self):
    """Drop every hold (a new episode)."""
    self._hold.reset()

  def __call__(self, actions, controlled=None):
    """(directions, engine actions) for `actions` in this side's layout;
    rows not in `controlled` (default: all) start no hold (they are about
    to be overridden, e.g. by a scripted opening)."""
    directions, buttons = self.layout.split(actions)
    held = self._hold.apply(buttons, controlled=controlled)
    directions[held] = 0
    return directions, buttons
