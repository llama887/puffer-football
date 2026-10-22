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
steps gives a gauge of 500 ms, shot power ~0.63.  The engine only knows the
19 default actions: to_base maps power actions to their kick.
"""

import numpy as np

from gfootball.env import football_action_set

ACTION_NAMES = tuple(
    str(action) for action in football_action_set.action_set_dict['default'])
BASE_ACTION_COUNT = len(ACTION_NAMES)
KICK_ACTIONS = frozenset(
    ACTION_NAMES.index(name)
    for name in ('long_pass', 'high_pass', 'short_pass', 'shot'))
POWER_ACTION_NAMES = ('power_long_pass', 'power_high_pass',
                      'power_short_pass', 'power_shot')
# The base kick of each power action, in POWER_ACTION_NAMES order.
_POWER_BASE = np.array([ACTION_NAMES.index(name[len('power_'):])
                        for name in POWER_ACTION_NAMES], dtype=np.int64)
MAX_STEPS = 5


def action_names(power_kicks=False):
  """The action names a match exposes: the 19 default ones, plus the power
  kicks when enabled."""
  return ACTION_NAMES + (POWER_ACTION_NAMES if power_kicks else ())


def to_base(actions):
  """Map power-kick actions to their base kick, in place; returns actions."""
  power = actions >= BASE_ACTION_COUNT
  if power.any():
    actions[power] = _POWER_BASE[actions[power] - BASE_ACTION_COUNT]
  return actions


class KickHold:
  """Per-agent kick holds for one match (`agents` action rows)."""

  def __init__(self, agents, steps=1, power_kicks=False):
    steps = int(steps)
    if not 1 <= steps <= MAX_STEPS:
      raise ValueError('kick hold steps must be in [1, {}]'.format(MAX_STEPS))
    self.steps = steps
    self.power_kicks = bool(power_kicks)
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
    if held.any():
      actions[held] = self._button[held]
      self._left[held] -= 1
    free = ~held if controlled is None else ~held & controlled
    if self.power_kicks:
      power = free & (actions >= BASE_ACTION_COUNT)
      if power.any():
        self._button[power] = _POWER_BASE[actions[power] - BASE_ACTION_COUNT]
        self._left[power] = MAX_STEPS - 1
    if self.steps > 1:
      starts = free & np.isin(actions, tuple(KICK_ACTIONS))
      self._button[starts] = actions[starts]
      self._left[starts] = self.steps - 1
    to_base(actions)
    return held
