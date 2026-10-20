"""Hold a pressed kick button for several steps, for kick power.

The engine sets a kick's power from how long its button is held (the gauge
in humancontroller.cpp grows 10 ms per physics frame, 100 ms per env step)
and fires the kick when the button is released.  An agent's kick press lasts
one env step (the engine releases non-sticky buttons after every step), so a
single press gives a gauge of about 100 ms: shot power ~0.15 of 1, passes
~0.11-0.13.  Pressing the same kick on following steps keeps the button
held, but trained policies almost never do (1.0-1.3 presses in a row,
2026-10-19 traces), so their kicks are weak.

KickHold makes one press count as `steps` held steps: after an agent presses
a kick button, the same button is pressed for it on the next `steps` - 1
steps, whatever it chooses (its held direction is sticky, so the aim stays
put).  The engine fires a held kick by itself once the gauge passes 500 ms
and treats every step's press as a new one, so a hold longer than MAX_STEPS
would start a second kick; 5 steps gives a gauge of 500 ms, shot power
~0.63.  steps=1 changes nothing.
"""

import numpy as np

from gfootball.env import football_action_set

ACTION_NAMES = tuple(
    str(action) for action in football_action_set.action_set_dict['default'])
KICK_ACTIONS = frozenset(
    ACTION_NAMES.index(name)
    for name in ('long_pass', 'high_pass', 'short_pass', 'shot'))
MAX_STEPS = 5


class KickHold:
  """Per-agent kick holds for one match (`agents` action rows)."""

  def __init__(self, agents, steps=1):
    steps = int(steps)
    if not 1 <= steps <= MAX_STEPS:
      raise ValueError('kick hold steps must be in [1, {}]'.format(MAX_STEPS))
    self.steps = steps
    self._button = np.zeros(agents, dtype=np.int64)
    self._left = np.zeros(agents, dtype=np.int64)

  def reset(self):
    """Drop every hold (a new episode)."""
    self._left.fill(0)

  def apply(self, actions, controlled=None):
    """Replace, in place, the actions of agents holding a kick, and start a
    hold for every agent in `controlled` (default: all) that presses one.

    Returns a mask of the agents whose action was replaced.
    """
    held = self._left > 0
    if held.any():
      actions[held] = self._button[held]
      self._left[held] -= 1
    if self.steps > 1:
      starts = np.isin(actions, tuple(KICK_ACTIONS)) & ~held
      if controlled is not None:
        starts &= controlled
      self._button[starts] = actions[starts]
      self._left[starts] = self.steps - 1
    return held
