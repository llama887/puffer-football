"""Tests for gfootball/env/kick_hold.py.

Pure numpy; run with `python -m gfootball.env.kick_hold_test` (or pytest).
"""

import numpy as np

from gfootball.env import kick_hold

A = {name: i for i, name in enumerate(kick_hold.ACTION_NAMES)}


def test_a_press_is_held_for_the_given_steps_whatever_the_agent_does():
  """After a kick press the same button goes out for steps - 1 more steps;
  the agent's own choices in between are replaced, then it is free again."""
  hold = kick_hold.KickHold(2, steps=3)
  chosen = [[A['shot'], A['right']], [A['top'], A['right']],
            [A['idle'], A['right']], [A['top'], A['right']]]
  sent, replaced = [], []
  for step in chosen:
    actions = np.array(step)
    replaced.append(hold.apply(actions).tolist())
    sent.append(actions.tolist())
  assert [s[0] for s in sent] == [A['shot'], A['shot'], A['shot'], A['top']]
  assert [r[0] for r in replaced] == [False, True, True, False]
  assert all(s[1] == A['right'] for s in sent)


def test_every_kick_button_is_held_and_one_step_changes_nothing():
  for name in ('long_pass', 'high_pass', 'short_pass', 'shot'):
    hold = kick_hold.KickHold(1, steps=2)
    first, second = np.array([A[name]]), np.array([A['idle']])
    hold.apply(first)
    hold.apply(second)
    assert second[0] == A[name]
  plain = kick_hold.KickHold(1, steps=1)
  for action in (A['shot'], A['idle'], A['shot']):
    actions = np.array([action])
    assert not plain.apply(actions).any() and actions[0] == action


def test_only_controlled_agents_start_holds_and_reset_drops_them():
  hold = kick_hold.KickHold(2, steps=4)
  actions = np.array([A['shot'], A['shot']])
  hold.apply(actions, controlled=np.array([True, False]))
  actions = np.array([A['idle'], A['idle']])
  hold.apply(actions)
  assert actions.tolist() == [A['shot'], A['idle']]
  hold.reset()
  actions = np.array([A['idle'], A['idle']])
  assert not hold.apply(actions).any()
  assert actions.tolist() == [A['idle'], A['idle']]


def test_holds_stop_before_the_engine_fires_a_kick_by_itself():
  """The engine fires a held kick once its gauge passes 500 ms (5 steps)
  and takes every step's press as a new one, so longer holds are refused."""
  kick_hold.KickHold(1, steps=kick_hold.MAX_STEPS)
  for steps in (0, kick_hold.MAX_STEPS + 1):
    try:
      kick_hold.KickHold(1, steps=steps)
    except ValueError:
      continue
    raise AssertionError('steps={} must be refused'.format(steps))


def test_power_kicks_hold_full_power_while_default_kicks_stay_quick():
  """With power_kicks, a power action sends its base kick for MAX_STEPS
  steps; a default kick stays one press; the engine never sees an action
  past the 19 default ones."""
  names = kick_hold.action_names(power_kicks=True)
  assert len(names) == kick_hold.BASE_ACTION_COUNT + 4
  assert kick_hold.action_names() == kick_hold.ACTION_NAMES
  power_shot = names.index('power_shot')
  hold = kick_hold.KickHold(2, steps=1, power_kicks=True)
  sent = []
  for step in range(kick_hold.MAX_STEPS + 1):
    actions = np.array([power_shot if step == 0 else A['idle'],
                        A['shot'] if step == 0 else A['idle']])
    hold.apply(actions)
    sent.append(actions.tolist())
  assert [s[0] for s in sent] == [A['shot']] * kick_hold.MAX_STEPS + [A['idle']]
  assert [s[1] for s in sent] == [A['shot']] + [A['idle']] * kick_hold.MAX_STEPS
  for name in kick_hold.POWER_ACTION_NAMES:
    actions = np.array([names.index(name)])
    kick_hold.to_base(actions)
    assert kick_hold.ACTION_NAMES[actions[0]] == name[len('power_'):]


def test_sixteen_directions_sit_between_the_engine_and_the_power_kicks():
  """With 16 directions the engine's actions are the 19 default ones then the
  8 in-between directions; power kicks follow them and map back to their
  kick, and the directions pass through untouched."""
  engine = kick_hold.engine_action_names(16)
  assert engine[:kick_hold.BASE_ACTION_COUNT] == kick_hold.ACTION_NAMES
  assert len(engine) == kick_hold.BASE_ACTION_COUNT + 8
  names = kick_hold.action_names(power_kicks=True, directions=16)
  assert names == engine + kick_hold.POWER_ACTION_NAMES
  actions = np.arange(len(names))
  kick_hold.to_base(actions, directions=16)
  assert actions[:len(engine)].tolist() == list(range(len(engine)))
  assert [kick_hold.ACTION_NAMES[a] for a in actions[len(engine):]] == [
      name[len('power_'):] for name in kick_hold.POWER_ACTION_NAMES]
  hold = kick_hold.KickHold(1, power_kicks=True, directions=16)
  sent = []
  for step in range(kick_hold.MAX_STEPS + 1):
    actions = np.array([names.index('power_shot') if step == 0 else
                        names.index('top_top_right')])
    hold.apply(actions)
    sent.append(names[actions[0]])
  assert sent == ['shot'] * kick_hold.MAX_STEPS + ['top_top_right']
  for directions, power_kicks in ((8, False), (8, True), (16, False),
                                  (16, True)):
    assert kick_hold.layout(len(kick_hold.action_names(
        power_kicks, directions))) == (directions, power_kicks)
  for bad in (lambda: kick_hold.engine_action_names(12),
              lambda: kick_hold.layout(20)):
    try:
      bad()
    except ValueError:
      continue
    raise AssertionError('must be refused')


if __name__ == '__main__':
  for test_name, test in sorted(globals().items()):
    if test_name.startswith('test_'):
      test()
      print('ok', test_name)
