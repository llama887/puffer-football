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
        power_kicks, directions))) == (directions, power_kicks, False)
  for bad in (lambda: kick_hold.engine_action_names(12),
              lambda: kick_hold.layout(20)):
    try:
      bad()
    except ValueError:
      continue
    raise AssertionError('must be refused')


def test_factored_actions_pair_every_direction_with_every_button():
  """A factored action is a (direction, button) pair, index
  direction * buttons + button.  The direction part becomes the engine
  action pressed first (keep: idle), the button part the action sent after
  it (none: idle, power kicks as power actions for KickHold).  Directions
  run once round the circle in angle order."""
  for directions, power_kicks in ((8, False), (8, True), (16, False),
                                  (16, True)):
    layout = kick_hold.ActionLayout(directions, power_kicks, factored=True)
    direction_names = kick_hold.direction_choice_names(directions)
    button_names = kick_hold.button_choice_names(power_kicks)
    assert direction_names[:2] == ('keep', 'release_direction')
    assert len(direction_names) == 2 + directions
    assert button_names[0] == 'none'
    assert len(button_names) == 10 + 4 * power_kicks
    assert layout.size == len(direction_names) * len(button_names)
    assert kick_hold.layout(layout.size) == layout
    angles = kick_hold.direction_angles(directions)
    assert len(angles) == directions and angles[0] == 0
    assert np.all(np.diff(angles) > 0) and angles[-1] < 2 * np.pi
    engine = kick_hold.engine_action_names(directions)
    policy = kick_hold.action_names(power_kicks, directions)
    actions = np.arange(layout.size)
    first, second = layout.split(actions)
    for action in actions:
      direction, button = divmod(int(action), len(button_names))
      expected_first = {'keep': 'idle'}.get(
          direction_names[direction], direction_names[direction])
      expected_second = {'none': 'idle'}.get(
          button_names[button], button_names[button])
      assert engine[first[action]] == expected_first
      assert policy[second[action]] == expected_second
  for directions, power_kicks in ((8, False), (16, True)):
    flat = kick_hold.ActionLayout(directions, power_kicks)
    assert not flat.factored
    assert kick_hold.layout(flat.size) == flat
    actions = np.arange(flat.size)
    first, second = flat.split(actions)
    assert not first.any() and second.tolist() == actions.tolist()


def test_directions_between_the_sixteen_are_pressed_by_angle():
  """Above 16 directions (factored only) every direction keeps its engine
  action where it has one (the 16 named ones), and the rest become angle
  codes that hold their own angle; the engine's flat actions stay the 27,
  and no two layouts share a size."""
  sizes = set()
  for directions in kick_hold.DIRECTIONS:
    for power_kicks in (False, True):
      for factored in (False, True):
        if directions > kick_hold.NAMED_DIRECTIONS and not factored:
          continue
        layout = kick_hold.ActionLayout(directions, power_kicks, factored)
        assert kick_hold.layout(layout.size) == layout
        sizes.add(layout.size)
  assert len(sizes) == 2 * 2 * 2 + 3 * 2
  for directions in (32, 48, 64):
    assert kick_hold.ANGLE_GRID % directions == 0
    assert kick_hold.engine_action_names(directions) == (
        kick_hold.engine_action_names(16))
    layout = kick_hold.ActionLayout(directions, False, factored=True)
    names = kick_hold.direction_choice_names(directions)
    buttons = kick_hold.button_choice_names(False)
    engine = kick_hold.engine_action_names(directions)
    first, second = layout.split(
        np.arange(len(names)) * len(buttons) + buttons.index('shot'))
    assert all(kick_hold.ACTION_NAMES[a] == 'shot' for a in second)
    assert engine[first[0]] == 'idle'
    assert engine[first[1]] == 'release_direction'
    for name, code, angle in zip(names[2:], first[2:],
                                 kick_hold.direction_angles(directions)):
      if code < kick_hold.ANGLE_CODES:
        assert engine[code] == name
      else:
        assert name.startswith('angle_')
        assert abs(kick_hold.angle_code_turns(code) * 2 * np.pi - angle) < 1e-9
    assert sum(code >= kick_hold.ANGLE_CODES for code in first) == (
        directions - 16)
  names = kick_hold.direction_choice_names(48)
  assert names[2:6] == ('right', 'angle_7.5', 'angle_15', 'right_top_right')
  assert kick_hold.angle_code(1.0) == kick_hold.angle_code(0.0)


def test_action_counts_report_each_part_of_a_factored_action():
  """Logged action counts: a flat policy's per action, a factored policy's
  per direction choice and per button choice, under names that do not
  collide (so action_shot_fraction means the same in both)."""
  flat = kick_hold.ActionLayout(8, False)
  assert flat.log_names == kick_hold.ACTION_NAMES
  assert flat.counts(np.array([A['shot'], A['shot'], A['top']])).tolist(
      ) == [2 if name == 'shot' else 1 if name == 'top' else 0
            for name in kick_hold.ACTION_NAMES]
  layout = kick_hold.ActionLayout(16, False, factored=True)
  names = layout.log_names
  assert len(set(names)) == len(names)
  directions = kick_hold.direction_choice_names(16)
  buttons = kick_hold.button_choice_names(False)
  assert names == directions + buttons
  pairs = [('top_right', 'shot'), ('keep', 'shot'), ('top_right', 'none')]
  actions = np.array([directions.index(d) * len(buttons) + buttons.index(b)
                      for d, b in pairs])
  counts = dict(zip(names, layout.counts(actions).tolist()))
  assert counts['top_right'] == 2 and counts['keep'] == 1
  assert counts['shot'] == 2 and counts['none'] == 1
  assert sum(counts.values()) == 2 * len(pairs)


def test_a_defender_plays_its_own_layout_and_kick_holds():
  """Astra B7: an 8-direction power-kick defender's power_long_pass is its
  action 19.  Decoded with a 48-direction match's layout (power kicks from
  27) it reached the engine as right_top_right, a run; and even a matching
  layout sent a power kick as one quick press.  SideActions reads the
  defender's actions with its own layout and holds its power kicks."""
  defender = kick_hold.ActionLayout(8, power_kicks=True)
  long_pass = kick_hold.action_names(True, 8).index('power_long_pass')
  assert long_pass == 19
  actions = np.zeros(11, dtype=np.int64)
  actions[3] = long_pass
  wrong = kick_hold.to_base(actions.copy(), 48)
  assert kick_hold.engine_action_names(48)[wrong[3]] == 'right_top_right'
  side = kick_hold.SideActions(defender, agents=11, steps=1,
                               match_directions=48)
  directions, buttons = side(actions)
  assert buttons[3] == A['long_pass'] and not directions.any()
  assert not buttons[np.arange(11) != 3].any()
  # Held at full power whatever the defender presses next.
  for _ in range(kick_hold.MAX_STEPS - 1):
    _, buttons = side(np.full(11, A['top'], dtype=np.int64))
    assert buttons[3] == A['long_pass'] and buttons[0] == A['top']
  _, buttons = side(np.zeros(11, dtype=np.int64))
  assert buttons[3] == 0
  # Rows not controlled this step (a scripted opening) start no hold.
  side.reset()
  _, buttons = side(actions, controlled=np.arange(11) != 3)
  _, buttons = side(np.zeros(11, dtype=np.int64))
  assert buttons[3] == 0
  # A factored 48-direction defender splits into its own direction choices.
  factored = kick_hold.ActionLayout(48, False, factored=True)
  names = kick_hold.direction_choice_names(48)
  choice = np.zeros(11, dtype=np.int64)
  choice[5] = names.index('top_right') * len(
      kick_hold.button_choice_names(False))
  if football_action_set_supports_angles():
    directions, _ = kick_hold.SideActions(factored, match_directions=48)(
        choice)
    assert kick_hold.engine_action_names(48)[directions[5]] == 'top_right'
  # The match's engine must be able to play the defender's directions.
  for layout, match in ((kick_hold.ActionLayout(16), 8),
                        (factored, 8)):
    try:
      kick_hold.SideActions(layout, match_directions=match)
    except ValueError:
      continue
    raise AssertionError('{} accepted in a {}-direction match'.format(
        layout, match))


def football_action_set_supports_angles():
  from gfootball.env import football_action_set
  return football_action_set.DIRECTION_ANGLES_SUPPORTED


if __name__ == '__main__':
  for test_name, test in sorted(globals().items()):
    if test_name.startswith('test_'):
      test()
      print('ok', test_name)
