"""Tests for gfootball/env/episode_outcome.py.

Pure numpy; run with `python -m gfootball.env.episode_outcome_test`.
"""

import numpy as np

from gfootball.env import episode_outcome

ROLES = np.array([0] + [1] * 10)


def _view(owner=-1, player=-1, speed=0.0, mode=0, steps_left=100,
          ball=(0.5, 0.0), left=None, right=None):
  """A left-team raw view: players spread out, the ball at `ball`."""
  if left is None:
    left = np.stack([np.linspace(-1, 0, 11), np.zeros(11)], axis=1)
  if right is None:
    right = np.stack([np.linspace(1, 0.1, 11), np.full(11, 0.3)], axis=1)
  return {'left_team': np.asarray(left, dtype=float),
          'right_team': np.asarray(right, dtype=float),
          'left_team_roles': ROLES, 'right_team_roles': ROLES,
          'ball': np.array([ball[0], ball[1], 0.1]),
          'ball_direction': np.array([speed, 0.0, 0.0]),
          'ball_owned_team': owner, 'ball_owned_player': player,
          'game_mode': mode, 'steps_left': steps_left}


def test_first_owner_after_a_loose_start():
  for owner, player, who in ((1, 0, 'keeper'), (1, 4, 'defender'),
                             (0, 3, 'attacker'), (0, 0, 'attack_keeper')):
    outcome = episode_outcome.EpisodeOutcome()
    outcome.start(_view(), attacking_left=True, loose_ball=True,
                  offsides=False)
    outcome.step(_view())
    outcome.step(_view(owner, player))
    outcome.step(_view(0, 2))
    info = outcome.finish(_view(0, 2, steps_left=0), 0.0)
    assert info['first_owner_' + who] == 1.0, (who, info)
    assert sum(info['first_owner_' + name]
               for name in episode_outcome.FIRST_OWNERS) == 1.0
    assert info['first_owner_step'] == 2.0
  # The right team attacking: its keeper first is the attacking keeper.
  outcome = episode_outcome.EpisodeOutcome()
  outcome.start(_view(), attacking_left=False, loose_ball=True,
                offsides=False)
  outcome.step(_view(1, 0))
  assert outcome.finish(_view(1, 0, steps_left=0), 0.0)[
      'first_owner_attack_keeper'] == 1.0
  # Nobody, and no first-owner fields outside loose-ball starts.
  outcome.start(_view(), True, True, False)
  info = outcome.finish(_view(steps_left=0), 0.0)
  assert info['first_owner_none'] == 1.0 and info['first_owner_step'] == -1
  outcome.start(_view(0, 1), True, False, False)
  assert 'first_owner_step' not in outcome.finish(_view(0, 1), 0.0)


def test_recoveries_count_dead_balls_payment_and_retention():
  """Two attack recoveries of a loose ball: one after 12 still steps
  (dead), paid, still owned 5 steps later; one after 3 rolling steps that
  the defence takes within 5 steps.  A steal from the defence is not a
  loose-ball recovery."""
  outcome = episode_outcome.EpisodeOutcome()
  outcome.start(_view(), True, True, False)
  for _ in range(12):
    assert outcome.step(_view(speed=0.001)) == (False, 0)
  assert outcome.still_steps == 12
  assert outcome.step(_view(0, 5), paid=True) == (True, 12)
  for _ in range(5):
    outcome.step(_view(0, 5))
  for _ in range(3):
    outcome.step(_view(speed=0.05))
  assert outcome.step(_view(0, 6)) == (True, 0)
  outcome.step(_view(1, 3))
  outcome.step(_view(0, 6))  # a steal: not from a loose ball
  for _ in range(4):
    outcome.step(_view(1, 3))
  info = outcome.finish(_view(1, 3, steps_left=0), 0.0)
  assert info['attack_recoveries'] == 2
  assert info['attack_recoveries_paid'] == 1
  assert info['attack_dead_recoveries'] == 1
  assert info['attack_recoveries_retained'] == 1
  assert info['attack_recovery_still_steps'] == 6.0
  assert info['attack_recovery_loose_steps'] == 7.5
  # A recovery the episode ends on is retained if the attack still has the
  # ball or scored.
  for last, reward, retained in ((_view(0, 5), 0.0, 1), (_view(), 1.0, 1),
                                 (_view(1, 2), 0.0, 0)):
    outcome.start(_view(), True, True, False)
    outcome.step(_view(0, 5))
    outcome.step(last)
    assert outcome.finish(last, reward)[
        'attack_recoveries_retained'] == retained


def test_endings_and_who_each_set_piece_favours():
  """A goal is the score; a stoppage ends on the set piece's first frame,
  the taker at the ball: its team is the one awarded it.  With offsides on,
  a free kick against the team that last had the ball is offside."""
  near_right = np.stack([np.linspace(1, 0.1, 11), np.full(11, 0.3)], axis=1)
  near_right[4] = (0.5, 0.01)
  near_left = np.stack([np.linspace(-1, 0, 11), np.zeros(11)], axis=1)
  near_left[7] = (0.49, 0.0)

  def end(mode=0, reward=0.0, steps_left=0, taker=None, offsides=False,
          attacking_left=True, last_owner=0):
    outcome = episode_outcome.EpisodeOutcome()
    outcome.start(_view(), attacking_left, False, offsides)
    outcome.step(_view(last_owner, 3))
    outcome.step(_view())
    last = _view(mode=mode, steps_left=steps_left,
                 left=near_left if taker == 'left' else None,
                 right=near_right if taker == 'right' else None)
    outcome.step(last)
    info = outcome.finish(last, reward)
    assert sum(info['end_' + name] for name in episode_outcome.ENDINGS) == 1
    assert info['end_game_mode'] == mode
    return next(name for name in episode_outcome.ENDINGS
                if info['end_' + name])

  assert end(reward=1.0, mode=1) == 'goal_attack'
  assert end(reward=-1.0, mode=1) == 'goal_defence'
  assert end() == 'timeout'
  assert end(steps_left=40) == 'other'
  assert end(mode=6, taker='left') == 'penalty_attack'
  assert end(mode=6, taker='left', attacking_left=False) == 'penalty_defence'
  assert end(mode=4, taker='right') == 'corner_defence'
  assert end(mode=2, taker='right') == 'goal_kick_defence'
  assert end(mode=5, taker='left') == 'throw_in_attack'
  assert end(mode=3, taker='left') == 'free_kick_attack'
  assert end(mode=3, taker='right') == 'free_kick_defence'
  assert end(mode=3, taker='right', offsides=True) == 'offside_defence'
  assert end(mode=3, taker='left', offsides=True) == 'free_kick_attack'
  assert end(mode=3, taker='left', offsides=True,
             last_owner=1) == 'offside_attack'


def test_a_simple115_frame_stands_in_for_the_raw_view():
  frame = np.zeros(115, dtype=np.float32)
  frame[0:22] = np.stack([np.linspace(-1, 0, 11), np.zeros(11)], 1).ravel()
  frame[44:66] = np.stack([np.linspace(1, 0.1, 11),
                           np.full(11, 0.3)], 1).ravel()
  frame[88:91] = (0.12, 0.29, 0.0)
  frame[91:94] = (0.001, 0.0, 0.0)
  frame[96] = 1  # the right team owns the ball
  frame[108 + 4] = 1  # corner
  view = episode_outcome.frame_view(frame)
  assert view['ball_owned_team'] == 1 and view['ball_owned_player'] == 10
  assert view['game_mode'] == 4 and view['steps_left'] is None
  outcome = episode_outcome.EpisodeOutcome()
  outcome.start(view, True, True, False)
  info = outcome.finish(view, 0.0)
  assert info['first_owner_defender'] == 1.0
  assert info['end_corner_defence'] == 1.0


if __name__ == '__main__':
  for test_name, test in sorted(globals().items()):
    if test_name.startswith('test_'):
      test()
      print('ok', test_name)
