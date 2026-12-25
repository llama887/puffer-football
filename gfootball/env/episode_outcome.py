"""What happened in an episode, for the logs: no reward, no behaviour.

EpisodeOutcome follows one match frame by frame, from the left team's raw
view (absolute coordinates; frame_view builds a stand-in from a
simple115v2 frame), and reports at the episode end (finish) the fields the
env puts in its episode info and the trainer sums in its ADR line
(train_puffer.OutcomeStats):

  first_owner_<who>, first_owner_step
      after a loose-ball start (adr.LOOSE_BALL) only: who first owned the
      ball, one-hot over FIRST_OWNERS (an attacker, an outfield defender,
      the defending keeper, the attacking keeper, nobody) and at which step
      (-1: nobody).
  attack_recoveries, attack_recoveries_paid, attack_recoveries_retained,
  attack_dead_recoveries, attack_recovery_still_steps,
  attack_recovery_loose_steps
      the attack gaining a loose ball (nobody owned it the frame before):
      how many, how many the touch reward paid, how many the attack still
      owned RETAIN_STEPS steps later (or at the episode end, or scored, if
      that came first), how many came after the ball had been still
      (DEAD_BALL_SPEED) for DEAD_BALL_STEPS steps, and the mean number of
      still and of loose steps before each (only with a recovery).
      touch/per_episode stays the count of touch payments.
  end_<ending>, end_game_mode
      how the episode ended, one-hot over ENDINGS, and the engine's game
      mode on the last frame.  A goal is the score; a stoppage ends the
      episode on the first frame of the set piece (end_episode_on_out_of_
      play), whose taker the engine has already placed at the ball: the
      team of the player nearest the ball is the one awarded it.  With
      offsides on, a free kick against the team that last had the ball is
      counted as offside (a foul by the team in possession would be too).
      A normal game mode at the end is a timeout (or, before the time is
      up, 'other': the fetch drill's touch).
"""

import math

import numpy as np

# A loose ball slower than this (raw pitch units per step, |ball_direction|
# in x and y) is still; gh/wesley-branch's DEAD_BALL_SPEED.
DEAD_BALL_SPEED = 0.002
# A recovery after this many still steps in a row is of a dead ball (1 s).
DEAD_BALL_STEPS = 10
# A recovery is retained if the attack still owns the ball this many steps
# later.
RETAIN_STEPS = 5
# The engine's game modes (e_GameMode), in order.
GAME_MODES = ('normal', 'kick_off', 'goal_kick', 'free_kick', 'corner',
              'throw_in', 'penalty')
FIRST_OWNERS = ('attacker', 'defender', 'keeper', 'attack_keeper', 'none')
_SET_PIECES = ('penalty', 'free_kick', 'offside', 'corner', 'goal_kick',
               'throw_in')
ENDINGS = (('goal_attack', 'goal_defence', 'timeout') + tuple(
    '{}_{}'.format(name, side) for name in _SET_PIECES
    for side in ('attack', 'defence')) + ('other',))
# e_PlayerRole_GK.
_KEEPER = 0
# Raw y in x-distance units (x is metres / 54.4, y metres / 83.6).
_Y_TO_X = 83.6 / 54.4


def frame_view(frame):
  """A stand-in for the left team's raw view from its simple115v2 frame (a
  simple115 match keeps no raw views): positions, ball, ball movement,
  owning team and game mode; the owning player is that team's nearest to
  the ball and the keepers are slot 0 (the scenario adds them first)."""
  frame = np.asarray(frame, dtype=np.float64)
  left = frame[0:22].reshape(11, 2)
  right = frame[44:66].reshape(11, 2)
  ball = frame[88:91]
  team = int(np.argmax(frame[94:97])) - 1
  player = -1
  if team >= 0:
    players = left if team == 0 else right
    player = int(np.argmin(np.hypot(*(players - ball[:2]).T)))
  roles = np.array([_KEEPER] + [1] * 10)
  return {'left_team': left, 'right_team': right, 'ball': ball,
          'ball_direction': frame[91:94], 'ball_owned_team': team,
          'ball_owned_player': player, 'left_team_roles': roles,
          'right_team_roles': roles,
          'game_mode': int(np.argmax(frame[108:115])), 'steps_left': None}


class EpisodeOutcome:
  """Tracks one match's episode (start, then step per frame, then
  finish); see the module docstring for what it reports."""

  def __init__(self):
    self.start(None, True, False, False)

  def start(self, view, attacking_left, loose_ball, offsides):
    """A new episode from its reset frame `view` (None: nothing yet)."""
    self._attack = 0 if attacking_left else 1
    self._loose_start = bool(loose_ball)
    self._offsides = bool(offsides)
    self._step = 0
    self._first_owner = None
    self._first_owner_step = -1
    self._owner = -1
    # The last team to own the ball, before and including this frame.
    self._last_owner_before = -1
    self._last_owner = -1
    self._loose_steps = 0
    self._still_steps = 0
    self._recoveries = 0
    self._paid = 0
    self._retained = 0
    self._dead = 0
    self._still_total = 0
    self._loose_total = 0
    # Steps of recoveries whose retention is not decided yet.
    self._pending = []
    if view is not None:
      self._observe(view)

  def _observe(self, view):
    """Ownership of this frame; the first owner after a loose start."""
    self._owner = int(view['ball_owned_team'])
    self._last_owner_before = self._last_owner
    if self._owner >= 0:
      self._last_owner = self._owner
      if self._loose_start and self._first_owner is None:
        roles = view['left_team_roles' if self._owner == 0
                     else 'right_team_roles']
        keeper = int(roles[int(view['ball_owned_player'])]) == _KEEPER
        attack = self._owner == self._attack
        self._first_owner = ('attack_keeper' if attack and keeper else
                             'attacker' if attack else
                             'keeper' if keeper else 'defender')
        self._first_owner_step = self._step

  def step(self, view, paid=False):
    """The frame after one more step; `paid`: the touch reward paid an
    attacking row this step.  Returns whether the attack recovered a
    loose ball on this frame and, if so, after how many still steps."""
    self._step += 1
    previous = self._owner
    self._observe(view)
    recovered = previous == -1 and self._owner == self._attack
    still = 0
    if recovered:
      still = self._still_steps
      self._recoveries += 1
      self._paid += int(bool(paid))
      self._dead += int(still >= DEAD_BALL_STEPS)
      self._still_total += still
      self._loose_total += self._loose_steps
      self._pending.append(self._step)
    while self._pending and self._step - self._pending[0] >= RETAIN_STEPS:
      self._pending.pop(0)
      self._retained += int(self._owner == self._attack)
    loose = self._owner == -1
    self._loose_steps = self._loose_steps + 1 if loose else 0
    still_now = loose and math.hypot(
        *np.asarray(view['ball_direction'])[:2].tolist()) < DEAD_BALL_SPEED
    self._still_steps = self._still_steps + 1 if still_now else 0
    return recovered, still

  @property
  def still_steps(self):
    """How many frames in a row, up to the latest, the ball has been loose
    and still."""
    return self._still_steps

  def _set_piece_team(self, view):
    """The team (0 left, 1 right) of the player nearest the ball."""
    ball = np.asarray(view['ball'], dtype=np.float64)[:2]
    nearest = []
    for name in ('left_team', 'right_team'):
      offsets = np.asarray(view[name], dtype=np.float64) - ball
      nearest.append(np.hypot(offsets[:, 0], offsets[:, 1] * _Y_TO_X).min())
    return int(np.argmin(nearest))

  def ending(self, view, attack_reward):
    """How the episode ended (one of ENDINGS), from its last frame and the
    attack's score reward on the last step."""
    mode = int(view['game_mode'])
    if attack_reward > 0:
      return 'goal_attack'
    if attack_reward < 0:
      return 'goal_defence'
    if mode == 0:
      steps_left = view.get('steps_left')
      return ('timeout' if steps_left is None or steps_left <= 0
              else 'other')
    name = GAME_MODES[mode] if 0 <= mode < len(GAME_MODES) else None
    if name not in _SET_PIECES:
      return 'other'
    awarded = self._set_piece_team(view)
    if (name == 'free_kick' and self._offsides and
        self._last_owner_before >= 0 and awarded != self._last_owner_before):
      name = 'offside'
    return '{}_{}'.format(name, 'attack' if awarded == self._attack
                          else 'defence')

  def finish(self, view, attack_reward):
    """The episode's info fields, from its last frame (already passed to
    step) and the attack's score reward on the last step."""
    ending = self.ending(view, attack_reward)
    scored = ending == 'goal_attack'
    for _ in self._pending:
      self._retained += int(scored or self._owner == self._attack)
    self._pending = []
    info = {'end_' + name: float(name == ending) for name in ENDINGS}
    info['end_game_mode'] = float(view['game_mode'])
    info.update({
        'attack_recoveries': float(self._recoveries),
        'attack_recoveries_paid': float(self._paid),
        'attack_recoveries_retained': float(self._retained),
        'attack_dead_recoveries': float(self._dead),
    })
    if self._recoveries:
      info['attack_recovery_still_steps'] = (
          self._still_total / self._recoveries)
      info['attack_recovery_loose_steps'] = (
          self._loose_total / self._recoveries)
    if self._loose_start:
      first = self._first_owner or 'none'
      info.update({'first_owner_' + name: float(name == first)
                   for name in FIRST_OWNERS})
      info['first_owner_step'] = float(self._first_owner_step)
    return info
