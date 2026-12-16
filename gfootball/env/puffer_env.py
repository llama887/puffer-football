"""PufferLib-native interface for headless 22-player self-play."""

from functools import partial
import multiprocessing
import os

import gymnasium
import numpy as np
import psutil
import pufferlib
import pufferlib.vector

import gfootball.env as football_env
from gfootball import adr
from gfootball.env import defence
from gfootball.env import episode_outcome
from gfootball.env import kick_hold
from gfootball.env import entity_observation
from gfootball.env import football_action_set
from gfootball.env import observation_rotation
from gfootball.env import pitch
from gfootball.env import wrappers


# Engine units converted to simple115v2's per-step coordinate system.
_RELATIVE_POSITION_MAX = np.array([
    2 * (55.0 + 2.55) / 54.4,
    2 * 36.0 / 83.6,
], dtype=np.float32)
_RELATIVE_PLAYER_STEP_MAX = np.array([
    2 * 8.0 / 10.0 / 54.4,
    2 * 8.0 / 10.0 / 83.6,
], dtype=np.float32)
_BALL_STEP_SCALE = np.array([
    45.0 / 10.0 / 54.4,
    45.0 / 10.0 / 83.6,
    45.0 / 10.0,
], dtype=np.float32)
_GOAL_HEIGHT = 2.5
# simple115v2 y times this is in x units: x is metres / 54.4, y metres / 83.6.
_Y_TO_X_DISTANCE = 83.6 / 54.4


def _soft_scale(values, scale):
  """Bound values without clipping when the simulator has no hard maximum."""
  values /= scale + np.abs(values)


def normalize_egocentric(observations):
  """Center simple115v2 physical features on each controlled player."""
  frames = observations.reshape(-1, 115)
  own_positions = frames[:, :22].reshape(-1, 11, 2)
  own_directions = frames[:, 22:44].reshape(-1, 11, 2)
  opponent_positions = frames[:, 44:66].reshape(-1, 11, 2)
  opponent_directions = frames[:, 66:88].reshape(-1, 11, 2)
  active = frames[:, 97:108].argmax(axis=1)
  rows = np.arange(frames.shape[0])
  ego_position = own_positions[rows, active].copy()
  ego_direction = own_directions[rows, active].copy()

  for positions, directions in (
      (own_positions, own_directions),
      (opponent_positions, opponent_directions)):
    missing = np.all(positions == -1, axis=-1)
    positions -= ego_position[:, None, :]
    positions /= _RELATIVE_POSITION_MAX
    directions -= ego_direction[:, None, :]
    directions /= _RELATIVE_PLAYER_STEP_MAX
    positions[missing] = -1
    directions[missing] = -1

  frames[:, 88:90] -= ego_position
  frames[:, 88:90] /= _RELATIVE_POSITION_MAX
  _soft_scale(frames[:, 90], _GOAL_HEIGHT)
  frames[:, 91:93] -= ego_direction
  _soft_scale(frames[:, 91:94], _BALL_STEP_SCALE)
  return observations


def sort_players_by_distance(observations):
  """Order teammates and opponents by distance from the controlled player.

  simple115v2 lists all 22 players in a fixed slot order, so one policy shared
  across 22 agents has to learn permutation invariance from data: the same
  teammate appears in a different slot depending on who is being controlled.
  Sorting each block by distance makes slot 0 always "me", slot 1 always "my
  nearest teammate", and so on, which is the same information in a form the
  network does not have to spend capacity untangling.

  Must run after normalize_egocentric, which is what makes positions relative.
  """
  frames = observations.reshape(-1, 115)
  rows = np.arange(frames.shape[0])[:, None]
  for base in (0, 44):
    positions = frames[:, base:base + 22].reshape(-1, 11, 2)
    directions = frames[:, base + 22:base + 44].reshape(-1, 11, 2)
    distance = np.linalg.norm(positions, axis=-1)
    # Absent players are the -1 sentinel; keep them last so they never
    # displace a real player from a near slot.
    distance[np.all(positions == -1, axis=-1)] = np.inf
    order = np.argsort(distance, axis=1)
    frames[:, base:base + 22] = positions[rows, order].reshape(-1, 22)
    frames[:, base + 22:base + 44] = directions[rows, order].reshape(-1, 22)
  return observations


def ball_potential(advance, lateral, scale, goal=1.0):
  """Potential of a state for the side attacking the goal at advance +1.

  Ng, Harada and Russell (1999) shape with an estimate of V*; here it is
  scale * (1 - the ball's distance to the centre of the attacked goal), the
  ball at (advance, lateral) in the [-1, 1] x [-0.42, 0.42] pitch frame and
  y counted in x-distance units (83.6 / 54.4) so the distance is physical.
  On the centre line this is scale * advance, the x-only potential it
  replaces: +scale in the goal mouth, -scale on the far goal line.  Off the
  centre line it is lower, so carrying the ball in from the wing is paid
  for; the x-only form paid a straight run outside the posts exactly as
  much as one between them, right up to the goal kick, and policies trained
  with it never learned to angle in (2026-10-14 lateral analysis).

  It reads only the ball's position, so it is a function of the state and
  potential_shaping keeps the optimal policies unchanged.  The defending
  team's potential is this negated (FootballPufferEnv._potentials), so the
  two teams' shaping cancels on every step, terminal correction included,
  and the shaped game stays zero-sum like the score.  An earlier form,
  -scale * (1 - advance), differed per team only by a constant but summed to
  -2 * scale, which paid both teams together 2 * scale * (1 - gamma) per
  step and 2 * scale at every episode end.

  `goal` is the attacked goal's x: 1 on the full-size pitch, the pitch's
  length scale on a smaller one (gfootball/env/pitch.py), where the goal is
  that much closer in the same units.
  """
  distance = np.hypot(float(goal) - float(advance),
                      float(lateral) * _Y_TO_X_DISTANCE)
  return float(scale) * float(1.0 - distance)


def potential_shaping(previous, current, gamma, terminal):
  """F(s, a, s') = gamma * Phi(s') - Phi(s), with Phi(absorbing) = 0.

  Theorem 1 of Ng et al.: a shaping reward of exactly this form, and only
  this form, leaves every optimal policy of the original MDP optimal in the
  shaped one.  Corollary 2 needs the absorbing state's potential to be zero,
  which is what the `terminal` branch does; the shaping over an episode then
  telescopes to -Phi(s_0), a constant the critic absorbs.
  """
  return (0.0 if terminal else float(gamma) * float(current)) - float(previous)


def closest_player_potential(positions, ball_position, scale):
  """Negative nearest teammate distance to the ball, in pitch-length units.

  Read absolute, unnormalised simple115v2 positions. Its x and y axes use
  different physical scales, so convert y to x-distance units before taking
  the Euclidean distance. Every present teammate, including the goalkeeper,
  is eligible; absent (-1, -1) slots are ignored. Use the ball's ground-plane
  position in the same absolute frame as the teammates. An empty team has zero
  potential. Taking the minimum makes this independent of player ordering
  and allows the identity of the nearest player to change without a bonus.
  This state potential is used only through potential_shaping, never as a
  per-step proximity reward. With zero terminal potential, the discounted
  shaping return is independent of the actions and episode outcome.
  """
  if not scale:
    return 0.0
  positions = np.asarray(positions).reshape(-1, 2)
  present = positions[~np.all(positions == -1, axis=1)]
  if not len(present):
    return 0.0
  delta = present - np.asarray(ball_position)[:2]
  distance = np.hypot(delta[:, 0], delta[:, 1] * _Y_TO_X_DISTANCE)
  return -float(scale) * float(distance.min())


def settled_ball_weight(ball_speed, fade_speed):
  """How much the player potential counts for a ball moving at `ball_speed`.

  1 for a still or rolling ball, falling linearly to 0 at `fade_speed` and
  staying 0 above it; a `fade_speed` of 0 disables the fade (always 1).
  Speeds are simple115v2 ball-direction magnitudes, y in x-distance units:
  that feature runs about 18 times the ball's per-step movement, a dribbled
  ball stays under ~0.16-0.27 and a struck one is ~1 (probed 2026-10-01).

  Multiplying the nearest-player potential by this keeps it a function of the
  observed state, so the shaping stays exactly potential-based, but changes
  what a kick does to it: the kicker was at distance zero, so the potential
  was ~0 before the kick and stays ~0 while the ball flies, where the plain
  distance potential dropped as soon as the ball left the kicker's feet.  Once
  a loose ball settles far from a team the full distance counts again, so the
  team gains potential by walking to it.
  """
  if not fade_speed:
    return 1.0
  return float(np.clip(1.0 - float(ball_speed) / float(fade_speed), 0.0, 1.0))


def centralized_score_rewards(score_reward, active_mask, out=None):
  """Share the zero-sum match score with every active player on each team."""
  active_mask = np.asarray(active_mask, dtype=bool)
  if active_mask.shape != (22,):
    raise ValueError('active_mask must have shape (22,)')
  score_reward = float(score_reward)
  rewards = np.empty(22, dtype=np.float32) if out is None else out
  rewards[:11] = score_reward
  rewards[11:] = -score_reward
  rewards[~active_mask] = 0
  return rewards


# A loose ball moving slower than this (pitch units per step) for
# DEAD_BALL_STEPS steps in a row (1 s) is dead: nobody has gone for it.  In
# the 2026-11-04 runs the ball sat loose and still for 65-87% of the
# episodes that timed out, which were 61-87% of all simulated steps.
DEAD_BALL_SPEED = 0.002
DEAD_BALL_STEPS = 10
# A match (match_fraction) ends once one set piece has lasted this many
# steps.  A set piece restarts only when its designated taker touches the
# ball, and policies trained on scenes, which end at the first stoppage,
# often never kick: 17 of 30 3000-step matches of the 2026-11 push policy
# froze in a free kick for over 300 steps, 42% of all steps
# (analysis/selfplay-gap-20261201).  Throw-ins and goal kicks that do get
# taken finish within ~26 steps.
MATCH_SET_PIECE_LIMIT = 40

# A scene ends at its first stoppage, scoring nothing, so a foul used to be
# free for the defence: in self-play the learned defence slid into the
# attacker to end 28-47% of easy scenes as penalties, where the built-in bot
# gives away 0-2% (analysis/selfplay-gap-20261201).  With foul_reward a scene
# that ends in a foul pays the fouled team foul_reward * foul_value and
# charges the fouling team as much.  simple115v2 game modes (108:115):
FREE_KICK_MODE = 3
PENALTY_MODE = 6
# football_action_set.action_set_v1's sliding tackle.
SLIDING_ACTION = 16
# A free kick is the fouling team's when it was the last to press sliding,
# within the last FOUL_SLIDE_STEPS steps: a sliding foul stops
# play within a few steps of the tackle (referee.cpp), and every penalty the
# 2026-11 push policy gave away followed its own slide within 6 steps.
FOUL_SLIDE_STEPS = 10


def foul_victim(mode, ball_x, last_owner, steps_since_slide):
  """The team (0: left, 1: right) a scene-ending stoppage fouled, or None.

  A penalty's spot is on the fouling team's end (x > 0: the right team's).
  A free kick is a foul or, with offsides on, an offside.  It is the foul of
  the team that slid last within FOUL_SLIDE_STEPS steps (steps_since_slide
  per team, None when it never slid); when both slid on the same step, of
  the team that was not last on the ball (last_owner, None when nobody has
  owned it); when neither slid (a standing tackle, an offside) it is not
  counted.  A bot's slides are not seen, so its free kicks count only when
  the learner slid.  In the 2026-11 push policy's self-play the defence
  pressed sliding on most steps and slid 0-2 steps before every foul it
  gave away; the victim was not always the last owner, as a sliding
  defender can win the ball and still be called for the foul.
  """
  if mode == PENALTY_MODE:
    return 0 if ball_x > 0 else 1
  if mode != FREE_KICK_MODE:
    return None
  since = [s if s is not None and s <= FOUL_SLIDE_STEPS else None
           for s in steps_since_slide]
  if since[0] is None and since[1] is None:
    return None
  if since[0] is None or since[1] is None:
    return 1 if since[1] is None else 0
  if since[0] != since[1]:
    return 1 if since[0] < since[1] else 0
  return last_owner


def foul_value(mode, ball_x, ball_y, victim):
  """What a foul ending a scene is worth to the fouled team: a goal for a
  penalty, and for a free kick the fouled team's ball potential at the spot
  (ball_potential at scale 1, clipped to [0, 1]): 0 in its own half, rising
  to ~0.7 at the edge of the box."""
  if mode == PENALTY_MODE:
    return 1.0
  advance = ball_x if victim == 0 else -ball_x
  return min(1.0, max(0.0, ball_potential(advance, ball_y, 1.0)))


def shared_touch_scale():
  """The current touch reward, in shared memory: the trainer anneals it,
  every env worker reads it when it pays a touch."""
  return multiprocessing.RawValue('d', 0.0)


# Fetch drill rewards (FootballPufferEnv's fetch_reward).
FETCH_REWARDS = ('none', 'team_potential', 'agent_potential', 'touch_team',
                 'touch_agent')
_FETCH_POTENTIAL_SCALE = 1.0
_FETCH_DIRECTIONS = np.array(
    [[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]],
    dtype=np.float64) / np.linalg.norm(
        [[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]],
        axis=1, keepdims=True)


def fetch_drill_values(rng):
  """The ADR settings of one fetch drill episode.

  A race for a still ball somewhere on the attacking half and beyond, nearest
  attacker 0.1 to 0.6 away, nobody holding a direction, no blockers.  Unlike
  the ADR ranges these never move: the drill asks only whether a policy can
  learn to go to the ball, not how hard a scene it copes with.
  """
  values = {parameter.name: parameter.start for parameter in adr.PARAMETERS}
  values.update({
      'ball_distance': float(rng.uniform(0.2, 0.9)),
      'ball_lateral': float(rng.uniform(-0.3, 0.3)),
      'blockers': 0.0,
      'fetch_distance': float(rng.uniform(0.1, 0.6)),
      'defender_head_start': 0.5,
      'formation': float(rng.uniform(0.0, 1.0)),
  })
  return values


# Which pool snapshot defends a probe (FootballPufferEnv adr_probe_opponent).
PROBE_OPPONENTS = ('range', 'newest', 'oldest')

# How many pool snapshots a worker keeps loaded; recency keeps probes on the
# newest few, so older ones are reloaded only now and then.
_POOL_CACHE_SIZE = 8


def press_engine_directions(engine, directions):
  """Press each agent's direction (an engine action index; 0 presses
  nothing) on a gfootball `engine` ahead of its next step(), so a factored
  action's direction and button act in the same step
  (kick_hold.ActionLayout.split).

  `directions` has one entry per agent the caller controls, in step()'s
  order: the left team's 11, then (in a self-play engine) the right team's,
  which are turned the way FootballEnv turns every action it sends for
  that team.  step() itself sends only one action per agent, so this is the
  only way to press two in one step; FootballPufferEnv and the scoring
  scripts both use it.  An angle code (kick_hold.ANGLE_CODES on, a
  direction between the 16 named ones) is held at its angle, half a turn
  round for the right team.
  """
  football = engine.unwrapped
  action_set = football_action_set.get_action_set(football._config)
  for row in np.flatnonzero(directions):
    code = int(directions[row])
    if code >= kick_hold.ANGLE_CODES:
      action = football_action_set.direction_angle_action(
          kick_hold.angle_code_turns(code) + (0.5 if row >= 11 else 0.0))
    else:
      action = action_set[code]
      if row >= 11:
        action = observation_rotation.flip_single_action(action,
                                                         football._config)
      action = action._backend_action
    football._env._env.perform_action(action, bool(row < 11), int(row % 11))


def opponent_file(index):
  """The file name of opponent-pool snapshot `index` (0 oldest) in the
  pool directory: the trainer saves them, 'pool' probes load them."""
  return 'opponent_{:04d}.pt'.format(int(index))


class FootballPufferEnv(pufferlib.PufferEnv):
  """One GRF match exposed as 22 PufferLib agents.

  Every episode is an ADR scene (gfootball/adr.py): its settings are drawn
  from the ranges in `adr_shared`, the shared-memory array the trainer moves
  (or a fixed test difficulty, for evaluation pools).  Without `adr_shared`
  the ranges are private points at the start values: the start scene.

  A defence of defence.BOT (`frozen_defence_path` for every episode,
  `adr_probe_defence` for probes) is the engine's own AI at the difficulty
  in `bot_difficulty` (shared memory the trainer's adr.BotLadder writes,
  read at every bot episode's reset).  The engine's AI only defends for a
  team with no agents (players handed to it with builtin_ai walk to the
  halfway line when the magnet is off), so bot episodes are played in a
  second engine, built at the first one, where agents control the left team
  only and the left team always attacks.  The caller still sees 22 rows;
  the bot's are hidden like any other defence's.

  A probe defence of defence.POOL is a saved snapshot of the learner: the
  one in `opponent_dir` (opponent_file) that the probe's ADR `opponent`
  value names, out of the `adr_opponents` saved so far (see adr.py).  The
  newest few are kept loaded.

  `touch_scale` (shared_touch_scale, entity observations only) pays an agent
  that many reward when it gains the ball from a loose ball or the other
  team, at most once per agent per episode, so kicking the ball to regain it
  cannot farm the reward.  Learners on either team are paid, or with
  `touch_attack_only` the attacking team's only (paying defenders for
  winning the ball also pays them for the tackles that give away fouls, and
  a foul ends the episode at no cost); hidden rows never are.  It is not
  potential-based: it changes what is optimal while it lasts, which is why
  the trainer anneals it (--touch-reward).  It never counts as a goal.
  `dead_ball_touches` pays an agent up to that many more times per episode,
  each for gaining a dead ball (loose and still for DEAD_BALL_STEPS steps),
  at the same scale: once every agent has had its first touch, nothing else
  pays for fetching a ball everyone has left.  A kicked ball moves, so
  kicking it away and regaining it cannot farm this.

  `fetch_reward` (FETCH_REWARDS, entity observations only) turns every
  episode into the fetch drill: a still ball (fetch_drill_values), the left
  team fetching, idle hidden defenders, and the first attacker touch ending
  the episode.  It replaces every other reward with: 'none' nothing;
  'team_potential' strict shaping on the nearest attacker's distance, paid
  to all attackers; 'agent_potential' strict shaping on each attacker's own
  distance; 'touch_team' 1 to all attackers on the touch; 'touch_agent' 1 to
  the toucher.  The potentials telescope, so they cannot change any action's
  true advantage; the touch rewards can.  `attacking_team` 'left'
  makes the left team attack in the self-play engine too (evaluation pools,
  so every defence plays the same scenes as the bot); None alternates.
  """

  # The pitch-size option and the (length, width) scales of the current
  # episode (see __init__); full size unless the option says otherwise.
  _pitch_scale = None
  _pitch = pitch.FULL_SIZE
  # Likewise off unless __init__ says otherwise: a full match instead of a
  # scene (match_fraction), and the possession potential.
  _match = False
  _possession_potential_scale = 0.0

  def __init__(self, env_name=adr.SCENARIO, buf=None, seed=0,
               frame_stack=4, sort_players=True, frozen_defence_path=None,
               frozen_defence_horizon=32, ball_potential_scale=0.0,
               potential_gamma=0.99, player_potential_scale=0.0,
               observation='simple115', player_potential_fade_speed=0.0,
               adr_shared=None, adr_probe_fraction=0.0, adr_generations=None,
               adr_minimums=None,
               adr_probe_defence=defence.RANDOM, bot_difficulty=None,
               attacking_team=None, opponent_dir=None,
               adr_opponents=None, adr_opponent_recency=3.0,
               fetch_reward=None, touch_scale=None, touch_attack_only=False,
               pitch_scale=None,
               lateral_scaling='absolute', kick_hold_steps=1,
               wide_practice_fraction=0.0, wide_practice_width=0.0,
               power_kicks=False,
               directions=8, factored_actions=False,
               keeper_waits=False, keeper_margin=None,
               adr_probe_opponent='range', penalty_value=0.0,
               fsp_defence_fraction=0.0, fsp_defence_recency=1.0,
               fsp_defence_min_snapshots=1,
               dead_ball_touches=0, match_fraction=0.0,
               match_steps=600, foul_reward=0.0,
               possession_potential_scale=0.0):
    if touch_scale is not None and observation != 'entities':
      raise ValueError('the touch reward needs entity observations')
    if dead_ball_touches < 0:
      raise ValueError('dead_ball_touches must be non-negative')
    if dead_ball_touches and touch_scale is None:
      raise ValueError('dead_ball_touches pays at the touch reward scale, '
                       'so it needs touch_scale')
    self._touch_scale = touch_scale
    self._dead_ball_touches = int(dead_ball_touches)
    self._touch_attack_only = bool(touch_attack_only)
    # pitch_scale: the size of the pitch as a fraction of full size (gfootball/
    # env/pitch.py): None plays full size exactly as before; a number or a
    # (length, width) pair fixes it; anything with a `.value` (shared
    # memory the trainer writes, like touch_scale) is read at every reset,
    # so the pitch can grow over training.  Scenes are relative to the
    # pitch and shrink with it; observations keep their units.
    self._pitch_scale = pitch_scale
    if pitch_scale is not None:
      pitch.scales(self._read_pitch_scale())
    # Per team (0: rows 0-10, 1: rows 11-21): whether it held the ball last
    # step; per row: whether it has been paid this episode, and how many
    # dead-ball payments it has had; steps the ball has been dead so far.
    self._team_owned = np.zeros(2, dtype=bool)
    self._touch_paid = np.zeros(22, dtype=bool)
    self._dead_paid = np.zeros(22, dtype=np.int64)
    self._dead_steps = 0
    self._touches = 0
    self._dead_touches = 0
    # penalty_value (PENALTY_VALUE): an episode ending on a penalty awarded
    # to the attack pays its rows that many goals and the defence's rows
    # minus that (episode_outcome decides who was awarded it); 0 is off.
    if not np.isfinite(penalty_value) or penalty_value < 0:
      raise ValueError('penalty_value must be finite and non-negative')
    self._penalty_value = float(penalty_value)
    self._penalty_reward = 0.0
    # fsp_defence_fraction (FSP_DEFENCE_FRACTION): share of non-probe
    # training episodes where a historical pool snapshot plays the ATTACK
    # while the learner plays DEFENCE only (symmetric Fictitious Self-Play
    # balancing the 20% attack-only ADR probes).  Zero-shaping, 0 disables.
    if not np.isfinite(fsp_defence_fraction) or not 0.0 <= float(fsp_defence_fraction) <= 1.0:
      raise ValueError('fsp_defence_fraction must lie in [0, 1]')
    if not np.isfinite(fsp_defence_recency) or float(fsp_defence_recency) <= 0.0:
      raise ValueError('fsp_defence_recency must be finite and positive')
    if int(fsp_defence_min_snapshots) < 1:
      raise ValueError('fsp_defence_min_snapshots must be >= 1')
    self._fsp_defence_fraction = float(fsp_defence_fraction)
    self._fsp_defence_recency = float(fsp_defence_recency)
    self._fsp_defence_min_snapshots = int(fsp_defence_min_snapshots)
    # keeper_waits (KEEPER_WAITS): in a race for a loose ball the defending
    # keeper is held idle and its row hidden (never trained on those
    # frames, like other scripted ones) until an outfield player of either
    # side first has the ball.  Needs entity observations (the raw views
    # say which row is the keeper); a bot defence is never held.
    if keeper_waits and observation != 'entities':
      raise ValueError('keeper_waits needs entity observations')
    self._keeper_waits = bool(keeper_waits)
    # keeper_margin (KEEPER_MARGIN): the scenario counts the defending keeper
    # in the race for a loose ball (adr.KEEPER_MARGIN), so the attack starts
    # at least that much nearer the ball than the keeper, and the keeper
    # plays every step.  None leaves the keeper out.  Training envs only:
    # evaluation pools keep the scenes every earlier run was scored on.
    if keeper_margin is not None and not 0 <= float(keeper_margin) <= 1:
      raise ValueError('keeper_margin must lie in [0, 1]')
    self._keeper_margin = (None if keeper_margin is None
                           else float(keeper_margin))
    self._keeper_row = None
    self._keeper_waited = 0
    # Whether the touch reward paid an attacking row this step.
    self._attack_paid = False
    # What happened in the episode, for its info (no behaviour).
    self._outcome = episode_outcome.EpisodeOutcome()
    if fetch_reward is not None:
      if fetch_reward not in FETCH_REWARDS:
        raise ValueError('fetch_reward must be one of {}'.format(FETCH_REWARDS))
      if observation != 'entities':
        raise ValueError('the fetch drill needs entity observations')
      frozen_defence_path = defence.IDLE
      attacking_team = 'left'
      ball_potential_scale = 0.0
      player_potential_scale = 0.0
      adr_probe_fraction = 0.0
    self._fetch_reward = fetch_reward
    self._fetch_potential = None
    self._fetch_steps = 0
    self._fetch_held_toward = 0
    self._fetch_pressed_direction = 0
    if frame_stack not in (1, 4):
      raise ValueError('frame_stack must be 1 or 4')
    # 'simple115': simple115v2 made egocentric (and sorted); 'entities': the
    # per-entity rows of entity_observation, built from the raw engine views.
    if observation not in ('simple115', 'entities'):
      raise ValueError("observation must be 'simple115' or 'entities'")
    if observation == 'entities' and frame_stack != 1:
      raise ValueError('entity observations need frame_stack=1')
    self._observation = observation
    if lateral_scaling not in adr.LATERAL_SCALINGS:
      raise ValueError('lateral_scaling must be one of {}'.format(
          adr.LATERAL_SCALINGS))
    # How the scenario places the ball for a ball_lateral (adr.ball_y).
    self._lateral_scaling = lateral_scaling
    # One kick press counts as kick_hold_steps held steps (kick power,
    # gfootball/env/kick_hold.py), for the rows the caller acts for.
    # power_kicks adds kick_hold.POWER_ACTION_NAMES after the engine's
    # actions: a power kick holds its kick for full power, the default kicks
    # stay quick single presses.  directions 16 adds the 8 in-between
    # directions (football_action_set.DIRECTION16_NAMES) to the engine's
    # actions, which needs an engine built with them; more than 16 (factored
    # only) puts more between those, held by angle, which needs an engine
    # built with direction angles too.
    if directions not in kick_hold.DIRECTIONS:
      raise ValueError('directions must be one of {}'.format(
          kick_hold.DIRECTIONS))
    if directions > kick_hold.NAMED_DIRECTIONS and not factored_actions:
      raise ValueError('more than {} directions need factored '
                       'actions'.format(kick_hold.NAMED_DIRECTIONS))
    if (directions >= kick_hold.NAMED_DIRECTIONS and
        not football_action_set.DIRECTION16_SUPPORTED):
      raise ValueError('directions={} needs an engine built with the 16 '
                       'directions first on the path (ENGINE_DIR)'.format(
                           directions))
    if (directions > kick_hold.NAMED_DIRECTIONS and
        not football_action_set.DIRECTION_ANGLES_SUPPORTED):
      raise ValueError('directions={} needs an engine built with direction '
                       'angles first on the path (ENGINE_DIR)'.format(
                           directions))
    self._directions = directions
    self._power_kicks = bool(power_kicks)
    # factored_actions: each action is a (direction, button) pair pressed in
    # one step (kick_hold.ActionLayout); the direction goes to the engine
    # first, then the button as a flat action.
    self._layout = kick_hold.ActionLayout(directions, self._power_kicks,
                                          bool(factored_actions))
    self._kick_hold = kick_hold.KickHold(22, kick_hold_steps, power_kicks,
                                         directions)
    # Training (non-probe) episodes with ball_lateral drawn over
    # +- adr.WIDE_PRACTICE_REACHES one-kick reaches, so the policy practises
    # balls a single kick cannot score from; or, with wide_practice_width
    # above 0, over +- that width (clamped to ball_lateral's limits), so it
    # practises past the ADR edge out to the touchline-side limit.
    if not 0 <= wide_practice_fraction <= 1:
      raise ValueError('wide_practice_fraction must be in [0, 1]')
    if wide_practice_width < 0:
      raise ValueError('wide_practice_width must not be negative')
    self._wide_practice_fraction = float(wide_practice_fraction)
    self._wide_practice_width = float(wide_practice_width)
    self._wide_practice = False
    # Training (non-probe) episodes played as a full match from the kick-off
    # (adr.MATCH) instead of an ADR scene: both teams the learner, or the
    # frozen defence playing the right team; match_steps steps long.
    if not 0 <= match_fraction <= 1:
      raise ValueError('match_fraction must be in [0, 1]')
    if match_fraction and not 1 <= match_steps <= 3000:
      raise ValueError('match_steps must be in [1, 3000]')
    self._match_fraction = float(match_fraction)
    self._match_steps = int(match_steps)
    self._match = False
    # Scenes ending in a foul pay the fouled team foul_reward * foul_value
    # (see FREE_KICK_MODE); the episode's last ball owner (0/1) and the step
    # each team last pressed sliding attribute free kicks.
    if foul_reward < 0:
      raise ValueError('foul_reward must be non-negative')
    if foul_reward and penalty_value:
      raise ValueError('foul_reward already pays the attack for a penalty; '
                       'set it or penalty_value, not both')
    self._foul_reward = float(foul_reward)
    self._last_owner = None
    self._last_slide = [None, None]
    # Directions to press on the first step of an episode with held players.
    self._warmup_actions = None
    if not 0 <= adr_probe_fraction <= 1:
      raise ValueError('adr_probe_fraction must be in [0, 1]')
    # adr_generations (adr.shared_generations): the trainer's edge
    # generations, carried by every probe so a result from an edge that has
    # moved since is dropped.  adr_minimums: the trainer's raised lower
    # limits (--adr-head-start-min), so probes skip an edge held at one.
    self._adr = adr.AutomaticDomainRandomization(
        shared=adr_shared, opponents=adr_opponents,
        recency=adr_opponent_recency, generations=adr_generations,
        minimums=adr_minimums)
    self._adr_probe_fraction = float(adr_probe_fraction)
    self._adr_values = None
    self._adr_probe = None
    # The probed edge's generation when it was sampled (-1: no probe, or no
    # shared generations).
    self._adr_generation = -1
    for name, scale in (('ball_potential_scale', ball_potential_scale),
                        ('player_potential_scale', player_potential_scale),
                        ('player_potential_fade_speed',
                         player_potential_fade_speed)):
      if not np.isfinite(scale) or scale < 0:
        raise ValueError(name + ' must be finite and non-negative')
    if not 0 < potential_gamma <= 1:
      raise ValueError('potential_gamma must be in (0, 1]')
    self.num_envs = 1
    self.num_agents = 22
    self.agents_per_batch = self.num_agents
    if observation == 'entities':
      self.single_observation_space = gymnasium.spaces.Box(
          low=-np.inf, high=np.inf, shape=(entity_observation.SIZE,),
          dtype=np.float32)
    else:
      self.single_observation_space = gymnasium.spaces.Box(
          low=-1, high=1, shape=(115 * frame_stack,), dtype=np.float32)
    self.single_action_space = gymnasium.spaces.Discrete(self._layout.size)
    super().__init__(buf)

    self._env_name = env_name
    self._seed = int(seed)
    # Episode-level draws (ADR settings and probes) use their
    # own generator so they move nothing else.
    self._episode_rng = np.random.default_rng([self._seed, 0xad5])
    self._frame_stack = frame_stack
    self._sort_players = bool(sort_players)
    self._episode_loose_ball = False
    # The race for the ball as requested and as built (adr.RACE).
    self._race = None
    self._attacking_left = True
    self._active_mask = np.ones(self.num_agents, dtype=bool)
    # Scratch buffers reused by step(), so a transition allocates nothing.
    self._episode_active_mask = np.ones(self.num_agents, dtype=bool)
    self._step_actions = np.zeros(self.num_agents, dtype=np.int64)
    self._step_rewards = np.zeros(self.num_agents, dtype=np.float32)
    # Who defends when the caller does not (gfootball/env/defence.py): the
    # frozen defence plays every episode (evaluation pools), the probe
    # defence plays ADR probe episodes.  Either way the defending rows are
    # hidden from the caller, so they are never trained.
    def side(spec):
      # Random and idle defences draw from the 19 default actions; a
      # snapshot brings its own head, and to_base maps any power kick it
      # plays.
      return defence.Defence(spec, kick_hold.BASE_ACTION_COUNT, self._seed,
                             memory_window=frozen_defence_horizon,
                             sort_players=sort_players)
    if attacking_team not in (None, 'left', 'right'):
      raise ValueError("attacking_team must be None, 'left' or 'right'")
    self._attacking_team = attacking_team
    # The bot plays in its own engine (see the class docstring).
    self._frozen_bot = frozen_defence_path == defence.BOT
    self._probe_bot = adr_probe_defence == defence.BOT
    # Pool probes: one Defence per loaded snapshot, by index (insertion
    # order, so the oldest-loaded goes first when the cache is full).
    self._probe_pool = adr_probe_defence == defence.POOL
    # adr_probe_opponent (ADR_PROBE_OPPONENT): which pool snapshot defends
    # a probe, 'range' the one its ADR opponent value names (drawn from
    # the opponent range like the other settings) or 'newest' always the
    # newest saved (adr_opponents - 1); then the opponent setting is never
    # probed itself.  'oldest': a probe of any other setting is defended by
    # the oldest snapshot in the opponent range (its lower edge), so the
    # scene settings are judged against a fixed weak defence and the
    # opponent setting alone (still probed at its edges) tracks how strong a
    # defence the attack beats.
    if adr_probe_opponent not in PROBE_OPPONENTS:
      raise ValueError('adr_probe_opponent must be one of {}'.format(
          PROBE_OPPONENTS))
    self._probe_newest = adr_probe_opponent == 'newest'
    self._probe_oldest = adr_probe_opponent == 'oldest'
    self._adr_opponents = adr_opponents
    if self._probe_pool and (opponent_dir is None or adr_opponents is None):
      raise ValueError("the 'pool' probe defence needs opponent_dir and "
                       'adr_opponents')
    self._opponent_dir = opponent_dir
    self._pool_defences = {}
    self._make_side = side
    self._bot_difficulty = (adr.shared_bot_difficulty()
                            if bot_difficulty is None else bot_difficulty)
    self._frozen_defence = (None if frozen_defence_path in (None, defence.BOT)
                            else side(frozen_defence_path))
    self._probe_defence = (None if self._probe_bot or self._probe_pool
                           else side(adr_probe_defence))
    # The defence of the current episode (None: the caller, self-play, or
    # the bot), and its actions for the next step, computed with each
    # observation.
    self._episode_defence = self._frozen_defence
    self._episode_attack = None
    self._bot_episode = False
    self._defence_actions = None
    self._attack_actions = None
    # How the episode's defence/attack actions reach the engine: each side's
    # own layout and kick holds (kick_hold.SideActions), one per layout seen.
    self._defence_side = None
    self._attack_side = None
    self._side_actions_by_layout = {}
    # Entity mode: the engine's raw per-agent views of the latest frame, and
    # the sticky buttons each agent holds (entity_observation.press_buttons).
    self._raw_views = None
    self._sticky = np.zeros(
        (self.num_agents, entity_observation.STICKY_ACTIONS), dtype=np.float32)
    # The self-play engine (22 agents; never built if the bot plays every
    # episode), the bot engine (built at the first bot episode) and the one
    # playing the current episode.
    self._env = None if self._frozen_bot else self._make_env(bot=False)
    self._bot_env = None
    self._engine = self._env
    # Where each engine's episode counter started, so an in-place reseed can
    # put it back there.
    self._initial_episode_numbers = {}
    if self._env is not None:
      self._initial_episode_numbers[id(self._env)] = self._env.unwrapped._config[
          'episode_number']
    self._episode_return = np.zeros(2, dtype=np.float32)
    self._episode_length = 0
    # Goals are far too rare to read progress from: a whole evaluation yields
    # a handful. These two move every step, so they show whether play is
    # improving before it starts converting.
    self._possession_steps = 0
    self._advance_sum = 0.0
    # Match bookkeeping (goals left/right, steps owned by either team, steps
    # loose and still), reset with every episode.
    self._match_goals = [0, 0]
    self._match_owned = 0
    self._match_dead = 0
    self._match_set_piece = 0
    self._match_frozen = False
    # Potential-based shaping on the ball's progress toward the attacked
    # goal.  The score reward stays the only thing that defines success;
    # shaping is added to the rewards the learner sees and nothing else.
    self._ball_potential_scale = float(ball_potential_scale)
    self._player_potential_scale = float(player_potential_scale)
    self._player_potential_fade_speed = float(player_potential_fade_speed)
    # +scale to the team that owns the ball and -scale to the other (0 when
    # it is loose), so winning the ball pays at once.  The self-play defence
    # of the 2026-12 foul-fix runs, no longer able to foul, let its own
    # attack score 0.62-0.88 of easy scenes (analysis/selfplay-gap-20261201).
    self._possession_potential_scale = float(possession_potential_scale)
    self._potential_gamma = float(potential_gamma)
    self._attack_potential = 0.0
    self._defence_potential = 0.0
    self._shaping_return = np.zeros(2, dtype=np.float32)

  @staticmethod
  def _ball_advance(raw_observations, attacking_left):
    """Ball x in [-1, 1], signed so +1 is the goal being attacked."""
    frame = np.asarray(raw_observations, dtype=np.float32).reshape(
        22, -1)[0, -115:]
    return float(frame[88] if attacking_left else -frame[88])

  def _set_potentials(self, raw_observations):
    """Initialise both teams' combined potentials from the new episode."""
    self._attack_potential, self._defence_potential = self._potentials(
        raw_observations)

  def _potentials(self, raw_observations):
    """Return attacker/defender potentials before egocentric normalisation.

    Row zero is the left team's absolute view: left teammates occupy 0:22,
    right teammates 44:66, and the ball 88:90. Both teams approach that same
    ball; the episode's designated attacker only changes the return order.
    The ball term is ball_potential (distance to the attacked goal centre)
    for the attack and exactly its negative for the defence, so it is
    zero-sum.  Adding fixed state potentials preserves their telescoping
    property; both terms use the same discount and terminal correction.
    The player terms are weighted by settled_ball_weight of the observed
    ball speed (91:93), which is also part of the state.
    """
    frame = np.asarray(raw_observations, dtype=np.float32).reshape(
        22, -1)[0, -115:]
    advance = self._ball_advance(raw_observations, self._attacking_left)
    ball = ball_potential(advance, frame[89], self._ball_potential_scale,
                          goal=self._pitch[0])
    if self._match:
      # Both teams attack in a match: the left team's potential is the
      # mean of its own attacking potential and minus the right team's, so
      # it is zero on the halfway line and the game stays zero-sum.
      ball = 0.5 * (ball - ball_potential(-advance, frame[89],
                                          self._ball_potential_scale,
                                          goal=self._pitch[0]))
    weight = settled_ball_weight(
        np.hypot(frame[91], frame[92] * _Y_TO_X_DISTANCE),
        self._player_potential_fade_speed)
    left = weight * closest_player_potential(
        frame[:22], frame[88:90], self._player_potential_scale)
    right = weight * closest_player_potential(
        frame[44:66], frame[88:90], self._player_potential_scale)
    attack, defence = (left, right) if self._attacking_left else (right, left)
    # simple115v2 94:97 is the none/left/right ownership one-hot.
    owner = int(np.argmax(frame[94:97]))
    held = 0.0 if owner == 0 else (
        1.0 if (owner == 1) == self._attacking_left else -1.0)
    held *= self._possession_potential_scale
    return ball + attack + held, -ball + defence - held

  def _make_env(self, bot):
    """A headless engine: self-play (22 agents) or, with `bot`, agents on
    the left team only, the left team attacking every episode and the right
    team left to the engine's AI."""
    options = {
        'action_set': 'default' if self._directions == 8 else 'directions16',
        'fast_mode': True,
        'game_engine_random_seed': self._seed,
        # simple115v2 does not encode sticky actions, and producing them
        # costs ten engine queries per controlled player per step.
        'needs_sticky_actions': False,
        'real_time': False,
    }
    if self._lateral_scaling != 'absolute':
      options[adr.LATERAL_SCALING] = self._lateral_scaling
    if self._keeper_margin is not None:
      options[adr.KEEPER_MARGIN] = self._keeper_margin
    if bot:
      options[adr.ATTACKING_TEAM] = 'left'
    elif self._attacking_team is not None:
      options[adr.ATTACKING_TEAM] = self._attacking_team
    return football_env.create_environment(
        env_name=self._env_name,
        representation=('raw' if self._observation == 'entities'
                        else 'simple115v2'),
        rewards='scoring',
        render=False,
        write_goal_dumps=False,
        write_full_episode_dumps=False,
        write_video=False,
        stacked=self._frame_stack == 4,
        number_of_left_players_agent_controls=11,
        number_of_right_players_agent_controls=0 if bot else 11,
        extra_players=None,
        other_config_options=options)

  def _bot_engine(self):
    """The bot engine, built on first use."""
    if self._bot_env is None:
      self._bot_env = self._make_env(bot=True)
      self._initial_episode_numbers[id(self._bot_env)] = (
          self._bot_env.unwrapped._config['episode_number'])
    return self._bot_env

  def _reset_match(self):
    self._adr_probe = None
    self._adr_generation = -1
    if self._episode_rng.random() < self._adr_probe_fraction:
      probe = self._adr.probe(self._episode_rng,
                             exclude=((adr.OPPONENT,) if self._probe_newest
                                      else ()))
      self._adr_values = probe.values
      self._adr_probe = (probe.index, probe.edge)
      self._adr_generation = probe.generation
      if self._probe_newest and self._probe_pool:
        self._adr_values[adr.OPPONENT] = float(
            max(0, self._adr_opponents.value - 1))
      elif (self._probe_oldest and self._probe_pool and
            probe.index != adr.PARAMETER_INDEX[adr.OPPONENT]):
        self._adr_values[adr.OPPONENT] = float(
            self._adr.ranges()[adr.PARAMETER_INDEX[adr.OPPONENT]][adr.LOWER])
    else:
      self._adr_values = self._adr.sample(self._episode_rng)
    if self._fetch_reward:
      self._adr_values = fetch_drill_values(self._episode_rng)
    self._wide_practice = False
    self._match = False
    # Drawn only when enabled, so runs without it keep their sequence.
    if (self._adr_probe is None and self._match_fraction > 0 and
        not self._fetch_reward and
        self._episode_rng.random() < self._match_fraction):
      self._adr_values = dict(self._adr_values)
      self._adr_values[adr.MATCH] = float(self._match_steps)
      self._match = True
    if (self._adr_probe is None and not self._match and
        self._wide_practice_fraction > 0 and
        self._episode_rng.random() < self._wide_practice_fraction):
      width = (min(self._wide_practice_width,
                   adr.PARAMETERS[adr.PARAMETER_INDEX['ball_lateral']].maximum)
               if self._wide_practice_width > 0 else
               adr.WIDE_PRACTICE_REACHES * adr.one_kick_reach(
                   adr.REACH_REFERENCE_DISTANCE))
      self._adr_values['ball_lateral'] = float(
          self._episode_rng.uniform(-width, width))
      self._wide_practice = True
    self._kick_hold.reset()
    probe = self._adr_probe is not None
    self._bot_episode = self._probe_bot if probe else self._frozen_bot
    self._engine = self._bot_engine() if self._bot_episode else self._env
    config = self._engine.unwrapped._config
    config[adr.VALUES] = self._adr_values
    if self._pitch_scale is not None:
      self._pitch = pitch.scales(self._read_pitch_scale())
      config[pitch.PITCH_SCALE] = self._pitch
    if self._bot_episode:
      config[adr.BOT_DIFFICULTY] = float(self._bot_difficulty.value)
    self._episode_defence = (
        None if self._bot_episode else
        self._pool_defence(self._adr_values[adr.OPPONENT])
        if probe and self._probe_pool else
        self._probe_defence if probe else self._frozen_defence)
    self._episode_attack = None
    if (not probe and not self._match and self._episode_defence is None and
        not self._bot_episode and self._probe_pool and
        self._fsp_defence_fraction > 0 and
        int(self._adr_opponents.value) >= self._fsp_defence_min_snapshots and
        self._episode_rng.random() < self._fsp_defence_fraction):
      count = int(self._adr_opponents.value)
      if self._fsp_defence_recency == 1.0:
        snap_index = int(self._episode_rng.integers(0, count))
      else:
        snap_index = min(count - 1, int(
            self._episode_rng.random() ** (1.0 / self._fsp_defence_recency) * count))
      self._episode_attack = self._pool_defence(snap_index)
    if self._episode_defence is not None:
      self._episode_defence.start_episode()
      self._defence_side = self._side_actions(self._episode_defence.layout)
      self._defence_side.reset()
    if self._episode_attack is not None:
      self._episode_attack.start_episode()
      self._attack_side = self._side_actions(self._episode_attack.layout)
      self._attack_side.reset()
    observations = self._from_engine(self._engine.reset())
    self._sticky.fill(0)
    scene = adr.read_scene(config)
    self._attacking_left = scene.attacking_left
    self._episode_loose_ball = scene.loose_ball
    self._race = scene.race
    # keeper_waits: in a race for a loose ball the defending keeper stands
    # idle, its row hidden, until an outfield player first has the ball.
    self._keeper_row = None
    self._keeper_waited = 0
    if self._keeper_waits and scene.loose_ball and not self._bot_episode:
      self._keeper_row = self._defending_keeper_row()
    self._set_active_players()
    # A scene with held players (ADR held_share) presses their directions on
    # the first step.  Every row is hidden for that step, so the trainer
    # (which skips all-zero rows) never trains on actions the policy did not
    # choose.
    held = scene.held_directions
    self._warmup_actions = held if held.any() else None
    if self._warmup_actions is not None:
      self._active_mask.fill(False)
    if (self._ball_potential_scale or self._player_potential_scale or
        self._possession_potential_scale):
      self._set_potentials(observations)
    if self._fetch_reward in ('team_potential', 'agent_potential'):
      self._fetch_potential = self._fetch_potentials()
    self._fetch_steps = 0
    self._fetch_held_toward = 0
    self._fetch_pressed_direction = 0
    if self._touch_scale is not None:
      self._reset_touches()
      self._read_touches()
    self._outcome.start(self._outcome_view(observations),
                        self._attacking_left, scene.loose_ball,
                        bool(config.ScenarioConfig().offsides))
    return observations

  def _reset_touches(self):
    """Forget every touch paid and the ball's dead time (a new episode)."""
    self._team_owned.fill(False)
    self._touch_paid.fill(False)
    self._dead_paid.fill(0)
    self._dead_steps = 0
    self._touches = 0
    self._dead_touches = 0

  def _read_pitch_scale(self):
    """The pitch scale asked for now: the option itself, or its `.value`
    when it is shared memory."""
    return getattr(self._pitch_scale, 'value', self._pitch_scale)

  def _read_touches(self):
    """The rows that just gained the ball for their team (none or one), as
    each team's own views report it, and remember who holds it now."""
    gained = []
    for team, start in enumerate((0, 11)):
      view = self._raw_views[start]
      owned = int(view['ball_owned_team']) == 0
      if owned and not self._team_owned[team]:
        owner = view['ball_owned_player']
        gained.extend(
            start + agent for agent in range(11)
            if self._raw_views[start + agent]['active'] == owner)
      self._team_owned[team] = owned
    return gained

  def _touch_rewards(self, active_mask):
    """This step's touch pay for all 22 rows: the current scale to any
    visible row that just gained the ball and has not been paid this
    episode, or (dead_ball_touches) gained a dead ball and has payments
    left; with touch_attack_only, attacking rows only."""
    rewards = np.zeros(self.num_agents, dtype=np.float32)
    scale = float(self._touch_scale.value)
    attack = self._attacking_rows()
    # Whether the ball was dead before this step's gain.
    dead = self._dead_steps >= DEAD_BALL_STEPS
    gained = self._read_touches()
    if self._dead_ball_touches:
      view = self._raw_views[0]
      still = (int(view['ball_owned_team']) == -1 and float(np.hypot(
          *np.asarray(view['ball_direction'])[:2])) < DEAD_BALL_SPEED)
      self._dead_steps = self._dead_steps + 1 if still else 0
    for row in gained:
      attacking = attack.start <= row < attack.stop
      if self._touch_attack_only and not attacking:
        continue
      if not active_mask[row] or scale <= 0:
        continue
      if not self._touch_paid[row]:
        self._touch_paid[row] = True
      elif dead and self._dead_paid[row] < self._dead_ball_touches:
        self._dead_paid[row] += 1
        self._dead_touches += 1
      else:
        continue
      self._touches += 1
      rewards[row] = scale
      self._attack_paid |= attacking
    return rewards

  def _fetch_offsets(self):
    """The attackers' (agent order) offsets to the ball, y in x-distance
    units, where the eight directions are evenly spaced."""
    view = self._raw_views[0]
    players = [self._raw_views[agent]['active'] for agent in range(11)]
    offsets = (np.asarray(view['ball'][:2], dtype=np.float64) -
               np.asarray(view['left_team'], dtype=np.float64)[players])
    offsets[:, 1] *= _Y_TO_X_DISTANCE
    return offsets

  def _fetch_potentials(self):
    """Each attacker's potential: minus its own distance to the ball, or
    with 'team_potential' minus the nearest attacker's, for all of them."""
    distances = np.linalg.norm(self._fetch_offsets(), axis=1)
    if self._fetch_reward == 'team_potential':
      distances = np.full(11, distances.min())
    return -_FETCH_POTENTIAL_SCALE * distances

  def _record_fetch_behaviour(self, actions):
    """Count, for this step's nearest attacker, whether it pressed a
    direction and whether the direction it now holds points at the ball."""
    offsets = self._fetch_offsets()
    nearest = int(np.argmin(np.linalg.norm(offsets, axis=1)))
    held = self._sticky[nearest, :8]
    toward = int(np.argmax(_FETCH_DIRECTIONS @ offsets[nearest]))
    self._fetch_steps += 1
    self._fetch_held_toward += int(held.any() and held.argmax() == toward)
    self._fetch_pressed_direction += int(1 <= actions[nearest] <= 8)

  def _fetch_rewards(self, touched, done):
    """This step's rewards for all 22 rows under the drill's reward."""
    rewards = np.zeros(self.num_agents, dtype=np.float32)
    if self._fetch_potential is not None:
      current = self._fetch_potentials()
      rewards[:11] = (0.0 if done else self._potential_gamma * current
                      ) - self._fetch_potential
      self._fetch_potential = current
    if touched and self._fetch_reward == 'touch_team':
      rewards[:11] = 1.0
    if touched and self._fetch_reward == 'touch_agent':
      owner = self._raw_views[0]['ball_owned_player']
      players = [self._raw_views[agent]['active'] for agent in range(11)]
      rewards[players.index(owner)] = 1.0
    return rewards

  def _pool_defence(self, opponent):
    """The Defence playing pool snapshot `opponent` (an ADR opponent
    value), loaded on first use and kept among the _POOL_CACHE_SIZE most
    recently loaded (the trainer writes each pool snapshot once, so the
    cache never goes stale)."""
    index = int(round(opponent))
    if index not in self._pool_defences:
      if len(self._pool_defences) >= _POOL_CACHE_SIZE:
        del self._pool_defences[next(iter(self._pool_defences))]
      self._pool_defences[index] = self._make_side(
          os.path.join(self._opponent_dir, opponent_file(index)))
    return self._pool_defences[index]

  def _outcome_view(self, observations):
    """The left team's raw view of the latest frame (absolute
    coordinates) for the episode outcome, or in a simple115 match its
    stand-in built from `observations` (episode_outcome.frame_view)."""
    if self._observation == 'entities':
      return self._raw_views[0]
    return episode_outcome.frame_view(np.asarray(
        observations, dtype=np.float32).reshape(self.num_agents, -1)[0, -115:])

  def _side_actions(self, layout):
    """The kick_hold.SideActions that plays a defence of `layout` in this
    match (holding default kicks kick_hold_steps like the learner's and
    power kicks at full power), built once per layout; refuses a layout
    this match's engine cannot play."""
    if layout not in self._side_actions_by_layout:
      self._side_actions_by_layout[layout] = kick_hold.SideActions(
          layout, 11, self._kick_hold.steps, self._directions)
    return self._side_actions_by_layout[layout]

  def _defending_rows(self):
    return slice(11, 22) if self._attacking_left else slice(0, 11)

  def _attacking_rows(self):
    return slice(0, 11) if self._attacking_left else slice(11, 22)


  def _set_active_players(self):
    self._active_mask.fill(True)
    if self._episode_defence is not None or self._bot_episode:
      # The defence is acted by this worker or the bot, never the caller.
      self._active_mask[self._defending_rows()] = False
    if self._episode_attack is not None:
      # FSP defence episode: the attack is acted by a historical pool
      # snapshot, so only the defending rows are trained.
      self._active_mask[self._attacking_rows()] = False
    if self._keeper_row is not None:
      # A waiting keeper is scripted: hidden like any scripted row.
      self._active_mask[self._keeper_row] = False

  def _defending_keeper_row(self):
    """The defending row that controls its team's keeper (each team's own
    views list its players as left_team), or None."""
    defending = self._defending_rows()
    for row in range(defending.start, defending.stop):
      view = self._raw_views[row]
      player = int(view['active'])
      if player >= 0 and int(view['left_team_roles'][player]) == 0:
        return row
    return None

  @staticmethod
  def _outfield_touched(view):
    """Whether an outfield player of either side has the ball in `view`
    (the left team's raw view)."""
    team = int(view['ball_owned_team'])
    if team < 0:
      return False
    roles = view['left_team_roles' if team == 0 else 'right_team_roles']
    return int(roles[int(view['ball_owned_player'])]) != 0

  def _adr_info(self):
    """Episode-end ADR fields: whether it was a probe, which setting and
    edge it tested (-1 if none) and that edge's generation when it was
    sampled (-1 if none or not shared), every setting it was played with
    and its race for the ball as requested and as built (adr.RACE:
    race_feasible, race_<attacker|defender>_distance and
    race_requested_<attacker|defender>, race_keeper_distance and
    race_fetch_capped, whether the keeper shortened fetch_distance:
    adr.KEEPER_MARGIN)."""
    index, edge = self._adr_probe if self._adr_probe else (-1, -1)
    info = {'adr_probe': float(self._adr_probe is not None),
            'adr_parameter': float(index), 'adr_edge': float(edge),
            'adr_generation': float(self._adr_generation),
            'wide_practice': float(self._wide_practice)}
    for name, value in self._adr_values.items():
      info['adr_' + name] = float(value)
    if ((self._probe_newest or self._probe_oldest) and self._adr_probe and
        self._probe_pool):
      # The pool snapshot that defended this probe (the newest saved).
      info['probe_opponent'] = float(self._adr_values[adr.OPPONENT])
    if self._race:
      info['race_feasible'] = float(self._race['feasible'])
      for name in ('attacker', 'defender'):
        info['race_{}_distance'.format(name)] = float(self._race[name])
        info['race_requested_' + name] = float(
            self._race['requested_' + name])
      info['race_keeper_distance'] = float(self._race['keeper'])
      info['race_fetch_capped'] = float(
          self._race.get('fetch_capped', False))
    return info

  def _from_engine(self, observations):
    """simple115v2 frames of what the engine returned, for this env's own use.

    Shaping, possession and ball-advance bookkeeping read simple115v2 frames
    in every mode.  In entity mode the engine returns raw per-agent views;
    they are kept for _write_observations and converted here exactly as
    the simple115v2 wrapper would.  The bot engine returns the left team's
    11 only; they are repeated to stand in for the bot's 11, whose rows are
    hidden and never read (each team's rows come from its own views).
    """
    if self._bot_episode:
      observations = (list(observations) * 2
                      if self._observation == 'entities' else
                      np.concatenate([observations, observations]))
    if self._observation != 'entities':
      return observations
    self._raw_views = observations
    return wrappers.Simple115StateWrapper.convert_observation(
        observations, True)

  def _write_observations(self, observations):
    """Fill the agent rows the trainer reads, then hide inactive agents.

    `observations` are simple115v2 frames (made egocentric and sorted here);
    in entity mode the rows come from the raw views kept by _from_engine.
    """
    if self._observation == 'entities':
      entity_observation.build(
          self._raw_views, self._sticky, out=self.observations,
          pitch_scale=None if self._pitch_scale is None else self._pitch)
    else:
      observations = np.asarray(observations, dtype=np.float32)
      if observations.shape != self.observations.shape:
        raise ValueError('Expected observations with shape {}, got {}'.format(
            self.observations.shape, observations.shape))
      self.observations[:] = observations
      normalize_egocentric(self.observations)
      if self._sort_players:
        sort_players_by_distance(self.observations)
    if self._episode_defence is not None:
      # The defence reads its rows before they are hidden below.
      defending = self._defending_rows()
      self._defence_actions = self._episode_defence.act(
          self.observations[defending],
          np.asarray(observations, dtype=np.float32).reshape(
              self.num_agents, -1)[defending])
    if self._episode_attack is not None:
      # Historical pool attack reads its rows before they are hidden below.
      attacking = self._attacking_rows()
      self._attack_actions = self._episode_attack.act(
          self.observations[attacking],
          np.asarray(observations, dtype=np.float32).reshape(
              self.num_agents, -1)[attacking])
    self.observations[~self._active_mask] = 0

  def reset(self, seed=None):
    if seed is not None:
      # Reseed in place instead of rebuilding the engine (10-20 s).  A fresh
      # engine is fully determined by these two values: the engine reseeds
      # its RNG from the scenario seed at every kickoff, and spawns depend
      # only on (seed, episode number).  This runs even for an unchanged
      # seed, so a reused evaluation pool replays the same episodes each time.
      self._seed = int(seed)
      for engine in (self._env, self._bot_env):
        if engine is not None:
          config = engine.unwrapped._config
          config['game_engine_random_seed'] = self._seed
          config['episode_number'] = self._initial_episode_numbers[id(engine)]
      # ADR settings and the defences are drawn here, not by the engine;
      # only a reseeding reset restarts the defences' streams.
      self._episode_rng = np.random.default_rng([self._seed, 0xad5])
      for side in (self._frozen_defence, self._probe_defence,
                   *self._pool_defences.values()):
        if side is not None:
          side.reseed(self._seed)
    self._write_observations(self._reset_match())
    self.rewards.fill(0)
    self.terminals.fill(False)
    self.truncations.fill(False)
    self._episode_return.fill(0)
    self._shaping_return.fill(0)
    self._episode_length = 0
    self._possession_steps = 0
    self._advance_sum = 0.0
    self._match_goals = [0, 0]
    self._match_owned = 0
    self._match_dead = 0
    self._match_set_piece = 0
    self._match_frozen = False
    self._last_owner = None
    self._last_slide = [None, None]
    return self.observations, []

  def step(self, actions):
    # _reset_match rewrites _active_mask mid-step, so the mask that governs
    # this transition has to be snapshotted first.  Reuse the buffers rather
    # than allocating three arrays on every step.
    episode_active_mask = self._episode_active_mask
    np.copyto(episode_active_mask, self._active_mask)
    np.copyto(self._step_actions, np.asarray(actions).reshape(self.num_agents),
              casting='unsafe')
    # Each row's direction to press first (a factored action's; idle
    # otherwise) and the flat action sent after it.
    directions, actions = self._layout.split(self._step_actions)
    actions[~episode_active_mask] = 0
    directions[~episode_active_mask] = 0
    # A held kick keeps the held direction too.
    held = self._kick_hold.apply(actions, controlled=episode_active_mask)
    directions[held] = 0
    warmup = self._warmup_actions is not None
    if self._episode_defence is not None:
      # Read with the defence's own layout and kick holds (it may have been
      # trained with other directions or power kicks than this match); on
      # an opening step its rows holding a scripted direction start none.
      defending = self._defending_rows()
      controlled = (self._warmup_actions[defending] == 0 if warmup
                    else None)
      if self._keeper_row is not None:
        # A waiting keeper starts no kick hold either.
        controlled = (np.ones(11, dtype=bool) if controlled is None
                      else controlled.copy())
        controlled[self._keeper_row - defending.start] = False
      directions[defending], actions[defending] = self._defence_side(
          self._defence_actions, controlled=controlled)
    if self._episode_attack is not None:
      attacking = self._attacking_rows()
      controlled = (self._warmup_actions[attacking] == 0 if warmup
                    else None)
      directions[attacking], actions[attacking] = self._attack_side(
          self._attack_actions, controlled=controlled)
    if warmup:
      pressed = self._warmup_actions > 0
      actions[pressed] = self._warmup_actions[pressed]
      directions[pressed] = 0
      self._warmup_actions = None
    if self._keeper_row is not None:
      # The defending keeper waits: no button, no direction.
      actions[self._keeper_row] = 0
      directions[self._keeper_row] = 0
      self._keeper_waited += 1
    if self._observation == 'entities':
      entity_observation.press_buttons(self._sticky, directions)
      entity_observation.press_buttons(self._sticky, actions)
    if directions.any():
      press_engine_directions(
          self._engine, directions[:11] if self._bot_episode else directions)
    if self._fetch_reward:
      self._record_fetch_behaviour(np.where(directions > 0, directions, actions))
    # The bot engine takes the left team's 11 actions only.
    observations, _, done, info = self._engine.step(
        actions[:11] if self._bot_episode else actions)
    observations = self._from_engine(observations)
    if (self._keeper_row is not None and
        self._outfield_touched(self._raw_views[0])):
      # An outfield player has the ball: the keeper plays from the next
      # step (and its row is visible from this observation).
      self._keeper_row = None
      self._set_active_players()
    rewards = centralized_score_rewards(
        info['score_reward'], episode_active_mask, out=self._step_rewards)
    for team, team_slice in enumerate((slice(0, 11), slice(11, 22))):
      team_active = episode_active_mask[team_slice]
      if team_active.any():
        self._episode_return[team] += rewards[team_slice][team_active].mean()
    self._episode_length += 1
    frame = np.asarray(observations, dtype=np.float32).reshape(
        self.num_agents, -1)[0, -115:]
    # simple115v2: 88 is ball x, 94:97 is a none/left/right ownership one-hot.
    owner = int(np.argmax(frame[94:97]))
    attacking_owner = 1 if self._attacking_left else 2
    if owner == attacking_owner:
      self._possession_steps += 1
    if self._match:
      score_reward = float(info['score_reward'])
      if score_reward > 0:
        self._match_goals[0] += 1
      elif score_reward < 0:
        self._match_goals[1] += 1
      # Owned by either team, or loose and still (simple115v2 91:93 is the
      # ball's movement).
      self._match_owned += owner != 0
      self._match_dead += owner == 0 and float(
          np.hypot(frame[91], frame[92])) < DEAD_BALL_SPEED
      # simple115v2 108:115 is the game mode one-hot (0: normal play).
      self._match_set_piece = (self._match_set_piece + 1
                               if int(np.argmax(frame[108:115])) else 0)
      if self._match_set_piece > MATCH_SET_PIECE_LIMIT and not done:
        done = True
        self._match_frozen = True
    touched = bool(self._fetch_reward) and owner == attacking_owner
    if self._fetch_reward:
      done = bool(done) or touched
      rewards = self._fetch_rewards(touched, done)
    fouled = None
    if self._foul_reward and not self._match and not self._fetch_reward:
      if owner:
        self._last_owner = owner - 1
      for team, rows in enumerate((slice(0, 11), slice(11, 22))):
        if (actions[rows] == SLIDING_ACTION).any():
          self._last_slide[team] = self._episode_length
      if done:
        mode = int(np.argmax(frame[108:115]))
        fouled = foul_victim(
            mode, float(frame[88]), self._last_owner,
            [None if s is None else self._episode_length - s
             for s in self._last_slide])
      if fouled is not None:
        value = self._foul_reward * foul_value(
            mode, float(frame[88]), float(frame[89]), fouled)
        # Zero-sum like the score; the left team's share is +value when
        # it was fouled.
        rewards = rewards + centralized_score_rewards(
            value if fouled == 0 else -value, episode_active_mask)
    # +1 means the ball is on the goal being attacked, -1 the other end.
    advance = float(frame[88] if self._attacking_left else -frame[88])
    self._advance_sum += advance
    if (self._ball_potential_scale or self._player_potential_scale or
        self._possession_potential_scale):
      # Shape each side from its own combined state potential. The terminal
      # state has zero potential even on timeout or a conceded goal, so the
      # discounted shaping return is always exactly -Phi(initial state).
      current_attack, current_defence = self._potentials(observations)
      attack_shaping = potential_shaping(
          self._attack_potential,
          current_attack,
          self._potential_gamma, done)
      defence_shaping = potential_shaping(
          self._defence_potential,
          current_defence,
          self._potential_gamma, done)
      attacking_team = 0 if self._attacking_left else 1
      shaping = np.zeros(self.num_agents, dtype=np.float32)
      shaping[:11] = attack_shaping if attacking_team == 0 else defence_shaping
      shaping[11:] = defence_shaping if attacking_team == 0 else attack_shaping
      shaping[~episode_active_mask] = 0
      self._shaping_return[attacking_team] += attack_shaping
      self._shaping_return[1 - attacking_team] += defence_shaping
      rewards = rewards + shaping
      if not done:
        self._attack_potential = current_attack
        self._defence_potential = current_defence
    self._attack_paid = False
    if self._touch_scale is not None:
      rewards = rewards + self._touch_rewards(episode_active_mask)
    self._outcome.step(self._outcome_view(observations),
                       paid=self._attack_paid)
    self._penalty_reward = 0.0
    if done and self._penalty_value and not self._match:
      # A penalty awarded to the attack ends the episode before it is
      # taken: worth penalty_value of a goal, zero-sum like the score.
      attack_reward = info['score_reward'] * (
          1.0 if self._attacking_left else -1.0)
      if self._outcome.ending(self._outcome_view(observations),
                              attack_reward) == 'penalty_attack':
        self._penalty_reward = self._penalty_value
        rewards = rewards + centralized_score_rewards(
            self._penalty_value * (1.0 if self._attacking_left else -1.0),
            episode_active_mask)
    self.rewards[:] = rewards
    self.terminals.fill(done)
    self.truncations.fill(False)

    infos = []
    if done:
      attacking_return = self._episode_return[
          0 if self._attacking_left else 1]
      infos.append({
          # The attack scored: what ADR probes and every evaluation count.
          'success': float(attacking_return > 0),
          'attacking_left': float(self._attacking_left),
          'loose_ball': float(self._episode_loose_ball),
          **self._adr_info(),
          # Identifies the match, so an asynchronous evaluator can take a
          # fixed quota of episodes from every match.
          'env_seed': float(self._seed),
          'episode_length': self._episode_length,
          'possession_fraction': (
              self._possession_steps / max(1, self._episode_length)),
          'mean_ball_advance': (
              self._advance_sum / max(1, self._episode_length)),
          'left_episode_return': float(self._episode_return[0]),
          'right_episode_return': float(self._episode_return[1]),
          'attacking_shaping_return': float(
              self._shaping_return[0 if self._attacking_left else 1]),
          'score_reward': float(info['score_reward']),
      })
      if self._foul_reward and not self._match and not self._fetch_reward:
        attacking = 0 if self._attacking_left else 1
        infos[0].update({
            # Scenes that ended in a foul against the attack (a penalty, or
            # a free kick after the defence's slide), and against the defence.
            'attack_fouled': float(fouled == attacking),
            'defence_fouled': float(fouled == 1 - attacking),
            'attack_penalty': float(
                fouled == attacking and
                int(np.argmax(frame[108:115])) == PENALTY_MODE),
        })
      if not self._match:
        # First owner, loose-ball recoveries and how the episode ended (a
        # scene's: a match is kept out of the outcome/ shares like the
        # scenes' other averages).
        infos[0].update(self._outcome.finish(
            self._outcome_view(observations),
            info['score_reward'] * (1.0 if self._attacking_left else -1.0)))
      if self._match:
        # A match is not a scene: 'success' (an attack's goal) would mix
        # wins into the scenes' goal rate, so it reports its own keys.
        # Neither are its scene settings, length or one-sided possession,
        # which would skew the scenes' averages on the dashboard.
        left, right = self._match_goals
        record = infos[0]
        for key in [k for k in record if k.startswith('adr_') and
                    k != 'adr_probe'] + [
                        'success', 'loose_ball', 'attacking_left',
                        'episode_length', 'possession_fraction',
                        'mean_ball_advance', 'attacking_shaping_return']:
          record.pop(key, None)
        record.update({'match': 1.0, 'match_goals': float(left + right),
                       'match_length': float(self._episode_length),
                       'match_goal_difference': float(left - right),
                       'match_win': float(left > right),
                       'match_frozen': float(self._match_frozen),
                       'match_dead_fraction': (
                           self._match_dead / max(1, self._episode_length)),
                       'match_possession': (
                           self._match_owned / max(1, self._episode_length))})
      if self._touch_scale is not None:
        infos[0]['touches'] = float(self._touches)
        if self._dead_ball_touches:
          infos[0]['dead_ball_touches'] = float(self._dead_touches)
      if self._penalty_value:
        # The penalty value paid to the attack's rows (the defence's lost
        # it); success stays a goal scored.
        infos[0]['penalty_value_reward'] = float(self._penalty_reward)
      if self._fsp_defence_fraction > 0:
        infos[0]['fsp_defence'] = float(self._episode_attack is not None)
      if self._pitch_scale is not None:
        infos[0]['pitch_length_scale'] = float(self._pitch[0])
        infos[0]['pitch_width_scale'] = float(self._pitch[1])
      if self._keeper_waits:
        # Steps the defending keeper was held idle this episode.
        infos[0]['keeper_waited_steps'] = float(self._keeper_waited)
      if self._fetch_reward:
        infos[0].update({
            'success': float(touched),
            'fetch_touched': float(touched),
            'fetch_held_toward': (
                self._fetch_held_toward / max(1, self._fetch_steps)),
            'fetch_pressed_direction': (
                self._fetch_pressed_direction / max(1, self._fetch_steps)),
        })
      observations = self._reset_match()
      self._episode_return.fill(0)
      self._shaping_return.fill(0)
      self._episode_length = 0
      self._possession_steps = 0
      self._advance_sum = 0.0
      self._match_goals = [0, 0]
      self._match_owned = 0
      self._match_dead = 0
      self._match_set_piece = 0
      self._match_frozen = False
      self._last_owner = None
      self._last_slide = [None, None]
    elif warmup:
      # The held directions are pressed; the policy takes over from here.
      self._set_active_players()
    self._write_observations(observations)
    return (self.observations, self.rewards, self.terminals,
            self.truncations, infos)

  def close(self):
    for engine in (self._env, self._bot_env):
      if engine is not None:
        engine.close()
    self._env = self._bot_env = self._engine = None


def make_vector_env(num_envs=None, num_workers=None, batch_size=None,
                    reserved_cpus=2, seed=0, envs_per_worker=1,
                    async_batch_workers=None, **env_kwargs):
  """Create headless matches across PufferLib multiprocessing workers.

  Two independent ways to stop a GRF reset (far dearer than a step) from
  stalling the whole batch; they compose:

  ``envs_per_worker`` above 1 has each worker hold several matches, so a
  worker keeps stepping its other matches while one resets.

  ``async_batch_workers`` switches PufferLib to its fully asynchronous path:
  every recv() returns whichever that many workers finished first, in any
  order, so a worker stuck in a reset delays nobody else.  The caller must
  then track agents by the ids recv() returns.
  """
  if num_workers is None:
    available_cpus = (len(psutil.Process().cpu_affinity())
                      if hasattr(psutil.Process(), 'cpu_affinity') else
                      psutil.cpu_count(logical=False) or 1)
    num_workers = max(1, available_cpus - reserved_cpus)
  envs_per_worker = max(1, int(envs_per_worker))
  num_envs = num_workers * envs_per_worker if num_envs is None else num_envs
  batch_size = num_workers if batch_size is None else batch_size
  if num_envs % num_workers:
    raise ValueError('num_envs must be a multiple of num_workers')
  if batch_size % envs_per_worker:
    raise ValueError('batch_size must be a multiple of envs_per_worker')
  is_async = async_batch_workers is not None
  if is_async:
    if not 0 < async_batch_workers < num_workers:
      raise ValueError('async_batch_workers must be between 1 and '
                       'num_workers - 1')
    batch_size = async_batch_workers * (num_envs // num_workers)
  vecenv = pufferlib.vector.make(
      partial(FootballPufferEnv, **env_kwargs),
      backend=pufferlib.vector.Multiprocessing,
      num_envs=num_envs,
      num_workers=num_workers,
      batch_size=batch_size,
      zero_copy=not is_async,
      seed=seed)
  if is_async:
    # recv() reads these per call; make() does not accept sync_traj.
    vecenv.zero_copy = False
    vecenv.sync_traj = False
  vecenv.is_async = is_async
  return vecenv
