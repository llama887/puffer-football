"""Score one policy's attack against a chosen defence, optionally on video.

This is the fixed-opponent check used to compare training runs: the same
attack-vs-defence match on the same scenes, whatever opponents each run
trained against.

The attack is --checkpoint.  The defence (--defence) is:
  self      the same policy (what ADR training episodes play)
  random    uniform random actions (what the default ADR probes play)
  idle      no action at all
  PATH      any policy snapshot, simple115 or entity observation (the
            fixed defender used to score runs is a simple115 MLP)
  bot:LEVEL the game's built-in AI, LEVEL easy / medium / hard (0.05 / 0.6
            / 0.95, as in the stock 11_vs_11_*_stochastic scenarios) or a
            difficulty in [0, 1]
Every defence except the bot is gfootball/env/defence.py, exactly what the
training env and its evaluation pools play, and both sides' actions reach
the engine as the training env sends them (MatchActions): each side in its
own action layout with its own kick holds, and on a held-direction opening
every learner row hidden for that step (its policy reads zeros) while only
the scripted directions and a frozen defence's own actions are pressed.  The bot is the engine's own AI
(adr.BOT_DIFFICULTY) with the ADR scenes' physics (no magnet, no automatic
aiming), like the policies.  Its team has no agents at all: players handed
to the AI with the builtin_ai action do not defend when the magnet is off
(they walk to the halfway line, 2026-10-14), while uncontrolled players do.
Agents then control only the left team, so in bot matches the left team
attacks every scene (adr.ATTACKING_TEAM).  Bot episodes share the other
defences' ADR values but not their placements (which side, blocker lanes,
spawn jitter), since the other defences alternate sides.
Scenes (--scene):
  adr:difficulty:D   every ADR setting uniform over its range at test
                     difficulty D (adr set_difficulty; what the trainer's
                     evaluations play)
  adr:start          every ADR setting at its start value
  adr:full           every ADR setting uniform over its ranges
  adr:pin:NAME:EDGE  as adr:full with NAME pinned at edge 0 (low) or 1
                     (high), exactly like an ADR probe
The ADR ranges are each setting's valid limits, or with --adr-log the last
`ADR {json}` line of a training log (the ranges that run had reached).

Each episode records whether the attack scored and how the defence played:
whether it ever won the ball, how many outfield defenders were goal-side of
the ball and how close the nearest defender was while the attack had it.
With --video-dir every episode is rendered to webm; rendering needs an EGL
display, which Torch has on GPU nodes but not on the cs6xx CPU nodes.

--keeper-waits plays the training env's KEEPER_WAITS rule: on a loose-ball
scene the defending keeper is held idle (no button, no direction) until an
outfield player of either side has the ball.  A 'self' defence reads a
zero row for the waiting keeper, as the learner does in training; any other
defence reads its real rows, as the env's frozen defence does.  The bot is
never held.  Each episode then also records the steps the keeper waited and
whether it was still waiting when the episode ended.
--trace-episodes N writes the ball and every player's position for every
step of the first N episodes to OUTPUT with .trace.json for .json, which
needs no display (unlike video).
--keeper-margin M builds the scenes as training with KEEPER_MARGIN=M does
(adr.KEEPER_MARGIN: the defending keeper counts in the race for a loose
ball), and --head-start-min H raises defender_head_start's lower limit to H
in the scene ranges (training's ADR_HEAD_START_MIN); the default benchmark
uses neither, so its scenes stay those every earlier run was scored on.

Every episode records its race for the ball as built (adr.RACE) and
whether it was attack-first: the nearest attacker nearer the ball than the
nearest outfield defender and the defending keeper.  The summary's `split`
gives the goal rate, regains and first owners for attack-first and
defender-first scenes apart.
"""

import argparse
import json
import os
import tempfile

import numpy as np

import gfootball.env as football_env
from gfootball import adr
from gfootball.env import defence
from gfootball.env import kick_hold
from gfootball.env import episode_outcome
from gfootball.env import entity_observation
from gfootball.env import wrappers
from gfootball.env.puffer_env import FootballPufferEnv
from gfootball.env.puffer_env import press_engine_directions
from gfootball.env.puffer_policy import snapshot_action_layout
from gfootball.examples.train_puffer import ACTION_NAMES

# Training resets the recurrent state every rollout window (32 steps), so
# both sides restart their memory every 32 of their own steps and at every
# episode start (gfootball/env/defence.py).  Scores from before the defence
# module (2026-10-11) used other seeds and windows, so they do not reproduce
# exactly.
HORIZON = 32
# The built-in AI's difficulty per bot:LEVEL name.
BOT_LEVELS = {'easy': 0.05, 'medium': 0.6, 'hard': 0.95}


def bot_difficulty(spec):
  """The built-in AI difficulty a --defence bot:LEVEL names, else None.

  LEVEL is easy / medium / hard or a number in [0, 1]; anything else is
  refused, so a typo never falls through to a snapshot path.
  """
  if not spec.startswith('bot:'):
    return None
  level = spec[len('bot:'):]
  difficulty = BOT_LEVELS[level] if level in BOT_LEVELS else float(level)
  if not 0.0 <= difficulty <= 1.0:
    raise ValueError('bot difficulty must be in [0, 1], got {}'.format(spec))
  return difficulty


def defending_keeper_row(views, defend):
  """The row in `defend` (a slice of the 22 rows) that controls its team's
  keeper, or None: FootballPufferEnv._defending_keeper_row on the scorer's
  raw views (each team's own views list its players as left_team)."""
  for row in range(defend.start, defend.stop):
    view = views[row]
    player = int(view['active'])
    if player >= 0 and int(view['left_team_roles'][player]) == 0:
      return row
  return None


def trace_frame(view, keeper_waiting):
  """One step of a --trace-episodes trace from the left team's raw view:
  ball (x, y, z), owner (team, player; -1 if none), both teams' (x, y)
  and whether the defending keeper is held."""
  return {'ball': np.round(np.asarray(view['ball'], float), 3).tolist(),
          'owner': [int(view['ball_owned_team']),
                    int(view['ball_owned_player'])],
          'left': np.round(np.asarray(view['left_team'], float), 3).tolist(),
          'right': np.round(np.asarray(view['right_team'], float),
                            3).tolist(),
          'keeper_waiting': bool(keeper_waiting)}


def attack_first(race):
  """Whether a scene's race for the ball (adr.RACE) puts the nearest
  attacker nearer the ball than the nearest outfield defender and the
  defending keeper; None without a race record."""
  if not race:
    return None
  return bool(race['attacker'] < min(race['defender'], race['keeper']))


def race_split(episodes):
  """Per kind of scene ('attack_first', 'defender_first'): how many
  episodes, their share, the attack's goal rate, how often the defence won
  the ball, and on loose-ball starts who reached the ball first."""
  split = {}
  known = [e for e in episodes if e.get('attack_first') is not None]
  for name, first in (('attack_first', True), ('defender_first', False)):
    group = [e for e in known if e['attack_first'] == first]
    loose = [e for e in group if 'first_owner_step' in e['outcome']]
    entry = {'episodes': len(group),
             'share': len(group) / len(known) if known else float('nan'),
             'scored': (float(np.mean([e['scored'] for e in group]))
                        if group else float('nan')),
             'regained': (float(np.mean([e['regained'] for e in group]))
                          if group else float('nan')),
             'loose_episodes': len(loose)}
    for who in episode_outcome.FIRST_OWNERS:
      entry['first_owner_' + who] = (
          float(np.mean([e['outcome']['first_owner_' + who]
                         for e in loose])) if loose else float('nan'))
    split[name] = entry
  return split


def scene_ranges(scene, log_path, head_start_min=None):
  """The ADR ranges a --scene draws its episodes from.

  A test difficulty's ranges, the start values (points), or for full and
  pin scenes every setting's valid limits, or with --adr-log the ranges of
  that training log's last `ADR {json}` line.  Any other scene is refused,
  so a misspelt or retired one (level:L) never quietly plays full ranges.
  `head_start_min` then lifts defender_head_start's range to that floor
  (--head-start-min), as training's ADR_HEAD_START_MIN does.
  """
  randomizer = adr.AutomaticDomainRandomization(
      minimums=(None if head_start_min is None else
                {'defender_head_start': float(head_start_min)}))
  kind = scene.split(':')
  parts = {'difficulty': 3, 'start': 2, 'full': 2, 'pin': 4}
  if kind[0] != 'adr' or len(kind) < 2 or parts.get(kind[1]) != len(kind):
    raise ValueError('unknown --scene {!r} (see the module docstring)'.format(
        scene))
  if kind[1] == 'difficulty':
    randomizer.set_difficulty(float(kind[2]))
  elif kind[1] != 'start':
    if log_path:
      with open(log_path) as log:
        lines = [line for line in log if line.startswith('ADR {')]
      randomizer.load_metrics(json.loads(lines[-1][4:]))
    else:
      randomizer.set_difficulty(1.0)
  randomizer.enforce_minimums()
  return randomizer


class MatchActions:
  """What a scored match sends the engine at each step: exactly what the
  training env (puffer_env.FootballPufferEnv.step) sends for the same
  policy actions (scripts/attack_vs_defence_test.py compares the two on
  real resets).

  The attack plays like the learner.  A 'self' defence (`self_play`) is
  the learner's other half; any other defence plays like the env's frozen
  defence; None is the bot (no rows).  On an opening step with held
  directions (ADR held_share) every learner row is hidden: its policy
  reads a zero row (policy_input), which still advances its memory as it
  does in training, its action is dropped and it starts no kick hold.  A
  frozen defence reads its real rows on that step and its actions stand
  except on rows pressing a scripted direction.  Then the scripted
  directions are pressed.  Each side reads its actions with its own layout
  and kick holds (kick_hold.SideActions).
  """

  def __init__(self, attack_layout, defence_layout, kick_hold_steps,
               directions, self_play=False):
    self._attack = kick_hold.SideActions(attack_layout, 11, kick_hold_steps,
                                         directions)
    self._defence = None if defence_layout is None else (
        kick_hold.SideActions(defence_layout, 11, kick_hold_steps,
                              directions))
    self._self_play = bool(self_play)
    self._held = None
    self.attacking_left = True

  @property
  def attack(self):
    return slice(0, 11) if self.attacking_left else slice(11, 22)

  @property
  def defend(self):
    return slice(11, 22) if self.attacking_left else slice(0, 11)

  def start(self, scene):
    """A new episode of `scene` (adr.read_scene)."""
    self.attacking_left = scene.attacking_left
    held = np.asarray(scene.held_directions, dtype=np.int64)
    self._held = held if held.any() else None
    self._attack.reset()
    if self._defence is not None:
      self._defence.reset()

  def _learner(self, side):
    return side == 'attack' or self._self_play

  def learner_mask(self):
    """The rows the learner plays this step (the training env's active
    mask): the attack, and with a 'self' defence the defence too; none on
    an opening step."""
    mask = np.zeros(22, dtype=bool)
    if self._held is None:
      mask[self.attack] = True
      if self._self_play and self._defence is not None:
        mask[self.defend] = True
    return mask

  def policy_input(self, rows, side):
    """What `side` ('attack' or 'defence') reads this step from `rows` (its
    entity rows or simple115 frames): zeros for a learner side on an
    opening step, as the training env hides every row then."""
    if self._held is not None and self._learner(side):
      return np.zeros_like(rows)
    return rows

  def step(self, attack_actions, defence_actions=None):
    """(directions to press first, engine actions, learner mask) for all
    22 rows from each side's policy actions in its own layout; advances
    the kick holds and ends the opening."""
    pressed = np.zeros(22, dtype=np.int64)
    actions = np.zeros(22, dtype=np.int64)
    mask = self.learner_mask()
    opening = self._held is not None
    if not opening:
      pressed[self.attack], actions[self.attack] = self._attack(
          attack_actions)
    if self._defence is not None and defence_actions is not None:
      if not self._self_play:
        pressed[self.defend], actions[self.defend] = self._defence(
            defence_actions,
            controlled=self._held[self.defend] == 0 if opening else None)
      elif not opening:
        pressed[self.defend], actions[self.defend] = self._defence(
            defence_actions)
    if opening:
      scripted = self._held > 0
      actions[scripted] = self._held[scripted]
      pressed[scripted] = 0
      self._held = None
    return pressed, actions, mask


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--checkpoint', required=True)
  parser.add_argument('--defence', required=True)
  parser.add_argument('--scene', required=True)
  parser.add_argument('--adr-log', default=None)
  parser.add_argument('--episodes', type=int, default=64)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--kick-hold', type=int, default=1,
                      help='one attacking kick press counts as this many held '
                           'steps, as in training with --kick-hold-steps '
                           '(gfootball/env/kick_hold.py)')
  parser.add_argument('--video-dir', default=None)
  parser.add_argument('--keeper-waits', action='store_true',
                      help='hold the defending keeper idle on loose-ball '
                           'scenes until an outfield player has the ball, '
                           'as training with KEEPER_WAITS=1 does')
  parser.add_argument('--trace-episodes', type=int, default=0,
                      help='write every step of the first N episodes to '
                           'OUTPUT with .trace.json for .json')
  parser.add_argument('--keeper-margin', type=float, default=None,
                      help='count the defending keeper in the race for a '
                           'loose ball, the attacker starting at least this '
                           'much nearer the ball, as training with '
                           'KEEPER_MARGIN does (adr.KEEPER_MARGIN)')
  parser.add_argument('--head-start-min', type=float, default=None,
                      help='raise defender_head_start\'s lower limit in the '
                           'scene ranges to this, as training with '
                           'ADR_HEAD_START_MIN does')
  parser.add_argument('--memory-window', default='auto',
                      help='recurrent memory window per side: auto (default, '
                           'honors checkpoint memory_carried else 32), 0 '
                           '(whole episodes), or a positive integer')
  parser.add_argument('--output', required=True)
  args = parser.parse_args()
  ranges = scene_ranges(args.scene, args.adr_log, args.head_start_min)
  pinned = args.scene.split(':')[2:] if ':pin:' in args.scene else None
  video = args.video_dir is not None
  bot = bot_difficulty(args.defence)
  # A 16-direction attack needs the engine's 16-direction action set
  # (ENGINE_DIR in sbatch/attack_vs_defence.sbatch).
  directions = snapshot_action_layout(args.checkpoint).directions
  options = {
      'action_set': 'default' if directions == 8 else 'directions16',
      'game_engine_random_seed': args.seed,
      'physics_steps_per_frame': 10, 'real_time': False}
  if bot is not None:
    options[adr.BOT_DIFFICULTY] = bot
    options[adr.ATTACKING_TEAM] = 'left'
  if args.keeper_margin is not None:
    options[adr.KEEPER_MARGIN] = float(args.keeper_margin)
  if video:
    options.update({'display_game_stats': True, 'render_resolution_x': 1280,
                    'render_resolution_y': 720, 'video_format': 'webm'})
  env = football_env.create_environment(
      env_name=adr.SCENARIO, representation='raw', rewards='scoring',
      render=video, write_goal_dumps=False, write_full_episode_dumps=video,
      write_video=video, dump_frequency=1,
      logdir=args.video_dir if video else tempfile.mkdtemp(),
      number_of_left_players_agent_controls=11,
      number_of_right_players_agent_controls=0 if bot is not None else 11,
      other_config_options=options)
  # Both sides are fixed policies ('self' defends with the attacking
  # checkpoint); separate seeds keep their sampling noise independent.
  # MatchActions turns their actions into what the training env would send.
  from gfootball.env.puffer_policy import snapshot_memory_window

  def resolve_window(spec):
    if args.memory_window == 'auto':
      return snapshot_memory_window(spec, default=HORIZON)
    value = int(args.memory_window)
    return None if value == 0 else value

  defence_spec = args.checkpoint if args.defence == 'self' else args.defence
  attacking_side = defence.Defence(args.checkpoint, len(ACTION_NAMES),
                                   args.seed,
                                   memory_window=resolve_window(args.checkpoint))
  defending_side = None if bot is not None else defence.Defence(
      defence_spec, len(ACTION_NAMES), args.seed + 1,
      memory_window=resolve_window(defence_spec))
  match = MatchActions(
      attacking_side.layout,
      None if defending_side is None else defending_side.layout,
      args.kick_hold, directions, self_play=args.defence == 'self')
  # Scenes have their own generator so every defence sees the same scenes.
  scene_rng = np.random.default_rng([args.seed, 0xad5])
  sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)

  self_play = args.defence == 'self'
  episodes = []
  traces = []
  try:
    for _ in range(args.episodes):
      if pinned:
        # Exactly like an ADR probe: one setting at one edge of its range.
        values = ranges.sample_pinned(
            scene_rng, adr.PARAMETER_INDEX[pinned[0]], int(pinned[1]))
      else:
        values = ranges.sample(scene_rng)
      env.unwrapped._config[adr.VALUES] = values
      raw = env.reset()
      scene = adr.read_scene(env.unwrapped._config)
      sticky.fill(0)
      match.start(scene)
      # First owner, loose-ball recoveries and how the episode ends, as the
      # training env reports them.
      outcome = episode_outcome.EpisodeOutcome()
      outcome.start(raw[0], scene.attacking_left, scene.loose_ball,
                    env.unwrapped._config.ScenarioConfig().offsides)
      last_reward = 0.0
      attacking_side.start_episode()
      if defending_side is not None:
        defending_side.start_episode()
      attacking_left = scene.attacking_left
      attack, defend = match.attack, match.defend
      # The training env's keeper-waits hold (never against the bot).
      keeper = (defending_keeper_row(raw, defend)
                if args.keeper_waits and scene.loose_ball and bot is None
                else None)
      waited = 0
      trace = ([trace_frame(raw[0], keeper is not None)]
               if len(episodes) < args.trace_episodes else None)
      flip = 1.0 if attacking_left else -1.0
      done, steps, reward = False, 0, 0.0
      regained, goal_side, pressure = False, [], []
      while not done:
        # Against the bot only the 11 left agents have views; build reads
        # each team's views on their own, so the copy stands in for the
        # right team's and its rows are never used.
        views = list(raw) * 2 if bot is not None else raw
        rows = entity_observation.build(views, sticky)
        frames = wrappers.Simple115StateWrapper.convert_observation(views, True)
        if keeper is not None and self_play:
          # The learner reads a zero row for its waiting keeper in
          # training; a frozen defence reads its real rows.
          rows[keeper] = 0
          frames[keeper] = 0
        attack_actions = attacking_side.act(
            match.policy_input(rows[attack], 'attack'),
            match.policy_input(frames[attack], 'attack'))
        defence_actions = None if defending_side is None else (
            defending_side.act(match.policy_input(rows[defend], 'defence'),
                               match.policy_input(frames[defend], 'defence')))
        pressed, actions, _ = match.step(attack_actions, defence_actions)
        if keeper is not None:
          # The waiting keeper: no button, no direction.
          pressed[keeper] = 0
          actions[keeper] = 0
          waited += 1
        first = raw[0]
        ball = np.asarray(first['ball'][:2]) * flip
        defenders = (np.asarray(first['right_team' if attacking_left
                                      else 'left_team']) * flip)[1:]
        owner = int(first['ball_owned_team'])
        if owner >= 0:
          attack_owns = (owner == 0) == attacking_left
          regained |= not attack_owns
          if attack_owns:
            goal_side.append(int((defenders[:, 0] > ball[0]).sum()))
            pressure.append(float(np.min(np.linalg.norm(
                defenders - ball, axis=1))))
        entity_observation.press_buttons(sticky, pressed)
        entity_observation.press_buttons(sticky, actions)
        press_engine_directions(env, pressed[:len(raw)])
        raw, step_reward, done, _ = env.step(
            actions[:len(raw)].astype(np.int32))
        last_reward = float(np.asarray(step_reward).reshape(-1)[
            0 if attacking_left else 11])
        reward += last_reward
        outcome.step(raw[0])
        steps += 1
        if keeper is not None and FootballPufferEnv._outfield_touched(raw[0]):
          # An outfield player has the ball: the keeper plays from the next
          # step, as in training.
          keeper = None
        if trace is not None:
          trace.append(trace_frame(raw[0], keeper is not None))
      record = {'scored': reward > 0, 'conceded': reward < 0,
                'steps': steps, 'regained': regained,
                'goal_side': float(np.mean(goal_side)) if goal_side else None,
                'pressure': float(np.mean(pressure)) if pressure else None,
                'values': values,
                'race': scene.race,
                'attack_first': attack_first(scene.race),
                'loose_ball': bool(scene.loose_ball),
                'keeper_waited': waited,
                'keeper_waiting_at_end': keeper is not None,
                'outcome': outcome.finish(raw[0], last_reward)}
      episodes.append(record)
      if trace is not None:
        traces.append({'attacking_left': bool(attacking_left),
                       'scored': record['scored'],
                       'conceded': record['conceded'],
                       'left_roles': np.asarray(
                           raw[0]['left_team_roles']).astype(int).tolist(),
                       'right_roles': np.asarray(
                           raw[0]['right_team_roles']).astype(int).tolist(),
                       'frames': trace})
      print('EPISODE ' + json.dumps(record), flush=True)
  finally:
    env.close()

  def mean(key):
    present = [e[key] for e in episodes if e[key] is not None]
    return float(np.mean(present)) if present else float('nan')

  summary = {'scene': args.scene, 'defence': args.defence,
             'checkpoint': args.checkpoint, 'episodes': len(episodes),
             'scored': mean('scored'), 'conceded': mean('conceded'),
             'regained': mean('regained'), 'goal_side': mean('goal_side'),
             'pressure': mean('pressure'), 'steps': mean('steps'),
             'keeper_waits': bool(args.keeper_waits),
             'keeper_margin': args.keeper_margin,
             'head_start_min': args.head_start_min,
             'split': race_split(episodes),
             'keeper_waited': mean('keeper_waited'),
             'scored_keeper_waiting': float(np.mean([
                 e['scored'] and e['keeper_waiting_at_end']
                 for e in episodes])) if episodes else float('nan'),
             'outcome': {
                 key: float(np.mean([e['outcome'][key] for e in episodes
                                     if key in e['outcome']]))
                 for key in sorted(set().union(
                     *(e['outcome'] for e in episodes)))}}
  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  with open(args.output, 'w') as f:
    json.dump({'summary': summary, 'episodes': episodes}, f)
  if traces:
    with open(os.path.splitext(args.output)[0] + '.trace.json', 'w') as f:
      json.dump({'summary': summary, 'episodes': traces}, f)
  print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
  main()
