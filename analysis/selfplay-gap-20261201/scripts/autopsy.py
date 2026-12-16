"""How a policy's episodes end, on ADR scenes or in a full 11v11 match.

Plays --checkpoint's attack (left team in bot matches, alternating sides
otherwise) against --defence and records, per episode, how it ended:

  goal        the attack scored
  conceded    the defence scored
  wide        goal kick: the attack put the ball over the goal line
  corner      corner: the defence put it over its own goal line
  throw_in    the ball crossed a touchline
  free_kick   a foul or offside
  penalty     a penalty
  timeout     the scene ran out of steps

and how the ball was spent: steps it lay loose and still (dead), owned by
each side, and the attack's kick presses while it held the ball.

Scenes (--scene) are those of scripts/attack_vs_defence.py (adr:start,
adr:difficulty:D, adr:full, with --adr-log the ranges a run reached), plus
`match:STEPS`: the stock 11_vs_11_stochastic kick-off with the ADR scenes'
physics (magnet off), played for STEPS steps without ending on out of play,
so set pieces, kick-offs after goals and the whole pitch are in it.  A match
records goals per side, steps per game mode and the longest stretch spent
in any one set piece (a frozen set piece shows as one that never ends).

Episodes run in --workers processes; each scene is drawn up front from one
generator, so every defence plays the same scenes.
"""

import argparse
import collections
import importlib
import json
import multiprocessing
import os
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..',
                                    '..'))
sys.path.insert(0, os.path.join(REPO, 'scripts'))

MODE_NAMES = {0: 'normal', 1: 'kick_off', 2: 'wide', 3: 'free_kick',
              4: 'corner', 5: 'throw_in', 6: 'penalty'}
KICKS = {9, 10, 11, 12}  # long_pass, high_pass, short_pass, shot
DEAD_SPEED = 0.002


def _match_scenario(steps, bot=None):
  """Patch the stock kick-off scenario to the ADR scenes' physics (and the
  bot's difficulty on the right team)."""
  module = importlib.import_module('gfootball.scenarios.11_vs_11_stochastic')
  original = getattr(module, '_original_build', module.build_scenario)
  module._original_build = original

  def build(builder):
    original(builder)
    builder.config().use_magnet = False
    builder.config().game_duration = steps
    builder.config().end_episode_on_out_of_play = False
    builder.config().end_episode_on_score = False
    if bot is not None:
      builder.config().right_team_difficulty = bot
  module.build_scenario = build
  return '11_vs_11_stochastic'


def _worker(job):
  args, indices, scene_values = job
  import gfootball.env as football_env
  from gfootball import adr
  from gfootball.env import defence, entity_observation, kick_hold, wrappers
  from gfootball.env.puffer_policy import snapshot_action_layout
  from gfootball.examples.train_puffer import ACTION_NAMES
  from attack_vs_defence import bot_difficulty, HORIZON

  match = args.scene.startswith('match:')
  bot = bot_difficulty(args.defence)
  directions = snapshot_action_layout(args.checkpoint).directions
  options = {'action_set': 'default' if directions == 8 else 'directions16',
             'game_engine_random_seed': args.seed, 'fast_mode': True,
             'real_time': False}
  if bot is not None:
    options[adr.BOT_DIFFICULTY] = bot
    options[adr.ATTACKING_TEAM] = 'left'
  if match:
    env_name = _match_scenario(int(args.scene.split(':')[1]), bot)
  else:
    env_name = adr.SCENARIO
  env = football_env.create_environment(
      env_name=env_name, representation='raw', rewards='scoring',
      render=False, logdir=tempfile.mkdtemp(),
      number_of_left_players_agent_controls=11,
      number_of_right_players_agent_controls=0 if bot is not None else 11,
      other_config_options=options)
  records = []
  for index in indices:
    seed = args.seed * 1000 + index
    attack = defence.Defence(args.checkpoint, len(ACTION_NAMES), seed,
                             memory_window=HORIZON)
    defending = None if bot is not None else defence.Defence(
        args.checkpoint if args.defence == 'self' else args.defence,
        len(ACTION_NAMES), seed + 1, memory_window=HORIZON)
    if not match:
      env.unwrapped._config[adr.VALUES] = scene_values[index]
    raw = env.reset()
    if match:
      attacking_left, held = True, np.zeros(22, np.int64)
    else:
      scene = adr.read_scene(env.unwrapped._config)
      attacking_left, held = scene.attacking_left, scene.held_directions
    attack.start_episode()
    if defending is not None:
      defending.start_episode()
    hold = kick_hold.KickHold(11, 1, power_kicks=True, directions=directions)
    sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)
    a_rows = slice(0, 11) if attacking_left else slice(11, 22)
    d_rows = slice(11, 22) if attacking_left else slice(0, 11)
    modes = collections.Counter()
    longest = collections.Counter()
    run_mode, run_length = 0, 0
    dead = owned_attack = owned_defence = kicks = 0
    goals = [0, 0]
    steps = 0
    done = False
    last_mode = 0
    ball_x = []
    while not done:
      views = list(raw) * 2 if bot is not None else raw
      if match:
        # Keep steps_left in the range training saw (<= 700).
        views = [dict(v, steps_left=min(int(v['steps_left']), 300))
                 for v in views]
      rows = entity_observation.build(views, sticky)
      frames = wrappers.Simple115StateWrapper.convert_observation(views, True)
      actions = np.zeros(22, np.int64)
      chosen = attack.act(rows[a_rows], frames[a_rows])
      held_attack = chosen.copy()
      hold.apply(held_attack)
      actions[a_rows] = held_attack
      if defending is not None:
        actions[d_rows] = kick_hold.to_base(
            defending.act(rows[d_rows], frames[d_rows]), directions)
      if steps == 0 and held.any():
        actions[held > 0] = held[held > 0]
      first = raw[0]
      owner = int(first['ball_owned_team'])
      attack_team = 0 if attacking_left else 1
      if owner == -1:
        speed = float(np.hypot(*np.asarray(first['ball_direction'])[:2]))
        dead += speed < DEAD_SPEED
      elif owner == attack_team:
        owned_attack += 1
        owner_player = int(first['ball_owned_player'])
        # The attack's agent rows follow its team's player order.
        if int(chosen[owner_player]) in KICKS:
          kicks += 1
      else:
        owned_defence += 1
      ball_x.append(float(first['ball'][0]) * (1 if attacking_left else -1))
      entity_observation.press_buttons(sticky, actions)
      raw, reward, done, _ = env.step(actions[:len(raw)].astype(np.int32))
      steps += 1
      mode = int(raw[0]['game_mode'])
      modes[MODE_NAMES[mode]] += 1
      if mode == run_mode:
        run_length += 1
      else:
        longest[MODE_NAMES[run_mode]] = max(longest[MODE_NAMES[run_mode]],
                                            run_length)
        run_mode, run_length = mode, 1
      last_mode = mode
      score = raw[0]['score']
      goals = [int(score[0]), int(score[1])] if attacking_left else [
          int(score[1]), int(score[0])]
    longest[MODE_NAMES[run_mode]] = max(longest[MODE_NAMES[run_mode]],
                                        run_length)
    if goals[0] > 0 and not match:
      outcome = 'goal'
    elif goals[1] > 0 and not match:
      outcome = 'conceded'
    elif match:
      outcome = 'match'
    elif last_mode != 0:
      outcome = MODE_NAMES[last_mode]
    else:
      outcome = 'timeout'
    record = {'index': index, 'outcome': outcome, 'steps': steps,
              'goals_for': goals[0], 'goals_against': goals[1],
              'dead': dead / steps, 'owned_attack': owned_attack / steps,
              'owned_defence': owned_defence / steps, 'kicks': kicks,
              'ball_x_mean': float(np.mean(ball_x)),
              'modes': dict(modes), 'longest_run': dict(longest)}
    if not match:
      record['values'] = scene_values[index]
    records.append(record)
  env.close()
  return records


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--checkpoint', required=True)
  parser.add_argument('--defence', required=True)
  parser.add_argument('--scene', required=True)
  parser.add_argument('--adr-log', default=None)
  parser.add_argument('--episodes', type=int, default=128)
  parser.add_argument('--seed', type=int, default=4242)
  parser.add_argument('--workers', type=int, default=8)
  parser.add_argument('--label', default='')
  parser.add_argument('--output', required=True)
  args = parser.parse_args()
  scene_values = [None] * args.episodes
  if not args.scene.startswith('match:'):
    from attack_vs_defence import scene_ranges
    ranges = scene_ranges(args.scene, args.adr_log)
    rng = np.random.default_rng([args.seed, 0xad5])
    scene_values = [ranges.sample(rng) for _ in range(args.episodes)]
  workers = max(1, min(args.workers, args.episodes))
  jobs = [(args, list(range(w, args.episodes, workers)), scene_values)
          for w in range(workers)]
  if workers == 1:
    chunks = [_worker(jobs[0])]
  else:
    with multiprocessing.get_context('fork').Pool(workers) as pool:
      chunks = pool.map(_worker, jobs)
  records = sorted((r for chunk in chunks for r in chunk),
                   key=lambda r: r['index'])
  outcomes = collections.Counter(r['outcome'] for r in records)
  n = len(records)
  summary = {'label': args.label, 'checkpoint': args.checkpoint,
             'defence': args.defence, 'scene': args.scene, 'episodes': n,
             'outcomes': {k: v / n for k, v in sorted(outcomes.items())},
             'dead': float(np.mean([r['dead'] for r in records])),
             'owned_attack': float(np.mean([r['owned_attack']
                                            for r in records])),
             'owned_defence': float(np.mean([r['owned_defence']
                                             for r in records])),
             'kicks': float(np.mean([r['kicks'] for r in records])),
             'steps': float(np.mean([r['steps'] for r in records])),
             'goals_for': float(np.mean([r['goals_for'] for r in records])),
             'goals_against': float(np.mean([r['goals_against']
                                             for r in records]))}
  if args.scene.startswith('match:'):
    modes = collections.Counter()
    longest = collections.Counter()
    for r in records:
      modes.update(r['modes'])
      for k, v in r['longest_run'].items():
        longest[k] = max(longest[k], v)
    summary['mode_share'] = {k: v / sum(modes.values())
                             for k, v in modes.items()}
    summary['longest_run'] = dict(longest)
  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  with open(args.output, 'w') as f:
    json.dump({'summary': summary, 'episodes': records}, f)
  print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
  main()
