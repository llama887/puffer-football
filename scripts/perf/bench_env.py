"""Single-core speed and trajectory check of one training match.

Plays the training environment (22 entity-observation agents, 48 directions,
factored actions) with random actions or a policy snapshot, and reports the
time per match-step split into stepping and resetting.  `--save` keeps every
observation, reward and end flag; `--compare` replays and reports the first
difference, so a change meant to leave play untouched can be shown to.
"""

import argparse
import ctypes
import json
import os
import time

import numpy as np
import torch

torch.set_num_threads(1)

from gfootball import adr
from gfootball.env import puffer_env
from gfootball.env.puffer_env import FootballPufferEnv

# Curriculum ranges of a trained run (seqadr rescue race_s0, epoch 13250),
# for timing the play a trained policy produces.
TRAINED = {
    'ball_distance': (0.05, 0.595), 'ball_lateral': (-0.2, 0.2),
    'blockers': (0.0, 3.0), 'fetch_distance': (0.03, 0.5),
    'defender_head_start': (-0.1, 0.3), 'attackers_ahead': (0.0, 1.75),
    'formation': (0.0, 0.65), 'held_share': (0.0, 0.6)}


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--snapshot', help='play this policy (default: random)')
  parser.add_argument('--trained-ranges', action='store_true')
  parser.add_argument('--steps', type=int, default=1000)
  parser.add_argument('--warmup', type=int, default=50)
  parser.add_argument('--seed', type=int, default=20261215)
  parser.add_argument('--pitch-scale', type=float, default=1.0)
  parser.add_argument('--probe-defence', help='defend every episode with this')
  parser.add_argument('--save')
  parser.add_argument('--compare')
  parser.add_argument('--actions', help='replay the actions of this --save')
  parser.add_argument('--profile', help='gperftools CPU profile to write')
  parser.add_argument('--tag', default='')
  args = parser.parse_args()

  shared = adr.shared_ranges()
  if args.trained_ranges:
    view = np.frombuffer(shared, dtype=np.float64).reshape(-1, 2)
    for name, limits in TRAINED.items():
      view[adr.PARAMETER_INDEX[name]] = limits
  env = FootballPufferEnv(
      env_name='11_vs_11_adr', observation='entities', frame_stack=1,
      sort_players=True, adr_shared=shared, adr_probe_fraction=0.0,
      directions=48, factored_actions=True, kick_hold_steps=1,
      power_kicks=False, keeper_margin=0.10, pitch_scale=args.pitch_scale,
      frozen_defence_path=args.probe_defence, seed=args.seed)
  observations, _ = env.reset(seed=args.seed)
  rng = np.random.default_rng(1)
  player = None
  if args.snapshot:
    from gfootball.env.puffer_policy import PolicyPlayer, load_frozen_policy
    player = PolicyPlayer(load_frozen_policy(args.snapshot, env), 1, 22, None,
                          args.seed)
  replay = np.load(args.actions)['actions'] if args.actions else None

  resets = [0.0, 0]
  original_reset = env._reset_match
  def timed_reset():
    start = time.perf_counter()
    result = original_reset()
    resets[0] += time.perf_counter() - start
    resets[1] += 1
    return result
  env._reset_match = timed_reset

  profiler = None
  if args.profile:
    profiler = ctypes.CDLL('libprofiler.so')
  history = {'observations': [], 'rewards': [], 'terminals': [],
             'actions': []}
  record = args.save or args.compare
  stepping = 0.0
  terminal = np.zeros(22, dtype=bool)
  infos_seen = []
  step_times = []
  for step in range(-args.warmup, args.steps):
    if step == 0:
      stepping = 0.0
      resets[:] = [0.0, 0]
      if profiler:
        profiler.ProfilerStart(args.profile.encode())
    if replay is not None:
      actions = replay[step + args.warmup]
    elif player is not None:
      actions = player.act(observations, [0], terminal)[0].numpy()
    else:
      actions = rng.integers(0, env.single_action_space.n, size=22,
                             dtype=np.int32)
    reset_before = resets[0]
    start = time.perf_counter()
    observations, rewards, terminals, _, infos = env.step(actions)
    elapsed = time.perf_counter() - start
    stepping += elapsed
    if step >= 0:
      step_times.append(elapsed - (resets[0] - reset_before))
    terminal = terminals.copy()
    infos_seen.extend(infos)
    if record:
      history['observations'].append(observations.copy())
      history['rewards'].append(rewards.copy())
      history['terminals'].append(terminals.copy())
      history['actions'].append(np.array(actions))
  if profiler:
    profiler.ProfilerStop()
  history = {key: np.asarray(value) for key, value in history.items()}
  step_ms = (stepping - resets[0]) / args.steps * 1e3
  result = {
      'tag': args.tag, 'steps': args.steps,
      'ms_per_step': round(stepping / args.steps * 1e3, 4),
      'step_only_ms': round(step_ms, 4),
      # The median is steadier than the mean on a shared node.
      'step_p50_ms': round(float(np.median(step_times)) * 1e3, 4),
      'step_p10_ms': round(float(np.quantile(step_times, 0.1)) * 1e3, 4),
      'resets': resets[1],
      'reset_ms': round(resets[0] / max(1, resets[1]) * 1e3, 3),
      'agent_sps_core': round(22 * args.steps / stepping),
      'episodes': len(infos_seen),
      'success': round(float(np.mean([i['success'] for i in infos_seen] or
                                     [0])), 3),
      'episode_length': round(float(np.mean(
          [i['episode_length'] for i in infos_seen] or [0])), 1),
      'possession': round(float(np.mean(
          [i['possession_fraction'] for i in infos_seen] or [0])), 3)}
  print('ENV_BENCH ' + json.dumps(result), flush=True)
  if args.save:
    np.savez_compressed(args.save, **history)
  if args.compare:
    reference = np.load(args.compare)
    steps = min(len(reference['actions']), len(history['actions']))
    for key in ('actions', 'rewards', 'terminals', 'observations'):
      a, b = reference[key][:steps], history[key][:steps]
      same = (a == b).reshape(steps, -1).all(1)
      if same.all():
        print('COMPARE {}: identical over {} steps'.format(key, steps))
      else:
        first = int(np.argmin(same))
        close = np.abs(a.astype(np.float64) - b).reshape(steps, -1).max(1)
        print('COMPARE {}: first difference at step {} (max {:.3g}); max over '
              'all {:.3g}'.format(key, first, close[first], close.max()))


if __name__ == '__main__':
  main()
