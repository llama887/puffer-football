"""Speed of matches that act for themselves (gfootball/env/match_actors.py).

Runs the training environment in `--matches` processes with the weights of a
snapshot (or fresh ones), takes their segments away as fast as they come, and
reports the time per match step and its parts.  `--profile` writes a gperftools
CPU profile of the first match's process.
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
from gfootball.env import match_actors
from gfootball.env.puffer_env import make_vector_env
from gfootball.env.puffer_policy import FootballPolicy
from bench_env import TRAINED


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--matches', type=int, default=8)
  parser.add_argument('--seconds', type=float, default=10)
  parser.add_argument('--warmup', type=float, default=3)
  parser.add_argument('--snapshot', help='play this policy (default: fresh)')
  parser.add_argument('--trained-ranges', action='store_true')
  parser.add_argument('--probe-defence', help='a snapshot that defends probes')
  parser.add_argument('--probe-fraction', type=float, default=0.2)
  parser.add_argument('--pitch-scale', type=float, default=0.35)
  parser.add_argument('--seed', type=int, default=20261215)
  parser.add_argument('--profile')
  parser.add_argument('--write-counts', action='store_true',
                      help='let every match end through exit(), where an '
                           'engine built with GFOOTBALL_PGO=generate writes '
                           'what it counted')
  parser.add_argument('--tag', default='')
  args = parser.parse_args()

  shared = adr.shared_ranges()
  if args.trained_ranges:
    view = np.frombuffer(shared, dtype=np.float64).reshape(-1, 2)
    for name, limits in TRAINED.items():
      view[adr.PARAMETER_INDEX[name]] = limits
  if args.profile:
    run = match_actors._Actor.run

    def profiled(self):
      if self.match != 0:
        return run(self)
      profiler = ctypes.CDLL('libprofiler.so')
      serve, steps = self._serve, [0]

      def counted():
        steps[0] += 1
        if steps[0] == 500:
          profiler.ProfilerStart(args.profile.encode())
        if steps[0] == 4500:
          profiler.ProfilerStop()
          profiler.ProfilerFlush()
        serve()

      self._serve = counted
      return run(self)

    match_actors._Actor.run = profiled
  if args.write_counts:
    play_match = match_actors._actor_process

    def counting(*arguments):
      play_match(*arguments)
      ctypes.CDLL(None).exit(0)

    match_actors._actor_process = counting
  network = match_actors.ActorNetwork(2, 256, 50, 10)
  probes = {}
  if args.probe_defence:
    probes = dict(adr_probe_defence=args.probe_defence,
                  adr_probe_fraction=args.probe_fraction)
  else:
    probes = dict(adr_probe_fraction=0.0)
  env = make_vector_env(
      num_envs=args.matches, num_workers=args.matches, seed=args.seed,
      actors=dict(network=network, horizon=32, carry_memory=True),
      observation='entities', frame_stack=1, sort_players=True,
      adr_shared=shared, directions=48, factored_actions=True,
      kick_hold_steps=1, power_kicks=False, keeper_margin=0.10,
      pitch_scale=args.pitch_scale, **probes)
  if args.snapshot:
    state = torch.load(args.snapshot, map_location='cpu', weights_only=True)
  else:
    torch.manual_seed(args.seed)
    state = FootballPolicy(env, network='entity').state_dict()
  env.async_reset(args.seed)
  env.publish((name, value.float().contiguous().numpy().reshape(-1))
              for name, value in state.items() if value.is_floating_point())

  def play(seconds):
    until = time.perf_counter() + seconds
    while time.perf_counter() < until:
      blocks, _, _ = env.poll()
      env.release(blocks)
      env.wait(0.01)

  play(args.warmup)
  names = ('steps', 'busy_seconds', 'acting_seconds', 'ending_seconds')
  before = {name: env.arrays[name].copy() for name in names}
  play(args.seconds)
  gained = {name: float((env.arrays[name] - before[name]).sum())
            for name in names}
  steps = gained['steps']
  print('ACTOR_BENCH ' + json.dumps({
      'tag': args.tag, 'matches': args.matches,
      'steps_per_second': round(steps / args.seconds),
      'step_ms': round(1e3 * gained['busy_seconds'] / steps, 4),
      'acting_ms': round(1e3 * gained['acting_seconds'] / steps, 4),
      'ending_ms': round(1e3 * gained['ending_seconds'] / steps, 4)}),
        flush=True)
  if args.profile:
    while not os.path.exists(args.profile) or not os.path.getsize(args.profile):
      play(1)
    play(3)
  env.close()


if __name__ == '__main__':
  main()
