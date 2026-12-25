"""GPU cost of acting and of the PPO update, without environments.

  bench_gpu.py --snapshot model.pt --observations ref.npz [--profile]

Builds the production policy from a snapshot and fills a rollout buffer with
recorded observations (a bench_env.py --save file), then times the acting step for
several batch sizes and PpoUpdate.update for one epoch of 46 matches.  With
--save/--compare the weights after a few updates are written or checked, so a
faster update can be shown to still train the same way.
"""

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

from gfootball.env import puffer_policy
from gfootball.examples import train_puffer

AGENTS, HORIZON = 22, 32


def production_config(args):
  return {
      'update_epochs': args.epochs, 'num_minibatches': args.minibatches,
      'clip_coef': 0.13, 'vf_clip_coef': 0.2, 'vf_coef': 0.5, 'ent_coef': 0.0,
      'past_kl_coef': 0.04, 'uniform_kl_base_coef': 0.02,
      'uniform_kl_power': 0.55, 'uniform_kl_min_coef': 0.00025,
      'max_grad_norm': 0.5}


def build_policy(path):
  policy = puffer_policy.load_frozen_policy(path, None)
  for parameter in policy.parameters():
    parameter.requires_grad_(True)
  return policy.cuda().train()


def build_rollout(policy, path, segments, seed=0):
  """Recorded matches cut into segments, acted on by the policy itself."""
  recorded = np.load(path)['observations'].astype(np.float32)
  generator = np.random.default_rng(seed)
  recorded = recorded.reshape(len(recorded), AGENTS, -1)
  observations = np.stack([
      recorded[start:start + HORIZON, agent] for start, agent in zip(
          generator.integers(0, len(recorded) - HORIZON, segments),
          generator.integers(0, AGENTS, segments))])
  observations = torch.as_tensor(observations).cuda()
  shape = observations.shape[:2]
  torch.manual_seed(seed)
  terminals = (torch.rand(shape, device='cuda') < 1 / 120).float()
  hidden = torch.randn(segments, policy.hidden_size, device='cuda') * 0.1
  cell = torch.randn_like(hidden) * 0.1
  with torch.no_grad():
    scores, values = policy(observations, {
        'done': terminals, 'lstm_h': hidden, 'lstm_c': cell, 'choices': True})
    # As sample_step stores them: each choice's own log-probabilities.
    log_probabilities = [torch.log_softmax(logits, -1)
                         for logits in policy.split_choices(scores.float())]
    actions = logprobs = 0
    for choice in log_probabilities:
      taken = torch.multinomial(choice.exp(), 1)
      actions = actions * choice.shape[-1] + taken
      logprobs = logprobs + choice.gather(-1, taken)
  rollout = SimpleNamespace(
      observations=observations, actions=actions.view(shape),
      logprobs=logprobs.view(shape), terminals=terminals,
      acting_log_probabilities=torch.cat(log_probabilities, -1).view(
          *shape, -1),
      values=values)
  return rollout, hidden, cell


def bench_actor(policy, rollout, rows, compile_encoder, repeats=300):
  """One captured acting step (forward and sampling) of `rows` agents."""
  import copy
  acting = copy.deepcopy(policy)
  stream = torch.cuda.Stream()
  observations = rollout.observations.flatten(0, 1)[:rows].contiguous()
  hidden = torch.zeros(rows, policy.hidden_size, device='cuda')
  done = torch.zeros(rows, device='cuda')
  uniform = torch.rand(rows, policy.choice_count, device='cuda')

  def step():
    with torch.no_grad(), acting.compiled_encoder(compile_encoder):
      return train_puffer.sample_step(
          acting, observations, hidden, hidden, done, uniform)

  graph = torch.cuda.CUDAGraph()
  with torch.cuda.stream(stream):
    for _ in range(3):
      step()
  stream.synchronize()
  with torch.cuda.graph(graph, stream=stream,
                        capture_error_mode='thread_local'):
    action = step()[0]
  with torch.cuda.stream(stream):
    for index in range(repeats + 20):
      if index == 20:
        started = time.perf_counter()
      graph.replay()
      action.cpu()
    latency = (time.perf_counter() - started) / repeats
  return {'rows': rows, 'latency_ms': 1e3 * latency,
          'us_per_row': 1e6 * latency / rows}


def build_update(policy, rollout, hidden, cell, args):
  optimizer = torch.optim.Adam(
      policy.parameters(), lr=torch.tensor(3.5e-4, device='cuda'),
      betas=(0.9, 0.999), eps=1e-5, capturable=True, fused=True)
  update = train_puffer.PpoUpdate(
      policy, optimizer, rollout, production_config(args), graph=not args.eager,
      starting_memory=lambda index: {
          'done': rollout.terminals[index], 'lstm_h': hidden[index],
          'lstm_c': cell[index]},
      capture_policy=policy, compile_encoder=args.compile)
  generator = torch.Generator('cuda').manual_seed(1)
  advantages = torch.randn(rollout.values.shape, device='cuda',
                           generator=generator)
  returns = rollout.values + 0.1 * advantages
  trainable = rollout.observations.abs().sum(-1) > 0
  rows = torch.arange(len(rollout.observations), device='cuda')

  def run():
    return update.update(rows, rollout.values, advantages, returns, trainable)
  return update, run


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--snapshot', required=True)
  parser.add_argument('--observations', required=True)
  parser.add_argument('--matches', type=int, default=46)
  parser.add_argument('--epochs', type=int, default=2)
  parser.add_argument('--minibatches', type=int, default=4)
  parser.add_argument('--actor-rows', type=int, nargs='*',
                      default=[330, 660, 1012, 2024])
  parser.add_argument('--repeats', type=int, default=20)
  parser.add_argument('--eager', action='store_true')
  parser.add_argument('--compile', action='store_true')
  parser.add_argument('--float32', action='store_true',
                      help='run the encoder in float32 (to judge how far the '
                           'faster versions stray from exact arithmetic)')
  parser.add_argument('--profile', action='store_true')
  parser.add_argument('--save')
  parser.add_argument('--compare')
  parser.add_argument('--tag', default='')
  args = parser.parse_args()

  policy = build_policy(args.snapshot)
  if args.float32:
    encoder = policy.encoder
    encoder.forward = lambda x: encoder._attend(
        *encoder._build_features(x), dtype=torch.float32)
  segments = args.matches * AGENTS
  rollout, hidden, cell = build_rollout(policy, args.observations, segments)
  result = {'tag': args.tag, 'actor': [
      bench_actor(policy, rollout, rows, args.compile) for rows in args.actor_rows]}
  update, run = build_update(policy, rollout, hidden, cell, args)
  torch.manual_seed(7)
  for _ in range(3):
    totals = run()
  result['totals'] = [round(x, 5) for x in totals.tolist()]
  weights = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
  if args.save:
    torch.save(weights, args.save)
  if args.compare:
    other = torch.load(args.compare)
    start = puffer_policy.upgrade_state_dict(
        torch.load(args.snapshot, map_location='cpu', weights_only=True))
    moved = sum(float((other[k].float() - start[k].float()).square().sum())
                for k in other) ** 0.5
    apart = sum(float((other[k].float() - weights[k].float()).square().sum())
                for k in other) ** 0.5
    print('COMPARE weights after 3 updates: moved {:.4g}, differ by {:.4g} '
          '({:.3%})'.format(moved, apart, apart / moved), flush=True)
  torch.cuda.synchronize()
  started = time.perf_counter()
  host = 0.0
  for _ in range(args.repeats):
    before = time.perf_counter()
    run()
    host += time.perf_counter() - before
  torch.cuda.synchronize()
  seconds = (time.perf_counter() - started) / args.repeats
  steps = args.epochs * args.minibatches
  result.update(
      update_ms=1e3 * seconds, step_ms=1e3 * seconds / steps,
      host_ms=1e3 * host / args.repeats,
      update_us_per_sample=1e6 * seconds / (segments * HORIZON),
      peak_gb=torch.cuda.max_memory_allocated() / 2**30)
  print('GPU_BENCH', json.dumps(
      result, default=float, sort_keys=True), flush=True)

  if args.profile:
    # The same step, eagerly, kernel by kernel.
    args.eager, args.epochs = True, 1
    update, run = build_update(policy, rollout, hidden, cell, args)
    run()
    activities = [torch.profiler.ProfilerActivity.CPU,
                  torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities,
                                record_shapes=True) as profile:
      run()
      torch.cuda.synchronize()
    print(profile.key_averages().table(
        sort_by='self_cuda_time_total', row_limit=45,
        max_name_column_width=60))
    kernels = {}
    for event in profile.events():
      if event.device_type == torch.autograd.DeviceType.CUDA:
        name = event.name
        count, total = kernels.get(name, (0, 0.0))
        kernels[name] = (count + 1, total + event.device_time)
    print('kernels: {} launches, {:.2f} ms for {} steps'.format(
        sum(c for c, _ in kernels.values()),
        sum(t for _, t in kernels.values()) / 1e3, args.minibatches))
    for name, (count, total) in sorted(kernels.items(),
                                       key=lambda x: -x[1][1])[:45]:
      print('{:9.3f} ms {:6d}  {}'.format(total / 1e3, count, name[:150]))


if __name__ == '__main__':
  main()
