"""Tests of rollout_kernels: the same numbers as the trainer's own steps."""

from types import SimpleNamespace

import torch

from gfootball.env import match_actors
from gfootball.env import rollout_kernels
from gfootball.env.puffer_policy import RunningNormalizer
from gfootball.examples.train_puffer import generalized_advantages

AGENTS, HORIZON, FEATURES, HIDDEN = 22, 32, 364, 256
NETWORK = match_actors.ActorNetwork(2, HIDDEN, 50, 10)


def _blocks(fields, count):
  """Random blocks with episode ends and unplayed steps, and their parts."""
  size = sum(int(torch.tensor(shape).prod()) for _, shape in fields)
  blocks = torch.randn(count, size, device='cuda')
  parts, start = {}, 0
  for name, shape in fields:
    end = start + int(torch.tensor(shape).prod())
    parts[name] = blocks[:, start:end].view(count, *shape)
    start = end
  for name in ('terminals', 'bootstrap_terminals'):
    parts[name].copy_(parts[name] > 1.5)
  parts['actions'].copy_(torch.randint(
      0, 500, parts['actions'].shape, dtype=torch.int32,
      device='cuda').view(torch.float32))
  parts['observations'].add_(torch.randn(FEATURES, device='cuda') * 3)
  unplayed = torch.rand(parts['values'].shape, device='cuda') < 0.1
  unplayed[0, 3] = True
  parts['observations'][unplayed] = 0
  # A single number counts as an observation.
  parts['observations'][0, 3, 5, 363] = 1e-3
  return blocks, parts


def test_block_reader_matches_the_trainer():
  torch.manual_seed(0)
  fields = match_actors.block_fields(AGENTS, HORIZON, FEATURES, NETWORK)
  blocks, parts = _blocks(fields, 9)
  taken = torch.tensor([4, 8, 0, 5, 2], device='cuda')
  rows = len(taken) * AGENTS
  shape = (rows, HORIZON)
  rollout = SimpleNamespace(
      values=torch.zeros(shape, device='cuda'),
      logprobs=torch.zeros(shape, device='cuda'),
      rewards=torch.zeros(shape, device='cuda'),
      terminals=torch.zeros(shape, device='cuda'),
      actions=torch.zeros(shape, dtype=torch.int32, device='cuda'),
      acting_log_probabilities=torch.zeros(*shape, 60, device='cuda'))
  memory = tuple(torch.zeros(rows, HIDDEN, device='cuda') for _ in range(2))
  normalizer = RunningNormalizer(FEATURES).cuda()
  normalizer.update(torch.randn(500, FEATURES, device='cuda') + 1)
  expected_normalizer = RunningNormalizer(FEATURES).cuda()
  expected_normalizer.load_state_dict(normalizer.state_dict())
  reader = rollout_kernels.BlockReader(
      fields, len(taken), rollout, memory, normalizer, 0.995, 0.934)
  played = reader(blocks, taken)
  epoch = reader.epoch

  parts = {name: value[taken].flatten(0, 1) for name, value in parts.items()}
  for name, value in (*vars(rollout).items(), ('start_h', memory[0]),
                      ('start_c', memory[1])):
    wanted = parts['log_probabilities' if name == 'acting_log_probabilities'
                   else name]
    if name == 'actions':
      wanted = wanted.contiguous().view(torch.int32)
    assert torch.equal(value, wanted), name
  active = parts['observations'].abs().sum(-1) > 0
  assert torch.equal(epoch.weight, active.float())
  assert int(played) == int(active.sum())
  before = torch.zeros_like(active)
  before[:, 1:] = ~active[:, :-1]
  assert torch.equal(epoch.starts, parts['terminals'].bool() | before)
  advantages, returns, _ = generalized_advantages(
      parts['values'], parts['rewards'], parts['terminals'], 0.995, 0.934,
      next_values=parts['bootstrap_values'],
      next_rewards=parts['bootstrap_rewards'],
      next_terminals=parts['bootstrap_terminals'])
  torch.testing.assert_close(epoch.advantages, advantages, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(epoch.returns, returns, atol=1e-5, rtol=1e-5)
  for row in (0, 25, rows - 1):
    start = int(epoch.origins[row])
    assert torch.equal(blocks.view(-1)[start:start + HORIZON * FEATURES],
                       parts['observations'][row].flatten())
  expected_normalizer.update(parts['observations'][active])
  for name, value in expected_normalizer.state_dict().items():
    torch.testing.assert_close(getattr(normalizer, name), value,
                               atol=2e-5, rtol=2e-5)


if __name__ == '__main__':
  if torch.cuda.is_available():
    test_block_reader_matches_the_trainer()
    print('rollout_kernels tests passed')
  else:
    print('rollout_kernels tests need a GPU')
