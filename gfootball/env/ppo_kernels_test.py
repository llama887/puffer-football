"""Tests of the GPU kernels PPO trains with, against autograd.

They need a GPU: run this file as a script on one.
"""

import copy
from types import SimpleNamespace

import gymnasium
import numpy as np
import torch

from gfootball.env import entity_kernels
from gfootball.env import entity_observation as entity
from gfootball.env import kick_hold
from gfootball.env import match_actors
from gfootball.env import ppo_kernels
from gfootball.env.puffer_policy import FootballPolicy
from gfootball.examples import train_puffer

AGENTS, HORIZON = 22, 32
CONFIG = dict(
    clip_coef=0.13, vf_clip_coef=0.2, vf_coef=0.5, ent_coef=0.003,
    max_grad_norm=0.5, past_kl_coef=0.04, uniform_kl_base_coef=0.02,
    uniform_kl_power=0.55, update_epochs=2, num_minibatches=4,
    gamma=0.995, gae_lambda=0.934)


def _policy():
  torch.manual_seed(0)
  spaces = SimpleNamespace(
      single_observation_space=gymnasium.spaces.Box(
          low=-np.inf, high=np.inf, shape=(entity.SIZE,), dtype=np.float32),
      single_action_space=gymnasium.spaces.Discrete(
          kick_hold.ActionLayout(48, False, factored=True).size))
  return FootballPolicy(spaces, hidden_size=256, network='entity',
                        entity_width=64, carry_memory=True).cuda()


def _observations(*shape):
  """Rows like the matches': some players absent, some rows hidden."""
  rows = 2 * torch.rand(int(np.prod(shape)), entity.SIZE, device='cuda') - 1
  players = rows[:, entity.PLAYERS_START:].view(
      -1, entity.PLAYERS, entity.PLAYER_FEATURES)
  players[..., entity.PLAYER_FEATURE_INDEX['present']] = 1
  players[::3, -4:] = 0
  rows[::17] = 0
  return rows.view(*shape, -1)


def _apart(value, wanted):
  return float((value.double() - wanted.double()).norm() /
               wanted.double().norm().clamp_min(1e-30))


def _full_precision(encoder):
  return lambda rows: encoder._attend(*encoder._build_features(rows),
                                      dtype=torch.float32)


def test_encoder_kernels_match_autograd():
  """The kernels work in bfloat16, so they are held to how far PyTorch's own
  bfloat16 encoder is from float32.  Gradients add up over the rows as they
  do in training: rows that all pull the same way."""
  encoder = _policy().encoder
  parameters = dict(encoder.named_parameters())

  def run(function, rows, gradient):
    encoded = function(rows)
    gradients = torch.autograd.grad(encoded, list(parameters.values()),
                                    gradient, allow_unused=True)
    return encoded.detach(), dict(zip(parameters, gradients))

  # An odd count and one smaller than a block's share take their own paths.
  for count in (1001, 3, 4096):
    rows = _observations(count)
    if count == 3:
      rows = _observations(5)[1:4]
    else:
      # Agents nobody plays: the kernels skip pairs of them.
      rows[count // 2:count // 2 + 301] = rows[-3:] = 0
    gradient = (torch.randn(1, 256, device='cuda') *
                (0.5 + torch.rand(count, 1, device='cuda')))
    # The memory ignores hidden rows, so nothing comes back to them.
    played = rows.any(-1)
    gradient = gradient * played[:, None]
    wanted = run(_full_precision(encoder), rows, gradient)
    kernels = run(lambda rows: entity_kernels.encode(encoder, rows), rows,
                  gradient)
    pytorch = run(encoder._encode, rows, gradient)
    assert kernels[0].isfinite().all()
    assert _apart(kernels[0][played], wanted[0][played]) < max(
        5e-3, 1.5 * _apart(pytorch[0][played], wanted[0][played])), count
    for name, value in wanted[1].items():
      if value is None or not value.norm():
        continue
      apart = _apart(kernels[1][name], value)
      assert apart < max(2e-2, 1.5 * _apart(pytorch[1][name], value)), (
          count, name, apart)


class _Matches:
  """What ActorCollector asks of MatchActors, with blocks made up here."""

  def __init__(self, policy, count):
    self.network = match_actors.ActorNetwork(2, 256, 50, 10)
    self.horizon, self.carry_memory = HORIZON, True
    self.num_matches, self.agents_per_match = count, AGENTS
    self.num_agents = count * AGENTS
    self.fields = match_actors.block_fields(AGENTS, HORIZON, entity.SIZE,
                                            self.network)
    size = sum(int(np.prod(shape)) for _, shape in self.fields)
    self.blocks = match_actors._shared_array((count, size), np.float32)
    self.published = []
    for number, block in enumerate(self.blocks):
      self._fill(policy, number, match_actors._block_views(block, self.fields))
    self._new = list(range(count))

  def _fill(self, policy, number, block):
    shape = (AGENTS, HORIZON)
    observations = _observations(*shape)
    # A probe: another policy plays one side, here until its episode ends.
    if number % 2:
      observations[11:] = 0
      observations[:11, 21:] = 0
    # A policy near the one that is trained played them.
    scores = 0.3 * torch.randn(*shape, policy.choice_count, device='cuda')
    actions = torch.stack([
        torch.randint(0, 50, shape, device='cuda'),
        torch.randint(0, 10, shape, device='cuda')], -1)
    log_probabilities = [torch.log_softmax(part, -1)
                         for part in policy.split_choices(scores)]
    taken = sum(part.gather(-1, actions[..., i:i + 1])[..., 0]
                for i, part in enumerate(log_probabilities))
    parts = dict(
        observations=observations,
        log_probabilities=torch.cat(log_probabilities, -1),
        actions=actions[..., 0] * 10 + actions[..., 1], logprobs=taken,
        values=torch.randn(shape), rewards=0.1 * torch.randn(shape),
        terminals=(torch.rand(HORIZON) < 0.05).float().expand(shape),
        bootstrap_rewards=torch.zeros(AGENTS),
        bootstrap_terminals=torch.full((AGENTS,), float(number == 1)),
        bootstrap_values=torch.randn(AGENTS),
        start_h=0.3 * torch.randn(AGENTS, 256),
        start_c=0.3 * torch.randn(AGENTS, 256))
    for name, value in parts.items():
      block[name][:] = value.cpu().numpy()

  def poll(self):
    blocks, self._new = self._new, []
    return blocks, [], 0

  def publish(self, named_arrays):
    self.published.append({name: value.copy()
                           for name, value in named_arrays})

  def wait(self, timeout=10):
    pass

  def take_turns(self, steps):
    pass

  def allow(self, segments):
    pass

  def release(self, blocks):
    pass


def _collected(policy, count=6):
  """A collector that has an epoch of segments, and its rollout buffers."""
  matches = _Matches(policy, count)
  shape = (matches.num_agents, HORIZON)
  rollout = SimpleNamespace(
      observations=torch.zeros(*shape, entity.SIZE, device='cuda'),
      actions=torch.zeros(shape, dtype=torch.int32, device='cuda'),
      acting_log_probabilities=torch.zeros(
          *shape, policy.choice_count, device='cuda'),
      **{name: torch.zeros(shape, device='cuda')
         for name in ('logprobs', 'values', 'rewards', 'terminals')},
      **{name: torch.zeros(shape[0], device='cuda') for name in (
          'bootstrap_values', 'bootstrap_rewards', 'bootstrap_terminals')})
  collector = train_puffer.ActorCollector(
      matches, policy, rollout, HORIZON, 'cuda', carry_memory=True,
      overlap=True)
  collector.collect_epoch()
  return matches, collector, rollout


def _epoch(rollout, policy):
  """update()'s arguments for all rows of a rollout, as the trainer makes
  them before it takes the epoch apart (FootballPuffeRL.train)."""
  active = rollout.observations.abs().sum(-1) > 0
  policy.normalizer.update(rollout.observations[active])
  advantages, returns, valid = train_puffer.generalized_advantages(
      rollout.values, rollout.rewards, rollout.terminals, CONFIG['gamma'],
      CONFIG['gae_lambda'], next_values=rollout.bootstrap_values,
      next_rewards=rollout.bootstrap_rewards,
      next_terminals=rollout.bootstrap_terminals)
  return rollout.values, advantages, returns, active & valid


class _Keep(torch.optim.SGD):
  """An optimizer that notes the gradients and changes nothing."""

  def step(self):
    self.gradients = [parameter.grad.detach().clone()
                      for group in self.param_groups
                      for parameter in group['params']]


def test_ppo_gradients_match_autograd():
  """In float32 the written-out loss, heads and LSTM are autograd's."""
  tf32 = torch.backends.cudnn.allow_tf32
  torch.backends.cudnn.allow_tf32 = False
  try:
    policy = _policy()
    _, collector, rollout = _collected(policy)
    rows, _ = collector.claim_training_rows()
    epoch = _epoch(rollout, policy)
    policy.encoder.forward = _full_precision(policy.encoder)
    config = dict(CONFIG, max_grad_norm=1e9, update_epochs=1,
                  num_minibatches=1)
    results = []
    for written_out in (False, True):
      optimizer = _Keep(policy.parameters(), lr=0.0)
      ppo = train_puffer.PpoUpdate(
          policy, optimizer, rollout, config,
          starting_memory=collector.starting_memory,
          compile_encoder=written_out)
      if written_out:
        ppo._gradients = ppo_kernels.PpoGradients(policy, rollout, config,
                                                  exact=True)
      totals = ppo.update(rows[:-9], *epoch)
      results.append((totals, optimizer.gradients))
    (totals, gradients), (own_totals, own_gradients) = results
    torch.testing.assert_close(own_totals, totals, rtol=1e-4, atol=1e-5)
    for (name, _), own, wanted in zip(policy.named_parameters(),
                                      own_gradients, gradients):
      if wanted.norm() > 1e-6:
        assert _apart(own, wanted) < 1e-3, (name, _apart(own, wanted))
  finally:
    torch.backends.cudnn.allow_tf32 = tf32


def test_block_update_is_ppo_update():
  """One launch for the whole epoch, reading the segments where they were
  uploaded, moves the weights as staging the epoch and launching the steps
  does; also when two updates are launched one behind the other."""
  results = []
  for blocks in (False, True):
    policy = _policy()
    matches, collector, rollout = _collected(policy)
    optimizer = torch.optim.Adam(
        policy.parameters(), lr=torch.tensor(3e-4, device='cuda'), eps=1e-5,
        capturable=True, fused=True)
    ppo = train_puffer.PpoUpdate(
        policy, optimizer, rollout, CONFIG, graph=True,
        starting_memory=collector.starting_memory, compile_encoder=True)
    totals = []
    if blocks:
      update = train_puffer.BlockUpdate(ppo, collector, rollout, CONFIG)
    launched = []
    for number in range(5):
      torch.manual_seed(number)
      if blocks:
        # The same segments again.
        collector._finished.clear()
        collector._finished.extend(range(
            len(collector.slots) - 1, len(collector.slots) - 7, -1))
        launched.append(update.launch(3e-4))
        # The last two run one behind the other.
        if number != 3:
          for one in launched:
            totals.append(torch.as_tensor(update.finish(one)[0]))
          launched = []
      else:
        if number == 0:
          rows, _ = collector.claim_training_rows()
        epoch = _epoch(rollout, policy)
        # The order BlockUpdate draws: on the host.
        size = len(rows) // CONFIG['num_minibatches']
        ppo._minibatches = lambda rows, *_: [
            part for _ in range(CONFIG['update_epochs'])
            for part in torch.randperm(len(rows))[
                :size * CONFIG['num_minibatches']].cuda().view(-1, size)]
        totals.append(ppo.update(rows, *epoch).cpu())
    weights = torch.cat([value.detach().flatten()
                         for value in policy.parameters()])
    results.append((torch.stack(totals), weights, ppo.optimizer_steps))
    if blocks:
      # What the matches act with is what was trained.
      for name, value in matches.published[-1].items():
        torch.testing.assert_close(
            torch.as_tensor(value),
            policy.state_dict()[name].flatten().float().cpu(), rtol=0, atol=0)
      weights_before = torch.cat([value.detach().flatten()
                                  for value in _policy().parameters()])
  (totals, weights, steps), (block_totals, block_weights, block_steps) = results
  assert steps == block_steps == 5 * 8
  torch.testing.assert_close(block_totals, totals, rtol=2e-2, atol=2e-3)
  moved = (weights - weights_before).norm()
  apart = (weights - block_weights).norm()
  assert apart < 0.05 * moved, (float(apart), float(moved))


def test_segments_stay_until_what_follows_the_update_has_read_them():
  """An update is done, and its segments free, only once follow()'s function
  is."""
  policy = _policy()
  _, collector, rollout = _collected(policy)
  optimizer = torch.optim.Adam(
      policy.parameters(), lr=torch.tensor(3e-4, device='cuda'), eps=1e-5,
      capturable=True, fused=True)
  ppo = train_puffer.PpoUpdate(
      policy, optimizer, rollout, CONFIG, graph=True,
      starting_memory=collector.starting_memory, compile_encoder=True)
  updates = train_puffer.BlockUpdate(ppo, collector, rollout, CONFIG)
  update = updates.launch(3e-4)
  wanted = collector.slots.double().sum(0)

  def slow():
    work = torch.randn(4000, 4000, device='cuda')
    for _ in range(200):
      work = torch.tanh(work @ work)
    return work.sum() * 0 + collector.slots.double().sum(0)

  updates.follow(update, slow)
  read = torch.cuda.current_stream().record_event()
  updates.finish(update)
  assert read.query()
  assert torch.equal(update.diagnostics, wanted)


def test_logging_does_not_wait_for_an_update():
  policy = _policy()
  _, collector, rollout = _collected(policy)
  optimizer = torch.optim.Adam(
      policy.parameters(), lr=torch.tensor(3e-4, device='cuda'), eps=1e-5,
      capturable=True, fused=True)
  ppo = train_puffer.PpoUpdate(
      policy, optimizer, rollout, CONFIG, graph=True,
      starting_memory=collector.starting_memory, compile_encoder=True)
  updates = train_puffer.BlockUpdate(ppo, collector, rollout, CONFIG)
  update = updates.launch(3e-4)

  def slow():
    work = torch.randn(4000, 4000, device='cuda')
    for _ in range(400):
      work = torch.tanh(work @ work)
    return work

  updates.follow(update, slow)
  with updates.side_stream():
    optimizer.param_groups[0]['lr'].item()
  assert not update.done.query()
  updates.finish(update)


def test_no_graph_is_captured_before_adam_has_state():
  optimizer = torch.optim.Adam([torch.zeros(3, device='cuda')],
                               capturable=True)
  try:
    train_puffer.record_graph(torch.cuda.CUDAGraph(), optimizer)
  except AssertionError:
    return
  raise AssertionError('captured without Adam state')


if __name__ == '__main__':
  if torch.cuda.is_available():
    for name, test in sorted(dict(globals()).items()):
      if name.startswith('test_'):
        test()
        print('ok', name, flush=True)
  else:
    print('ppo_kernels tests need a GPU')
