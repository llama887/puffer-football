"""Tests of PPO on CPU cores (cpu_ppo) against autograd."""

import copy
from types import SimpleNamespace
import unittest

import gymnasium
import numpy as np
import torch

from gfootball.env import cpu_ppo
from gfootball.env import entity_observation as entity
from gfootball.env import kick_hold
from gfootball.env import match_actors
from gfootball.env.puffer_policy import FootballPolicy, episode_pieces
from gfootball.examples import train_puffer

AGENTS, HORIZON = 22, 32
CONFIG = dict(
    clip_coef=0.13, vf_clip_coef=0.2, vf_coef=0.5, ent_coef=0.003,
    max_grad_norm=0.5, past_kl_coef=0.04, uniform_kl_base_coef=0.02,
    uniform_kl_power=0.55, update_epochs=2, num_minibatches=4,
    gamma=0.995, gae_lambda=0.934)
NETWORK = match_actors.ActorNetwork(2, 256, 50, 10)
FIELDS = match_actors.block_fields(AGENTS, HORIZON, entity.SIZE, NETWORK)


def _need_matrix_unit():
  if not match_actors.supported():
    raise unittest.SkipTest('needs a CPU with AMX')


def _policy():
  torch.manual_seed(0)
  spaces = SimpleNamespace(
      single_observation_space=gymnasium.spaces.Box(
          low=-np.inf, high=np.inf, shape=(entity.SIZE,), dtype=np.float32),
      single_action_space=gymnasium.spaces.Discrete(
          kick_hold.ActionLayout(48, False, factored=True).size))
  return FootballPolicy(spaces, hidden_size=256, network='entity',
                        entity_width=64, carry_memory=True)


def _observations(*shape):
  """Rows like the matches': some players absent, some rows hidden."""
  rows = 2 * torch.rand(int(np.prod(shape)), entity.SIZE) - 1
  players = rows[:, entity.PLAYERS_START:].view(
      -1, entity.PLAYERS, entity.PLAYER_FEATURES)
  players[..., entity.PLAYER_FEATURE_INDEX['present']] = 1
  players[::3, -4:] = 0
  rows[::17] = 0
  return rows.view(*shape, -1)


def _blocks(policy, count):
  """What `count` matches might have written."""
  size = sum(int(np.prod(shape)) for _, shape in FIELDS)
  blocks = match_actors._shared_array((count, size), np.float32)
  for number, block in enumerate(blocks):
    shape = (AGENTS, HORIZON)
    # A policy near the one that is trained played them.
    scores = 0.3 * torch.randn(*shape, policy.choice_count)
    actions = torch.stack([torch.randint(0, 50, shape),
                           torch.randint(0, 10, shape)], -1)
    log_probabilities = [torch.log_softmax(part, -1)
                         for part in policy.split_choices(scores)]
    taken = sum(part.gather(-1, actions[..., i:i + 1])[..., 0]
                for i, part in enumerate(log_probabilities))
    observations = _observations(*shape)
    # A probe: another policy plays one side, here until its episode ends.
    if number % 2:
      observations[11:] = 0
      observations[:11, 21:] = 0
    parts = dict(
        observations=observations,
        log_probabilities=torch.cat(log_probabilities, -1),
        actions=actions[..., 0] * 10 + actions[..., 1], logprobs=taken,
        values=torch.randn(shape), rewards=0.1 * torch.randn(shape),
        terminals=(torch.rand(HORIZON) < 0.05).float().expand(shape),
        bootstrap_rewards=0.1 * torch.randn(AGENTS),
        bootstrap_terminals=torch.full((AGENTS,), float(number == 1)),
        bootstrap_values=torch.randn(AGENTS),
        start_h=0.3 * torch.randn(AGENTS, 256),
        start_c=0.3 * torch.randn(AGENTS, 256))
    for name, view in match_actors._block_views(block, FIELDS).items():
      view[:] = parts[name].numpy()
  return blocks


def _rollout(blocks, taken):
  """Those blocks as PpoUpdate's rollout, and its starting_memory."""
  views = [match_actors._block_views(blocks[row], FIELDS) for row in taken]
  whole = {name: torch.from_numpy(np.concatenate(
      [view[name] for view in views])) for name in views[0]}
  whole['acting_log_probabilities'] = whole.pop('log_probabilities')
  rollout = SimpleNamespace(**whole)
  return rollout, lambda index: {
      'lstm_h': rollout.start_h[index], 'lstm_c': rollout.start_c[index],
      'done': rollout.terminals[index]}


def _epoch(rollout, policy):
  """update()'s arguments for all rows of a rollout, as the trainer makes
  them (FootballPuffeRL.train)."""
  active = rollout.observations.abs().sum(-1) > 0
  policy.normalizer.update(rollout.observations[active])
  advantages, returns, valid = train_puffer.generalized_advantages(
      rollout.values, rollout.rewards, rollout.terminals, CONFIG['gamma'],
      CONFIG['gae_lambda'], next_values=rollout.bootstrap_values,
      next_rewards=rollout.bootstrap_rewards,
      next_terminals=rollout.bootstrap_terminals)
  return rollout.values, advantages, returns, active & valid


def _full_precision(encoder):
  return lambda rows: encoder._attend(*encoder._build_features(rows),
                                      dtype=torch.float32)


def _apart(value, wanted):
  return float((value.double() - wanted.double()).norm() /
               wanted.double().norm().clamp_min(1e-30))


class _Keep(torch.optim.SGD):
  """An optimizer that notes the gradients and changes nothing."""

  def step(self):
    self.gradients = [parameter.grad.detach().clone()
                      for group in self.param_groups
                      for parameter in group['params']]


def _trainer(policy, count, threads=3):
  optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
  return cpu_ppo.CpuPpo(policy, optimizer, FIELDS, count, CONFIG, threads)


def test_epoch_is_prepared_as_the_trainer_does():
  _need_matrix_unit()
  policy, own_policy = _policy(), _policy()
  blocks, taken = _blocks(policy, 5), [4, 1, 0, 2]
  values, advantages, returns, trainable = _epoch(
      _rollout(blocks, taken)[0], policy)
  trainer = _trainer(own_policy, len(taken))
  assert trainer.read(blocks, taken) == int(trainable.sum())
  epoch = trainer.epoch
  torch.testing.assert_close(epoch.values, values, rtol=0, atol=0)
  torch.testing.assert_close(epoch.advantages, advantages)
  torch.testing.assert_close(epoch.returns, returns)
  assert torch.equal(epoch.weight > 0, trainable)
  rollout, _ = _rollout(blocks, taken)
  assert torch.equal(epoch.starts, policy.reset_flags(
      rollout.observations, rollout.terminals))
  for name, value in policy.normalizer.state_dict().items():
    torch.testing.assert_close(own_policy.normalizer.state_dict()[name],
                               value, rtol=1e-4, atol=1e-5)


def test_gradients_match_autograd():
  """The matrix unit works in bfloat16: that is as far as the gradients may be
  from autograd's in float32."""
  _need_matrix_unit()
  # Full groups of 16 segments, one with room, and fewer than one.
  for count in (64, 37, 5):
    _compare_gradients(count)


def _compare_gradients(count):
  policy = _policy()
  blocks, taken = _blocks(policy, 4), [2, 0, 3, 1]
  rollout, memory = _rollout(blocks, taken)
  epoch = _epoch(rollout, policy)
  index = torch.randperm(4 * AGENTS)[:count]
  policy.encoder.forward = _full_precision(policy.encoder)
  optimizer = _Keep(policy.parameters(), lr=0.0)
  ppo = train_puffer.PpoUpdate(
      policy, optimizer, rollout, dict(
          CONFIG, max_grad_norm=1e9, update_epochs=1, num_minibatches=1),
      starting_memory=memory)
  totals = ppo.update(index, *epoch).double()
  with torch.no_grad():
    pieces = episode_pieces(policy.reset_flags(
        rollout.observations[index], rollout.terminals[index]))
    scores, values = policy(rollout.observations[index], {
        'episode_pieces': pieces, 'choices': True, **memory(index)})

  trainer = _trainer(policy, 4)
  trainer.read(blocks, taken)
  own_scores = trainer.scores(index.numpy())
  assert _apart(own_scores[..., :-1],
                scores.float().view(count, HORIZON, -1)) < 1e-2
  assert _apart(own_scores[..., -1], values.view(count, HORIZON)) < 1e-2
  gradients, own_totals = trainer.gradient(index.numpy(),
                                           ppo.uniform_kl_weight)
  norm = train_puffer.PpoUpdate.LOSS_NAMES.index('gradient_norm')
  own_totals[norm] = totals[norm]
  torch.testing.assert_close(torch.from_numpy(own_totals), totals, rtol=1e-2,
                             atol=1e-4)
  whole = torch.cat([value.flatten() for value in optimizer.gradients])
  for (name, _), wanted in zip(policy.named_parameters(), optimizer.gradients):
    # What hardly has a gradient may be off by more of it.
    apart = (gradients[name] - wanted).norm()
    assert apart < 0.03 * wanted.norm() + 1e-3 * whole.norm(), (
        name, float(apart), float(wanted.norm()))


def test_updates_are_ppo_updates():
  """Epochs of steps, clipped and with Adam, end where PpoUpdate's do."""
  _need_matrix_unit()
  results = []
  for native in (False, True):
    policy = _policy()
    before = torch.cat([value.detach().flatten().clone()
                        for value in policy.parameters()])
    torch.manual_seed(1)
    blocks, taken = _blocks(policy, 4), [2, 0, 3, 1]
    rollout, memory = _rollout(blocks, taken)
    order = [torch.randperm(4 * AGENTS).view(4, -1) for _ in range(6)]
    totals = []
    if native:
      trainer = _trainer(policy, 4)
      weights = [0.02 / update ** 0.55 for update in (1, 2, 3)]
      for number, weight in enumerate(weights):
        trainer.read(blocks, taken)
        totals.append(torch.from_numpy(trainer.update(
            torch.cat(order[2 * number:2 * number + 2]).numpy(), 3e-4,
            weight)))
      optimizer = trainer.optimizer
    else:
      optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
      ppo = train_puffer.PpoUpdate(policy, optimizer, rollout, CONFIG,
                                   starting_memory=memory)
      for number in range(3):
        ppo._minibatches = lambda *_: [
            part for epoch in order[2 * number:2 * number + 2]
            for part in epoch]
        totals.append(ppo.update(torch.arange(4 * AGENTS),
                                 *_epoch(rollout, policy)).double())
    after = torch.cat([value.detach().flatten()
                       for value in policy.parameters()])
    results.append((torch.stack(totals), after - before,
                    optimizer.state_dict()))
  (totals, moved, adam), (own_totals, own_moved, own_adam) = results
  torch.testing.assert_close(own_totals, totals, rtol=2e-2, atol=2e-3)
  assert _apart(own_moved, moved) < 0.1
  # The optimizer is as if it had taken the steps itself.
  assert adam['state'].keys() == own_adam['state'].keys()
  for index, state in adam['state'].items():
    assert float(own_adam['state'][index]['step']) == float(state['step']) == 24


def test_adam_restored_from_a_checkpoint_goes_on():
  """A new trainer with the old one's weights and Adam state takes the same
  steps.  On one thread, that is: several add up a gradient in no fixed
  order."""
  _need_matrix_unit()
  policy = _policy()
  blocks, taken = _blocks(policy, 2), [1, 0]
  order = torch.randperm(2 * AGENTS).view(4, -1).numpy()
  trainer = _trainer(policy, 2, threads=1)
  trainer.read(blocks, taken)
  trainer.update(order, 3e-4, 0.02)
  weights = copy.deepcopy(policy.state_dict())
  state = copy.deepcopy(trainer.optimizer.state_dict())
  trainer.update(order, 3e-4, 0.02)

  other = _policy()
  other.load_state_dict(weights)
  again = _trainer(other, 2, threads=1)
  again.optimizer.load_state_dict(state)
  again.read(blocks, taken)
  again.update(order, 3e-4, 0.02)
  for (name, value), wanted in zip(other.named_parameters(),
                                   policy.parameters()):
    assert torch.equal(value, wanted), name


def test_updates_in_the_background_are_the_same():
  """CpuBlockUpdate: two updates launched in a row, each logged, are what
  CpuPpo makes of the same blocks one after the other, and the matches get
  each one's own weights."""
  _need_matrix_unit()
  policy = _policy()
  blocks, epochs = _blocks(policy, 4), [[2, 0], [1, 3]]
  twin = copy.deepcopy(policy)
  rollout, memory = _rollout(blocks, [0, 1])
  returned = []
  collector = SimpleNamespace(
      vecenv=SimpleNamespace(blocks=blocks, fields=FIELDS,
                             nudge=lambda: None),
      blocks_per_epoch=2, claim_slots=iter(epochs).__next__,
      finish_update=lambda slots, weights: returned.append(
          (slots, {name: value.copy() for name, value in weights})))
  optimizer = torch.optim.Adam(policy.parameters(), lr=1.0, eps=1e-5)
  ppo = train_puffer.PpoUpdate(policy, optimizer, rollout, CONFIG,
                               starting_memory=memory)
  background = train_puffer.CpuBlockUpdate(ppo, collector, rollout, CONFIG,
                                           threads=1)
  index = torch.arange(5)
  updates = []
  for rate in (3e-4, 2e-4):
    update = background.launch(rate)
    background.follow(update, lambda: (
        rollout.actions.clone(), background.scores(index)))
    updates.append(update)
  finished = [background.finish(update) for update in updates]
  assert ppo.optimizer_steps == 16 and ppo.last_minibatches == 4

  trainer = _trainer(twin, 2, threads=1)
  for number, (update, taken, rate) in enumerate(
      zip(updates, epochs, (3e-4, 2e-4))):
    played = trainer.read(blocks, taken)
    assert update.segments.shape == (8, 2 * AGENTS // 4)
    totals = trainer.update(update.segments, rate,
                            0.02 / (number + 1) ** 0.55)
    np.testing.assert_array_equal(finished[number][0], totals)
    assert finished[number][1] == played
    slots, weights = returned[number]
    assert slots == taken
    for name, value in train_puffer.published_weights(twin):
      np.testing.assert_array_equal(weights[name], value.numpy().reshape(-1))
    actions, (scores, values) = update.diagnostics
    np.testing.assert_array_equal(
        actions, _rollout(blocks, taken)[0].actions)
    np.testing.assert_array_equal(torch.cat([scores, values[..., None]], -1),
                                  trainer.scores(index.numpy()))


if __name__ == '__main__':
  for name, test in sorted(dict(globals()).items()):
    if name.startswith('test_'):
      test()
      print('ok', name, flush=True)
