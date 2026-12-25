"""Tests of the matches that act for themselves (match_actors.py)."""

import time
from types import SimpleNamespace

from absl.testing import absltest
import gfootball_engine as libgame
import gymnasium
import numpy as np
import torch

from gfootball import adr
from gfootball.env import entity_observation as entity
from gfootball.env import kick_hold
from gfootball.env import match_actors
from gfootball.env.puffer_env import make_vector_env
from gfootball.env.puffer_policy import FootballPolicy, load_entity_network
from gfootball.examples import train_puffer

AGENTS, HORIZON = 22, 8
NETWORK = match_actors.ActorNetwork(layers=2, hidden=256, directions=50,
                                    buttons=10)


def _policy(seed=0):
  torch.manual_seed(seed)
  spaces = SimpleNamespace(
      single_observation_space=gymnasium.spaces.Box(
          low=-np.inf, high=np.inf, shape=(entity.SIZE,), dtype=np.float32),
      single_action_space=gymnasium.spaces.Discrete(
          kick_hold.ActionLayout(48, False, factored=True).size))
  policy = FootballPolicy(spaces, hidden_size=256, network='entity',
                          entity_width=64, carry_memory=True)
  with torch.no_grad():
    # Fresh heads are nearly uniform, which would hide mistakes.
    for name, value in policy.named_parameters():
      if name.startswith('actor_'):
        value.mul_(30)
    policy.normalizer.update(torch.randn(500, entity.SIZE) * 0.7 + 0.1)
  return policy.eval()


def _named_arrays(policy):
  return [(name, value.float().flatten().numpy())
          for name, value in train_puffer.published_weights(policy)]


def _acting(policy):
  network = NETWORK.build()
  load_entity_network(network, _named_arrays(policy))
  weights = match_actors._shared_array((network.weights_size(),), np.int8)
  assert network.pack(weights)
  network.use(weights)
  return network


def _matches(count, carry_memory, shared):
  return make_vector_env(
      num_envs=count, num_workers=count, seed=11,
      actors=dict(network=NETWORK, horizon=HORIZON,
                  carry_memory=carry_memory),
      observation='entities', frame_stack=1, adr_shared=shared,
      adr_probe_fraction=0.0, directions=48, factored_actions=True)


@absltest.skipUnless(match_actors.supported(),
                     'this CPU cannot run the policy')
class MatchActorsTest(absltest.TestCase):

  def test_entity_policy_is_the_pytorch_policy(self):
    """Scores, values and memory, with hidden rows, absent players and
    episode starts; the actions are drawn from the scores it reports."""
    policy = _policy()
    network = _acting(policy)
    rng = np.random.default_rng(0)
    state = {'lstm_h': torch.zeros(AGENTS, 256),
             'lstm_c': torch.zeros(AGENTS, 256), 'choices': True}
    hidden = np.zeros(AGENTS * 256, np.float32)
    cell = np.zeros_like(hidden)
    actions = np.zeros(AGENTS, np.int32)
    log_probabilities = np.zeros((AGENTS, 60), np.float32)
    logprobs, values = (np.zeros(AGENTS, np.float32) for _ in range(2))
    drawn = np.zeros(60)
    expected = np.zeros(60)
    for step in range(60):
      rows = (2 * rng.random((AGENTS, entity.SIZE)) - 1).astype(np.float32)
      players = rows[:, entity.PLAYERS_START:].reshape(
          AGENTS, entity.PLAYERS, entity.PLAYER_FEATURES)
      players[..., entity.PLAYER_FEATURE_INDEX['present']] = 1
      players[::3, -4:] = 0
      rows[step % AGENTS] = 0
      done = rng.random(AGENTS) < 0.1
      network.act(rows.reshape(-1), AGENTS, done, hidden, cell,
                  rng.random(2 * AGENTS), actions,
                  log_probabilities.reshape(-1), logprobs, values)
      state['done'] = torch.as_tensor(done).float()
      with torch.no_grad():
        scores, value = policy.forward_eval(torch.as_tensor(rows), state)
      wanted = torch.cat([torch.log_softmax(part, -1)
                          for part in policy.split_choices(scores.float())],
                         -1).numpy()
      # Both sides round the encoder to bfloat16 in their own way.
      np.testing.assert_allclose(log_probabilities, wanted, atol=0.05)
      np.testing.assert_allclose(values, value.flatten().numpy(), atol=0.05)
      np.testing.assert_allclose(hidden.reshape(AGENTS, -1),
                                 state['lstm_h'].numpy(), atol=0.03)
      # Go on from the same memory, so that rounding does not add up.
      hidden[:] = state['lstm_h'].numpy().reshape(-1)
      cell[:] = state['lstm_c'].numpy().reshape(-1)
      choices = actions // 10, 50 + actions % 10
      np.testing.assert_allclose(
          logprobs, sum(log_probabilities[np.arange(AGENTS), choice]
                        for choice in choices), atol=1e-5)
      for choice in choices:
        np.add.at(drawn, choice, 1)
      expected += np.exp(log_probabilities).sum(0)
    # 1320 draws each: within five standard deviations.
    self.assertLess(np.abs((drawn - expected) /
                           np.sqrt(expected + 1)).max(), 5)

  def test_rounding_never_draws_an_action_without_a_chance(self):
    policy = _policy()
    hopeless = {'actor_direction': slice(40, 50), 'actor_button': slice(5, 10)}
    with torch.no_grad():
      for head, choices in hopeless.items():
        getattr(policy, head).bias[choices] -= 60
    network = _acting(policy)
    rng = np.random.default_rng(0)
    actions = np.zeros(AGENTS, np.int32)
    almost_one = np.full(2 * AGENTS, np.nextafter(1.0, 0.0))
    for _ in range(50):
      rows = (2 * rng.random((AGENTS, entity.SIZE)) - 1).astype(np.float32)
      network.act(rows.reshape(-1), AGENTS, np.ones(AGENTS, bool),
                  np.zeros(AGENTS * 256, np.float32),
                  np.zeros(AGENTS * 256, np.float32), almost_one, actions,
                  np.zeros(AGENTS * 60, np.float32),
                  np.zeros(AGENTS, np.float32), np.zeros(AGENTS, np.float32))
      self.assertLess((actions // 10).max(), 40)
      self.assertLess((actions % 10).max(), 5)

  def test_training_replays_what_the_matches_recorded(self):
    """Segment for segment, the policy started from the recorded memory gives
    the recorded log-probabilities and values, and what follows a segment
    opens its match's next one."""
    shared = adr.shared_ranges()
    adr.AutomaticDomainRandomization(shared=shared)
    for carry_memory in (True, False):
      policy = _policy()
      matches = _matches(2, carry_memory, shared)
      try:
        matches.async_reset(3)
        matches.publish(_named_arrays(policy))
        segments = [[], []]
        while min(len(taken) for taken in segments) < 12:
          matches.wait()
          blocks, _, _ = matches.poll()
          for block in blocks:
            views = {name: value.copy() for name, value in
                     match_actors._block_views(
                         matches.blocks[block], matches.fields).items()}
            # Which match played it: the one whose segment it continues.
            taken = [one for one in segments if one and np.array_equal(
                one[-1]['bootstrap_values'], views['values'][:, 0])]
            (taken[0] if taken else
             next(one for one in segments if not one)).append(views)
          matches.release(blocks)
      finally:
        matches.close()
      ends = 0
      for taken in segments:
        for number, one in enumerate(taken):
          if not carry_memory or number == 0:
            self.assertFalse(one['start_h'].any())
          state = {'lstm_h': torch.as_tensor(one['start_h']),
                   'lstm_c': torch.as_tensor(one['start_c']),
                   'done': torch.as_tensor(one['terminals']), 'choices': True}
          if not carry_memory:
            state = {'done': state['done'], 'choices': True}
          with torch.no_grad():
            scores, values = policy(torch.as_tensor(one['observations']),
                                    state)
          wanted = torch.cat([
              torch.log_softmax(part, -1)
              for part in policy.split_choices(scores.float())], -1)
          active = one['observations'].any(-1)
          np.testing.assert_allclose(
              one['log_probabilities'][active],
              wanted.view(AGENTS, HORIZON, -1).numpy()[active], atol=0.08)
          np.testing.assert_allclose(
              one['values'][active],
              values.view(AGENTS, HORIZON).numpy()[active], atol=0.08)
          ends += int(one['terminals'][0].sum())
        for before, after in zip(taken, taken[1:]):
          np.testing.assert_array_equal(before['bootstrap_rewards'],
                                        after['rewards'][:, 0])
          np.testing.assert_array_equal(before['bootstrap_terminals'],
                                        after['terminals'][:, 0])
      self.assertGreater(ends, 0)

  def test_matches_take_new_weights_at_their_turn(self):
    """A match goes on to its turn and waits there for the next weights; the
    steps before it are the last ones', which also value the segment's end."""
    shared = adr.shared_ranges()
    adr.AutomaticDomainRandomization(shared=shared)
    policies = [_policy(seed) for seed in range(4)]
    for turn in (0, 3, HORIZON):
      matches = _matches(1, True, shared)
      segments = []
      try:
        matches.take_turns([turn])
        matches.async_reset(5)
        for number, policy in enumerate(policies):
          matches.publish(_named_arrays(policy))
          matches.allow(number + 1)
          steps = (number + 1) * HORIZON + turn
          while len(segments) < steps // HORIZON:
            matches.wait()
            blocks = matches.poll()[0]
            for block in blocks:
              segments.append({name: value.copy() for name, value in
                               match_actors._block_views(
                                   matches.blocks[block],
                                   matches.fields).items()})
            matches.release(blocks)
          time.sleep(0.1)
          self.assertEqual(matches.poll()[0], [])
          self.assertEqual(matches.arrays['steps'][0], steps)
      finally:
        matches.close()

      def value(number, step, state):
        """Of a step of segment `number`, by whoever should have played it."""
        policy = policies[max(0, number - (step < turn))]
        segment = segments[number]
        state['done'] = torch.as_tensor(segment['terminals'][:, step])
        with torch.no_grad():
          return policy.forward_eval(
              torch.as_tensor(segment['observations'][:, step]),
              state)[1].flatten().numpy()

      for number, segment in enumerate(segments):
        memory = {'lstm_h': torch.as_tensor(segment['start_h']),
                  'lstm_c': torch.as_tensor(segment['start_c'])}
        state = dict(memory)
        for step in range(HORIZON):
          active = segment['observations'][:, step].any(-1)
          np.testing.assert_allclose(segment['values'][active, step],
                                     value(number, step, state)[active],
                                     atol=0.08)
        if number:
          before = segments[number - 1]
          np.testing.assert_array_equal(before['bootstrap_rewards'],
                                        segment['rewards'][:, 0])
          np.testing.assert_array_equal(before['bootstrap_terminals'],
                                        segment['terminals'][:, 0])
          active = segment['observations'][:, 0].any(-1)
          last = policies[max(0, number - 1 - (turn == HORIZON))]
          with torch.no_grad():
            wanted = last.forward_eval(
                torch.as_tensor(segment['observations'][:, 0]),
                dict(memory, done=torch.as_tensor(
                    segment['terminals'][:, 0])))[1].flatten().numpy()
          np.testing.assert_allclose(before['bootstrap_values'][active],
                                     wanted[active], atol=0.08)

  def test_every_epoch_has_one_segment_of_every_match(self):
    turns = train_puffer.ActorCollector._turns
    for lag in (0.0, 0.3, 0.6, 0.999):
      for matches in (1, 7, 48):
        steps = turns(lag, matches, HORIZON)
        self.assertGreaterEqual(steps.min(), 0)
        self.assertLess(steps.max(), HORIZON)
    for lag in (-0.1, 1, 1.5):
      with self.assertRaises(ValueError):
        turns(lag, 4, HORIZON)

  def test_no_match_plays_before_it_is_allowed_to(self):
    shared = adr.shared_ranges()
    adr.AutomaticDomainRandomization(shared=shared)
    matches = _matches(1, True, shared)
    try:
      matches.allow(0)
      matches.async_reset(5)
      matches.publish(_named_arrays(_policy()))
      time.sleep(0.2)
      self.assertEqual(matches.arrays['steps'][0], 0)
      matches.allow(1)
      while not matches.poll()[0]:
        matches.wait()
    finally:
      matches.close()

  def test_evaluation_repeats_itself(self):
    """The same policy and seed play the same episodes, whatever the pool did
    before; every match gives the same number of them."""
    shared = adr.shared_ranges()
    adr.AutomaticDomainRandomization(shared=shared).set_difficulty(0.2)
    matches = _matches(3, True, shared)
    try:
      first, other, again = [
          train_puffer.evaluate_on_actors(_policy(seed), matches, 10, 40)
          for seed in (0, 1, 0)]
    finally:
      matches.close()
    self.assertEqual(first['episodes'], 12)
    self.assertEqual(first, again)
    self.assertNotEqual(first, other)

  def test_only_the_trainers_network_acts_in_the_matches(self):
    flags = ['--network', 'entity', '--observation', 'entities',
             '--frame-stack', '1', '--factored-actions', '--directions', '48']
    parse = train_puffer.build_parser().parse_args
    self.assertEqual(train_puffer.worker_actors(parse(flags))['network'],
                     NETWORK)
    for other in (['--no-worker-actors'], ['--network', 'transformer'],
                  ['--direction-harmonics', '3']):
      self.assertIsNone(train_puffer.worker_actors(parse(flags + other)))


class EngineRowsTest(absltest.TestCase):

  def test_press_buttons_presses_two_actions_in_one_call(self):
    rng = np.random.default_rng(0)
    sticky = np.zeros((AGENTS, entity.STICKY_ACTIONS), np.float32)
    apart = sticky.copy()
    codes = len(entity._PRESS_BUTTONS)
    for _ in range(200):
      first, then = rng.integers(0, codes, (2, AGENTS))
      entity.press_buttons(sticky, first, then)
      entity.press_buttons(apart, first)
      entity.press_buttons(apart, then)
      np.testing.assert_array_equal(sticky, apart)


if __name__ == '__main__':
  absltest.main()
