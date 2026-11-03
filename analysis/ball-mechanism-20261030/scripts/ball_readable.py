"""Can this network read the ball's direction at all, without any RL?

Rows come from fetch drill scenes played with random attackers.  The label is
each attacker's direction bin to the ball.  'fresh' trains a new transformer
policy end to end on the labels; a checkpoint path freezes that policy and
fits only a new linear head on its LSTM output (a probe of what its features
already hold).  Episodes are split into train and held-out sets.
"""
import argparse
import json
import os
import tempfile

import numpy as np
import torch

import gfootball.env as football_env
from gfootball import adr
from gfootball.env import entity_observation
from gfootball.env.puffer_env import _FETCH_DIRECTIONS, fetch_drill_values
from gfootball.env.puffer_policy import FootballPolicy, load_frozen_policy
from gfootball.examples.train_puffer import ACTION_NAMES
from types import SimpleNamespace

Y_TO_X = 83.6 / 54.4


def collect(episodes, seed):
  """(rows, labels, episode ids, distance to ball) for attackers."""
  options = {'action_set': 'default', 'game_engine_random_seed': seed,
             'physics_steps_per_frame': 10, 'real_time': False,
             adr.ATTACKING_TEAM: 'left'}
  env = football_env.create_environment(
      env_name=adr.SCENARIO, representation='raw', rewards='scoring',
      render=False, write_goal_dumps=False, write_full_episode_dumps=False,
      write_video=False, logdir=tempfile.mkdtemp(),
      number_of_left_players_agent_controls=11,
      number_of_right_players_agent_controls=11, other_config_options=options)
  rng = np.random.default_rng(seed)
  sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)
  rows, labels, ids = [], [], []
  try:
    for episode in range(episodes):
      env.unwrapped._config[adr.VALUES] = fetch_drill_values(rng)
      raw = env.reset()
      sticky.fill(0)
      done, steps = False, 0
      while not done and steps < 150:
        built = entity_observation.build(raw, sticky)
        first = raw[0]
        players = [raw[i]['active'] for i in range(11)]
        offsets = (np.asarray(first['ball'][:2], dtype=np.float64) -
                   np.asarray(first['left_team'], dtype=np.float64)[players])
        offsets[:, 1] *= Y_TO_X
        if steps % 5 == 0:
          rows.append(built[:11].copy())
          labels.append(np.argmax(offsets @ _FETCH_DIRECTIONS.T, axis=1))
          ids.append(np.full(11, episode))
        actions = np.zeros(22, np.int64)
        actions[:11] = rng.integers(0, len(ACTION_NAMES), size=11)
        entity_observation.press_buttons(sticky, actions)
        raw, _, done, _ = env.step(actions.astype(np.int32))
        steps += 1
  finally:
    env.close()
  return (np.concatenate(rows), np.concatenate(labels), np.concatenate(ids))


def accuracy(policy, head, rows, labels):
  """Share of rows whose best of the eight directions is the right one."""
  correct = 0
  with torch.no_grad():
    for start in range(0, len(rows), 2048):
      logits = head(policy, rows[start:start + 2048])
      correct += (logits.argmax(-1) == labels[start:start + 2048]).sum().item()
  return correct / len(rows)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--target', required=True)
  parser.add_argument('--episodes', type=int, default=400)
  parser.add_argument('--iterations', type=int, default=3000)
  parser.add_argument('--seed', type=int, default=4242)
  parser.add_argument('--output', required=True)
  args = parser.parse_args()
  torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
  torch.manual_seed(args.seed)
  rows, labels, ids = collect(args.episodes, args.seed)
  held_out = ids >= int(args.episodes * 0.8)
  rows = torch.as_tensor(rows, dtype=torch.float32)
  labels = torch.as_tensor(labels, dtype=torch.long)
  train_rows, train_labels = rows[~held_out], labels[~held_out]
  test_rows, test_labels = rows[held_out], labels[held_out]
  spaces = SimpleNamespace(
      single_observation_space=SimpleNamespace(shape=(rows.shape[1],)),
      single_action_space=SimpleNamespace(n=len(ACTION_NAMES)))
  if args.target == 'fresh':
    policy = FootballPolicy(spaces, hidden_size=256, network='transformer')
    policy.normalizer.update(train_rows)
    parameters = list(policy.parameters())

    def head(net, batch):
      logits, _ = net.forward_eval(batch, {})
      return logits[:, 1:9]
  else:
    policy = load_frozen_policy(args.target, spaces)
    for parameter in policy.parameters():
      parameter.requires_grad_(False)
    probe = torch.nn.Linear(policy.hidden_size, 8)
    parameters = list(probe.parameters())

    def head(net, batch):
      state = {}
      net.forward_eval(batch, state)
      return probe(state['lstm_h'])
  optimizer = torch.optim.Adam(
      [p for p in parameters if p.requires_grad], lr=3e-4)
  rng = np.random.default_rng(args.seed)
  curve = []
  for iteration in range(args.iterations + 1):
    if iteration % 250 == 0:
      curve.append({'iteration': iteration,
                    'train': accuracy(policy, head, train_rows[:4096],
                                      train_labels[:4096]),
                    'held_out': accuracy(policy, head, test_rows, test_labels)})
      print(json.dumps(curve[-1]), flush=True)
    index = torch.as_tensor(rng.integers(0, len(train_rows), size=256))
    loss = torch.nn.functional.cross_entropy(
        head(policy, train_rows[index]), train_labels[index])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  with open(args.output, 'w') as out:
    json.dump({'target': args.target, 'rows': len(rows),
               'held_out_rows': int(held_out.sum()), 'curve': curve}, out)


if __name__ == '__main__':
  main()
