"""Why do attackers run in straight lines?  Plays one checkpoint's attack and
measures, per ball phase: what the policy wants (probabilities), what it holds
(the sticky direction), how long it holds it and whether that points at the
ball or the goal.  Also a counterfactual: move only the ball to each of 8
directions around the nearest attacker and see whether the policy's direction
choice follows it."""
import argparse
import json
import os
import tempfile
from collections import defaultdict

import numpy as np
import torch

import gfootball.env as football_env
from gfootball import adr
from gfootball.env import defence, entity_observation, wrappers
from gfootball.examples.train_puffer import ACTION_NAMES
from scripts.attack_vs_defence import HORIZON, bot_difficulty, scene_ranges

DIRECTIONS = np.array([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1],
                       [0, 1], [-1, 1]], dtype=np.float64)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)
Y_TO_X = 83.6 / 54.4
STILL_SPEED = 0.002
GROUPS = {'direction': ACTION_NAMES[1:9], 'idle': ['idle'],
          'release_direction': ['release_direction'],
          'kick': ['long_pass', 'high_pass', 'short_pass', 'shot'],
          'sprint_buttons': ['sprint', 'release_sprint'],
          'dribble_buttons': ['dribble', 'release_dribble'],
          'sliding': ['sliding']}
GROUP_INDEX = {g: [ACTION_NAMES.index(n) for n in names]
               for g, names in GROUPS.items()}
GOAL = np.array([1.0, 0.0])


def physical(vector):
  """Raw pitch offsets in x-units, where the eight directions are evenly
  spaced."""
  out = np.array(vector, dtype=np.float64)
  out[..., 1] = out[..., 1] * Y_TO_X
  return out


def unit(vector):
  norm = np.linalg.norm(vector, axis=-1, keepdims=True)
  return vector / np.maximum(norm, 1e-9)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--checkpoint', required=True)
  parser.add_argument('--defence', required=True)
  parser.add_argument('--scene', required=True)
  parser.add_argument('--episodes', type=int, default=64)
  parser.add_argument('--seed', type=int, default=4242)
  parser.add_argument('--output', required=True)
  # With the ball loose and still: 'no_hold' sends release_direction for any
  # agent whose action is not a direction, so nothing is held between
  # presses; 'fetch' makes the nearest attacker run at the ball.
  parser.add_argument('--intervention', default='none',
                      choices=('none', 'no_hold', 'fetch'))
  args = parser.parse_args()
  ranges = scene_ranges(args.scene, None)
  bot = bot_difficulty(args.defence)
  options = {'action_set': 'default', 'game_engine_random_seed': args.seed,
             'physics_steps_per_frame': 10, 'real_time': False,
             adr.ATTACKING_TEAM: 'left'}
  if bot is not None:
    options[adr.BOT_DIFFICULTY] = bot
  env = football_env.create_environment(
      env_name=adr.SCENARIO, representation='raw', rewards='scoring',
      render=False, write_goal_dumps=False, write_full_episode_dumps=False,
      write_video=False, logdir=tempfile.mkdtemp(),
      number_of_left_players_agent_controls=11,
      number_of_right_players_agent_controls=0 if bot is not None else 11,
      other_config_options=options)
  attacking = defence.Defence(args.checkpoint, len(ACTION_NAMES), args.seed,
                              memory_window=HORIZON)
  defending = None if bot is not None else defence.Defence(
      args.defence, len(ACTION_NAMES), args.seed + 1, memory_window=HORIZON)
  player = attacking._load()
  rng = np.random.default_rng([args.seed, 0xad5])
  sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)

  # phase -> group ('all' / 'nearest') -> metric -> running [sum, count]
  totals = defaultdict(lambda: [0.0, 0])
  phase_steps = defaultdict(int)
  counterfactual = {d: np.zeros((8, 8)) for d in (0.05, 0.15, 0.4)}
  cleared = defaultdict(float)
  recoveries = []
  counterfactual_count = 0
  holds = []
  scored = []
  steps_total = 0

  def add(phase, group, metric, values):
    values = np.asarray(values, dtype=np.float64).ravel()
    entry = totals[(phase, group, metric)]
    entry[0] += float(values.sum())
    entry[1] += int(values.size)

  try:
    for _ in range(args.episodes):
      env.unwrapped._config[adr.VALUES] = ranges.sample(rng)
      raw = env.reset()
      scene = adr.read_scene(env.unwrapped._config)
      sticky.fill(0)
      held = scene.held_directions
      attacking.start_episode()
      if defending is not None:
        defending.start_episode()
      done, steps, reward = False, 0, 0.0
      last_direction = np.full(11, -2)
      run_length = np.zeros(11, dtype=np.int64)
      history = []
      last_phase = None
      episode_recoveries = 0
      while not done:
        views = list(raw) * 2 if bot is not None else raw
        rows = entity_observation.build(views, sticky)
        frames = wrappers.Simple115StateWrapper.convert_observation(views, True)
        first = raw[0]
        ball = np.asarray(first['ball'][:2], dtype=np.float64)
        ball_speed = float(np.linalg.norm(first['ball_direction'][:2]))
        owner = int(first['ball_owned_team'])
        phase = ('attack_owns' if owner == 0 else 'defence_owns' if owner == 1
                 else 'loose_still' if ball_speed < STILL_SPEED
                 else 'loose_moving')
        active = np.array([raw[i]['active'] for i in range(11)])
        positions = np.asarray(first['left_team'], dtype=np.float64)[active]
        velocities = np.asarray(first['left_team_direction'],
                                dtype=np.float64)[active]
        to_ball = physical(ball - positions)
        to_goal = physical(GOAL - positions)
        nearest = int(np.argmin(np.linalg.norm(to_ball, axis=1)))

        if last_phase in ('loose_still', 'loose_moving') and (
            phase == 'attack_owns'):
          episode_recoveries += 1
        last_phase = phase
        history.append(positions.copy())

        # Counterfactuals on every 10th still-ball step: same memory and
        # players, only the ball moved around the nearest attacker, at three
        # distances; and the same state with the held direction cleared.
        if (args.intervention == 'none' and phase == 'loose_still' and
            steps % 10 == 0):
          index = torch.as_tensor(np.arange(11))

          def nearest_probabilities(observed):
            state = {'lstm_h': player._hidden[index].clone(),
                     'lstm_c': player._cell[index].clone(), 'done': None}
            with torch.no_grad():
              logits, _ = player.policy.forward_eval(
                  torch.as_tensor(observed[:11]), state)
            return torch.softmax(logits[nearest].float(), -1).numpy()

          for distance, matrix in counterfactual.items():
            for direction in range(8):
              moved = positions[nearest] + distance * DIRECTIONS[direction] / [
                  1.0, Y_TO_X]
              new_ball = [float(moved[0]), float(moved[1]),
                          float(first['ball'][2])]
              moved_views = [dict(view, ball=new_ball) for view in views]
              matrix[direction] += nearest_probabilities(
                  entity_observation.build(moved_views, sticky))[1:9]
          ball_direction_bin = int(np.argmax(
              unit(to_ball[nearest]) @ DIRECTIONS.T))
          actual = nearest_probabilities(rows)
          no_hold_sticky = sticky.copy()
          no_hold_sticky[:, :8] = 0
          released = nearest_probabilities(
              entity_observation.build(views, no_hold_sticky))
          cleared['p_direction_holding'] += float(actual[1:9].sum())
          cleared['p_direction_cleared'] += float(released[1:9].sum())
          cleared['p_toward_holding'] += float(actual[1 + ball_direction_bin])
          cleared['p_toward_cleared'] += float(released[1 + ball_direction_bin])
          counterfactual_count += 1

        actions = np.zeros(22, np.int64)
        attack_actions, logits = player.act(rows[:11], [0])
        actions[:11] = attack_actions.numpy()
        if defending is not None:
          actions[11:] = defending.act(rows[11:], frames[11:])
        if steps == 0 and held.any():
          actions[held > 0] = held[held > 0]
        if phase == 'loose_still' and args.intervention == 'no_hold':
          attackers = actions[:11]
          attackers[(attackers < 1) | (attackers > 8)] = ACTION_NAMES.index(
              'release_direction')
        if phase == 'loose_still' and args.intervention == 'fetch':
          actions[nearest] = 1 + int(np.argmax(
              unit(to_ball[nearest]) @ DIRECTIONS.T))

        probabilities = torch.softmax(logits.float(), -1).numpy()
        held_now = sticky[:11, :8]
        holding = held_now.any(axis=1)
        held_index = held_now.argmax(axis=1)
        held_vector = DIRECTIONS[held_index]
        ball_bin = np.argmax(unit(to_ball) @ DIRECTIONS.T, axis=1)
        goal_bin = np.argmax(unit(to_goal) @ DIRECTIONS.T, axis=1)
        toward_ball = probabilities[np.arange(11), 1 + ball_bin]
        entropy = -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1)
        speed = np.linalg.norm(physical(velocities), axis=1)
        moving = speed > 1e-3
        modal = np.bincount(held_index[holding], minlength=8).max() if (
            holding.any()) else 0

        for group, mask in (('all', np.ones(11, bool)),
                            ('nearest', np.arange(11) == nearest)):
          for name, indices in GROUP_INDEX.items():
            add(phase, group, 'p_' + name,
                probabilities[mask][:, indices].sum(axis=1))
          add(phase, group, 'p_direction_toward_ball', toward_ball[mask])
          add(phase, group, 'entropy', entropy[mask])
          add(phase, group, 'holding_a_direction', holding[mask])
          held_mask = mask & holding
          if held_mask.any():
            add(phase, group, 'held_cos_ball',
                (held_vector[held_mask] * unit(to_ball[held_mask])).sum(1))
            add(phase, group, 'held_cos_goal',
                (held_vector[held_mask] * unit(to_goal[held_mask])).sum(1))
            add(phase, group, 'held_is_ball_bin',
                held_index[held_mask] == ball_bin[held_mask])
            add(phase, group, 'held_is_goal_bin',
                held_index[held_mask] == goal_bin[held_mask])
          move_mask = mask & moving
          add(phase, group, 'moving', moving[mask])
          if move_mask.any():
            add(phase, group, 'velocity_cos_ball', (
                unit(physical(velocities[move_mask])) *
                unit(to_ball[move_mask])).sum(1))
        add(phase, 'team', 'team_share_same_direction', modal / 11.0)
        window = 20
        if len(history) > window:
          recent = physical(np.stack(history[-window - 1:]))
          path = np.linalg.norm(np.diff(recent, axis=0), axis=2).sum(axis=0)
          net = np.linalg.norm(recent[-1] - recent[0], axis=1)
          ran = path > 0.02
          if ran.any():
            add(phase, 'all', 'straightness', net[ran] / path[ran])
            add(phase, 'all', 'straight_runs',
                net[ran] / path[ran] > 0.95)
          add(phase, 'all', 'ran_20_steps', ran)
        held_moving = holding & moving
        if held_moving.any():
          add(phase, 'all', 'velocity_cos_held', (
              unit(physical(velocities[held_moving])) *
              held_vector[held_moving]).sum(1))
        phase_steps[phase] += 1

        # Run lengths of an unchanged held direction, in steps.
        current = np.where(holding, held_index, -1)
        changed = current != last_direction
        for agent in np.flatnonzero(changed):
          if run_length[agent] > 0:
            holds.append(int(run_length[agent]))
          run_length[agent] = 0
        run_length += 1
        last_direction = current

        entity_observation.press_buttons(sticky, actions)
        raw, step_reward, done, _ = env.step(
            actions[:len(raw)].astype(np.int32))
        reward += float(np.asarray(step_reward).reshape(-1)[0])
        steps += 1
      holds.extend(int(x) for x in run_length if x > 0)
      scored.append(reward > 0)
      recoveries.append(episode_recoveries)
      steps_total += steps
  finally:
    env.close()

  result = {'checkpoint': args.checkpoint, 'defence': args.defence,
            'scene': args.scene, 'episodes': args.episodes,
            'scored': float(np.mean(scored)), 'steps': steps_total,
            'phase_share': {k: v / steps_total for k, v in phase_steps.items()},
            'hold_steps': {'mean': float(np.mean(holds)),
                           'median': float(np.median(holds)),
                           'p90': float(np.percentile(holds, 90))},
            'metrics': defaultdict(dict),
            'intervention': args.intervention,
            'recoveries_per_episode': float(np.mean(recoveries)),
            'counterfactual_samples': counterfactual_count,
            'counterfactual': {
                str(d): (m / max(1, counterfactual_count)).tolist()
                for d, m in counterfactual.items()},
            'cleared': {k: v / max(1, counterfactual_count)
                        for k, v in cleared.items()}}
  for (phase, group, metric), (total, count) in totals.items():
    result['metrics']['{}/{}'.format(phase, group)][metric] = (
        total / count if count else None)
  os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
  with open(args.output, 'w') as out:
    json.dump(result, out)
  print(json.dumps({k: result[k] for k in ('scored', 'steps', 'phase_share',
                                           'hold_steps')}))


if __name__ == '__main__':
  main()
