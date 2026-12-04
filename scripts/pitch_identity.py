"""Fingerprint fixed matches, to compare two builds of the game bit for bit.

Making the pitch size a runtime setting must not change a full-size match in
any way.  This script plays a fixed list of matches with whatever `gfootball`
and `gfootball_engine` are first on the path and records everything the
engine reports; run it with the old code and engine and with the new, then
compare:

  PYTHONPATH=<old engine dir>:<old repo>:<old repo>/third_party \
      python pitch_identity.py record --out old1.npz --workers 30
  (again as old2.npz, old3.npz, and the same three with the new build)
  python pitch_identity.py compare old1.npz new1.npz
  python pitch_identity.py states --first old1.npz,old2.npz,old3.npz \
      --second new1.npz,new2.npz,new3.npz

It uses only what both trees have, so the same file runs against either.

What a recording holds, per match (a "case"):
  obs     one 64-bit hash per frame of the full observation (every key of
          every agent's raw observation, or the env's observation buffer),
          the rewards, the done flag and the info; `compare` checks them
  states  the engine's saved state (get_state), every byte, every
          STATE_EVERY steps and at each episode end, in <out>.states/;
          `states` checks them
  plus counts that say what the matches covered (episodes, goals, frames per
  game mode), which compare prints.

Why the states need three recordings a side: a saved state is not
reproducible even by one engine.  It copies whole C structs, and the padding
bytes inside them are whatever was in memory (about 0.3% of a state; two
runs of the same unmodified engine on the same match differ there).  So
`states` first finds, per saved state, the bytes that differ between
recordings of the same build (three each, made with different MALLOC_PERTURB_
so that uninitialised heap bytes differ for certain), sets those aside, and
requires every other byte to be equal between the builds.  A byte that
carries game state is reproducible, so none is set aside.

The cases (`cases()`):
  core    FootballEnv, raw observations with sticky actions.  Stock 11 v 11
          scenarios, 5 v 5, 1 v 1, the academy scenarios and the set-piece
          test scenarios (corner, penalty, offside, keeper, goal, kick-off,
          second half), each with one agent against the built-in AI, one
          agent a side, and every player an agent; actions random, scripted
          (run at goal, sprint, pass, shoot, slide) or all left to the
          built-in AI; several seeds.  The magnet is on in these.
  puffer  FootballPufferEnv on 11_vs_11_adr (the training env, magnet off)
          at five ADR difficulties: entity observations with 48 factored
          directions (self-play, the bot defending, random and idle
          defences, probes, touch reward, keeper waiting) and simple115 with
          potential shaping.
Every case runs in a fresh process, so no engine state is carried from one
to the next and a recording does not depend on how many workers made it; a
case that crashes the engine is recorded as an error, not lost.
"""

import argparse
import hashlib
import json
import concurrent.futures
import os
import pickle
import platform
import struct
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

STATE_EVERY = 50
GAME_MODES = 7

_STOCK_11 = ('11_vs_11_stochastic', '11_vs_11_easy_stochastic',
             '11_vs_11_hard_stochastic', '11_vs_11_competition',
             '11_vs_11_kaggle')
_SMALL = ('5_vs_5', '1_vs_1_easy')
_ACADEMY = (
    'academy_3_vs_1_with_keeper', 'academy_corner',
    'academy_counterattack_easy', 'academy_counterattack_hard',
    'academy_empty_goal', 'academy_empty_goal_close',
    'academy_pass_and_shoot_with_keeper',
    'academy_run_pass_and_shoot_with_keeper', 'academy_run_to_score',
    'academy_run_to_score_with_keeper', 'academy_single_goal_versus_lazy')
_TESTS = (
    'tests.11_vs_11_deterministic', 'tests.11_vs_11_easy_deterministic',
    'tests.11_vs_11_hard_deterministic',
    'tests.11_vs_11_single_goal_deterministic',
    'tests.11_vs_11_single_goal_stochastic',
    'tests.11_vs_4_offence_deterministic', 'tests.11_vs_4_offence_stochastic',
    'tests.corner_test', 'tests.goal_test', 'tests.keeper_test',
    'tests.kickoff_for_goal_loosing_team_test', 'tests.offside_test',
    'tests.penalty', 'tests.second_half', 'tests.symmetric')

# The scripted policy, as names of the default action set: mostly running at
# the goal (each team's own 'right' after the engine turns the pitch), with
# sprints, passes, shots, a slide and some turning.  One entry is held for
# _SCRIPT_HOLD steps; agent i starts i entries in.
_SCRIPT = ('right', 'sprint', 'right', 'top_right', 'right', 'short_pass',
           'right', 'shot', 'bottom_right', 'right', 'dribble', 'right',
           'release_dribble', 'long_pass', 'right', 'top', 'right',
           'high_pass', 'release_sprint', 'bottom', 'right', 'sliding',
           'left', 'right', 'shot', 'idle', 'top_left', 'right',
           'release_direction', 'bottom_left', 'right', 'short_pass')
_SCRIPT_HOLD = 3


def cases(scale=1.0):
  """The fixed list of matches.  `scale` multiplies the step counts (a
  quick check uses less than 1)."""
  steps = lambda count: max(40, int(round(count * scale)))
  out = []

  def core(level, left, right, policy, seed, count):
    out.append({'kind': 'core', 'level': level, 'left': left, 'right': right,
                'policy': policy, 'seed': seed, 'steps': steps(count)})

  # Full 11 v 11 matches (3000 steps: kick-offs, both halves, set pieces).
  for level in _STOCK_11:
    for seed in (1, 2):
      core(level, 1, 0, 'random', seed, 3000)
      core(level, 1, 0, 'script', 10 + seed, 3000)
    for seed in (3, 4):
      core(level, 11, 11, 'random', seed, 3000)
    core(level, 11, 11, 'script', 5, 3000)
    core(level, 11, 11, 'builtin', 6, 3000)
    core(level, 1, 1, 'random', 7, 3000)
    core(level, 11, 0, 'random', 8, 3000)
    core(level, 0, 11, 'script', 9, 3000)
  for level in ('tests.11_vs_11_deterministic',
                'tests.11_vs_11_easy_deterministic',
                'tests.11_vs_11_hard_deterministic'):
    core(level, 1, 0, 'random', 1, 3000)
    core(level, 11, 11, 'random', 2, 3000)
    core(level, 11, 11, 'builtin', 3, 3000)
    core(level, 1, 1, 'script', 4, 3000)
  for level in _SMALL:
    for seed in (1, 2, 3):
      core(level, 1, 0, 'random', seed, 3000)
      core(level, 1, 1, 'script', 10 + seed, 3000)
    core(level, 'all', 'all', 'random', 4, 3000)
    core(level, 'all', 'all', 'builtin', 5, 3000)
  # Short scenarios: many episodes each (every reset is fingerprinted too).
  for level in _ACADEMY + _TESTS[3:]:
    for seed in (1, 2, 3):
      core(level, 1, 0, 'random', seed, 1200)
    core(level, 1, 0, 'script', 4, 1200)
    core(level, 1, 0, 'builtin', 5, 1200)
    core(level, 'all', 0, 'random', 6, 1200)
    core(level, 'all', 'all', 'random', 7, 1200)
    core(level, 'all', 'all', 'script', 8, 1200)

  def puffer(profile, difficulty, seed, count):
    out.append({'kind': 'puffer', 'profile': profile,
                'difficulty': difficulty, 'seed': seed, 'steps': steps(count)})

  for difficulty in (0.0, 0.25, 0.5, 0.75, 1.0):
    for profile in sorted(_PUFFER_PROFILES):
      for seed in (1, 2, 3):
        puffer(profile, difficulty, seed, 2500)
  for index, case in enumerate(out):
    case['index'] = index
  return out


def case_name(case):
  if case['kind'] == 'core':
    return 'core/{level}/L{left}R{right}/{policy}/s{seed}'.format(**case)
  return 'puffer/{profile}/d{difficulty}/s{seed}'.format(**case)


# ---------------------------------------------------------------- hashing


def _update(digest, value):
  """Feed `value` into `digest`, the same bytes for the same content."""
  if isinstance(value, dict):
    digest.update(b'{')
    for key in sorted(value):
      digest.update(str(key).encode())
      _update(digest, value[key])
    digest.update(b'}')
  elif isinstance(value, (list, tuple)):
    digest.update(b'[' + str(len(value)).encode())
    for item in value:
      _update(digest, item)
  elif isinstance(value, np.ndarray):
    if value.dtype.hasobject:
      _update(digest, value.tolist())
    else:
      digest.update(value.dtype.str.encode())
      digest.update(str(value.shape).encode())
      digest.update(np.ascontiguousarray(value).tobytes())
  elif isinstance(value, (bool, np.bool_)):
    digest.update(b'T' if value else b'F')
  elif isinstance(value, (int, np.integer)):
    digest.update(b'i' + struct.pack('<q', int(value)))
  elif isinstance(value, (float, np.floating)):
    # Every bit of the double (a float32 widens exactly).
    digest.update(b'd' + struct.pack('<d', float(value)))
  elif value is None:
    digest.update(b'N')
  elif isinstance(value, bytes):
    digest.update(b'b' + value)
  else:
    digest.update(b's' + str(value).encode())


def _hash(*values):
  digest = hashlib.blake2b(digest_size=8)
  for value in values:
    _update(digest, value)
  return int.from_bytes(digest.digest(), 'little')


class _Recording:
  """What one case's match produced."""

  def __init__(self):
    self.obs = []
    self.state = []
    self.episodes = 0
    self.goals = [0, 0]
    self.modes = [0] * GAME_MODES
    self.steps = 0

  def result(self, case):
    return {'index': case['index'], 'name': case_name(case),
            'obs': np.asarray(self.obs, dtype=np.uint64),
            'states': self.state,
            'counts': [self.steps, self.episodes] + self.goals + self.modes}


# ---------------------------------------------------------------- core cases


def _run_core(case):
  from gfootball.env import config
  from gfootball.env import football_action_set
  from gfootball.env import football_env

  policy = case['policy']
  values = {
      'level': case['level'],
      'game_engine_random_seed': case['seed'],
      # No trace or video work, but the sticky-action bits stay in the
      # observation (needs_sticky_actions defaults to True).
      'fast_mode': True,
      'action_set': 'v2' if policy == 'builtin' else 'default',
  }
  # How many players each side has for agents to control.
  probe = config.Config(dict(values, players=['agent:left_players=1']))
  scenario = probe.ScenarioConfig()
  counts = []
  for side, available in (('left', scenario.controllable_left_players),
                          ('right', scenario.controllable_right_players)):
    wanted = case[side]
    counts.append(available if wanted == 'all' else min(wanted, available))
  left, right = counts
  if left + right == 0:
    left = 1
  values['players'] = ['agent:left_players={},right_players={}'.format(
      left, right)]
  cfg = config.Config(values)
  env = football_env.FootballEnv(cfg)
  action_set = football_action_set.get_action_set(cfg)
  names = [str(action) for action in action_set]
  script = [names.index(name) for name in _SCRIPT]
  builtin = names.index('builtin_ai') if policy == 'builtin' else None
  agents = left + right
  rng = np.random.RandomState(1000003 * case['seed'] + case['index'])

  record = _Recording()
  observation = env.reset()
  record.obs.append(_hash(observation))
  step_in_episode = 0
  for step in range(case['steps']):
    if policy == 'random':
      actions = [int(a) for a in rng.randint(0, len(names), size=agents)]
    elif policy == 'script':
      actions = [script[(step // _SCRIPT_HOLD + agent) % len(script)]
                 for agent in range(agents)]
    else:
      actions = [builtin] * agents
    observation, reward, done, info = env.step(actions)
    step_in_episode += 1
    record.steps += 1
    record.obs.append(_hash(observation, reward, bool(done), info))
    record.modes[int(observation[0]['game_mode'])] += 1
    if done or step_in_episode % STATE_EVERY == 0:
      record.state.append(bytes(env.get_state()))
    if done:
      record.episodes += 1
      record.goals[0] += int(observation[0]['score'][0])
      record.goals[1] += int(observation[0]['score'][1])
      observation = env.reset()
      record.obs.append(_hash(observation))
      step_in_episode = 0
  env.close()
  return record.result(case)


# ---------------------------------------------------------------- puffer cases

# FootballPufferEnv settings per profile (see its docstring).  'bot',
# 'random', 'idle' name the frozen defence; 'probe' the probe defence.
_PUFFER_PROFILES = {
    # The training env: entity rows, 48 factored directions, half the
    # episodes probes (a random defence stands in for the opponent pool),
    # touch reward, keeper waiting, self-play otherwise.
    'train': dict(observation='entities', frame_stack=1, directions=48,
                  factored_actions=True, adr_probe_fraction=0.5,
                  probe='random', touch=1.0, keeper_waits=True),
    # The same without the keeper rule and with potentials and held kicks.
    'shaped': dict(observation='entities', frame_stack=1, directions=48,
                   factored_actions=True, ball_potential_scale=1.0,
                   player_potential_scale=0.5,
                   player_potential_fade_speed=0.5, kick_hold_steps=5,
                   lateral_scaling='reach'),
    # The engine's own AI defends (the evaluation setting).
    'bot': dict(observation='entities', frame_stack=1, directions=48,
                factored_actions=True, frozen='bot', bot_difficulty=0.6),
    # Hidden random and idle defences, 16 named directions, power kicks.
    'random': dict(observation='entities', frame_stack=1, directions=16,
                   power_kicks=True, frozen='random',
                   attacking_team='left'),
    'idle': dict(observation='entities', frame_stack=1, directions=8,
                 frozen='idle', attacking_team='right'),
    # simple115 frames, stacked, with potential shaping.
    'simple': dict(observation='simple115', frame_stack=4, directions=8,
                   ball_potential_scale=1.0, player_potential_scale=1.0),
}


def _run_puffer(case):
  from gfootball import adr
  from gfootball.env import puffer_env

  options = dict(_PUFFER_PROFILES[case['profile']])
  shared = adr.shared_ranges()
  adr.AutomaticDomainRandomization(shared=shared).set_difficulty(
      case['difficulty'])
  kwargs = {'seed': case['seed'], 'adr_shared': shared}
  frozen = options.pop('frozen', None)
  if frozen is not None:
    kwargs['frozen_defence_path'] = frozen
  probe = options.pop('probe', None)
  if probe is not None:
    kwargs['adr_probe_defence'] = probe
  if 'bot_difficulty' in options:
    difficulty = adr.shared_bot_difficulty()
    difficulty.value = options.pop('bot_difficulty')
    kwargs['bot_difficulty'] = difficulty
  if 'touch' in options:
    touch = puffer_env.shared_touch_scale()
    touch.value = options.pop('touch')
    kwargs['touch_scale'] = touch
  kwargs.update(options)
  env = puffer_env.FootballPufferEnv(**kwargs)
  actions_count = int(env.single_action_space.n)
  rng = np.random.RandomState(7000003 * case['seed'] + case['index'])

  record = _Recording()
  observations, _ = env.reset(case['seed'])
  record.obs.append(_hash(observations))
  step_in_episode = 0
  for _ in range(case['steps']):
    actions = rng.randint(0, actions_count, size=22)
    # The engine about to be stepped; a finished episode is reset inside
    # step(), so its state is taken from the frame before.
    observations, rewards, terminals, truncations, infos = env.step(actions)
    step_in_episode += 1
    record.steps += 1
    record.obs.append(_hash(observations, rewards, terminals, truncations,
                            json.dumps(infos, sort_keys=True, default=float)))
    done = bool(terminals.any())
    if done or step_in_episode % STATE_EVERY == 0:
      # After a finished episode this is the freshly reset next one.
      record.state.append(bytes(env._engine.unwrapped.get_state()))
    if done:
      record.episodes += 1
      reward = infos[0]['score_reward']
      record.goals[0] += int(reward > 0)
      record.goals[1] += int(reward < 0)
      record.modes[int(infos[0].get('end_game_mode', 0))] += 1
      step_in_episode = 0
  env.close()
  return record.result(case)


def _failed(case, error):
  return {'index': case['index'], 'name': case_name(case),
          'obs': np.zeros(0, np.uint64), 'states': [],
          'counts': [0] * (4 + GAME_MODES), 'error': error}


def run_case(args):
  """The child process of one case: play it, pickle its result."""
  case = json.loads(args.case)
  try:
    result = (_run_core if case['kind'] == 'core' else _run_puffer)(case)
    result['error'] = ''
  except Exception:  # pylint: disable=broad-except
    result = _failed(case, traceback.format_exc())
  states = result.pop('states')
  result['state_sizes'] = [len(state) for state in states]
  if args.states:
    np.savez_compressed(
        _states_file(args.states, case['index']),
        sizes=np.asarray(result['state_sizes'], dtype=np.int64),
        data=np.frombuffer(b''.join(states), dtype=np.uint8))
  with open(args.out, 'wb') as out:
    pickle.dump(result, out)
  return 0


def _states_dir(recording):
  """Where the saved states of the recording <name>.npz are kept."""
  return os.path.splitext(recording)[0] + '.states'


def _states_file(directory, index):
  return os.path.join(directory, '{:05d}.npz'.format(index))


def _run(case, timeout, states):
  """Play `case` in a process of its own and return its result."""
  started = time.time()
  handle, path = tempfile.mkstemp(suffix='.pkl')
  os.close(handle)
  try:
    done = subprocess.run(
        [sys.executable, os.path.abspath(__file__), 'case', '--case',
         json.dumps(case), '--out', path, '--states', states],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if done.returncode == 0 and os.path.getsize(path):
      with open(path, 'rb') as source:
        result = pickle.load(source)
    else:
      result = _failed(case, 'exit code {}: {}'.format(
          done.returncode, done.stdout.decode(errors='replace')[-2000:]))
  except subprocess.TimeoutExpired:
    result = _failed(case, 'timed out after {} s'.format(timeout))
  finally:
    os.unlink(path)
  result['seconds'] = time.time() - started
  return result


# ---------------------------------------------------------------- commands


def record(args):
  import gfootball
  import gfootball_engine
  selected = cases(args.scale)
  if args.only:
    selected = [case for case in selected if args.only in case_name(case)]
  print('{} cases, {} steps; gfootball {}; engine {}; host {} ({})'.format(
      len(selected), sum(case['steps'] for case in selected),
      os.path.dirname(gfootball.__file__),
      os.path.dirname(gfootball_engine.__file__), platform.node(),
      _cpu_model()), flush=True)
  started = time.time()
  states = '' if args.no_states else _states_dir(args.out)
  if states:
    os.makedirs(states, exist_ok=True)
  # A fresh process per case: nothing carries over between matches.
  with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
    results = []
    futures = [pool.submit(_run, case, args.timeout, states)
               for case in selected]
    for future in concurrent.futures.as_completed(futures):
      result = future.result()
      results.append(result)
      if result['error']:
        print('ERROR in {}:\n{}'.format(result['name'], result['error']),
              flush=True)
      if len(results) % 50 == 0:
        print('{} / {} cases, {:.0f} s'.format(
            len(results), len(selected), time.time() - started), flush=True)
  results.sort(key=lambda result: result['index'])
  arrays = {}
  meta = {'cases': [], 'host': platform.node(), 'cpu': _cpu_model(),
          'gfootball': os.path.dirname(gfootball.__file__),
          'engine': os.path.dirname(gfootball_engine.__file__),
          'scale': args.scale,
          'malloc_perturb': os.environ.get('MALLOC_PERTURB_', '')}
  for result in results:
    key = '{:05d}'.format(result['index'])
    arrays['obs_' + key] = result['obs']
    arrays['sizes_' + key] = np.asarray(result.get('state_sizes', []),
                                        dtype=np.int64)
    meta['cases'].append({'index': result['index'], 'name': result['name'],
                          'counts': result['counts'],
                          'error': result['error'],
                          'seconds': result['seconds']})
  arrays['meta'] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
  np.savez_compressed(args.out, **arrays)
  errors = sum(bool(result['error']) for result in results)
  steps = sum(result['counts'][0] for result in results)
  print('recorded {} cases ({} errors), {} steps, {:.0f} s -> {}'.format(
      len(results), errors, steps, time.time() - started, args.out),
        flush=True)
  return 1 if errors else 0


def _cpu_model():
  try:
    with open('/proc/cpuinfo') as cpuinfo:
      for line in cpuinfo:
        if line.startswith('model name'):
          return line.split(':', 1)[1].strip()
  except OSError:
    pass
  return platform.processor()


def _load(path):
  data = np.load(path)
  meta = json.loads(bytes(data['meta']).decode())
  return data, meta


def compare(args):
  first, first_meta = _load(args.first)
  second, second_meta = _load(args.second)
  for label, meta in (('first', first_meta), ('second', second_meta)):
    print('{}: gfootball {}; engine {}; host {} ({})'.format(
        label, meta['gfootball'], meta['engine'], meta['host'], meta['cpu']))
  first_cases = {case['name']: case for case in first_meta['cases']}
  second_cases = {case['name']: case for case in second_meta['cases']}
  problems = []
  if set(first_cases) != set(second_cases):
    problems.append('different case lists: {} only in first, {} only in '
                    'second'.format(len(set(first_cases) - set(second_cases)),
                                    len(set(second_cases) - set(first_cases))))
  totals = np.zeros(4 + GAME_MODES, dtype=np.int64)
  frames = identical = 0
  groups = {}
  for name in sorted(set(first_cases) & set(second_cases)):
    a, b = first_cases[name], second_cases[name]
    if a['error'] or b['error']:
      problems.append('{}: a case failed to run'.format(name))
      continue
    same = True
    x = first['obs_{:05d}'.format(a['index'])]
    y = second['obs_{:05d}'.format(b['index'])]
    if x.shape != y.shape:
      problems.append('{}: {} vs {} frames'.format(name, len(x), len(y)))
      same = False
    elif not np.array_equal(x, y):
      at = int(np.flatnonzero(x != y)[0])
      problems.append('{}: frame {} of {} differs ({} of them do)'.format(
          name, at, len(x), int((x != y).sum())))
      same = False
    else:
      frames += len(x)
    # The saved states' sizes (their bytes: the `states` command).
    if not np.array_equal(first['sizes_{:05d}'.format(a['index'])],
                          second['sizes_{:05d}'.format(b['index'])]):
      problems.append('{}: saved states differ in number or size'.format(
          name))
      same = False
    if a['counts'] != b['counts']:
      problems.append('{}: counts differ'.format(name))
      same = False
    identical += same
    totals += np.asarray(a['counts'], dtype=np.int64)
    group = groups.setdefault('/'.join(name.split('/')[:2]),
                              np.zeros(3, dtype=np.int64))
    group += (1, a['counts'][0], a['counts'][1])
  print('\ncases by scenario (cases, steps, episodes):')
  for group in sorted(groups):
    print('  {:58s} {:4d} {:9d} {:6d}'.format(group, *groups[group]))
  modes = ('normal', 'kick_off', 'goal_kick', 'free_kick', 'corner',
           'throw_in', 'penalty')
  print('\ncovered: {} steps, {} episodes, {} + {} goals'.format(*totals[:4]))
  print('frames per game mode (core), episode-ending mode (puffer): ' +
        ', '.join('{} {}'.format(mode, count)
                  for mode, count in zip(modes, totals[4:])))
  print('\n{} of {} cases identical: {} frames with equal observations, '
        'rewards, done flags and infos'.format(
            identical, len(set(first_cases) | set(second_cases)), frames))
  if problems:
    print('\n{} PROBLEMS:'.format(len(problems)))
    for problem in problems[:60]:
      print('  ' + problem)
    return 1
  print('IDENTICAL')
  return 0


def _case_states(recording, index):
  """The saved states of one case: (sizes, all their bytes in a row)."""
  with np.load(_states_file(_states_dir(recording), index)) as data:
    return data['sizes'], data['data']


def compare_states(args):
  """Every reproducible byte of every saved state equal between two builds
  (see the module docstring)."""
  groups = [args.first.split(','), args.second.split(',')]
  metas = [[_load(path)[1] for path in group] for group in groups]
  for label, group, meta in zip(('first', 'second'), groups, metas):
    print('{}: {} recordings, engine {}; MALLOC_PERTURB_ {}'.format(
        label, len(group), meta[0]['engine'],
        [m.get('malloc_perturb', '') for m in meta]))
    if len(group) < 2:
      print('need at least two recordings of each build')
      return 2
  names = [{case['name']: case for case in meta[0]['cases']}
           for meta in metas]
  problems = []
  if set(names[0]) != set(names[1]):
    problems.append('different case lists')
  total = unstable = unequal = count = cases = 0
  unstable_by_group = [0, 0]
  for name in sorted(set(names[0]) & set(names[1])):
    loaded = []
    failed = False
    for group, meta in zip(groups, metas):
      for path, one in zip(group, meta):
        case = next(case for case in one['cases'] if case['name'] == name)
        failed = failed or bool(case['error'])
        if not failed:
          loaded.append(_case_states(path, case['index']))
    if failed:
      problems.append('{}: a case failed to run'.format(name))
      continue
    sizes = loaded[0][0]
    if any(not np.array_equal(sizes, other[0]) for other in loaded[1:]):
      problems.append('{}: saved states differ in number or size'.format(
          name))
      continue
    first = [data for _, data in loaded[:len(groups[0])]]
    second = [data for _, data in loaded[len(groups[0]):]]
    # Bytes a build does not reproduce between its own recordings.
    masks = []
    for runs in (first, second):
      mask = np.zeros(len(runs[0]), dtype=bool)
      for other in runs[1:]:
        mask |= runs[0] != other
      masks.append(mask)
    mask = masks[0] | masks[1]
    differ = (first[0] != second[0]) & ~mask
    cases += 1
    count += len(sizes)
    total += len(mask)
    unstable += int(mask.sum())
    unstable_by_group[0] += int(masks[0].sum())
    unstable_by_group[1] += int(masks[1].sum())
    if differ.any():
      unequal += int(differ.sum())
      at = int(np.flatnonzero(differ)[0])
      ends = np.cumsum(sizes)
      which = int(np.searchsorted(ends, at, side='right'))
      offset = at - (int(ends[which - 1]) if which else 0)
      problems.append(
          '{}: {} reproducible bytes differ; first in saved state {} of {} '
          'at byte {} of {} ({!r} vs {!r})'.format(
              name, int(differ.sum()), which, len(sizes), offset,
              int(sizes[which]), bytes(first[0][max(0, at - 8):at + 8]),
              bytes(second[0][max(0, at - 8):at + 8])))
  print('\n{} cases, {} saved states, {} bytes'.format(cases, count, total))
  print('not reproducible within a build (set aside): {} bytes, {:.3f}% '
        '({} in the first build\'s recordings, {} in the second\'s)'.format(
            unstable, 100.0 * unstable / max(1, total), *unstable_by_group))
  print('compared between the builds: {} bytes; {} differ'.format(
      total - unstable, unequal))
  if problems:
    print('\n{} PROBLEMS:'.format(len(problems)))
    for problem in problems[:60]:
      print('  ' + problem)
    return 1
  print('STATES IDENTICAL')
  return 0


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  commands = parser.add_subparsers(dest='command', required=True)
  recorder = commands.add_parser('record')
  recorder.add_argument('--out', required=True)
  recorder.add_argument('--workers', type=int,
                        default=max(1, (os.cpu_count() or 2) - 1))
  recorder.add_argument('--scale', type=float, default=1.0,
                        help='multiplies every case\'s step count')
  recorder.add_argument('--only', default='',
                        help='only cases whose name contains this')
  recorder.add_argument('--timeout', type=float, default=3600.0,
                        help='seconds one case may take')
  recorder.add_argument('--no-states', action='store_true',
                        help='do not keep the saved states')
  child = commands.add_parser('case')
  child.add_argument('--case', required=True)
  child.add_argument('--out', required=True)
  child.add_argument('--states', default='')
  checker = commands.add_parser('states')
  checker.add_argument('--first', required=True,
                       help='comma-separated recordings of one build')
  checker.add_argument('--second', required=True,
                       help='comma-separated recordings of the other')
  comparer = commands.add_parser('compare')
  comparer.add_argument('first')
  comparer.add_argument('second')
  args = parser.parse_args()
  sys.exit({'record': record, 'compare': compare, 'states': compare_states,
            'case': run_case}[args.command](args))


if __name__ == '__main__':
  main()
