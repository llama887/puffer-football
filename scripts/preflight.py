"""Check a training launch in seconds, before it spends a GPU allocation.

sbatch/train_selfplay.sbatch runs this with the trainer's own arguments
(the same array it hands gfootball.examples.train_puffer), so a typo fails
here too; PREFLIGHT=0 skips it and PREFLIGHT_ONLY=1 stops the job after it.
The 15 Nov resume jobs died 3 s into their allocation on a missing
interpreter (the copied repo had no .venv), after queueing for hours.

Checks, each printed as one `PREFLIGHT PASS|FAIL <check>: ...` line:
  interpreter  this Python imports torch, pufferlib and the env modules.
  engine       gfootball_engine is the one in ENGINE_DIR (when set); it has
               the 16 named directions when --directions is 16 or more and
               direction angles above 16.  A match with the run's action
               layout resets and steps; above 16 directions one player holds
               a direction between the 16 (an angle press) for ten steps and
               must run along it.
  resume       (--resume-state) the state file parses, its checkpoint loads
               strictly into the policy this run builds, and with
               --adr-probe-defence pool the earlier run's pool holds every
               snapshot the resume copies (resume_pool_size), each a
               readable state dict.
Exits 1 if any check fails.

Usage: python scripts/preflight.py <train_puffer arguments>
"""

import math
import os
import sys
import traceback
from types import SimpleNamespace

import numpy as np

# An angle press must leave the player running within this many degrees of
# the pressed direction (the named neighbours are 360 / 16 = 22.5 apart).
_HEADING_TOLERANCE = 6.0
_ANGLE_STEPS = 10


def _interpreter(args):
  import pufferlib
  import torch
  from gfootball.env import puffer_env  # noqa: F401
  return '{} (torch {}, pufferlib {})'.format(
      sys.executable, torch.__version__,
      getattr(pufferlib, '__version__', '?'))


def _engine_source(args):
  import gfootball_engine
  from gfootball.env import football_action_set
  path = os.path.realpath(gfootball_engine.__file__)
  engine_dir = os.environ.get('ENGINE_DIR')
  if engine_dir and not path.startswith(
      os.path.realpath(engine_dir) + os.sep):
    raise RuntimeError('gfootball_engine is {}, not the one in ENGINE_DIR '
                       '{}'.format(path, engine_dir))
  if (args.directions >= 16 and
      not football_action_set.DIRECTION16_SUPPORTED):
    raise RuntimeError('--directions {} needs an engine built with the 16 '
                       'directions'.format(args.directions))
  if args.directions > 16 and (
      not football_action_set.DIRECTION_ANGLES_SUPPORTED):
    raise RuntimeError('--directions {} needs an engine built with direction '
                       'angles'.format(args.directions))
  return path + ('' if engine_dir else ' (ENGINE_DIR unset)')


def _heading_error(direction, turns):
  """Degrees between a raw-view movement `direction` and the direction
  `turns` of a turn counter-clockwise from right, the closer of the two y
  conventions (raw y is metres / 83.6, x metres / 54.4)."""
  dx, dy = float(direction[0]), float(direction[1]) * 83.6 / 54.4
  target = 360.0 * turns
  errors = []
  for sign in (1.0, -1.0):
    heading = math.degrees(math.atan2(sign * dy, dx))
    errors.append(abs((heading - target + 180.0) % 360.0 - 180.0))
  return min(errors)


def _engine_match(args):
  from gfootball.env import kick_hold
  from gfootball.env import puffer_env
  env = puffer_env.FootballPufferEnv(
      seed=args.seed, observation='entities', frame_stack=1,
      directions=args.directions, factored_actions=args.factored_actions,
      power_kicks=args.power_kicks, kick_hold_steps=args.kick_hold_steps,
      attacking_team='left')
  try:
    env.reset()
    idle = np.zeros(22, dtype=np.int64)
    if args.directions <= kick_hold.NAMED_DIRECTIONS:
      env.step(idle)
      return 'a {}-direction match resets and steps'.format(args.directions)
    names = kick_hold.direction_choice_names(args.directions)
    buttons = kick_hold.button_choice_names(args.power_kicks)
    # The first direction above 'right' is between the 16 named ones.
    turns = 1.0 / args.directions
    actions = np.full(22, names.index('keep') * len(buttons), dtype=np.int64)
    row = 5
    actions[row] = (2 + 1) * len(buttons)
    for _ in range(_ANGLE_STEPS):
      env.step(actions)
    player = env._raw_views[row]['active']
    direction = env._raw_views[0]['left_team_direction'][player]
    speed = float(np.hypot(*direction[:2]))
    error = _heading_error(direction, turns)
    detail = ('angle press {:.2f} deg: player runs at speed {:.4f}, {:.2f} '
              'deg off'.format(360.0 * turns, speed, error))
    if speed < 1e-4 or error > _HEADING_TOLERANCE:
      raise RuntimeError(detail)
    return detail
  finally:
    env.close()


def _resume(args):
  import gymnasium
  import torch
  from gfootball.env import entity_observation
  from gfootball.env import kick_hold
  from gfootball.env.puffer_env import opponent_file
  from gfootball.examples import train_puffer
  state = train_puffer.load_resume_state(args.resume_state)
  layout = kick_hold.ActionLayout(args.directions, args.power_kicks,
                                  args.factored_actions)
  size = (entity_observation.SIZE if args.observation == 'entities'
          else 115 * args.frame_stack)
  spaces = SimpleNamespace(
      single_observation_space=gymnasium.spaces.Box(
          low=-np.inf, high=np.inf, shape=(size,), dtype=np.float32),
      single_action_space=gymnasium.spaces.Discrete(layout.size))
  policy = train_puffer.FootballPolicy(
      spaces, hidden_size=args.hidden_size, network=args.network,
      direction_harmonics=args.direction_harmonics,
      entity_width=args.entity_width,
      carry_memory=args.carry_lstm_memory)
  policy.load_state_dict(torch.load(state['checkpoint'], map_location='cpu'))
  if state.get('trainer_state'):
    if 'seed' in state and args.seed != state['seed']:
      raise ValueError("seed {} differs from the resumed run's {}".format(
          args.seed, state['seed']))
    matches = args.num_workers * args.envs_per_worker
    if state.get('matches') is not None and matches != state['matches']:
      raise ValueError("{} matches differ from the resumed run's {}".format(
          matches, state['matches']))
    train_puffer.restore_latest_adam(torch.optim.Adam(policy.parameters()), state, 'cpu')
  detail = 'epoch {} checkpoint {} loads'.format(state['epoch'],
                                                 state['checkpoint'])
  if args.adr_probe_defence != train_puffer.POOL_DEFENCE:
    return detail
  directory = state.get('opponents')
  if not directory:
    raise RuntimeError("resuming with a snapshot pool needs 'opponents'")
  expected = train_puffer.resume_pool_size(state['epoch'],
                                           args.opponent_snapshot_interval)
  missing, unreadable = [], []
  for index in range(expected):
    path = os.path.join(directory, opponent_file(index))
    if not os.path.isfile(path):
      missing.append(index)
      continue
    try:
      torch.load(path, map_location='cpu', weights_only=True)
    except Exception:  # pylint: disable=broad-except
      unreadable.append(index)
  if missing or unreadable:
    raise RuntimeError('{} needs snapshots 0-{}: missing {}, unreadable '
                       '{}'.format(directory, expected - 1, missing,
                                   unreadable))
  return '{}; pool {} holds all {} snapshots 0-{}'.format(
      detail, directory, expected, expected - 1)


def main(argv=None):
  try:
    from gfootball.examples import train_puffer
  except Exception as error:  # pylint: disable=broad-except
    # The interpreter cannot even load the trainer: that is the finding.
    traceback.print_exc()
    print('PREFLIGHT FAIL interpreter: {} cannot import the trainer: '
          '{}: {}'.format(sys.executable, type(error).__name__, error),
          flush=True)
    return 1
  args = train_puffer.build_parser().parse_args(argv)
  checks = [('interpreter', _interpreter), ('engine', _engine_source),
            ('match', _engine_match)]
  if args.resume_state:
    checks.append(('resume', _resume))
  failed = 0
  for name, check in checks:
    try:
      print('PREFLIGHT PASS {}: {}'.format(name, check(args)), flush=True)
    except Exception as error:  # pylint: disable=broad-except
      failed += 1
      print('PREFLIGHT FAIL {}: {}: {}'.format(
          name, type(error).__name__, error), flush=True)
      traceback.print_exc(file=sys.stderr)
  print('PREFLIGHT {}'.format('FAILED' if failed else 'OK'), flush=True)
  return 1 if failed else 0


if __name__ == '__main__':
  sys.exit(main())
