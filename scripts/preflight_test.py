"""Checks of scripts/preflight.py.

The resume checks need no engine; test_main_* builds one match (ENGINE_DIR
first on PYTHONPATH, as sbatch/train_selfplay.sbatch puts it).  Run from the
repo root: python -m scripts.preflight_test
"""

import contextlib
import io
import json
import os
import tempfile

import gymnasium
import numpy as np

try:
  from scripts import preflight
except ImportError:  # run from the scripts directory
  import preflight
from gfootball.env import football_action_set
from gfootball.env import kick_hold
from gfootball.env.puffer_env import opponent_file
from gfootball.examples import train_puffer


def _policy(hidden_size=16, actions=19):
  """A small simple115 policy choosing among `actions` actions (19: the
  default 8-direction layout; more: e.g. a factored 48-direction one)."""
  spaces = type('Spaces', (), {
      'single_observation_space': gymnasium.spaces.Box(
          low=-1, high=1, shape=(115,), dtype=np.float32),
      'single_action_space': gymnasium.spaces.Discrete(actions)})()
  return train_puffer.FootballPolicy(spaces, hidden_size=hidden_size)


def _resume_run(directory, snapshots=5, epoch=50, actions=19):
  """An earlier run's checkpoint at `epoch` (a policy of `actions`
  actions), `snapshots` pool files and the resume state naming them;
  returns the state's path."""
  pool = os.path.join(directory, 'opponents')
  os.makedirs(pool)
  policy = _policy(actions=actions)
  checkpoint = os.path.join(directory, 'model.pt')
  train_puffer.save_policy_snapshot(policy, checkpoint)
  for index in range(snapshots):
    train_puffer.save_policy_snapshot(
        policy, os.path.join(pool, opponent_file(index)))
  path = os.path.join(directory, 'state.json')
  with open(path, 'w') as f:
    json.dump({'checkpoint': checkpoint, 'epoch': epoch, 'global_step': 1,
               'opponents': pool, 'adr': {}}, f)
  return path


def _args(state, *extra):
  return train_puffer.build_parser().parse_args([
      '--resume-state', state, '--hidden-size', '16',
      '--adr-probe-defence', 'pool', '--opponent-snapshot-interval', '10',
      *extra])


def _fails(check, args, text):
  try:
    check(args)
  except Exception as error:  # pylint: disable=broad-except
    assert text in str(error), (text, str(error))
    return
  raise AssertionError('{} passed; expected a failure with {!r}'.format(
      check.__name__, text))


def test_resume_needs_every_snapshot_the_resume_copies():
  """A resume at epoch 50 with a snapshot every 10 epochs copies snapshots
  0-4: each must exist and load; the checkpoint must load strictly into the
  policy the run's arguments build."""
  assert train_puffer.resume_pool_size(50, 10) == 5
  assert train_puffer.resume_pool_size(51, 10) == 6
  assert train_puffer.resume_pool_size(122000, 1000) == 122
  with tempfile.TemporaryDirectory() as directory:
    state = _resume_run(directory)
    args = _args(state)
    assert 'holds all 5 snapshots 0-4' in preflight._resume(args)
    # Another probe defence copies no pool.
    assert 'snapshots' not in preflight._resume(
        _args(state, '--adr-probe-defence', 'bot'))
    _fails(preflight._resume, _args(state, '--hidden-size', '32'),
           'size mismatch')
    pool = os.path.join(directory, 'opponents')
    with open(os.path.join(pool, opponent_file(3)), 'w') as f:
      f.write('half a file')
    _fails(preflight._resume, args, 'unreadable [3]')
    os.remove(os.path.join(pool, opponent_file(2)))
    _fails(preflight._resume, args, 'missing [2]')


def test_heading_error_reads_either_y_convention():
  assert preflight._heading_error((1.0, 0.0), 0.0) < 1e-9
  # 7.5 degrees physically: raw y is metres / 83.6, x metres / 54.4.
  dy = np.tan(np.radians(7.5)) * 54.4 / 83.6
  assert preflight._heading_error((1.0, dy), 7.5 / 360) < 1e-6
  assert preflight._heading_error((1.0, -dy), 7.5 / 360) < 1e-6
  assert abs(preflight._heading_error((1.0, 0.0), 7.5 / 360) - 7.5) < 1e-6


def test_main_runs_every_check_and_fails_on_any():
  """main prints one line per check and returns 1 when any fails: here the
  engine checks pass (a 48-direction angle press when the engine has
  direction angles) and a resume whose pool lacks a snapshot fails."""
  directions = (['--directions', '48', '--factored-actions']
                if football_action_set.DIRECTION_ANGLES_SUPPORTED else [])
  with tempfile.TemporaryDirectory() as directory:
    # The checkpoint matches the layout the arguments build.
    actions = (kick_hold.ActionLayout(48, False, factored=True).size
               if directions else 19)
    state = _resume_run(directory, snapshots=4, actions=actions)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
      status = preflight.main([
          '--resume-state', state, '--hidden-size', '16',
          '--adr-probe-defence', 'pool', '--opponent-snapshot-interval',
          '10', *directions])
    lines = output.getvalue().splitlines()
    print('\n'.join(lines))
    assert status == 1
    for check in ('interpreter', 'engine', 'match'):
      assert any(line.startswith('PREFLIGHT PASS ' + check)
                 for line in lines), check
    assert any(line.startswith('PREFLIGHT FAIL resume') and 'missing [4]'
               in line for line in lines)
    if directions:
      assert any('angle press 7.50 deg' in line for line in lines)
    assert lines[-1] == 'PREFLIGHT FAILED'


if __name__ == '__main__':
  for name, test in sorted(dict(globals()).items()):
    if name.startswith('test_'):
      test()
      print('ok', name)
