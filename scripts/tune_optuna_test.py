"""Checks of the Optuna harness with a fake launcher (no GPU, no engine).

Run with the Optuna environment from the scripts directory:
  cd scripts && /scratch/$USER/envs/optuna/bin/python tune_optuna_test.py
"""

import json
import os
from pathlib import Path
import tempfile

import optuna

import tune_optuna

# Prints one `ADR {json}` line per FAKE_SCORES entry (each the bot goal rate
# at every difficulty), with the bot at FAKE_BOT, plus the settings it got.
FAKE_LAUNCHER = r'''
echo "launcher saw SEED=$SEED BOT_CHECK_INTERVAL=$BOT_CHECK_INTERVAL ENT_COEF=$ENT_COEF"
epoch=0
for score in ${FAKE_SCORES//,/ }; do
  echo "ADR {\"epoch\": $epoch, \"bot/difficulty\": $FAKE_BOT, \"vs_bot/difficulty_0.25/success_rate\": $score, \"vs_bot/difficulty_0.5/success_rate\": $score, \"vs_bot/difficulty_1.0/success_rate\": $score, \"vs_random/difficulty_0.25/success_rate\": 0.5}"
  echo "training noise"
  epoch=$((epoch + EVALUATION_INTERVAL))
done
exit ${FAKE_EXIT:-0}
'''


def _study(directory, scores, bot=0.05, exit_code=0):
  """A fresh study whose launcher reports `scores`; returns its directory
  and the launcher path."""
  study_dir = Path(directory)
  launcher = study_dir / 'fake_launcher.sh'
  launcher.write_text(FAKE_LAUNCHER)
  tune_optuna.init(study_dir)
  os.environ.update(FAKE_SCORES=','.join(str(score) for score in scores),
                    FAKE_BOT=str(bot), FAKE_EXIT=str(exit_code))
  return study_dir, launcher


def test_score_is_the_mean_over_difficulties_against_the_fixed_bot():
  metrics = {'vs_bot/difficulty_0.25/success_rate': 0.6,
             'vs_bot/difficulty_0.5/success_rate': 0.3,
             'vs_bot/difficulty_1.0/success_rate': 0.0,
             'bot/difficulty': 0.05}
  assert abs(tune_optuna.evaluation_score(metrics) - 0.3) < 1e-12
  assert tune_optuna.evaluation_score({'epoch': 0}) is None
  try:
    tune_optuna.evaluation_score(dict(metrics, **{'bot/difficulty': 0.2}))
  except RuntimeError:
    pass
  else:
    raise AssertionError('a moved bot must not be scored')


def test_trial_value_averages_the_flat_end_of_the_curve():
  scores = [0.0] * 30 + [0.4] * 10
  # A quarter of 40 evaluations: exactly the last ten.
  assert abs(tune_optuna.trial_value(scores) - 0.4) < 1e-12
  # Never fewer than SMOOTHING evaluations.
  assert abs(tune_optuna.trial_value([0.0] * 5 + [1.0] * 5) - 0.5) < 1e-12


def test_a_trial_trains_the_baseline_first_and_records_its_value():
  scores = [0.1 * i for i in range(12)]
  with tempfile.TemporaryDirectory() as directory:
    study_dir, launcher = _study(directory, scores)
    tune_optuna.run_trial(study_dir, 1000, 12, str(launcher),
                          evaluation_interval=20)
    result = json.loads((study_dir / 'results/0.json').read_text())
    assert result['state'] == 'complete'
    assert result['params'] == tune_optuna.BASELINE
    assert result['settings']['BOT_CHECK_INTERVAL'] == 0
    assert result['settings']['EVALUATION_INTERVAL'] == 20
    assert result['settings']['ENT_COEF'] == 0
    assert [point['epoch'] for point in result['curve']] == list(
        range(0, 240, 20))
    expected = sum(scores[-10:]) / 10
    assert abs(result['value'] - expected) < 1e-9
    study = optuna.load_study(study_name=tune_optuna.STUDY_NAME,
                              storage=tune_optuna.storage(study_dir))
    trial, = study.get_trials()
    assert trial.state == optuna.trial.TrialState.COMPLETE
    assert abs(trial.value - expected) < 1e-9
    assert trial.intermediate_values[11] == expected


def test_a_trial_against_a_moved_bot_fails():
  with tempfile.TemporaryDirectory() as directory:
    study_dir, launcher = _study(directory, [0.2] * 12, bot=0.2)
    try:
      tune_optuna.run_trial(study_dir, 1000, 12, str(launcher))
    except SystemExit as error:
      assert error.code == 1
    else:
      raise AssertionError('the trial must fail')
    result = json.loads((study_dir / 'results/0.json').read_text())
    assert result['state'] == 'fail' and result['value'] is None
    study = optuna.load_study(study_name=tune_optuna.STUDY_NAME,
                              storage=tune_optuna.storage(study_dir))
    assert study.get_trials()[0].state == optuna.trial.TrialState.FAIL


def test_a_crashed_trainer_fails_the_trial():
  with tempfile.TemporaryDirectory() as directory:
    study_dir, launcher = _study(directory, [0.2] * 12, exit_code=3)
    try:
      tune_optuna.run_trial(study_dir, 1000, 12, str(launcher))
    except SystemExit:
      pass
    result = json.loads((study_dir / 'results/0.json').read_text())
    assert result['state'] == 'fail'


def test_fixed_settings_and_baselines_set_at_init_reach_every_trial():
  """init can pin experiment settings (e.g. factored actions) for every
  trial and queue given baselines instead of BASELINE; with factored
  actions the direction harmonics join the search, below directions / 2.
  A fixed setting may not override a searched or fixed-opponent one."""
  baseline = dict(tune_optuna.BASELINE, direction_harmonics=0)
  fixed = {'FACTORED_ACTIONS': '1', 'DIRECTIONS': '16',
           'TOUCH_REWARD': '1'}
  with tempfile.TemporaryDirectory() as directory:
    study_dir = Path(directory)
    launcher = study_dir / 'fake_launcher.sh'
    launcher.write_text(FAKE_LAUNCHER)
    tune_optuna.init(study_dir, fixed=fixed, baselines=[baseline])
    os.environ.update(FAKE_SCORES=','.join(['0.2'] * 12), FAKE_BOT='0.05',
                      FAKE_EXIT='0')
    for _ in range(3):
      tune_optuna.run_trial(study_dir, 1000, 12, str(launcher),
                            evaluation_interval=20)
    results = [json.loads((study_dir / 'results/{}.json'.format(n))
                          .read_text()) for n in range(3)]
    assert results[0]['params'] == baseline
    for result in results:
      assert result['state'] == 'complete'
      for key, value in fixed.items():
        assert result['settings'][key] == value
      harmonics = result['params']['direction_harmonics']
      assert 0 <= harmonics < 8
      assert result['settings']['DIRECTION_HARMONICS'] == harmonics
    for bad in ({'LEARNING_RATE': '0.1'}, {'BOT_CHECK_INTERVAL': '5'}):
      try:
        tune_optuna.init(Path(directory) / 'other', fixed=bad)
      except ValueError:
        continue
      raise AssertionError('must be refused: {}'.format(bad))
  with tempfile.TemporaryDirectory() as directory:
    study_dir, launcher = _study(directory, [0.2] * 12)
    tune_optuna.run_trial(study_dir, 1000, 12, str(launcher))
    tune_optuna.run_trial(study_dir, 1000, 12, str(launcher))
    result = json.loads((study_dir / 'results/1.json').read_text())
    assert 'direction_harmonics' not in result['params']
    assert 'DIRECTION_HARMONICS' not in result['settings']


if __name__ == '__main__':
  for name, test in sorted(dict(globals()).items()):
    if name.startswith('test_'):
      test()
      print('ok', name)
