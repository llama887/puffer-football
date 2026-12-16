#!/usr/bin/env python3
"""Optuna search over the PPO and KL-regularization settings, scored by goals
against a fixed opponent: the engine's built-in bot at difficulty 0.05.

Why: the KL terms of Sokota, Vinitsky et al. 2025 (arXiv 2511.07312, Eq. 6)
came back into the loss (PpoUpdate), and the launcher's PPO settings were
tuned without them, on the level curriculum that no longer exists.  Self-play
and ADR move the training distribution as the run learns, so the score has to
come from an opponent and scenes that never change.

How a trial works (one trial per Slurm array task):
  * Optuna samples the settings (suggest) with TPE, multivariate, constant
    liar so parallel workers do not sample the same point.
  * The unchanged launcher (repo/sbatch/train_selfplay.sbatch) trains with
    its defaults plus the sampled settings.  BOT_CHECK_INTERVAL=0 keeps the
    ADR probe bot at its first rung, difficulty 0.05, for the whole trial, so
    the trainer's own evaluation against the bot (every EVALUATION_INTERVAL
    epochs, at ADR test difficulties 0.25 / 0.5 / 1.0, the same scenes every
    time) is always against the same opponent.  The bot's difficulty is set
    on the defending team only.
  * Each evaluation is read from the trainer's `ADR {json}` log lines; its
    score is the goal rate against the bot averaged over the three
    difficulties.  Optuna gets the mean of the last SMOOTHING scores.  A
    percentile pruner may stop a trial in the bottom quarter, but only after
    half of its evaluations: learning speed differs a lot between seeds of
    the same settings.
  * The trial value is the mean score over the last SCORE_FRACTION of its
    evaluations.  Trials are as long as the pilot run showed it takes for
    this score to start flattening (--steps), so the value is the level a
    setting plateaus at, not how fast it starts.

Every trial has its own seed (SEED_BASE + trial number), so the study's
noise includes seed noise; re-run the best settings with several seeds
before adopting them.

A study can pin an experiment's own launcher settings for every trial
(init --fixed KEY=VALUE, e.g. FACTORED_ACTIONS=1 DIRECTIONS=16), kept in
the study so every worker uses them, and queue its own baselines first
(init --baseline FILE) instead of BASELINE.  With FACTORED_ACTIONS=1 the
direction harmonics (the policy's angle smoothing) join the search.

This script only needs optuna and the standard library; the trainer runs in
its own environment.  Actions: init (once), run (per array task), summarize.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

import optuna

STUDY_NAME = 'kl-vs-bot'
# Evaluation scenes: ADR test difficulties, as the trainer logs them.
DIFFICULTIES = ('0.25', '0.5', '1.0')
SCORE_KEYS = tuple('vs_bot/difficulty_{}/success_rate'.format(difficulty)
                   for difficulty in DIFFICULTIES)
# The bot never moves past its first rung (adr.BOT_LADDER[0]).
BOT_DIFFICULTY = 0.05
EVALUATION_INTERVAL = 500
SMOOTHING = 10
SCORE_FRACTION = 0.25
SEED_BASE = 20261100
# The trainer's Python environment; the study's repo snapshot has no .venv of
# its own.  Override with FOOTBALL_ENV_PREFIX.
FOOTBALL_PYTHON_ENV = os.environ.get(
    'FOOTBALL_ENV_PREFIX',
    '/scratch/{}/repos/football/.venv'.format(os.environ.get('USER', '')))
# The launcher's defaults with the paper's KL weights, enqueued first as the
# reference point.
BASELINE = dict(
    learning_rate=0.000543, gamma=0.995, gae_lambda=0.927, clip_coef=0.132,
    vf_coef=0.428, update_epochs=3, past_kl_coef=0.1,
    uniform_kl_base_coef=0.05, uniform_kl_power=0.3)


def storage(study_dir):
  """Journal file storage: safe for many Slurm tasks on a network filesystem."""
  path = str(study_dir / 'optuna_journal.log')
  return optuna.storages.JournalStorage(
      optuna.storages.journal.JournalFileBackend(
          path, lock_obj=optuna.storages.journal.JournalFileOpenLock(path)))


def load_study(study_dir, evaluations):
  """Open the shared study with the sampler and pruner every worker uses.

  `evaluations` is how many evaluations a full trial makes; the pruner waits
  for half of them, and then stops only trials in the bottom quarter of the
  trials that got that far.
  """
  return optuna.load_study(
      study_name=STUDY_NAME, storage=storage(study_dir),
      sampler=optuna.samplers.TPESampler(
          n_startup_trials=8, multivariate=True, constant_liar=True),
      pruner=optuna.pruners.PercentilePruner(
          25.0, n_startup_trials=6, n_warmup_steps=max(1, evaluations // 2),
          interval_steps=5, n_min_trials=4))


def suggest(trial, fixed=None):
  """Sample one full set of settings; the search space lives only here.

  Ranges sit around the launcher defaults (BASELINE).  The entropy bonus is
  not searched: KL(pi || uniform) = log(actions) - entropy, so the uniform
  KL's weight and anneal already cover it (ENT_COEF stays 0).  With
  factored actions among the study's `fixed` settings, the direction
  harmonics are searched too: 0 (each direction scored freely) up to the
  largest order below directions / 2.
  """
  fixed = fixed or {}
  params = dict(
      learning_rate=trial.suggest_float('learning_rate', 1.5e-4, 1.5e-3,
                                        log=True),
      gamma=trial.suggest_categorical('gamma', [0.99, 0.995, 0.997, 0.999]),
      gae_lambda=trial.suggest_float('gae_lambda', 0.85, 0.98),
      clip_coef=trial.suggest_float('clip_coef', 0.08, 0.3),
      vf_coef=trial.suggest_float('vf_coef', 0.2, 1.0),
      update_epochs=trial.suggest_int('update_epochs', 1, 8, log=True),
      past_kl_coef=trial.suggest_float('past_kl_coef', 0.003, 1.0, log=True),
      uniform_kl_base_coef=trial.suggest_float('uniform_kl_base_coef', 0.005,
                                               0.5, log=True),
      uniform_kl_power=trial.suggest_float('uniform_kl_power', 0.0, 0.5))
  if fixed.get('FACTORED_ACTIONS') == '1':
    directions = int(fixed.get('DIRECTIONS', 8))
    params['direction_harmonics'] = trial.suggest_int(
        'direction_harmonics', 0, (directions - 1) // 2)
  return params


# Launcher variables of the searched settings (suggest) and of the
# fixed-opponent controls (trainer_environment); a study's --fixed settings
# may not set these.
SEARCHED_SETTINGS = ('LEARNING_RATE', 'GAMMA', 'GAE_LAMBDA', 'CLIP_COEF',
                     'VF_COEF', 'UPDATE_EPOCHS', 'PAST_KL_COEF',
                     'UNIFORM_KL_BASE_COEF', 'UNIFORM_KL_POWER',
                     'DIRECTION_HARMONICS')
CONTROL_SETTINGS = ('ENT_COEF', 'SEED', 'TOTAL_TIMESTEPS', 'ADR_PROBE_DEFENCE',
                    'BOT_CHECK_INTERVAL', 'EVALUATION_INTERVAL',
                    'EVALUATION_DIFFICULTIES', 'ANNEAL_LR')


def trainer_environment(study_dir, params, seed, steps,
                        evaluation_interval=EVALUATION_INTERVAL, fixed=None):
  """Translate sampled settings into the launcher's environment variables.

  Everything searched comes from `params`; the fixed-opponent controls are
  pinned here (bot held at 0.05, evaluation every `evaluation_interval`
  epochs); the study's `fixed` settings (strings, as the launcher reads
  them) come next; the rest are the launcher's defaults.  The run's
  checkpoints go under the study directory.
  """
  settings = dict(fixed or {})
  settings.update(
      LEARNING_RATE=params['learning_rate'], GAMMA=params['gamma'],
      GAE_LAMBDA=params['gae_lambda'], CLIP_COEF=params['clip_coef'],
      VF_COEF=params['vf_coef'], UPDATE_EPOCHS=params['update_epochs'],
      PAST_KL_COEF=params['past_kl_coef'],
      UNIFORM_KL_BASE_COEF=params['uniform_kl_base_coef'],
      UNIFORM_KL_POWER=params['uniform_kl_power'], ENT_COEF=0,
      SEED=seed, TOTAL_TIMESTEPS=steps, ADR_PROBE_DEFENCE='bot',
      BOT_CHECK_INTERVAL=0, EVALUATION_INTERVAL=evaluation_interval,
      EVALUATION_DIFFICULTIES=','.join(DIFFICULTIES), ANNEAL_LR=0)
  if 'direction_harmonics' in params:
    settings['DIRECTION_HARMONICS'] = params['direction_harmonics']
  environment = dict(os.environ, **{k: str(v) for k, v in settings.items()})
  environment.update(REPO=str(study_dir / 'repo'),
                     ENV_PREFIX=FOOTBALL_PYTHON_ENV,
                     EXPERIMENTS_DIR=str(study_dir / 'runs'),
                     WANDB_GROUP=study_dir.name)
  return settings, environment


def evaluation_score(metrics):
  """Goal rate against the bot, averaged over the test difficulties, from
  one `ADR {json}` line; None if the line has no bot evaluation."""
  if any(key not in metrics for key in SCORE_KEYS):
    return None
  difficulty = metrics.get('bot/difficulty')
  if difficulty is not None and abs(difficulty - BOT_DIFFICULTY) > 1e-9:
    raise RuntimeError('the bot moved to difficulty {}'.format(difficulty))
  return statistics.mean(metrics[key] for key in SCORE_KEYS)


def trial_value(scores, score_fraction=SCORE_FRACTION):
  """Mean score over the last `score_fraction` of the evaluations (at least
  SMOOTHING of them): where the curve has flattened."""
  window = max(SMOOTHING, int(round(len(scores) * score_fraction)))
  return statistics.mean(scores[-window:])


def run_trial(study_dir, steps, evaluations, trainer,
              evaluation_interval=EVALUATION_INTERVAL):
  """Ask for one trial, train it, report as it learns, tell the result.

  The trainer is started in its own process group so a pruned or cancelled
  trial can be stopped completely.  A trial that crashes, is cancelled or
  hits the time limit is told FAIL and writes its partial curve, so it never
  counts as a result.
  """
  study = load_study(study_dir, evaluations)
  fixed = study.user_attrs.get('fixed', {})
  trial = study.ask()
  params = suggest(trial, fixed)
  seed = SEED_BASE + trial.number
  settings, environment = trainer_environment(study_dir, params, seed, steps,
                                              evaluation_interval, fixed)
  environment['WANDB_TAG'] = 'trial-{}'.format(trial.number)
  print('OPTUNA_TRIAL ' + json.dumps(
      dict(number=trial.number, params=params, settings=settings)), flush=True)
  process = subprocess.Popen(
      ['bash', trainer], env=environment, stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)

  def stop_trainer():
    if process.poll() is None:
      os.killpg(process.pid, signal.SIGTERM)
      try:
        process.wait(timeout=60)
      except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()

  def on_signal(signum, _frame):
    raise KeyboardInterrupt('signal {}'.format(signum))

  signal.signal(signal.SIGTERM, on_signal)
  curve = []
  state = 'running'
  try:
    for line in process.stdout:
      sys.stdout.write(line)
      if not line.startswith('ADR {'):
        continue
      metrics = json.loads(line[len('ADR '):])
      score = evaluation_score(metrics)
      if score is None:
        continue
      curve.append(dict(
          epoch=metrics['epoch'], score=score,
          optimizer_steps=metrics.get('optimizer_steps'),
          **{key: metrics.get(key) for key in SCORE_KEYS},
          **{key: metrics.get(key) for key in metrics
             if key.startswith('vs_random/')}))
      scores = [point['score'] for point in curve]
      smoothed = statistics.mean(scores[-SMOOTHING:])
      step = len(curve) - 1
      trial.report(smoothed, step)
      print('OPTUNA_REPORT ' + json.dumps(dict(
          number=trial.number, step=step, epoch=metrics['epoch'],
          smoothed=smoothed, raw=score)), flush=True)
      if trial.should_prune():
        state = 'pruned'
        stop_trainer()
        break
    if state == 'running':
      if process.wait() != 0:
        raise RuntimeError('trainer exited with {}'.format(process.returncode))
      if len(curve) < SMOOTHING:
        raise RuntimeError('too few evaluations: {}'.format(len(curve)))
      state = 'complete'
  except BaseException as error:  # pylint: disable=broad-except
    state = 'fail'
    stop_trainer()
    print('OPTUNA_FAIL {!r}'.format(error), flush=True)
  scores = [point['score'] for point in curve]
  value = trial_value(scores) if state == 'complete' else None
  (study_dir / 'results').mkdir(exist_ok=True)
  (study_dir / 'results/{}.json'.format(trial.number)).write_text(json.dumps(
      dict(number=trial.number, state=state, value=value, seed=seed,
           params=params, settings=settings, curve=curve,
           slurm_job=os.environ.get('SLURM_JOB_ID'),
           slurm_account=os.environ.get('SLURM_JOB_ACCOUNT'),
           finished=time.strftime('%Y-%m-%dT%H:%M:%S')), indent=2) + '\n')
  if state == 'complete':
    study.tell(trial, value)
  elif state == 'pruned':
    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
  else:
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
    sys.exit(1)


def init(study_dir, fixed=None, baselines=None):
  """Create the shared study once, keep its `fixed` launcher settings
  (KEY: value, used by every trial) and queue `baselines` (parameter dicts;
  default: the launcher defaults, BASELINE) first."""
  fixed = {key: str(value) for key, value in (fixed or {}).items()}
  pinned = sorted(set(fixed) & set(SEARCHED_SETTINGS + CONTROL_SETTINGS))
  if pinned:
    raise ValueError('searched or fixed-opponent settings cannot be fixed: '
                     '{}'.format(', '.join(pinned)))
  study = optuna.create_study(
      study_name=STUDY_NAME, storage=storage(study_dir), direction='maximize')
  study.set_user_attr('fixed', fixed)
  for baseline in baselines or [BASELINE]:
    study.enqueue_trial(baseline)
  print('created study {} in {} (fixed: {})'.format(
      STUDY_NAME, study_dir, json.dumps(fixed)))


def summarize(study_dir):
  """Rank finished trials and estimate which settings matter.

  Parameter importances need several completed trials; with a noisy
  objective they are a hint, not a conclusion.
  """
  study = optuna.load_study(study_name=STUDY_NAME,
                            storage=storage(study_dir))
  trials = study.get_trials(deepcopy=False)
  counts = {}
  for trial in trials:
    counts[trial.state.name] = counts.get(trial.state.name, 0) + 1
  completed = sorted(
      (t for t in trials if t.state == optuna.trial.TrialState.COMPLETE),
      key=lambda t: t.value, reverse=True)
  importances = None
  if len(completed) >= 8:
    importances = optuna.importance.get_param_importances(study)
  report = dict(
      counts=counts,
      top=[dict(number=t.number, value=t.value, params=t.params)
           for t in completed[:10]],
      baseline=[dict(number=t.number, value=t.value, state=t.state.name)
                for t in trials if t.number == 0],
      importances=importances)
  (study_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
  print(json.dumps(report, indent=2))


def main():
  """Dispatch init / run / summarize for one study directory."""
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('action', choices=('init', 'run', 'summarize'))
  parser.add_argument('--study', type=Path, required=True)
  parser.add_argument('--steps', type=int, default=None,
                      help='agent steps per trial (run); size it from the '
                           'pilot so the score has started to flatten')
  parser.add_argument('--evaluations', type=int, default=None,
                      help='evaluations a full trial makes (run; sets the '
                           "pruner's warm-up); by default steps / 32384 "
                           'agent steps per epoch / --evaluation-interval')
  parser.add_argument('--evaluation-interval', type=int,
                      default=EVALUATION_INTERVAL,
                      help='epochs between evaluations (run)')
  parser.add_argument('--fixed', nargs='*', default=[], metavar='KEY=VALUE',
                      help='launcher settings every trial uses (init), e.g. '
                           'FACTORED_ACTIONS=1 DIRECTIONS=16')
  parser.add_argument('--baseline', type=Path, default=None,
                      help='JSON file with a list of parameter dicts to '
                           'queue first (init); default BASELINE')
  parser.add_argument('--trainer', default=None,
                      help='launcher script to run (run); default '
                           '<study>/repo/sbatch/train_selfplay.sbatch')
  args = parser.parse_args()
  study_dir = args.study.resolve()
  if args.action == 'init':
    fixed = dict(setting.split('=', 1) for setting in args.fixed)
    baselines = (json.loads(args.baseline.read_text())
                 if args.baseline else None)
    init(study_dir, fixed, baselines)
  elif args.action == 'run':
    if args.steps is None:
      parser.error('run needs --steps')
    # 46 matches x 22 agents x 32 steps per epoch at the launcher defaults.
    evaluations = args.evaluations or max(
        1, args.steps // (46 * 22 * 32 * args.evaluation_interval))
    trainer = args.trainer or str(study_dir /
                                  'repo/sbatch/train_selfplay.sbatch')
    run_trial(study_dir, args.steps, evaluations, trainer,
              args.evaluation_interval)
  else:
    summarize(study_dir)


if __name__ == '__main__':
  main()
