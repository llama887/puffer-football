"""Why do the ADR ranges stop growing?  Per run: how far each setting got,
where its edge tallies sit against the 0.2/0.4 thresholds, and how the
probe success relates to the run's overall success."""
import glob
import json
import statistics as st
import sys

X = '/scratch/fyy2003/experiments'
RUNS = {'touch': ('football-touch-reward-20261101', [21624711, 21624712, 21624713]),
        'trial17': ('football-kl-trial17-20261021', [20535243, 20535244, 20535245])}
LIMITS = {'ball_distance': (0.05, 1.0, 0.10, 0.10),
          'ball_lateral': (-0.36, 0.36, -0.08, 0.08),
          'blockers': (0.0, 5.0, 1.0, 1.0),
          'fetch_distance': (0.03, 0.9, 0.03, 0.03),
          'defender_head_start': (-0.5, 0.5, 0.05, 0.05),
          'attackers_ahead': (0.0, 3.0, 0.0, 0.0),
          'formation': (0.0, 1.0, 0.0, 0.0),
          'held_share': (0.0, 1.0, 0.0, 0.0)}


def rows(experiment, job):
  path = glob.glob('{}/{}/repo/sbatch/logs/*{}*.out'.format(X, experiment, job))[0]
  return [json.loads(line[4:]) for line in open(path, errors='replace')
          if line.startswith('ADR {')]


def coverage(row, name):
  """Share of the room between the start range and the limits that the
  range covers (each side separately, averaged over the sides that have
  room)."""
  low_limit, high_limit, start_low, start_high = LIMITS[name]
  low, high = row['adr/%s/low' % name], row['adr/%s/high' % name]
  shares = []
  if start_low > low_limit:
    shares.append((start_low - low) / (start_low - low_limit))
  if high_limit > start_high:
    shares.append((high - start_high) / (high_limit - start_high))
  return st.mean(shares)


for label, (experiment, jobs) in RUNS.items():
  print('=' * 20, label)
  runs = [rows(experiment, job) for job in jobs]
  for name in LIMITS:
    finals = [coverage(run[-1], name) for run in runs]
    late = [st.mean(coverage(r, name) for r in run if r['epoch'] >= 115000)
            for run in runs]
    print('%-20s coverage last quarter %s' % (
        name, ' '.join('%.2f' % x for x in late)))
  if label != 'touch':
    continue
  # Edge tallies (logged since the relative-rule commit): where do they sit?
  print('-- edge tally success, last half of training, all seeds pooled')
  print('%-20s %-5s %6s %6s %6s %6s %6s' % (
      'setting', 'edge', 'n', 'mean', '<=0.2', 'mid', '>=0.4'))
  for name in LIMITS:
    for edge in ('low', 'high'):
      values = []
      for run in runs:
        previous = None
        for r in run:
          if r['epoch'] < 77000:
            continue
          rate = r.get('adr/%s/%s_rate' % (name, edge))
          if rate is None or rate != rate:
            continue
          if rate != previous:  # a new tally since the last line
            values.append(rate)
          previous = rate
      if not values:
        continue
      low = sum(v <= 0.2 for v in values) / len(values)
      high = sum(v >= 0.4 for v in values) / len(values)
      print('%-20s %-5s %6d %6.2f %6.2f %6.2f %6.2f' % (
          name, edge, len(values), st.mean(values), low, 1 - low - high, high))
  # Overall success: the evaluation against the bot at test difficulties.
  for run, job in zip(runs, jobs):
    late = [r for r in run if r['epoch'] >= 115000]
    print('job', job, 'bot difficulty', late[-1].get('bot/difficulty'),
          'entropy %.2f' % st.mean(r['adr/entropy'] for r in late))
