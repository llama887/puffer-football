"""ADR entropy over the eight scene settings only, last quarter of training,
recomputed from the logged ranges, for every run compared so far."""
import glob
import json
import math
import statistics as st

X = '/scratch/fyy2003/experiments'
NAMES = ['ball_distance', 'ball_lateral', 'blockers', 'fetch_distance',
         'defender_head_start', 'attackers_ahead', 'formation', 'held_share']
FLOOR = 1e-3
RUNS = [
    ('Trial 17 (absolute)', 'football-kl-trial17-20261021',
     [20535243, 20535244, 20535245]),
    ('Previous-tally, fixed bot', 'football-adr-relative-nopatience-20261028',
     [21215940, 21215941]),
    ('Previous-tally, pool', 'football-adr-opponent-pool-20261028',
     [21217070, 21217071, 21217072]),
    ('Fixed reference, fixed bot', 'football-adr-fixedref-bot-20261028',
     [21312134, 21312136, 21312137]),
    ('Fixed reference, pool', 'football-adr-fixedref-pool-20261028',
     [21312334, 21312335, 21312336]),
    ('Touch reward (absolute)', 'football-touch-reward-20261101',
     [21624711, 21624712, 21624713]),
]
for label, experiment, jobs in RUNS:
  logged, eight = [], []
  for job in jobs:
    path = glob.glob('{}/{}/repo/sbatch/logs/*{}*.out'.format(
        X, experiment, job))[0]
    rows = [json.loads(l[4:]) for l in open(path, errors='replace')
            if l.startswith('ADR {')]
    rows = [r for r in rows if 115000 <= r['epoch'] <= 153500]
    logged.append(st.mean(r['adr/entropy'] for r in rows))
    eight.append(st.mean(st.mean(
        math.log(max(r['adr/%s/high' % n] - r['adr/%s/low' % n], FLOOR))
        for n in NAMES) for r in rows))
  print('%-28s logged %6.2f   eight settings %6.2f  [%s]' % (
      label, st.mean(logged), st.mean(eight),
      ' / '.join('%.2f' % x for x in eight)))
