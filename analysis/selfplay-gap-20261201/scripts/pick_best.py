"""Pick each run's checkpoint by its in-training score against the easy bot
and write autopsy.sbatch configs for it.

The October-November rounds picked the checkpoint with the best vs_random
d0.5 and scored it against the fixed defender, which regains the ball in
about 5% of scenes; both reward an attack that only beats a passive
defence.  Here the pick is the saved checkpoint nearest the peak of the
10-evaluation rolling mean of (vs_bot d0.25 + vs_bot d0.5) / 2, and the
scoring is autopsy.py against the bot, against itself (where fouls show)
and in full matches.

  pick_best.py ARM=LOG [ARM=LOG ...] > configs.txt

LOG is a training log (sbatch/logs/*.out); its run directory and seed index
are read from it, and labels are ARM_s<task>_{best,final}_<test>.
"""

import glob
import json
import os
import re
import sys

import numpy as np

TESTS = [
    ('bot_start', '--defence bot:0.05 --scene adr:start --episodes 240'),
    ('bot_d50', '--defence bot:0.05 --scene adr:difficulty:0.5 --episodes 240'),
    ('self_start', '--defence self --scene adr:start --episodes 240'),
    ('self_d50', '--defence self --scene adr:difficulty:0.5 --episodes 240'),
    ('match_self', '--defence self --scene match:3000 --episodes 30'),
    ('match_bot', '--defence bot:0.05 --scene match:3000 --episodes 30'),
]
WINDOW = 10


def evaluations(log):
  rows = []
  for line in open(log, errors='replace'):
    if line.startswith('ADR {') and 'vs_bot/difficulty_0.5' in line:
      r = json.loads(line[4:].replace('NaN', 'null'))
      a = r.get('vs_bot/difficulty_0.25/success_rate')
      b = r.get('vs_bot/difficulty_0.5/success_rate')
      if a is not None and b is not None:
        rows.append((r['epoch'], (a + b) / 2))
  return np.array(rows, float)


def main():
  for spec in sys.argv[1:]:
    arm, log = spec.split('=', 1)
    run = re.search(r'football-selfplay-\d+(-\d+)?', open(log).read()).group(0)
    task = run.rsplit('-', 1)[1] if run.count('-') == 3 else '0'
    root = os.path.join('/scratch/wz2445/experiments', run)
    checkpoints = sorted(glob.glob(os.path.join(root, 'checkpoints', '*',
                                                'model_*.pt')))
    if not checkpoints:
      print('# no checkpoints for', log, file=sys.stderr)
      continue
    epochs = np.array([int(re.search(r'model_(\d+)', c).group(1))
                       for c in checkpoints])
    ev = evaluations(log)
    rolling = np.convolve(ev[:, 1], np.ones(WINDOW) / WINDOW, mode='valid')
    peak = int(np.argmax(rolling))
    peak_epoch = ev[peak + WINDOW // 2, 0]
    best = checkpoints[int(np.argmin(np.abs(epochs - peak_epoch)))]
    final = checkpoints[int(np.argmax(epochs))]
    print('# %s seed %s: vs_bot rolling peak %.3f at epoch %d -> %s; final %s'
          % (arm, task, rolling[peak], peak_epoch, os.path.basename(best),
             os.path.basename(final)))
    for which, path in (('best', best), ('final', final)):
      for name, args in TESTS:
        print('%s_s%s_%s_%s | --checkpoint %s %s' % (arm, task, which, name,
                                                     path, args))


if __name__ == '__main__':
  main()
