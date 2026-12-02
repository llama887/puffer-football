"""Table of autopsy.py results named ARM_s<seed>_<which>_<test> (pick_best.py),
averaged over seeds, per seed values in brackets.

  summarize.py DIR [ARM ...]
"""

import collections
import glob
import json
import os
import re
import sys

import numpy as np

# test -> [(column, function of the summary)]
COLUMNS = {
    'bot_start': [('goal', lambda s: s['outcomes'].get('goal', 0))],
    'bot_d50': [('goal', lambda s: s['outcomes'].get('goal', 0))],
    'self_start': [('goal', lambda s: s['outcomes'].get('goal', 0)),
                   ('pen', lambda s: s['outcomes'].get('penalty', 0))],
    'self_d50': [('goal', lambda s: s['outcomes'].get('goal', 0)),
                 ('pen+fk', lambda s: s['outcomes'].get('penalty', 0) +
                  s['outcomes'].get('free_kick', 0))],
    'match_self': [('goals', lambda s: s['goals_for'] + s['goals_against']),
                   ('dead', lambda s: s['dead']),
                   ('setp', lambda s: 1 - s['mode_share'].get('normal', 0))],
    'match_bot': [('gd', lambda s: s['goals_for'] - s['goals_against']),
                  ('dead', lambda s: s['dead'])],
}


def main():
  folder, arms = sys.argv[1], set(sys.argv[2:])
  table = collections.defaultdict(lambda: collections.defaultdict(dict))
  for path in glob.glob(os.path.join(folder, '*.json')):
    m = re.match(r'(.+)_s(\d+)_(best|final)_(\w+?)\.json$',
                 os.path.basename(path))
    if not m or m.group(4) not in COLUMNS:
      continue
    arm, seed, which, test = m.groups()
    if arms and arm not in arms:
      continue
    table[(arm, which)][test][int(seed)] = json.load(open(path))['summary']
  header = ['arm', 'pick'] + ['%s:%s' % (t, c) for t, cols in COLUMNS.items()
                              for c, _ in cols]
  print(' | '.join(header))
  for (arm, which), tests in sorted(table.items()):
    cells = [arm, which]
    for test, cols in COLUMNS.items():
      runs = tests.get(test, {})
      for _, f in cols:
        if not runs:
          cells.append('-')
          continue
        values = [f(runs[s]) for s in sorted(runs)]
        cells.append('%.2f (%s)' % (np.mean(values),
                                    '/'.join('%.2f' % v for v in values)))
    print(' | '.join(cells))


if __name__ == '__main__':
  main()
