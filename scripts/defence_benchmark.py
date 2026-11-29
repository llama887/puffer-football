"""Defence benchmark: how well a policy defends against fixed attacks.

The attack benchmark (scripts/attack_vs_defence.py rows with a fixed
defence) scores only the attack.  This scores the other half: each
candidate checkpoint defends against the same fixed set of reference
attacks on the same scenes, so candidates from any run compare directly.

  rows       print sbatch/attack_vs_defence.sbatch rows, one per (candidate,
             reference attack, difficulty): "LABEL ATTACK DEFENCE SCENE".
             Labels are def__<candidate>__att__<reference>__d<difficulty>.
  aggregate  read the result JSONs those rows wrote and print, per
             candidate, the goals it conceded (lower is better) and how often
             it won the ball back, overall, per difficulty and on
             attack-first and defender-first races apart (the summary's
             race split), with each row's numbers; --output also writes it
             all as JSON.

Candidates and references are NAME=PATH pairs.  Keep the references the
same for every comparison: they define the benchmark.  Scenes are the
evaluation difficulties' (adr:difficulty:D) with the keeper free and no
keeper-in-race, exactly the attack benchmark's, and the sbatch's SEED (4242
by default) fixes them, so every candidate meets the same scenes.  A
candidate that is also a reference plays its own attack; leave it out of
comparisons or accept that.
"""

import argparse
import glob
import json
import math
import os
import sys

LABEL = 'def__{candidate}__att__{reference}__d{difficulty}'


def pairs(values):
  """NAME=PATH arguments as a list of (name, path); names must be unique
  and free of the label separator '__' and of whitespace."""
  out = []
  for value in values:
    name, sep, path = value.partition('=')
    if not sep or not name or not path:
      raise ValueError('expected NAME=PATH, got {!r}'.format(value))
    if '__' in name or any(c.isspace() for c in name + path):
      raise ValueError('names may not contain "__" or spaces: {!r}'.format(
          value))
    out.append((name, path))
  names = [name for name, _ in out]
  if len(set(names)) != len(names):
    raise ValueError('duplicate names in {}'.format(names))
  return out


def rows(candidates, references, difficulties):
  """sbatch rows: every candidate defending against every reference attack
  at every difficulty."""
  out = []
  for candidate, defence in candidates:
    for reference, attack in references:
      for difficulty in difficulties:
        label = LABEL.format(candidate=candidate, reference=reference,
                             difficulty=difficulty)
        out.append('{} {} {} adr:difficulty:{}'.format(label, attack, defence,
                                                       difficulty))
  return out


def parse_label(label):
  """(candidate, reference, difficulty) from a rows() label, else None."""
  parts = label.split('__')
  if (len(parts) != 5 or parts[0] != 'def' or parts[2] != 'att' or
      not parts[4].startswith('d')):
    return None
  return parts[1], parts[3], parts[4][1:]


def _mean(values):
  values = [v for v in values if v is not None and not math.isnan(v)]
  return sum(values) / len(values) if values else float('nan')


def _weighted(entries, key, weight='episodes'):
  """Episode-weighted mean of entries[key] (NaN where nothing counts)."""
  total = sum(e[weight] for e in entries if e[weight] and
              not math.isnan(e[key]))
  if not total:
    return float('nan')
  return sum(e[key] * e[weight] for e in entries
             if e[weight] and not math.isnan(e[key])) / total


def aggregate(results):
  """Per candidate from {label: attack_vs_defence summary}: conceded and
  regained (the mean over its rows, each row equally), per difficulty, and
  on attack-first / defender-first races (episode-weighted over its rows).
  Rows whose label is not a rows() label are ignored."""
  by_candidate = {}
  for label, summary in sorted(results.items()):
    parsed = parse_label(label)
    if parsed is None:
      continue
    candidate, reference, difficulty = parsed
    by_candidate.setdefault(candidate, []).append(
        (reference, difficulty, summary))
  report = {}
  for candidate, entries in sorted(by_candidate.items()):
    per_difficulty = {}
    for difficulty in sorted({d for _, d, _ in entries}, key=float):
      chosen = [s for _, d, s in entries if d == difficulty]
      per_difficulty[difficulty] = {
          'conceded': _mean([s['scored'] for s in chosen]),
          'regained': _mean([s['regained'] for s in chosen]),
          'rows': len(chosen)}
    split = {}
    for kind in ('attack_first', 'defender_first'):
      parts = [s['split'][kind] for _, _, s in entries
               if 'split' in s and kind in s['split']]
      split[kind] = {
          'episodes': sum(p['episodes'] for p in parts),
          'conceded': _weighted(parts, 'scored'),
          'regained': _weighted(parts, 'regained'),
          'first_owner_keeper': _weighted(parts, 'first_owner_keeper',
                                          'loose_episodes'),
          'first_owner_defender': _weighted(parts, 'first_owner_defender',
                                            'loose_episodes')}
    report[candidate] = {
        'conceded': _mean([s['scored'] for _, _, s in entries]),
        'regained': _mean([s['regained'] for _, _, s in entries]),
        'rows': len(entries),
        'episodes': sum(s['episodes'] for _, _, s in entries),
        'per_difficulty': per_difficulty,
        'split': split,
        'per_row': {'{}@d{}'.format(r, d): {'conceded': s['scored'],
                                            'regained': s['regained']}
                    for r, d, s in entries}}
  return report


def load_results(directory):
  """{label: summary} for every result JSON in `directory` (traces
  skipped)."""
  results = {}
  for path in sorted(glob.glob(os.path.join(directory, '*.json'))):
    if path.endswith('.trace.json'):
      continue
    with open(path) as f:
      results[os.path.splitext(os.path.basename(path))[0]] = (
          json.load(f)['summary'])
  return results


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  sub = parser.add_subparsers(dest='command', required=True)
  make = sub.add_parser('rows')
  make.add_argument('--candidate', action='append', required=True,
                    help='NAME=PATH of a checkpoint to judge as defence')
  make.add_argument('--reference', action='append', required=True,
                    help='NAME=PATH of a fixed reference attack')
  make.add_argument('--difficulties', nargs='+', default=['0.5', '1.0'])
  agg = sub.add_parser('aggregate')
  agg.add_argument('--results', required=True,
                   help='directory of the rows\' result JSONs')
  agg.add_argument('--output', default=None)
  args = parser.parse_args(argv)
  if args.command == 'rows':
    for line in rows(pairs(args.candidate), pairs(args.reference),
                     args.difficulties):
      print(line)
    return 0
  report = aggregate(load_results(args.results))
  print('{:24s} {:>5s} {:>9s} {:>9s}  {:>14s} {:>14s}  {}'.format(
      'candidate defence', 'rows', 'conceded', 'regained',
      'conc att-first', 'conc def-first', 'conceded per difficulty'))
  for candidate, entry in report.items():
    print('{:24s} {:5d} {:9.3f} {:9.3f}  {:14.3f} {:14.3f}  {}'.format(
        candidate, entry['rows'], entry['conceded'], entry['regained'],
        entry['split']['attack_first']['conceded'],
        entry['split']['defender_first']['conceded'],
        ' '.join('d{}:{:.3f}'.format(d, v['conceded'])
                 for d, v in entry['per_difficulty'].items())))
  if args.output:
    with open(args.output, 'w') as f:
      json.dump(report, f, indent=1, sort_keys=True)
  return 0


if __name__ == '__main__':
  sys.exit(main())
