"""Tests for scripts/defence_benchmark.py (no engine needed).

Run from the repo root: python -m scripts.defence_benchmark_test
"""

import json
import math
import os
import tempfile

try:
  from scripts import defence_benchmark
except ImportError:  # run from the scripts directory
  import defence_benchmark


def test_rows_cover_every_candidate_reference_and_difficulty():
  """One sbatch row per (candidate, reference, difficulty): the reference
  attacks, the candidate defends, on the evaluation scenes."""
  rows = defence_benchmark.rows(
      [('c1', '/a/c1.pt'), ('c2', '/a/c2.pt')],
      [('r1', '/b/r1.pt')], ['0.5', '1.0'])
  assert rows == [
      'def__c1__att__r1__d0.5 /b/r1.pt /a/c1.pt adr:difficulty:0.5',
      'def__c1__att__r1__d1.0 /b/r1.pt /a/c1.pt adr:difficulty:1.0',
      'def__c2__att__r1__d0.5 /b/r1.pt /a/c2.pt adr:difficulty:0.5',
      'def__c2__att__r1__d1.0 /b/r1.pt /a/c2.pt adr:difficulty:1.0']
  assert defence_benchmark.parse_label('def__c1__att__r1__d0.5') == (
      'c1', 'r1', '0.5')
  assert defence_benchmark.parse_label('A-w2ctrl-s0-kw0') is None
  for bad in (['nopath'], ['a__b=/x'], ['a=/x', 'a=/y'], ['a b=/x']):
    try:
      defence_benchmark.pairs(bad)
    except ValueError:
      continue
    raise AssertionError('accepted {}'.format(bad))


def _summary(scored, regained, first_split, other_split):
  return {'scored': scored, 'regained': regained, 'episodes': 10,
          'split': {'attack_first': first_split,
                    'defender_first': other_split}}


def _part(episodes, scored, regained=0.5, keeper=0.1, defender=0.2):
  return {'episodes': episodes, 'scored': scored, 'regained': regained,
          'loose_episodes': episodes, 'first_owner_keeper': keeper,
          'first_owner_defender': defender}


def test_aggregate_scores_each_candidate_over_its_rows():
  """Conceded and regained are row means; the race split is episode
  weighted; rows with other labels are ignored."""
  results = {
      'def__c1__att__r1__d0.5': _summary(0.2, 0.6, _part(6, 0.3),
                                         _part(4, 0.05)),
      'def__c1__att__r2__d0.5': _summary(0.4, 0.4, _part(2, 0.5),
                                         _part(8, 0.375)),
      'def__c1__att__r1__d1.0': _summary(0.1, 0.5, _part(5, 0.2),
                                         _part(5, 0.0)),
      'other-label': _summary(1.0, 0.0, _part(1, 1.0), _part(1, 1.0)),
  }
  report = defence_benchmark.aggregate(results)
  assert list(report) == ['c1']
  entry = report['c1']
  assert entry['rows'] == 3 and entry['episodes'] == 30
  assert abs(entry['conceded'] - 0.7 / 3) < 1e-9
  assert abs(entry['per_difficulty']['0.5']['conceded'] - 0.3) < 1e-9
  assert entry['per_difficulty']['1.0']['rows'] == 1
  first = entry['split']['attack_first']
  assert first['episodes'] == 13
  assert abs(first['conceded'] - (6 * 0.3 + 2 * 0.5 + 5 * 0.2) / 13) < 1e-9
  other = entry['split']['defender_first']
  assert abs(other['conceded'] - (4 * 0.05 + 8 * 0.375) / 17) < 1e-9


def test_aggregate_reads_result_files_and_skips_traces():
  with tempfile.TemporaryDirectory() as directory:
    summary = _summary(0.25, 0.5, _part(3, 0.25), _part(1, math.nan))
    for name in ('def__c__att__r__d0.5.json', 'x.trace.json'):
      with open(os.path.join(directory, name), 'w') as f:
        json.dump({'summary': summary, 'episodes': []}, f)
    loaded = defence_benchmark.load_results(directory)
    assert list(loaded) == ['def__c__att__r__d0.5']
    report = defence_benchmark.aggregate(loaded)
    assert report['c']['conceded'] == 0.25
    assert math.isnan(report['c']['split']['defender_first']['conceded'])


if __name__ == '__main__':
  for name, test in sorted(dict(globals()).items()):
    if name.startswith('test_'):
      test()
      print('ok', name)
