"""Model-checks what processes and threads share without locks.

Every model must hold, and must stop holding for every broken variant of it.
Sizes come from match_actors.py, so a change there is checked here.
"""

import ast
import concurrent.futures
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TLC = ('https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/'
       'tla2tools.jar')
TLC_SHA256 = '936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88'
CACHE = pathlib.Path(os.environ.get('TLA_CACHE',
                                    pathlib.Path.home() / '.cache/pf-tla'))


def constant(path, name):
  for node in ast.parse((ROOT / path).read_text()).body:
    if (isinstance(node, ast.Assign) and
        getattr(node.targets[0], 'id', None) == name):
      return ast.literal_eval(node.value)
  raise LookupError('{} is not in {}'.format(name, path))


ACTORS = 'gfootball/env/match_actors.py'
SLOTS = constant(ACTORS, '_WEIGHT_SLOTS')
WEIGHTS = dict(Matches='{1, 2}', WeightSlots=SLOTS, RetryAt=SLOTS - 1,
               Versions=3 * SLOTS)
GPU = dict(Matches='{1, 2}', Horizon=2, Epochs=3, SlotsPerMatch=2,
           BlocksPerMatch=constant(ACTORS, '_BLOCKS_PER_MATCH'), Gpu='TRUE',
           LatestTurn=1, Break='"none"')
CPU = dict(GPU, Gpu='FALSE')
LATE = dict(LatestTurn=2, SlotsPerMatch=3)
SEGMENTS = ('EveryBlockHasOneOwner', 'EverySlotHasOneOwner',
            'NothingReadIsOverwritten',
            'EpochIsOneSegmentOfEveryMatch', 'DataIsAsOldAsTheTurnSays',
            'OneUpdateAtATime')
TORN = ('NoActionFromTornWeights',)
MEETING = dict(Threads='{1, 2, 3}', Rounds=2, Jobs=2, Break='"none"')
MEETINGS = ('EveryJobIsDoneOnce', 'NobodyIsAheadOfTheTeam')
SCHEDULE = dict(Threads='{1, 2, 3}', Segments=3, GroupSize=2, Break='"none"')
SCHEDULES = ('NothingRunsBeforeWhatItNeeds', 'NothingRunsTwice',
             'TheTeamLeavesNothingUndone')
OPTIONS = dict(Weights='CHECK_DEADLOCK FALSE', Segments='VIEW UpToNumbering')


def broken(how, base=GPU, **changes):
  return dict(base, Break='"{}"'.format(how), **changes)


RUNS = [
    ('Weights', 'holds', WEIGHTS, TORN, None),
    ('Weights', 'retry one version later', dict(WEIGHTS, RetryAt=SLOTS), TORN,
     TORN[0]),
    ('Weights', 'one slot fewer', dict(WEIGHTS, WeightSlots=SLOTS - 1), TORN,
     TORN[0]),
    ('Segments', 'GPU', GPU, SEGMENTS, None),
    ('Segments', 'CPU', CPU, SEGMENTS, None),
    ('Segments', 'a lag of 1', dict(GPU, **LATE), SEGMENTS[:-1],
     'EpochIsOneSegmentOfEveryMatch'),
    ('Segments', 'blocks released before they are copied',
     broken('release_early'), SEGMENTS, 'EveryBlockHasOneOwner'),
    ('Segments', 'an update does not wait for uploads', broken('read_early'),
     SEGMENTS, 'NothingReadIsOverwritten'),
    ('Segments', 'matches do not wait for their turn', broken('no_turns'),
     SEGMENTS, 'EpochIsOneSegmentOfEveryMatch'),
    ('Segments', 'matches start before a limit is set', broken('open_start'),
     SEGMENTS, 'EpochIsOneSegmentOfEveryMatch'),
    ('Segments', 'the log reads blocks after the update is done',
     broken('log_after_done'), SEGMENTS, 'NothingReadIsOverwritten'),
    ('Segments', 'nobody wakes the matches', broken('no_wake'), SEGMENTS,
     'Deadlock'),
    ('Meeting', 'holds', MEETING, MEETINGS, None),
    ('Meeting', 'the count is cleared after the bell',
     broken('reset_late', MEETING), MEETINGS, 'EveryJobIsDoneOnce'),
    ('Meeting', 'the bell is heard after arriving',
     broken('heard_late', MEETING), MEETINGS, 'Deadlock'),
    ('Meeting', 'sleepers are counted before the bell rings',
     broken('look_first', MEETING), MEETINGS, 'Deadlock'),
    ('Meeting', 'going to sleep does not look at the bell',
     broken('sleep_blindly', MEETING), MEETINGS, 'Deadlock'),
    ('Schedule', 'holds', SCHEDULE, SCHEDULES, None),
    ('Schedule', 'the bell is heard after looking for work',
     broken('heard_late', SCHEDULE), SCHEDULES, 'Deadlock'),
    ('Schedule', 'the bell rings before there is work',
     broken('ring_early', SCHEDULE), SCHEDULES, 'Deadlock'),
    ('Schedule', 'the end is not announced', broken('quiet_recur', SCHEDULE),
     SCHEDULES, 'Deadlock'),
]


def tlc():
  jar = CACHE / 'tla2tools.jar'
  if not jar.exists():
    CACHE.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(TLC, jar)
  if hashlib.sha256(jar.read_bytes()).hexdigest() != TLC_SHA256:
    raise RuntimeError('{} is not the pinned model checker'.format(jar))
  bundled = CACHE / 'jre/bin/java'
  java = str(bundled) if bundled.exists() else shutil.which('java')
  if not java:
    raise RuntimeError('the model checker needs Java 11 or newer')
  return [java, '-XX:+UseSerialGC', '-Xmx1g', '-cp', str(jar)]


def check(command, run):
  model, title, constants, invariants, expected = run
  with tempfile.TemporaryDirectory() as directory:
    shutil.copy(HERE / (model + '.tla'), directory)
    config = ['SPECIFICATION Spec', 'CONSTANTS']
    config += ['  {} = {}'.format(*item) for item in constants.items()]
    config += ['INVARIANT ' + name for name in invariants]
    config.append(OPTIONS.get(model, ''))
    pathlib.Path(directory, model + '.cfg').write_text('\n'.join(config))
    output = subprocess.run(
        command + ['-Djava.io.tmpdir=' + directory, 'tlc2.TLC', '-workers', '1', '-config', model + '.cfg', model],
        cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding='utf-8').stdout
  violated = re.search(r'Invariant (\w+) is violated', output)
  found = (violated[1] if violated else
           'Deadlock' if 'Deadlock reached' in output else
           None if 'No error has been found' in output else 'Error')
  states = re.search(r'(\d+) distinct states found, 0 states left', output)
  ok = found == expected
  print('{} {}: {}: {}{}'.format(
      'ok  ' if ok else 'FAIL', model, title,
      'holds' if found is None else found + ' broken',
      ' in {} states'.format(states[1]) if states and not found else ''),
        flush=True)
  if not ok:
    steps = re.findall(r'^State \d+: <(\w+)', output, re.M)
    print(' -> '.join(steps) or output[-3000:])
  return ok


def main():
  command = tlc()
  chosen = [run for run in RUNS
            if not sys.argv[1:] or sys.argv[1] in ' '.join(run[:2])]
  with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
    results = list(pool.map(lambda run: check(command, run), chosen))
  sys.exit(not all(results))


if __name__ == '__main__':
  main()
