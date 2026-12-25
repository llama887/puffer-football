"""Keeps what is known to be slow out of the code that runs all the time.

The functions are named here, and must exist: whoever renames or splits one
moves its entry along.
"""

import ast
import pathlib
import re
import sys

import comments

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENGINE = 'third_party/gfootball_engine/src/'
PITCH = ENGINE + 'onthepitch/'
TRAINER = 'gfootball/examples/train_puffer.py'

GPU_QUEUE = {
    TRAINER: (
        'BlockUpdate.launch', 'BlockUpdate._capture', 'BlockUpdate._run',
        'BlockUpdate.scores', 'BlockUpdate.follow', 'PpoUpdate._begin',
        'PpoUpdate._fused_steps', 'ActorCollector.publish_weights',
        'ActorCollector._upload', 'ActorCollector.claim_slots',
        'ActorCollector.starting_memory', 'FootballPuffeRL._launch',
        'FootballPuffeRL._diagnose', 'FootballPuffeRL._diagnose_blocks'),
    'gfootball/env/ppo_kernels.py': (
        'PpoGradients.__call__', 'PpoGradients.forward',
        'PpoGradients._forward', 'PpoGradients._idle_last',
        'PpoGradients._gradients'),
    'gfootball/env/rollout_kernels.py': ('BlockReader.__call__',),
    'gfootball/env/entity_kernels.py': (
        '_Kernels.launch', '_Kernels.launch_branch', '_Kernels.add_up',
        '_Pass.forward', '_Pass.backward', 'Run.forward', 'Run.backward')}
WAITS_FOR_THE_GPU = {
    'item', 'cpu', 'tolist', 'numpy', 'nonzero', 'argwhere', 'unique',
    'masked_select', 'synchronize', 'equal'}
REDUCTIONS = {'any', 'all', 'sum', 'max', 'min', 'mean', 'norm'}

MATCH_STEP = {
    'gfootball/env/match_actors.py': (
        '_Actor.run', '_Actor._serve', '_Actor._act', '_Actor._forget_step',
        '_Actor._record', '_Actor._finish_segment', '_Actor._start_segment',
        '_Actor._take_weights')}
SLOW_IN_A_MATCH = {
    'sleep', 'recv', 'send', 'print', 'zeros', 'empty', 'array', 'copy',
    'concatenate', 'stack', 'tolist', 'deepcopy'}

NATIVE = {
    ENGINE + 'entity_policy.cpp': (
        'Multiply', 'Columns', 'Normalize', 'Shares', 'Attend', 'Forward',
        'Pool', 'EncodeBatch', 'Encode', 'Remember', 'Choose'),
    ENGINE + 'entity_trainer.cpp': (
        'Encode', 'Return', 'Recur', 'GoForward', 'GoBack', 'Score', 'Lose',
        'RowNorm', 'Settle', 'Meet', 'Next', 'Take', 'Work'),
    ENGINE + 'entity_rows.cpp': ('WriteSide', 'Write'),
    PITCH + 'player/player.cpp': (
        'Obvious', 'Estimate', 'Query', 'Search', 'SearchTogether'),
    PITCH + 'player/humanoid/humanoidbase.cpp': (
        'CalculatePhysicsVector', 'SetMovementSimilarityPredicate'),
    PITCH + 'player/humanoid/animcollection.cpp': (
        'GetKind', 'SelectByKind'),
    PITCH + 'ball.cpp': ('Step', 'ExtendPredictions', 'CalculatePrediction')}
SLOW_NATIVE = re.compile(
    r'\bnew\b|\b(?:m|re|c)alloc\s*\(|\b[Rr]esize\s*\(|'
    r'std::(?:vector|string|map|set|list|function|to_string|ostringstream)\b'
    r'(?!(?:<[^;(){}]*>)?\s*&)|'
    r'\bato[fi]\s*\(|\bGetVariable\s*\(|\bdynamic_cast\b|\bprintf\s*\(')
ARC_TANGENT = re.compile(r'\batan2?f?\s*\(')


def functions(tree):
  for node in tree.body:
    if isinstance(node, ast.FunctionDef):
      yield node.name, node
    elif isinstance(node, ast.ClassDef):
      for inner in node.body:
        if isinstance(inner, ast.FunctionDef):
          yield node.name + '.' + inner.name, inner


def called(call):
  return (call.func.attr if isinstance(call.func, ast.Attribute) else
          getattr(call.func, 'id', ''))


def calls(node):
  return (inner for inner in ast.walk(node) if isinstance(inner, ast.Call))


def waits_for_the_gpu(call):
  name = called(call)
  if name in WAITS_FOR_THE_GPU:
    return name + '() waits for the GPU'
  if name == 'to' and any(isinstance(value, ast.Constant) and
                          value.value == 'cpu' for value in call.args):
    if not any(word.arg == 'non_blocking' for word in call.keywords):
      return "to('cpu') waits for the GPU without non_blocking"
  if name in ('bool', 'int', 'float') and any(
      isinstance(value, ast.Call) and called(value) in REDUCTIONS
      for value in call.args):
    return name + '() of a tensor waits for the GPU'
  return None


def slows_a_match(call):
  name = called(call)
  return name + '() in every step' if name in SLOW_IN_A_MATCH else None


def check_python(sources, table, rule):
  for path, names in table.items():
    found = dict(functions(ast.parse(sources(path))))
    for name in names:
      if name not in found:
        yield '{}: {} is gone; move its entry'.format(path, name)
        continue
      for call in calls(found[name]):
        slow = rule(call)
        if slow:
          yield '{}:{}: {}: {}'.format(path, call.lineno, name, slow)


def check_structure(sources):
  path = 'gfootball/env/match_actors.py'
  tree = ast.parse(sources(path))
  for node in tree.body:
    if (isinstance(node, (ast.Import, ast.ImportFrom)) and
        'torch' in ast.unparse(node)):
      yield '{}:{}: every match would load PyTorch'.format(path, node.lineno)
  for name, node in functions(tree):
    if name.startswith('_Actor.') and name != '_Actor._sleep':
      for call in calls(node):
        if called(call) == 'acquire':
          yield '{}:{}: a match may only wait in _sleep'.format(
              path, call.lineno)
  for path in (TRAINER, 'gfootball/env/ppo_kernels.py',
               'gfootball/env/entity_kernels.py',
               'gfootball/env/rollout_kernels.py', 'scripts/perf/bench_gpu.py'):
    for call in calls(ast.parse(sources(path))):
      if ast.unparse(call.func) == 'torch.cuda.graph' and not any(
          word.arg == 'capture_error_mode' and
          ast.unparse(word.value) == "'thread_local'"
          for word in call.keywords):
        yield ("{}:{}: other threads launch kernels meanwhile; "
               "capture_error_mode='thread_local'").format(path, call.lineno)


def code_only(path, text):
  parts, last = [], 0
  for start, end, comment in comments.spans(pathlib.PurePosixPath(path), text):
    parts += [text[last:start], re.sub(r'[^\n]', ' ', comment)]
    last = end
  text = ''.join(parts) + text[last:]
  return re.sub(r'"(?:\\.|[^"\\\n])*"',
                lambda match: '"' + ' ' * (len(match[0]) - 2) + '"', text)


def closing(code, end, pair):
  depth = 1
  while depth and end < len(code):
    depth += (code[end] == pair[0]) - (code[end] == pair[1])
    end += 1
  return end


def bodies(code, name):
  for match in re.finditer(r'(?<![\w.>])' + name + r'\s*\(', code):
    opening = re.compile(r'[^;{}()]*\{').match(
        code, closing(code, match.end(), '()'))
    if opening:
      yield match.start(), closing(code, opening.end(), '{}')


def check_native(sources, names):
  for path, wanted in NATIVE.items():
    code = code_only(path, sources(path))
    for name in wanted:
      found = list(bodies(code, name))
      if not found:
        yield '{}: {} is gone; move its entry'.format(path, name)
      for start, end in found:
        for slow in SLOW_NATIVE.finditer(code, start, end):
          yield '{}:{}: {}: {} in a hot function'.format(
              path, code.count('\n', 0, slow.start()) + 1, name,
              slow[0].strip('( '))
  for path in names:
    if path.startswith((PITCH, ENGINE + 'base/math/')):
      code = code_only(path, sources(path))
      for slow in ARC_TANGENT.finditer(code):
        yield '{}:{}: use ArcTangent, the library takes ten times as long'.format(
            path, code.count('\n', 0, slow.start()) + 1)


def check(sources, names):
  yield from check_python(sources, GPU_QUEUE, waits_for_the_gpu)
  yield from check_python(sources, MATCH_STEP, slows_a_match)
  yield from check_structure(sources)
  yield from check_native(sources, names)


def read(path):
  return (ROOT / path).read_text(encoding='utf-8', errors='replace')


VIOLATIONS = (
    (TRAINER, "    ppo.totals.zero_()\n", "    ppo.totals.zero_().tolist()\n"),
    (TRAINER, "    update.diagnostics = function()\n    self._stream",
     "    update.diagnostics = function().to('cpu')\n    self._stream"),
    (TRAINER, "capture_error_mode='thread_local'",
     "capture_error_mode='global'"),
    (TRAINER, "  def scores(self, index):", "  def scored(self, index):"),
    ('gfootball/env/match_actors.py', "import numpy as np\n",
     "import numpy as np\nimport torch\n"),
    ('gfootball/env/match_actors.py',
     "    block, step = self.blocks[self.block], self.step\n",
     "    block, step = self.blocks[self.block], self.step\n"
     "    self.actions = self.actions.copy()\n"),
    ('gfootball/env/match_actors.py', "    if infos:\n      self.pipe",
     "    self.wake.acquire()\n    if infos:\n      self.pipe"),
    (ENGINE + 'entity_policy.cpp', "    alignas(64) float share[kMaxChoices];",
     "    std::vector<float> share(kMaxChoices);"),
    (ENGINE + 'base/math/vector3.hpp', "ArcTangent(coords[1], coords[0])",
     "std::atan2(coords[1], coords[0])"),
    (PITCH + 'player/player.cpp', "  bool Estimate(", "  bool Guess("))


def self_test(names):
  for path, good, bad in VIOLATIONS:
    assert good in read(path), (path, good)
    changed = lambda name: (
        read(name).replace(good, bad) if name == path else read(name))
    if not list(check(changed, names)):
      yield '{}: nothing noticed {!r}'.format(path, bad.strip())


def main():
  names = [str(path) for path in comments.tracked()]
  failures = list(check(read, names)) or list(self_test(names))
  print('\n'.join(failures) or
        'hot paths: ok, and {} violations noticed'.format(len(VIOLATIONS)))
  sys.exit(bool(failures))


if __name__ == '__main__':
  main()
