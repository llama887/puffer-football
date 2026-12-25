"""Bans comments: a rule belongs in a type, an assert, a test or a lint.

comments.py            fail on a comment or an essay in OWNED files, and on
                       more lines of them than the baseline has elsewhere
comments.py --list     print every banned comment
comments.py --lower    write the counts to the baseline (they may only fall)
"""

import io
import json
import pathlib
import re
import subprocess
import sys
import tokenize

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASELINE = pathlib.Path(__file__).with_name('comment_baseline.json')
C_LIKE = {'.cpp', '.hpp', '.cu', '.h', '.c'}
HASH = {'.sh', '.sbatch', '.cmake'}
LONGEST_DOCSTRING = 8
OWNED = (
    'gfootball/env/cpu_ppo', 'gfootball/env/entity_kernels',
    'gfootball/env/layer_kernels', 'gfootball/env/match_actors',
    'gfootball/env/match_workers', 'gfootball/env/ppo_kernels',
    'gfootball/env/recording_engine', 'gfootball/env/rollout_kernels',
    'scripts/checks/', 'scripts/perf/',
    'third_party/gfootball_engine/src/entity_')
ALLOWED = re.compile(
    r'^#!|^#SBATCH\b|^(#|//|/\*)\s*EXTERNAL\(https://\S+\):|'
    r'^(#|//|/\*)\s*(noqa|pylint|type|clang-format)\b')
LICENSE = re.compile(r'copyright|licensed under|public domain', re.I)
C_TOKEN = re.compile(
    r'R"(?P<tag>[^(\s]*)\((?:.|\n)*?\)(?P=tag)"|"(?:\\.|[^"\\\n])*"|'
    r"'(?:\\.|[^'\\\n])*'|(?P<comment>//(?:\\\n|[^\n])*|/\*(?:.|\n)*?\*/)")
HASH_COMMENT = re.compile(r'(?m)^[ \t]*(#[^\n]*)')


def spans(path, text):
  """(first character, end, comment) of every comment in `text`."""
  if path.suffix == '.py':
    starts = [0]
    for line in text.splitlines(keepends=True):
      starts.append(starts[-1] + len(line))
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
      if token.type == tokenize.COMMENT:
        start = starts[token.start[0] - 1] + token.start[1]
        yield start, start + len(token.string), token.string
  elif path.suffix in C_LIKE:
    for match in C_TOKEN.finditer(text):
      if match['comment']:
        yield match.start(), match.end(), match['comment']
  elif path.suffix in HASH or path.name == 'CMakeLists.txt':
    for match in HASH_COMMENT.finditer(text):
      yield match.start(1), match.end(1), match[1]


def banned(path, text):
  """(line, lines, comment) of every comment that has no business here."""
  found = [(text.count('\n', 0, start) + 1, comment)
           for start, _, comment in spans(path, text)]
  header = 0
  if any(LICENSE.search(comment) for line, comment in found if line < 40):
    for line, comment in found:
      if line > header + 2:
        break
      header = line + comment.count('\n')
  return [(line, comment.count('\n') + 1, comment) for line, comment in found
          if line > header and not ALLOWED.match(comment)]


def essays(path, text):
  """(line, lines, '') of every docstring too long to be a contract."""
  if path.suffix != '.py':
    return []
  import ast
  found = []
  for node in ast.walk(ast.parse(text)):
    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
      doc = ast.get_docstring(node, clean=False)
      if doc is not None and doc.count('\n') >= LONGEST_DOCSTRING:
        found.append((node.body[0].lineno, doc.count('\n') + 1, 'docstring'))
  return found


def tracked():
  names = subprocess.run(
      ['git', 'ls-files', '-co', '--exclude-standard'], cwd=ROOT, check=True,
      stdout=subprocess.PIPE, encoding='utf-8').stdout.splitlines()
  for name in sorted(set(names)):
    path = pathlib.PurePosixPath(name)
    if (path.suffix in C_LIKE | HASH | {'.py'} or
        path.name == 'CMakeLists.txt') and (ROOT / name).is_file():
      yield path


def main():
  counts, failures = {}, []
  baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
  for path in tracked():
    text = (ROOT / path).read_text(encoding='utf-8', errors='replace')
    found = banned(path, text)
    owned = str(path).startswith(OWNED)
    found += essays(path, text)
    if '--list' in sys.argv:
      for line, _, comment in found:
        print('{}:{}: {}'.format(path, line, comment))
    total = sum(lines for _, lines, _ in found)
    if owned:
      failures += ['{}:{}: {} here; encode the rule instead'.format(
          path, line, 'an essay' if comment == 'docstring' else 'a comment')
                   for line, _, comment in found]
    elif total:
      counts[str(path)] = total
      if total > baseline.get(str(path), 0) and '--lower' not in sys.argv:
        failures.append('{}: {} lines of comments, at most {} allowed'.format(
            path, total, baseline.get(str(path), 0)))
  if '--lower' in sys.argv:
    if baseline:
      counts = {name: min(count, baseline.get(name, 0))
                for name, count in counts.items() if baseline.get(name)}
    BASELINE.write_text(json.dumps(counts, indent=0, sort_keys=True) + '\n')
  if '--list' not in sys.argv:
    print('\n'.join(failures) or 'comments: ok')
    sys.exit(bool(failures))


if __name__ == '__main__':
  main()
