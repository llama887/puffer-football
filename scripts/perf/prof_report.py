"""Flat and cumulative function times from a gperftools CPU profile.

pprof is not installed on the cluster; this reads the profile's own format
(64-bit words: header, then [count, depth, pcs...] records, then /proc maps)
and names addresses with nm.
"""

import bisect
import collections
import struct
import subprocess
import sys


def symbols(path):
  table = {}
  for flags in (['-C', '--defined-only'], ['-C', '-D', '--defined-only']):
    text = subprocess.run(['nm', *flags, path], capture_output=True,
                          text=True).stdout
    for line in text.splitlines():
      parts = line.split(' ', 2)
      if len(parts) == 3 and parts[1] in 'tTwWuiV':
        table.setdefault(int(parts[0], 16), parts[2].split('@@')[0])
  addresses = sorted(table)
  return addresses, [table[a] for a in addresses]


def main(path, top=60, focus=None):
  data = open(path, 'rb').read()
  words = struct.unpack('<{}Q'.format(len(data) // 8), data[:len(data) // 8 * 8])
  index = 2 + words[1]
  samples = []
  while True:
    count, depth = words[index], words[index + 1]
    pcs = words[index + 2:index + 2 + depth]
    index += 2 + depth
    if count == 0:
      break
    samples.append((count, pcs))
  maps = []
  for line in data[index * 8:].decode(errors='replace').splitlines():
    parts = line.split()
    if len(parts) >= 6 and 'x' in parts[1]:
      low, high = (int(x, 16) for x in parts[0].split('-'))
      maps.append((low, high, int(parts[2], 16), parts[5]))
  maps.sort()
  lows = [m[0] for m in maps]
  tables = {}

  def name(pc):
    i = bisect.bisect_right(lows, pc) - 1
    if i < 0 or pc >= maps[i][1]:
      return '?'
    low, _, offset, file = maps[i]
    if file not in tables:
      # File offset -> virtual address through the executable segment.
      delta = 0
      for line in subprocess.run(['readelf', '-lW', file], capture_output=True,
                                 text=True).stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == 'LOAD' and 'E' in ''.join(parts[6:-1]):
          delta = int(parts[2], 16) - int(parts[1], 16)
      tables[file] = (*symbols(file), delta)
    addresses, names, delta = tables[file]
    address = pc - low + offset + delta
    j = bisect.bisect_right(addresses, address) - 1
    label = names[j] if j >= 0 else '?'
    short = file.rsplit('/', 1)[-1]
    return label if 'gameplayfootball' in short else '{} [{}]'.format(
        label[:50], short[:24])

  cache = {}
  flat, cumulative = collections.Counter(), collections.Counter()
  callers = collections.Counter()
  total = 0
  for count, pcs in samples:
    names = []
    for depth, pc in enumerate(pcs):
      pc = pc if depth == 0 else pc - 1
      if pc not in cache:
        cache[pc] = name(pc)
      names.append(cache[pc])
    total += count
    flat[names[0]] += count
    for label in set(names):
      cumulative[label] += count
    if focus and focus in names[0]:
      callers[' <- '.join(n.split('(')[0][-60:] for n in names[1:5])] += count
  print('samples', total)
  print('--- self'); 
  for label, count in flat.most_common(top):
    print('{:6.2f}%  {}'.format(100 * count / total, label[:150]))
  print('--- cumulative')
  for label, count in cumulative.most_common(top + 25):
    print('{:6.2f}%  {}'.format(100 * count / total, label[:150]))
  for label, count in callers.most_common(25):
    print('{:6.2f}%  {}'.format(100 * count / total, label))


if __name__ == '__main__':
  main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60,
       sys.argv[3] if len(sys.argv) > 3 else None)
