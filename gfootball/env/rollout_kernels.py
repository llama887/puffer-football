"""An epoch of segments out of the matches' blocks, prepared for PPO on the GPU.

`BlockReader` does what the trainer otherwise does operator by operator
between two updates (copying the segments into the rollout buffers,
generalized advantage estimation, finding the steps the learner played, the
observation statistics) in three kernels, so that all of it fits in the CUDA
graph of the update.  Observations are not copied: they are most of a block,
and the encoder finds them by `origins`.
"""

import math
import os
import threading

import numpy as np
import torch

_KERNELS = ('observe', 'update_normalizer', 'take_rows')
_ACTION_TYPES = {torch.int64: 'long long', torch.int32: 'int'}
_ROWS_PER_BLOCK = 4


class BlockReader:
  """Reads the segments of `count` blocks (match_actors.block_fields).

  A call fills the rollout's buffers (all but the observations), the memory
  the segments start from, and `epoch`: values, advantages, returns, weight (1
  for steps the learner played), starts (steps whose memory starts from zero)
  and origins (where each segment's observations begin in `blocks`).  It
  updates `normalizer` with the played observations and returns their number.
  """

  _compiled = {}
  _lock = threading.Lock()

  def __init__(self, fields, count, rollout, memory, normalizer, gamma,
               gae_lambda):
    shapes = dict(fields)
    agents, horizon, features = shapes['observations']
    self.rollout, self.memory, self.normalizer = rollout, memory, normalizer
    self.rows = rows = count * agents
    device = rollout.values.device
    self.epoch = _Epoch(rollout.values, rows, horizon)
    self._parts = -(-rows // _ROWS_PER_BLOCK)
    self._sums = torch.zeros((self._parts, 2, features), device=device)
    self._counts = torch.zeros(self._parts, dtype=torch.int32, device=device)
    self._played = torch.zeros(1, device=device)
    # The kernels rely on these.
    assert rollout.values.shape == (rows, horizon)
    assert all(value.dtype == torch.float32 for value in (
        rollout.values, rollout.logprobs, rollout.rewards, rollout.terminals,
        rollout.acting_log_probabilities, *memory, normalizer.mean,
        normalizer.var, normalizer.count))
    defines = {
        'AGENTS': agents, 'HORIZON': horizon, 'FEATURES': features,
        'ROWS': rows, 'ROWS_PER_BLOCK': _ROWS_PER_BLOCK,
        'CHOICES': shapes['log_probabilities'][-1],
        'UNITS': shapes['start_h'][-1],
        'ACTION': _ACTION_TYPES[rollout.actions.dtype],
        'GAMMA': '({!r}f)'.format(float(gamma)),
        'GAE_LAMBDA': '({!r}f)'.format(float(gae_lambda))}
    start = 0
    for name, shape in fields:
      defines['AT_' + name.upper()] = start
      start += int(np.prod(shape))
    defines['BLOCK'] = '{}ll'.format(start)
    self.kernels = self._compile(defines)
    self._feature_threads = 32 * math.ceil(features / 32)
    self._features = features

  @classmethod
  def _compile(cls, defines):
    from torch.cuda import _utils
    head = ''.join('#define {} {}\n'.format(*item) for item in defines.items())
    key = (torch.cuda.current_device(), head)
    with cls._lock:
      if key not in cls._compiled:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'rollout_kernels.cu')
        with open(path) as handle:
          binary, _ = _utils._nvrtc_compile(head + handle.read(), _KERNELS[0])
        cls._compiled[key] = _utils._cuda_load_module(binary, list(_KERNELS))
      return cls._compiled[key]

  def __call__(self, blocks, taken):
    """Take the segments of rows `taken` (int64) of `blocks`."""
    rollout, epoch, normalizer = self.rollout, self.epoch, self.normalizer
    epoch.observations = blocks
    self.kernels['observe'](
        grid=(self._parts, 1, 1), block=(self._feature_threads, 1, 1),
        args=[blocks, taken, normalizer.mean, epoch.weight, self._sums,
              self._counts])
    self.kernels['update_normalizer'](
        grid=(1, 1, 1), block=(self._features, 1, 1),
        args=[self._sums, self._counts, normalizer.mean, normalizer.var,
              normalizer.count, self._played])
    self.kernels['take_rows'](
        grid=(self.rows, 1, 1), block=(64, 1, 1),
        args=[blocks, taken, epoch.weight, rollout.acting_log_probabilities,
              rollout.actions, rollout.logprobs, rollout.values,
              rollout.rewards, rollout.terminals, *self.memory,
              epoch.advantages, epoch.returns, epoch.starts, epoch.origins])
    return self._played


class _Epoch:
  """What PPO reads of an epoch besides the rollout (BlockReader)."""

  def __init__(self, values, rows, horizon):
    self.values = values
    self.advantages = torch.zeros_like(values)
    self.returns = torch.zeros_like(values)
    self.weight = torch.zeros_like(values)
    self.starts = torch.zeros_like(values, dtype=torch.bool)
    self.origins = torch.zeros(rows, dtype=torch.int64, device=values.device)
    # The blocks, once some were read.
    self.observations = None
