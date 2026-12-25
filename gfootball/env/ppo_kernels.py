"""One PPO gradient of the recurrent entity policy, written out for the GPU.

`PpoGradients` computes what PpoUpdate's loss.backward() does (the encoder,
the LSTM over whole segments, the heads, the loss of PpoUpdate and all their
gradients) without autograd:

  * The encoder is entity_kernels.
  * The LSTM runs on a (step, segment) grid and starts from zero memory where
    an episode starts, instead of cutting the segments into packed episode
    pieces for cuDNN.  The shapes are then the same for every rollout, no row
    is padding, and nothing has to be sorted or read back by the host.  Its
    matrix products are cuBLAS's, everything between two products is one
    kernel (ppo_kernels.cu).
  * The heads are one matrix, and the loss with its gradient and statistics is
    one kernel.

The numbers are those of the operator-by-operator version up to rounding;
as in cuDNN, products run on tensor cores (TF32).
"""

import contextlib
import math
import os
import threading
from types import SimpleNamespace

import torch

from gfootball.env import entity_kernels

_KERNELS = ('lstm_forward', 'lstm_backward', 'advantage_statistics',
            'ppo_loss')
_STATISTICS = 11
_ACTION_TYPES = {torch.int64: 'long long', torch.int32: 'int',
                 torch.float32: 'float', torch.uint8: 'unsigned char',
                 torch.int16: 'short'}


def supports(policy):
  """Whether `policy` is the network these kernels are written for."""
  return (getattr(policy, 'network', None) == 'entity' and
          entity_kernels.supports(policy.encoder) and
          policy.hidden_size == entity_kernels.OUTPUT and
          policy.freeze_inactive_rnn)


@contextlib.contextmanager
def _tensor_cores(enabled):
  previous = torch.backends.cuda.matmul.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = enabled
  try:
    yield
  finally:
    torch.backends.cuda.matmul.allow_tf32 = previous


class _ExactEncoder:
  """entity_kernels.Run in float32 and with autograd."""

  def __init__(self, encoder):
    self._encoder = encoder

  def forward(self, observations, origins=None, index=None):
    if origins is not None:
      raise NotImplementedError('exact gradients of blocks')
    with torch.enable_grad():
      self._encoded = self._encoder._attend(
          *self._encoder._build_features(observations), dtype=torch.float32)
    return self._encoded.detach()

  def backward(self, encoded_grad):
    self._encoded.backward(encoded_grad)


class PpoGradients:
  """The gradient of PpoUpdate's loss on a minibatch of segments.

  `config` has the loss's coefficients (see PpoUpdate); they are compiled in.
  `epoch` and `rollout` are namespaces of (segments, horizon, ...) buffers:
  the rollout's observations, actions, logprobs and acting_log_probabilities,
  and the epoch's values, advantages, returns, weight (1 for trainable
  steps) and starts (steps whose memory starts from zero).  An epoch with
  `origins` has the observations itself (rollout_kernels.BlockReader).  With
  `exact` everything is computed in float32 (the encoder by autograd), for
  tests.
  """

  _compiled = {}
  _lock = threading.Lock()

  def __init__(self, policy, rollout, config, exact=False):
    self.policy = policy
    self.rollout = rollout
    self.exact = bool(exact)
    self.horizon = rollout.observations.shape[1]
    self.choices = policy.choice_count
    directions = [len(part) for part in policy.split_choices(
        torch.zeros(self.choices))][0]
    self.kernels = self._compile({
        'UNITS': policy.hidden_size, 'HORIZON': self.horizon,
        'CHOICES': self.choices, 'DIRECTIONS': directions,
        'STATISTICS': _STATISTICS,
        'ACTION': _ACTION_TYPES[rollout.actions.dtype],
        'CLIP': config['clip_coef'], 'VALUE_CLIP': config['vf_clip_coef'],
        'VALUE_COEF': config['vf_coef'], 'ENTROPY_COEF': config['ent_coef'],
        'PAST_KL_COEF': config['past_kl_coef'],
        'LOG_ACTIONS': math.log(policy.action_count)})

  @classmethod
  def _compile(cls, defines):
    from torch.cuda import _utils
    lines = ['#define {} {}\n'.format(name, '({!r}f)'.format(float(value))
                                      if isinstance(value, float) else value)
             for name, value in defines.items()]
    key = (torch.cuda.current_device(), ''.join(lines))
    with cls._lock:
      if key not in cls._compiled:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'ppo_kernels.cu')
        with open(path) as handle:
          source = key[1] + handle.read()
        binary, _ = _utils._nvrtc_compile(source, _KERNELS[0])
        cls._compiled[key] = _utils._cuda_load_module(binary, list(_KERNELS))
      return cls._compiled[key]

  def __call__(self, epoch, index, hidden, cell, uniform_kl_weight):
    """Sets the gradient of every parameter from segments `index`; returns
    the loss statistics (PpoUpdate.LOSS_NAMES, the gradient norm zero).
    `hidden` and `cell` are the memory these segments start from (None:
    zero)."""
    with torch.no_grad(), _tensor_cores(not self.exact):
      return self._gradients(epoch, index, hidden, cell, uniform_kl_weight)

  def forward(self, epoch, index, hidden, cell):
    """The scores of every choice and the value, (segments, horizon, choices
    + 1), for segments `index`; no gradients."""
    with torch.no_grad(), _tensor_cores(not self.exact):
      outputs = self._forward(epoch, index, hidden, cell, keep=False).outputs
      weight, bias = self.policy.heads()
      scores = torch.addmm(bias, outputs, weight.T)
      return scores.view(self.horizon, len(index), -1).transpose(0, 1)

  def _forward(self, epoch, index, hidden, cell, keep=True):
    """The encoder and the LSTM: what the backward pass needs of them."""
    policy, rollout, kernels = self.policy, self.rollout, self.kernels
    horizon, segments = self.horizon, len(index)
    rows, units = horizon * segments, policy.hidden_size
    device = index.device
    encoder = (_ExactEncoder(policy.encoder) if self.exact else
               entity_kernels.Run(policy.encoder, rows, keep=keep))
    if getattr(epoch, 'origins', None) is not None:
      inputs = encoder.forward(epoch.observations, epoch.origins, index)
    else:
      steps = torch.arange(horizon, device=device)[:, None]
      inputs = encoder.forward(rollout.observations.flatten(0, 1).index_select(
          0, (index * horizon + steps).flatten()).float())

    # Forward through time.
    rnn = policy.rnn
    grid = (horizon, segments)
    # Of the memory each step starts from.
    hidden_before = torch.empty((*grid, units), device=device)
    cell_before = torch.empty_like(hidden_before)
    outputs = torch.empty_like(hidden_before)
    squashed = torch.empty_like(hidden_before)
    if hidden is None:
      hidden_before[0] = cell_before[0] = 0
    else:
      kept = (~epoch.starts[:, 0].index_select(0, index))[:, None]
      hidden_before[0], cell_before[0] = hidden * kept, cell * kept
    gates = torch.addmm(rnn.bias_ih_l0 + rnn.bias_hh_l0, inputs,
                        rnn.weight_ih_l0.T).view(*grid, 4 * units)
    recurrent = torch.empty((segments, 4 * units), device=device)
    launch = dict(grid=(segments, 1, 1), block=(units, 1, 1))
    for step in range(horizon):
      after = min(step + 1, horizon - 1)
      torch.mm(hidden_before[step], rnn.weight_hh_l0.T, out=recurrent)
      kernels['lstm_forward'](args=[
          gates[step], recurrent, cell_before[step], outputs[step],
          squashed[step], hidden_before[after], cell_before[after],
          epoch.starts, index, step], **launch)
    return SimpleNamespace(
        encoder=encoder, inputs=inputs, gates=gates, squashed=squashed,
        hidden_before=hidden_before, cell_before=cell_before,
        outputs=outputs.view(rows, units), launch=launch)

  @staticmethod
  def _idle_last(epoch, index, *memory):
    """A minibatch in another order: the segments that the learner played
    nothing of side by side, as the encoder skips pairs of such rows."""
    idle = epoch.weight.index_select(0, index).sum(1) == 0
    place = torch.where(idle, (~idle).sum() + idle.cumsum(0),
                        (~idle).cumsum(0)) - 1
    order = torch.empty_like(index).scatter_(
        0, place, torch.arange(len(index), device=index.device))
    return [None if value is None else value.index_select(0, order)
            for value in (index, *memory)]

  def _gradients(self, epoch, index, hidden, cell, uniform_kl_weight):
    policy, rollout, kernels = self.policy, self.rollout, self.kernels
    horizon, segments = self.horizon, len(index)
    rows, units = horizon * segments, policy.hidden_size
    grid, device, rnn = (horizon, segments), index.device, policy.rnn
    index, hidden, cell = self._idle_last(epoch, index, hidden, cell)
    run = self._forward(epoch, index, hidden, cell)
    gates, outputs, launch = run.gates, run.outputs, run.launch

    # Heads and loss.
    with torch.enable_grad():
      weight, bias = policy.heads()
    scores = torch.addmm(bias, outputs, weight.T)
    statistics = torch.empty(3, device=device)
    parts = torch.empty((rows, _STATISTICS), device=device)
    kernels['advantage_statistics'](
        grid=(1, 1, 1), block=(256, 1, 1),
        args=[epoch.weight, epoch.advantages, index, statistics, segments])
    warps = 4
    kernels['ppo_loss'](
        grid=(-(-rows // warps), 1, 1), block=(32 * warps, 1, 1),
        args=[scores, rollout.acting_log_probabilities, rollout.actions,
              rollout.logprobs, epoch.values, epoch.advantages, epoch.returns,
              epoch.weight, index, statistics, uniform_kl_weight, parts,
              segments])
    torch.autograd.backward(
        (weight, bias), (scores.T @ outputs, scores.sum(0)))

    # Back through time; `gates` becomes the gradient of the gates' inputs.
    output_grad = (scores @ weight).view(*grid, units)
    cell_grad = torch.empty((segments, units), device=device)
    recurrent_grad = torch.empty_like(cell_grad)
    for step in reversed(range(horizon)):
      kernels['lstm_backward'](args=[
          gates[step], run.squashed[step], run.cell_before[step],
          output_grad[step],
          recurrent_grad, cell_grad, epoch.starts, index, step], **launch)
      if step:
        torch.mm(gates[step], rnn.weight_hh_l0, out=recurrent_grad)
    gates = gates.view(rows, 4 * units)
    rnn.weight_ih_l0.grad = gates.T @ run.inputs
    rnn.weight_hh_l0.grad = gates.T @ run.hidden_before.view(rows, units)
    rnn.bias_ih_l0.grad = gates.sum(0)
    rnn.bias_hh_l0.grad = rnn.bias_ih_l0.grad.clone()
    run.encoder.backward(gates @ rnn.weight_ih_l0)
    return parts.sum(0)
