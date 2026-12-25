"""PPO on CPU cores with a matrix unit (AMX), for training without a GPU.

The counterpart of ppo_kernels and rollout_kernels: libgame.EntityTrainer
(entity_trainer.cpp) computes train_puffer.PpoUpdate's steps for the entity
policy, reading the segments in the blocks the matches wrote them to.  With
PyTorch the update is nearly all of what a trainer without a GPU does.
"""

from types import SimpleNamespace

import gfootball_engine as libgame
import numpy as np
import torch

from gfootball.env import entity_kernels
from gfootball.env import match_actors

_CACHE_LINE = 64


def supports(policy, horizon):
  """Whether this CPU can train `policy` on segments of `horizon` steps."""
  return (match_actors.supported() and hasattr(libgame, 'EntityTrainer') and
          getattr(policy, 'network', None) == 'entity' and
          policy.encoder.width == entity_kernels.WIDTH and
          all(block.self_attn.num_heads == entity_kernels.HEADS and
              block.linear1.out_features == 2 * entity_kernels.WIDTH
              for block in policy.encoder.blocks) and
          hasattr(policy, 'actor_direction') and policy.freeze_inactive_rnn and
          libgame.entity_trainer_supports(policy.hidden_size, horizon))


def _aligned(size):
  """Zeroed float32 numbers that start on a cache line."""
  memory = np.zeros(4 * size + _CACHE_LINE, np.uint8)
  start = -memory.ctypes.data % _CACHE_LINE
  return memory[start:start + 4 * size].view(np.float32)


class CpuPpo:
  """Trains `policy` with `optimizer`'s Adam on `count` blocks at a time.

  The policy's parameters and Adam's averages move into flat arrays that the
  trainer works on: they stay what the policy and the optimizer hold, so
  checkpoints and everything else that reads them need not know.
  `epoch` has values, advantages, returns, weight (1 for steps the learner
  played) and starts (steps whose memory starts from zero) of the segments
  read last.
  """

  def __init__(self, policy, optimizer, fields, count, config, threads):
    shapes = dict(fields)
    self._agents, self._horizon, features = shapes['observations']
    self.rows = count * self._agents
    self.normalizer = policy.normalizer
    self.optimizer = optimizer
    self.config = config
    choices = [policy.actor_direction.out_features,
               policy.actor_button.out_features]
    self._outputs = sum(choices) + 1
    self.trainer = libgame.EntityTrainer(
        len(policy.encoder.blocks), policy.hidden_size, *choices,
        self._horizon, threads)
    self._parameters, self._averages, self._squares = (
        _aligned(self.trainer.size()) for _ in range(3))
    named = dict(policy.named_parameters())
    # Of every parameter: itself, and its averages in the flat arrays.
    self._places = []
    for name, offset, size in self.trainer.parameters():
      parameter = named.pop(name)
      own, average, square = (
          torch.from_numpy(flat[offset:offset + size]).view(parameter.shape)
          for flat in (self._parameters, self._averages, self._squares))
      own.copy_(parameter.detach())
      parameter.data = own
      self._places.append((parameter, average, square))
    if named:
      raise ValueError('the trainer does not know {}'.format(sorted(named)))
    self._steps = torch.zeros(())
    self._offsets = np.cumsum(
        [0] + [int(np.prod(shape)) for _, shape in fields])[:-1].astype(
            np.int64)
    self._sums, self._sums_of_squares = np.zeros((2, features))
    shape = (self.rows, self._horizon)
    self.epoch = SimpleNamespace(
        starts=torch.zeros(shape, dtype=torch.bool),
        **{name: torch.zeros(shape)
           for name in ('values', 'advantages', 'returns', 'weight')})

  def read(self, blocks, taken):
    """Prepare the epoch of rows `taken` of `blocks`, which have to stay as
    they are until it is over; the normalizer learns from what was played.
    Returns the number of steps the learner played."""
    normalizer = self.normalizer
    mean = normalizer.mean.numpy()
    epoch = self.epoch
    played = self.trainer.read(
        blocks, np.asarray(taken, np.int64), self._offsets, self._agents,
        self.config['gamma'], self.config['gae_lambda'], mean,
        *(getattr(epoch, name).numpy() for name in (
            'values', 'advantages', 'returns', 'weight', 'starts')),
        self._sums, self._sums_of_squares)
    if played >= 2:
      # RunningNormalizer.update; the sums are of what differs from the mean.
      delta = self._sums / played
      variance = self._sums_of_squares / played - delta ** 2
      count = float(normalizer.count)
      total = count + played
      normalizer.var.copy_(torch.from_numpy(
          (normalizer.var.numpy() * count + variance * played +
           delta ** 2 * count * played / total) / total))
      normalizer.mean.copy_(torch.from_numpy(mean + delta * played / total))
      normalizer.count.fill_(total)
    return played

  def update(self, segments, learning_rate, uniform_kl_weight):
    """Take an optimizer step on each row of `segments`, (steps, segments);
    returns the totals of the loss statistics."""
    self._hold_adam()
    group, = self.optimizer.param_groups
    adam = np.array([learning_rate, *group['betas'], group['eps'],
                     self.config['max_grad_norm']], np.float64)
    totals = np.zeros(libgame.ENTITY_TRAINER_STATISTICS)
    self.trainer.update(
        segments, self._loss(uniform_kl_weight), adam, int(self._steps),
        self._parameters, self._averages, self._squares, totals)
    self._steps += len(segments)
    return totals

  def gradient(self, segments, uniform_kl_weight):
    """The gradient of every parameter for a step on `segments` (by name,
    before clipping), and the loss statistics."""
    flat, totals = _aligned(self.trainer.size()), np.zeros(libgame.ENTITY_TRAINER_STATISTICS)
    self.trainer.gradient(segments, self._loss(uniform_kl_weight),
                          self._parameters, flat, totals)
    return {name: torch.from_numpy(flat[offset:offset + size]).view(
        parameter.shape) for (name, offset, size), (parameter, _, _) in zip(
            self.trainer.parameters(), self._places)}, totals

  def scores(self, segments):
    """The policy's scores of every choice, and last its value, over
    segments of the epoch: (segments, horizon, choices + 1)."""
    result = np.empty((len(segments), self._horizon, self._outputs),
                      np.float32)
    self.trainer.scores(segments, self._parameters, result)
    return torch.from_numpy(result)

  def _loss(self, uniform_kl_weight):
    return np.array(
        [self.config[name] for name in (
            'clip_coef', 'vf_clip_coef', 'vf_coef', 'ent_coef',
            'past_kl_coef')] + [uniform_kl_weight], np.float64)

  def _hold_adam(self):
    """Have Adam's state in the flat arrays: a new or restored optimizer keeps
    it elsewhere."""
    states = self.optimizer.state
    for parameter, average, square in self._places:
      state = states[parameter]
      if state.get('exp_avg') is average:
        continue
      if state:
        average.copy_(state['exp_avg'])
        square.copy_(state['exp_avg_sq'])
        self._steps.fill_(float(state['step']))
      state.update(step=self._steps, exp_avg=average, exp_avg_sq=square)
