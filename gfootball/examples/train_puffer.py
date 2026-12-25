#!/usr/bin/env python3
"""Recurrent PPO self-play training on ADR scenes (gfootball/adr.py).

One shared trunk feeds an LSTM; the actor and critic read the same recurrent
state and train under a single optimizer.  The vector env always exposes 22
agent rows, but some are hidden (a frozen probe defence, the first step of a
scene with held directions), so every loss is masked down to the rows the
learner actually played.
"""

import argparse
import collections
import concurrent.futures
import contextlib
import fcntl
from collections import defaultdict
import filecmp
import json
import math
import multiprocessing
import os
import shutil
import time
import weakref
from types import SimpleNamespace

import numpy as np
import torch

import pufferlib
from pufferlib import pufferl
import pufferlib.pytorch

from gfootball import adr
from gfootball.env.defence import BOT as BOT_DEFENCE
from gfootball.env.defence import IDLE as IDLE_DEFENCE
from gfootball.env.defence import POOL as POOL_DEFENCE
from gfootball.env.defence import RANDOM as RANDOM_DEFENCE
from gfootball.env import cpu_ppo
from gfootball.env import kick_hold
from gfootball.env import match_actors
from gfootball.env import pitch
from gfootball.env import ppo_kernels
from gfootball.env import rollout_kernels
from gfootball.env.puffer_env import (
    FETCH_REWARDS, PROBE_OPPONENTS, make_vector_env, opponent_file,
    shared_touch_scale)
from gfootball.env import football_action_set
# Re-exported: scripts and tests import the policy from this module.
from gfootball.env.puffer_policy import (  # noqa: F401
    FootballPolicy, PolicyPlayer, episode_batch_sizes, episode_pieces,
    save_policy_snapshot)


ACTION_NAMES = tuple(
    str(action) for action in football_action_set.action_set_dict['default'])
SHOT_ACTION = ACTION_NAMES.index('shot')
# --adr-probe-defence: the probe defence starts as the learner's own weights.
SELF_PROBE_DEFENCE = 'self'

def generalized_advantages(values, rewards, terminals, gamma, gae_lambda,
                           next_values=None, next_rewards=None,
                           next_terminals=None):
  """Standard GAE for Puffer's next-step reward storage convention.

  When `next_values`, `next_rewards` and `next_terminals` supply the step
  immediately after each segment's last stored action (horizon - 1), every
  step in [0, horizon) has a valid transition and no boundary goals are
  dropped.  Without them, step horizon - 1 has no next-step reward/terminal
  and is masked out (`valid[:, -1] = False`).
  """
  advantages = torch.zeros_like(rewards)
  running = torch.zeros(rewards.shape[0], device=rewards.device)
  has_bootstrap = next_values is not None
  if has_bootstrap:
    next_active = ~next_terminals.bool()
    delta = (next_rewards + gamma * next_values * next_active -
             values[:, -1])
    running = delta
    advantages[:, -1] = running
  for timestep in range(rewards.shape[1] - 2, -1, -1):
    next_timestep = timestep + 1
    next_active = ~terminals[:, next_timestep].bool()
    delta = (rewards[:, next_timestep] +
             gamma * values[:, next_timestep] * next_active -
             values[:, timestep])
    running = delta + gamma * gae_lambda * next_active * running
    advantages[:, timestep] = running
  valid = torch.ones_like(terminals, dtype=torch.bool)
  if not has_bootstrap:
    valid[:, -1] = False
  return advantages, advantages + values, valid


def cosine_learning_rate(initial, global_step, total_timesteps):
  """Cosine-annealed learning rate for a point in training, zero at the end.

  Replaces PufferLib's CosineAnnealingLR, which counts epochs and is sized as
  total_timesteps // batch_size.  batch_size is buffer room (2x for async
  collection, 3x with overlap) while an epoch trains one segment per agent,
  and overlap drops surplus segments, so no epoch count matches the run: a
  1B-step run hit zero at ~500M and, the cosine being periodic, climbed back
  to the full rate by 1B.  Keyed on agent steps done instead, the rate falls
  monotonically to exactly zero at total_timesteps and stays there.
  """
  progress = min(1.0, max(0.0, global_step / total_timesteps))
  if progress >= 1.0:
    return 0.0
  return initial * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_learning_rate(optimizer, value):
  """Set every param group's rate; tensor rates are filled in place.

  train() calls it before each update.  A captured update graph reads the
  rate tensor's memory on every replay, so replacing the tensor would leave
  the graph on the old value.
  """
  for group in optimizer.param_groups:
    if torch.is_tensor(group['lr']):
      group['lr'].fill_(value)
    else:
      group['lr'] = value


def record_graph(graph, optimizer=None, **options):
  """torch.cuda.graph that other threads may launch kernels during, for steps
  of `optimizer` that find its state in place."""
  assert optimizer is None or optimizer.state, (
      'a captured first step would start Adam over on every replay')
  return torch.cuda.graph(graph, capture_error_mode='thread_local', **options)


def normalize_advantages(advantages):
  advantages = advantages.float()
  return ((advantages - advantages.mean()) /
          advantages.std(unbiased=False).clamp_min(1e-8))


def masked_moments(values, mask):
  """Mean and (biased) variance of the values where `mask` is set, without
  the data-dependent shapes that make the host wait for the GPU."""
  values, mask = values.float(), mask.float()
  count = mask.sum().clamp_min(1)
  mean = (values * mask).sum() / count
  return mean, ((values - mean).square() * mask).sum() / count


def explained_variance(predictions, targets, mask=None):
  """Fraction of return variance the critic accounts for (NaN without any),
  where `mask` is set: a scalar tensor."""
  if mask is None:
    mask = torch.ones_like(targets)
  predictions, targets = predictions.float(), targets.float()
  _, variance = masked_moments(targets, mask)
  _, left = masked_moments(targets - predictions, mask)
  return torch.where(variance == 0, math.nan, 1 - left / variance)


def policy_diagnostics(logits, mask=None):
  """Small policy-health signals that expose uniform or collapsed behavior,
  over the rows where `mask` is set."""
  logits = logits.float()
  if mask is None:
    mask = torch.ones_like(logits[..., 0])
  probabilities = torch.softmax(logits, dim=-1)
  top_two = probabilities.topk(2, dim=-1).values
  entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(-1)
  return {
      'policy_entropy_fraction': (masked_moments(entropy, mask)[0] /
                                  math.log(logits.shape[-1])),
      'policy_max_abs_logit': (logits.abs().amax(-1) * mask).max(),
      'policy_max_probability': masked_moments(top_two[..., 0], mask)[0],
      'policy_probability_margin': masked_moments(
          top_two[..., 0] - top_two[..., 1], mask)[0],
  }


def _episode_metrics(rows, recurrent_horizon):
  """What finished episodes' infos say about how the attack did."""
  return {
      'success_rate': sum(float(row['success']) for row in rows) / len(rows),
      # 0: memory ran through whole episodes.
      'recurrent_horizon': float(recurrent_horizon or 0),
      'episodes': float(len(rows)),
      'mean_episode_length': sum(
          row['episode_length'] for row in rows) / len(rows),
      'possession_fraction': sum(
          row.get('possession_fraction', 0.0) for row in rows) / len(rows),
      'mean_ball_advance': sum(
          row.get('mean_ball_advance', 0.0) for row in rows) / len(rows),
  }


def _evaluation_metrics(rows, action_counts, decisions, active_logits_rows,
                        recurrent_horizon, action_names=ACTION_NAMES):
  diagnostics = policy_diagnostics(torch.cat(active_logits_rows))
  action_counts = action_counts.cpu()
  decisions = max(1, int(decisions))
  return {
      **_episode_metrics(rows, recurrent_horizon),
      'max_action_fraction': action_counts.max().item() / decisions,
      'shot_fraction': action_counts[
          list(action_names).index('shot')].item() / decisions,
      **{name: value.item() for name, value in diagnostics.items()},
      **{
          'action_{}_fraction'.format(name):
          action_counts[index].item() / decisions
          for index, name in enumerate(action_names)
      },
  }


def evaluate_episodes(policy, vecenv, episodes, seed, device,
                      recurrent_horizon, directions=8, factored_actions=False,
                      power_kicks=False):
  """Play `episodes` held-out episodes on a pool whose matches run at their
  own pace, and summarize them (_evaluation_metrics).

  Every match contributes its first ceil(episodes / matches) episodes and
  nothing else.  Taking the first `episodes` to finish overall would favour
  short episodes, and a short episode is usually a goal.

  The result does not depend on timing: each match's engine, defence and
  scene draws are seeded per match (reset(seed) gives match i the seed
  seed + i, which its episode infos report as env_seed), the policy plays
  through a PolicyPlayer (memory window `recurrent_horizon` per match,
  sampling noise per match and step), and everything reported is taken from
  a fixed number of each match's first episodes.  Actions are counted as
  the engine's (kick_hold.engine_action_names of `directions`), or with
  `factored_actions` per direction choice and per button choice
  (kick_hold.ActionLayout.counts).
  """
  if getattr(vecenv, 'envs_per_worker', 1) != 1:
    raise ValueError('async evaluation needs one match per worker, so that '
                     'match i is reset with seed + i')
  per_env = vecenv.driver_env.num_agents
  matches = vecenv.num_agents // per_env
  quota = -(-episodes // matches)
  player = PolicyPlayer(policy, matches, per_env, recurrent_horizon, seed,
                        device=device)
  vecenv.async_reset(seed)
  # Per match: finished episodes, and the action counts and active logits
  # of each finished episode and of the one in progress.
  taken = [[] for _ in range(matches)]
  episode_actions = [[] for _ in range(matches)]
  episode_logits = [[] for _ in range(matches)]
  factored = kick_hold.ActionLayout(directions, power_kicks, factored=True)
  action_names = (factored.log_names if factored_actions else
                  kick_hold.engine_action_names(directions))
  current_actions = np.zeros((matches, len(action_names)), dtype=np.int64)
  current_logits = [[] for _ in range(matches)]
  was_training = policy.training
  policy.eval()
  try:
    while any(len(rows) < quota for rows in taken):
      observations, _, terminals, _, infos, agent_ids, _ = vecenv.recv()
      agent_ids = np.asarray(agent_ids)
      match_ids = agent_ids[::per_env] // per_env
      for info in infos:
        if 'success' not in info:
          continue
        # reset(seed) gives match i the seed `seed + i`.
        match = int(info['env_seed']) - int(seed)
        if not 0 <= match < matches:
          raise RuntimeError('episode from an unknown match')
        taken[match].append(info)
        episode_actions[match].append(current_actions[match].copy())
        episode_logits[match].append(current_logits[match])
        current_actions[match] = 0
        current_logits[match] = []
      active = np.abs(np.asarray(observations)).reshape(
          len(agent_ids), -1).sum(axis=-1) > 0
      actions, logits = player.act(observations, match_ids, terminals)
      active_rows = active.reshape(len(match_ids), per_env)
      match_actions = actions.view(len(match_ids), per_env).cpu().numpy()
      match_logits = logits.view(len(match_ids), per_env, -1).float().cpu()
      for position, match in enumerate(match_ids):
        if len(taken[match]) >= quota:
          continue
        rows = active_rows[position]
        played = match_actions[position][rows]
        if factored_actions:
          current_actions[match] += factored.counts(played)
        else:
          # Power kicks count as their base kick.
          current_actions[match] += np.bincount(
              kick_hold.to_base(played.copy(), directions),
              minlength=len(action_names))
        current_logits[match].append(match_logits[position][rows])
      vecenv.send(actions.cpu().numpy())
  finally:
    policy.train(was_training)
  rows = [row for match in range(matches) for row in taken[match][:quota]]
  action_counts = torch.as_tensor(sum(
      (counts for match in range(matches)
       for counts in episode_actions[match][:quota]),
      np.zeros(len(action_names), dtype=np.int64)))
  active_logits_rows = [
      step for match in range(matches)
      for episode in episode_logits[match][:quota] for step in episode]
  # A factored action is counted twice, once per part.
  decisions = max(1, int(action_counts.sum()) // (2 if factored_actions else 1))
  return _evaluation_metrics(rows, action_counts, decisions,
                             active_logits_rows, recurrent_horizon,
                             action_names)


def evaluate_on_actors(policy, actors, episodes, seed):
  """evaluate_episodes on matches that act for themselves (MatchActors), many
  times faster; the matches rest when it is done.  Returns _episode_metrics.

  The same rules: match i starts from seed + i and contributes its first
  ceil(episodes / matches) episodes, and its sampling noise is its own, so the
  result does not depend on timing.  Memory is what the matches were built
  with.
  """
  quota = -(-episodes // actors.num_matches)
  taken = [[] for _ in range(actors.num_matches)]
  actors.pause()
  actors.async_reset(seed)
  actors.publish([(name, value.float().flatten().cpu().numpy())
                  for name, value in published_weights(policy)])
  actors.pause(False)
  try:
    while any(len(rows) < quota for rows in taken):
      actors.wait()
      blocks, infos, _ = actors.poll()
      actors.release(blocks)
      for info in infos:
        # reset(seed) gives match i the seed `seed + i`.
        taken[int(info['env_seed']) - int(seed)].append(info)
  finally:
    actors.pause()
  return _episode_metrics(
      [row for rows in taken for row in rows[:quota]],
      None if actors.carry_memory else actors.horizon)


def sample_step(policy, observations, hidden, cell, done, uniform):
  """One acting step: forward_eval plus action sampling.

  A factored action is a direction and a button, drawn on their own: their
  joint softmax is exactly that.  Sampling uses no RNG of its own: `uniform`
  (one number per row and choice, policy.choice_count) is drawn by the
  caller, and each choice is argmax(logits + Gumbel(uniform)), which is an
  exact sample from softmax(logits).  A CUDA graph that consumes the default
  generator conflicts with the training graph that also does.

  Returns the action, its log-prob, the log-probabilities of every choice
  (the distribution it was drawn from, which the past KL needs), the value
  and the new memory.
  """
  state = {'lstm_h': hidden, 'lstm_c': cell, 'done': done, 'choices': True}
  scores, value = policy.forward_eval(observations, state)
  gumbel = -torch.log(-torch.log(uniform.clamp(1e-20, 1 - 1e-7)))
  action = logprob = 0
  log_probabilities = []
  for logits, noise in zip(policy.split_choices(scores.float()),
                           policy.split_choices(gumbel)):
    log_probabilities.append(torch.log_softmax(logits, dim=-1))
    choice = (log_probabilities[-1] + noise).argmax(dim=-1)
    action = action * logits.shape[-1] + choice
    logprob = logprob + log_probabilities[-1].gather(
        1, choice[:, None]).squeeze(1)
  return (action, logprob, torch.cat(log_probabilities, dim=-1), value,
          state['lstm_h'], state['lstm_c'])


class _BatchStaging:
  """Everything one collected batch sends to the GPU, as one transfer.

  `host` and `device` hold the same named arrays (NumPy views of one pinned
  buffer, and tensors): per agent row its observation, reward, done flag
  and whether its memory restarts, and the buffer rows it reads and writes.
  """

  def __init__(self, rows, observation_size, device):
    layout = [('observations', (rows, observation_size), torch.float32)]
    layout += [(name, (rows,), torch.float32)
               for name in ('rewards', 'done', 'restart')]
    layout += [(name, (rows,), torch.long) for name in (
        'agent_rows', 'start_rows', 'pending_rows', 'record_rows',
        'record_steps')]
    # The 8-byte fields are aligned: they follow an even count of floats.
    padding = rows * (observation_size + 3) % 2
    size = sum(int(np.prod(shape)) * dtype.itemsize
               for _, shape, dtype in layout) + 4 * padding
    self.host_bytes = torch.zeros(size, dtype=torch.uint8).pin_memory()
    self.device_bytes = torch.zeros(size, dtype=torch.uint8, device=device)
    self.host, self.device = SimpleNamespace(), SimpleNamespace()
    start = 0
    for name, shape, dtype in layout:
      if name == 'agent_rows':
        start += 4 * padding
      end = start + int(np.prod(shape)) * dtype.itemsize
      setattr(self.host, name,
              self.host_bytes[start:end].view(dtype).view(shape).numpy())
      setattr(self.device, name,
              self.device_bytes[start:end].view(dtype).view(shape))
      start = end
    self.actions = torch.zeros(rows, dtype=torch.long).pin_memory()


class SegmentCollector:
  """Collects `horizon`-step segments from matches that run at their own pace.

  PuffeRL's collector steps every env exactly `horizon` times per epoch in a
  fixed order, so one env in an engine reset holds up the rest.  Here each
  match fills its own `horizon`-step segment (one row per agent) as fast as
  it runs, into blocks of the rollout buffers with room for several segments
  per match.  An epoch trains on exactly one segment per match's worth of
  completed blocks; segments in progress, and any completed beyond that,
  carry over.  By default recurrent memory starts from zero at every segment
  and every episode end, exactly as in PuffeRL's rollout.  With carry_memory
  it clears only at episode ends: each segment continues its match's memory,
  and the memory it started from is kept per buffer row for training
  (starting_memory).  Either way BPTT replays what the policy saw.

  With overlap, collection continues while the update runs on the GPU
  (collect_during_update): a copy of the policy acts on its own CUDA stream
  and is synced after every update, so an action is at most one update
  stale.  Its log-prob is stored with the transition, so PPO's importance
  ratio stays exact, and so is the whole distribution it sampled from, so
  the past KL is taken against exactly the policy that acted.

  With graph_actor a whole batch is one CUDA graph: the upload, the acting
  forward and sampling, every buffer write and the download of the actions
  (_act_and_store).  Launched one by one those are ~60 calls for very little
  arithmetic, and the matches wait for all of them.  A graph has fixed
  shapes, so rows with nothing to store write to a spare block.  It reads
  the policy's parameters in place: weight updates need no recapture.

  `rollout` holds the buffers (observations, actions, logprobs, the acting
  policy's acting_log_probabilities of every choice, rewards, terminals,
  values; one row per agent segment); `on_batch(infos, steps)`
  receives every batch's episode infos and its agent steps; `profile(name)`
  times the phases.
  """

  def __init__(self, vecenv, policy, rollout, horizon, device,
               carry_memory=False, overlap=False, graph_actor=False,
               amp_context=None, on_batch=None, profile=None,
               compile_encoder=False):
    self.vecenv = vecenv
    self.compile_encoder = bool(compile_encoder)
    self.policy = policy
    self.rollout = rollout
    self.horizon = int(horizon)
    self.device = device
    self.carry_memory = bool(carry_memory)
    self.overlap = bool(overlap)
    self.graph_actor = bool(graph_actor)
    self._amp_context = amp_context or contextlib.nullcontext
    self._on_batch = on_batch or (lambda infos, steps: None)
    self._profile = profile or (lambda name: None)
    self.agents_per_env = vecenv.driver_env.num_agents
    total_agents = vecenv.num_agents
    segments = rollout.observations.shape[0]
    self.num_matches = total_agents // self.agents_per_env
    self.num_blocks = segments // self.agents_per_env
    self.blocks_per_epoch = self.num_matches
    needed = (3 if self.overlap else 2) * self.num_matches
    if self.num_blocks < needed:
      raise ValueError('async collection needs {} segment blocks, the buffer '
                       'has {}'.format(needed, self.num_blocks))
    # The graph's writes that go nowhere go to the last block, if the buffer
    # has one to spare (FootballPuffeRL allocates it).
    self.spare_block = None
    if (self.graph_actor and self.num_blocks > needed and
        torch.device(device).type == 'cuda'):
      self.num_blocks -= 1
      self.spare_block = self.num_blocks
    self.free_blocks = list(range(self.num_blocks))
    self.complete_blocks = []
    self.training_blocks = []
    self.match_block = np.full(self.num_matches, -1, dtype=np.int64)
    self.match_step = np.zeros(self.num_matches, dtype=np.int64)
    self._has_bootstrap = hasattr(rollout, 'bootstrap_values')
    # Block that finished step horizon-1 and awaits the next recv() for its
    # step-horizon reward, terminal and value before entering complete_blocks.
    self.pending_block = np.full(self.num_matches, -1, dtype=np.int64)
    hidden = policy.hidden_size
    self.agent_h = torch.zeros(total_agents, hidden, device=device)
    self.agent_c = torch.zeros(total_agents, hidden, device=device)
    if self.carry_memory:
      # Per buffer row: the actor's memory when that row's segment began.
      self.segment_h = torch.zeros(segments, hidden, device=device)
      self.segment_c = torch.zeros(segments, hidden, device=device)
    # Per buffer row: whether it belongs to the epoch being trained.
    self.row_training = torch.zeros(segments, dtype=torch.bool,
                                    device=device)
    self.agent_offsets = np.arange(self.agents_per_env)
    self.discarded_steps = 0
    self.dropped_segments = 0
    self._graph = None
    self._staging = None
    self._synced_tensors = None
    # Batches collected, and the time spent waiting for matches, acting
    # (staging, the GPU round trip) and on everything after it.
    self.seconds = dict(batches=0, receive=0.0, act=0.0, book=0.0)
    self.acting_policy = policy
    self.acting_stream = None
    if self.overlap:
      import copy
      self._updater = concurrent.futures.ThreadPoolExecutor(
          1, thread_name_prefix='ppo-update')
      self.acting_policy = copy.deepcopy(policy)
      for parameter in self.acting_policy.parameters():
        parameter.requires_grad_(False)
      if torch.device(device).type == 'cuda':
        _, highest = torch.cuda.Stream.priority_range()
        self.acting_stream = torch.cuda.Stream(device=device,
                                               priority=highest)

  def collect_epoch(self):
    """Recycle the rows last trained on; collect one epoch of segments."""
    self.free_blocks.extend(self.training_blocks)
    self.training_blocks = []
    while len(self.complete_blocks) < self.blocks_per_epoch:
      self._collect_batch()

  def collect_during_update(self, update):
    """Run `update()` (the PPO steps) to its end and return its result.

    With overlap it runs on a thread of its own, launching the steps and
    waiting for the GPU to finish them, while this one keeps the
    environments busy; then the actor gets the new weights.  Launching from
    this thread would hold it up: a CUDA graph that is still running cannot
    be launched again, so every launch but the first waits for the step
    before it."""
    if not self.overlap:
      return update()

    main = torch.cuda.current_stream()

    def run():
      # Threads have their own current stream.
      with torch.cuda.stream(main):
        result = update()
        main.record_event().synchronize()
        return result

    pending = self._updater.submit(run)
    while not pending.done():
      if self.vecenv.batch_ready():
        self._collect_batch()
      else:
        self.vecenv.wait(0.0005)
    self._sync_acting_policy()
    return pending.result()

  def claim_training_rows(self):
    """Hand exactly one epoch of the newest completed segments to PPO.

    Returns their buffer rows (a fixed count) and a per-row mask of them;
    the mask is reused, so it holds only until the next claim.  Call it
    before reading the buffers: it waits for the actor's stream.
    With overlap the environments can outrun the learner: older surplus
    segments are dropped rather than queued, so trained data is never more
    than about one update stale.
    """
    per_env = self.agents_per_env
    self.training_blocks = self.complete_blocks[-self.blocks_per_epoch:]
    surplus = self.complete_blocks[:-self.blocks_per_epoch]
    self.dropped_segments += len(surplus)
    self.free_blocks.extend(surplus)
    self.complete_blocks = []
    rows = (np.asarray(self.training_blocks)[:, None] * per_env +
            self.agent_offsets).ravel()
    rows = torch.as_tensor(rows, device=self.row_training.device)
    self.row_training.zero_()
    self.row_training[rows] = True
    if self.acting_stream is not None:
      # Everything the actor wrote must land before PPO reads it.
      torch.cuda.current_stream().wait_stream(self.acting_stream)
    return rows, self.row_training

  def _sync_acting_policy(self):
    """Copy the trained weights (and normalizer statistics) to the actor."""
    if self.acting_policy is self.policy:
      return
    main = torch.cuda.current_stream() if self.acting_stream else None
    if main is not None:
      # Nothing the actor has queued may read weights mid-copy.
      main.wait_stream(self.acting_stream)
    with torch.no_grad():
      if self._synced_tensors is None:
        self._synced_tensors = tuple(zip(*[
            (target, source) for target, source in zip(
                self.acting_policy.state_dict().values(),
                self.policy.state_dict().values())]))
      torch._foreach_copy_(*self._synced_tensors)
    if main is not None:
      self.acting_stream.wait_stream(main)

  def starting_memory(self, index):
    """The window-forward state that starts buffer rows `index` as collected.

    Empty when memory restarts at every segment (the window forward starts
    from zero by itself).  With carry_memory, the memory each row's segment
    started from plus the done flags that clear it where the segment opens
    on a new episode.  Shapes are fixed by `index`, so a captured update can
    read it.
    """
    if not self.carry_memory:
      return {}
    return {'done': self.rollout.terminals[index],
            'lstm_h': self.segment_h[index], 'lstm_c': self.segment_c[index]}

  def _block_rows(self, blocks):
    """The buffer rows of the agents of each block, in agent order."""
    return (np.asarray(blocks, dtype=np.int64)[:, None] *
            self.agents_per_env + self.agent_offsets).ravel()

  def _collect_batch(self):
    """Receive one batch of matches, act for them and store the step."""
    profile = self._profile
    per_env = self.agents_per_env

    started = time.perf_counter()
    profile('env')
    o, r, d, t, info, agent_ids, mask = self.vecenv.recv()
    received = time.perf_counter()

    profile('eval_misc')
    agent_ids = np.asarray(agent_ids)
    matches = agent_ids[::per_env] // per_env
    pending = (self.pending_block[matches] >= 0 if self._has_bootstrap
               else np.zeros(len(matches), dtype=bool))
    fresh = np.zeros(len(matches), dtype=bool)
    for position in np.flatnonzero(self.match_block[matches] < 0):
      if self.free_blocks:
        self.match_block[matches[position]] = self.free_blocks.pop()
        self.match_step[matches[position]] = 0
        fresh[position] = True
    # Only matches holding a block are stored; the rest (no free block while
    # an update runs) act, and start a fresh segment later.
    recording = self.match_block[matches] >= 0
    self.discarded_steps += int((~recording).sum())

    profile('eval_forward')
    stream = (torch.cuda.stream(self.acting_stream)
              if self.acting_stream is not None else contextlib.nullcontext())
    with stream, torch.no_grad():
      if self.spare_block is not None:
        if self._graph is None:
          self._capture(len(agent_ids), int(np.prod(o.shape[1:])))
        action = self._replay(o, r, d, agent_ids, matches, fresh, pending,
                              recording)
      else:
        action = self._act_eagerly(o, r, d, agent_ids, matches, fresh,
                                   pending, recording)
    acted = time.perf_counter()

    profile('eval_misc')
    for match in matches[pending]:
      self.complete_blocks.append(int(self.pending_block[match]))
      self.pending_block[match] = -1
    recorded = matches[recording]
    self.match_step[recorded] += 1
    for match in recorded[self.match_step[recorded] >= self.horizon]:
      if self._has_bootstrap:
        self.pending_block[match] = int(self.match_block[match])
      else:
        self.complete_blocks.append(int(self.match_block[match]))
      self.match_block[match] = -1

    profile('env')
    self.vecenv.send(action)
    self._on_batch(info, int(mask.sum()))
    seconds = self.seconds
    seconds['batches'] += 1
    seconds['receive'] += received - started
    seconds['act'] += acted - received
    seconds['book'] += time.perf_counter() - acted

  def _act_eagerly(self, o, r, d, agent_ids, matches, fresh, pending,
                   recording):
    """Act and store with exactly the rows that need storing."""
    device = self.device
    per_env = self.agents_per_env

    def tensor(values):
      return torch.as_tensor(values, device=device)

    batch = SimpleNamespace(
        observations=tensor(o), rewards=tensor(r), done=tensor(d),
        restart=tensor(np.repeat(fresh, per_env).astype(np.float32)),
        agent_rows=tensor(agent_ids.astype(np.int64)),
        start_rows=tensor(self._block_rows(self.match_block[matches[fresh]])),
        pending_rows=tensor(self._block_rows(
            self.pending_block[matches[pending]])),
        record_rows=tensor(self._block_rows(
            self.match_block[matches[recording]])),
        record_steps=tensor(np.repeat(
            self.match_step[matches[recording]], per_env)))
    uniform = torch.rand(len(agent_ids), self.acting_policy.choice_count,
                         device=device)
    with self._amp_context():
      return self._act_and_store(batch, uniform, *(
          tensor(np.flatnonzero(np.repeat(chosen, per_env)))
          for chosen in (fresh, pending, recording))).cpu().numpy()

  def _act_and_store(self, batch, uniform, fresh=None, pending=None,
                     recording=None):
    """Act for a batch and write the step to the buffers; returns the
    actions.  The last three pick the agent rows that `batch`'s start_rows,
    pending_rows and record_rows are for (None: all of them)."""
    rollout = self.rollout

    def put(buffer, index, values, chosen):
      # Indexed writes, unlike PuffeRL's slice writes, do not cast.
      buffer[index] = (values if chosen is None else values[chosen]).to(
          buffer.dtype)

    hidden = self.agent_h[batch.agent_rows]
    cell = self.agent_c[batch.agent_rows]
    if self.carry_memory:
      # The segment continues its match's memory; keep where it started so
      # training can replay the segment from the same state.
      put(self.segment_h, batch.start_rows, hidden, fresh)
      put(self.segment_c, batch.start_rows, cell, fresh)
    else:
      # Every segment starts from zero memory, as PuffeRL's windows do.
      keep = 1 - batch.restart.unsqueeze(-1)
      hidden, cell = hidden * keep, cell * keep
    action, logprob, log_probabilities, value, hidden, cell = sample_step(
        self.acting_policy, batch.observations, hidden, cell, batch.done,
        uniform)
    self.agent_h[batch.agent_rows] = hidden
    self.agent_c[batch.agent_rows] = cell
    value = value.flatten()
    if self._has_bootstrap:
      # Complete the boundary transition for segments that ended at step
      # horizon - 1 on the previous recv() for these matches.
      rows = batch.pending_rows
      put(rollout.bootstrap_rewards, rows, batch.rewards, pending)
      put(rollout.bootstrap_terminals, rows, batch.done, pending)
      put(rollout.bootstrap_values, rows, value, pending)
    # Rewards are stored unclipped.  Clipping to [-1, 1] cut the terminal
    # refund of potential-based shaping (up to 2 * ball scale), so the
    # shaping stopped telescoping and changed what is optimal.
    index = (batch.record_rows, batch.record_steps)
    for buffer, values in (
        (rollout.observations, batch.observations),
        (rollout.actions, action), (rollout.logprobs, logprob),
        (rollout.acting_log_probabilities, log_probabilities),
        (rollout.rewards, batch.rewards), (rollout.terminals, batch.done),
        (rollout.values, value)):
      put(buffer, index, values, recording)
    return action

  def _capture(self, rows, observation_size):
    """Capture _act_and_store, with its transfers, for batches of `rows`."""
    self._staging = staging = _BatchStaging(rows, observation_size,
                                            self.device)
    self._uniform = torch.full((rows, self.acting_policy.choice_count), 0.5,
                               device=self.device)
    host = staging.host
    host.agent_rows[:] = np.arange(rows)
    spare = np.resize(self._block_rows([self.spare_block]), rows)
    host.start_rows[:] = host.pending_rows[:] = host.record_rows[:] = spare
    host.record_steps[:] = 0

    def run():
      staging.device_bytes.copy_(staging.host_bytes, non_blocking=True)
      with self.acting_policy.compiled_encoder(self.compile_encoder):
        action = self._act_and_store(staging.device, self._uniform)
      staging.actions.copy_(action, non_blocking=True)

    # Trying it out advances real matches' memory: put that back.
    memory = self.agent_h.clone(), self.agent_c.clone()
    # Graphs cannot be captured on the default stream.
    stream = self.acting_stream or torch.cuda.Stream(device=self.device)
    torch.cuda.current_stream().synchronize()
    with torch.cuda.stream(stream):
      for _ in range(3):
        run()
    stream.synchronize()
    self._graph = torch.cuda.CUDAGraph()
    with record_graph(self._graph, stream=stream):
      run()
    self.agent_h.copy_(memory[0])
    self.agent_c.copy_(memory[1])
    self._finished = torch.cuda.Event()
    batch = getattr(self.vecenv, 'batch', None)
    if batch is not None:
      # From here on recv() gathers straight into the pinned buffer.
      batch.update(observations=host.observations, rewards=host.rewards,
                   terminals=host.done)

  def _replay(self, o, r, d, agent_ids, matches, fresh, pending, recording):
    host = self._staging.host
    if o is not host.observations:
      host.observations[:] = np.asarray(o).reshape(host.observations.shape)
      host.rewards[:] = r
      host.done[:] = d
    spare = self.spare_block
    host.agent_rows[:] = agent_ids
    host.restart[:] = np.repeat(fresh, self.agents_per_env)
    host.start_rows[:] = self._block_rows(
        np.where(fresh, self.match_block[matches], spare))
    host.pending_rows[:] = self._block_rows(
        np.where(pending, self.pending_block[matches], spare))
    host.record_rows[:] = self._block_rows(
        np.where(recording, self.match_block[matches], spare))
    host.record_steps[:] = np.repeat(
        np.where(recording, self.match_step[matches], 0), self.agents_per_env)
    self._uniform.uniform_()
    self._graph.replay()
    self._finished.record()
    self._finished.synchronize()
    return self._staging.actions.numpy()


def published_weights(policy):
  """The (name, tensor) pairs the matches get to act with."""
  return [(name, value) for name, value in policy.state_dict().items()
          if value.is_floating_point()]


class ActorCollector:
  """Collects the segments of matches that act for themselves.

  The counterpart of SegmentCollector for match_actors.MatchActors, with the
  same segments, recurrent memory and boundary values, and the same data for
  PPO.  The matches play by themselves, so there is no batch to wait for and
  the GPU only trains.  Finished blocks are uploaded as they come; without a
  GPU they are trained on where they are.

  An epoch trains on one segment of every match.  `lag` is the share of its
  steps that the policy before the current one played.  When a central actor
  served matches that never waited, each was at its own point of a segment when
  new weights came, so about half the steps were older than the last update.
  Here every match takes new weights at a step of its own too (_turns), and
  waits for them there: what an epoch trains on does not depend on how fast
  anything runs, and most matches have steps to play during the update.  How
  old the data is matters: with nothing from before the last update the policy
  learns fastest at first and narrows down sooner; with one to two updates it
  took twice as many epochs to get going.

  BlockUpdate trains on the uploaded blocks where they are (CpuBlockUpdate on
  the matches' own): it takes them with claim_slots and gives them back with
  finish_update.
  """

  def __init__(self, vecenv, policy, rollout, horizon, device,
               carry_memory=False, overlap=False, on_batch=None, profile=None,
               lag=0.0):
    self.vecenv = vecenv
    self.policy = policy
    self.rollout = rollout
    self.horizon = int(horizon)
    self.device = torch.device(device)
    self.carry_memory = bool(carry_memory)
    self.overlap = bool(overlap)
    self._on_batch = on_batch or (lambda infos, steps: None)
    self._profile = profile or (lambda name: None)
    self.agents_per_env = vecenv.agents_per_match
    self.num_matches = self.blocks_per_epoch = vecenv.num_matches
    if (vecenv.horizon, vecenv.carry_memory) != (self.horizon,
                                                 self.carry_memory):
      raise ValueError('the matches play other segments than PPO trains on')
    rows = rollout.observations.shape[0]
    if rows != vecenv.num_agents:
      raise ValueError('one segment per agent makes {} rollout rows, not '
                       '{}'.format(vecenv.num_agents, rows))
    self.discarded_steps = self.dropped_segments = 0
    # `act` stays 0: the matches' own time is in vecenv.arrays.
    self.seconds = dict(batches=0, receive=0.0, act=0.0, book=0.0)
    vecenv.take_turns(self._turns(lag, self.num_matches, self.horizon))
    # Segments every match may have played so far, up to its turn.
    self._allowed = 0
    self._cuda = self.device.type == 'cuda'
    self._host = torch.from_numpy(vecenv.blocks)
    if self._cuda:
      status = torch.cuda.cudart().cudaHostRegister(
          self._host.data_ptr(), self._host.numel() * 4, 0)
      if int(status) != 0:
        raise RuntimeError('cannot pin the segment blocks: {}'.format(status))
      # Unpinned before the memory can be given to somebody else.
      weakref.finalize(self, torch.cuda.cudart().cudaHostUnregister,
                       self._host.data_ptr()).atexit = False
      self._upload_stream = torch.cuda.Stream(device=self.device)
      slots = 2 * self.blocks_per_epoch
      self.slots = torch.zeros(slots, self._host.shape[1], device=self.device)
      # Another stream fills them: not before they are zeroed.
      torch.cuda.current_stream().synchronize()
      self._free_slots = list(range(slots))
    else:
      self.slots = self._host
    self._finished = collections.deque()  # slots, the earliest first
    self._uploading = collections.deque()  # (event, host block)
    self._waiting = collections.deque()  # host blocks without a slot yet
    hidden = policy.hidden_size
    # Per buffer row: the actor's memory when that row's segment began.
    self.segment_h = torch.zeros(rows, hidden, device=self.device)
    self.segment_c = torch.zeros(rows, hidden, device=self.device)
    targets = dict(vars(rollout), start_h=self.segment_h,
                   start_c=self.segment_c,
                   log_probabilities=rollout.acting_log_probabilities)
    # (start, end, buffer) of every field of a block.
    self._fields, start = [], 0
    for name, shape in vecenv.fields:
      end = start + int(np.prod(shape))
      self._fields.append((name, start, end, targets[name]))
      start = end
    self._rows = torch.arange(rows, device=self.device)
    self._all_rows = torch.ones(rows, dtype=torch.bool, device=self.device)
    # The weights on their way to the matches.
    self._parameters = published_weights(policy)
    count = sum(value.numel() for _, value in self._parameters)
    self._flat_host = torch.zeros(count, pin_memory=self._cuda)
    self._named_arrays, start = [], 0
    for name, value in self._parameters:
      end = start + value.numel()
      self._named_arrays.append((name, self._flat_host[start:end].numpy()))
      start = end
    self._publishing = None
    if self.overlap:
      self._updater = concurrent.futures.ThreadPoolExecutor(
          1, thread_name_prefix='ppo-update')
    vecenv.allow(self._allowed)
    self.publish_weights()
    self._finish_publishing(wait=True)

  @staticmethod
  def _turns(lag, matches, horizon):
    """The step of its segments at which each match takes new weights: spread
    evenly, as widely as a mean of `lag` segments leaves room for."""
    if not 0 <= lag < 1:
      raise ValueError('the lag is a share of an epoch below 1, not {}: '
                       'matches a whole segment late would put two segments '
                       'of one match into an epoch'.format(lag))
    low, high = max(0.0, 2 * lag - 1), min(1.0, 2 * lag)
    share = (np.arange(matches) + 0.5) / matches
    turns = np.floor((low + (high - low) * share) * horizon).astype(np.int64)
    assert turns.max() < horizon
    return turns

  def publish_weights(self):
    """Send the policy's weights to the matches: starts the copy, a later
    poll finishes it (the update that comes next may then run meanwhile)."""
    with torch.no_grad():
      flat = torch.cat([value.detach().reshape(-1).float()
                        for _, value in self._parameters])
      self._flat_host.copy_(flat, non_blocking=self._cuda)
    self._publishing = torch.cuda.Event() if self._cuda else True
    if self._cuda:
      self._publishing.record()

  def _finish_publishing(self, wait=False):
    if self._publishing is None:
      return
    if self._cuda and not self._publishing.query():
      if not wait:
        return
      self._publishing.synchronize()
    self._publishing = None
    self._go_on(self._named_arrays)

  def _go_on(self, weights):
    """The matches go over to `weights` (named arrays), each at its turn, and
    may play another segment."""
    self.vecenv.publish(weights)
    self._allowed += 1
    self.vecenv.allow(self._allowed)

  def _poll(self):
    """Take in what the matches finished and keep them supplied."""
    self._finish_publishing()
    blocks, infos, steps = self.vecenv.poll()
    self.seconds['batches'] += len(blocks)
    if self._cuda:
      self._waiting.extend(blocks)
      self._upload()
    else:
      self._finished.extend(blocks)
    if steps or infos:
      self._on_batch(infos, steps)

  def _upload(self):
    """Start copying finished blocks to the GPU; those that are there can be
    played to again."""
    copied = []
    while self._uploading and self._uploading[0][0].query():
      copied.append(self._uploading.popleft()[1])
    while self._waiting and self._free_slots:
      block, slot = self._waiting.popleft(), self._free_slots.pop()
      with torch.cuda.stream(self._upload_stream):
        self.slots[slot].copy_(self._host[block], non_blocking=True)
        self._uploading.append((self._upload_stream.record_event(), block))
      self._finished.append(slot)
    if copied:
      self.vecenv.release(copied)

  def _free(self, slots):
    """What is in these slots was trained on."""
    if self._cuda:
      self._free_slots.extend(slots)
    else:
      self.vecenv.release(slots)

  def collect_epoch(self):
    """Wait until one epoch of segments is there."""
    self._profile('env')
    started = time.perf_counter()
    self._poll()
    while len(self._finished) < self.blocks_per_epoch:
      # A copy under way has to be noticed too.
      self.vecenv.wait(0.001 if self._uploading or self._publishing else 10)
      self._poll()
    self.seconds['receive'] += time.perf_counter() - started

  def collect_during_update(self, update):
    """Run `update()` (the PPO steps) to its end and return its result; then
    the matches get the new weights.  With overlap it runs on a thread of its
    own (see SegmentCollector), while this one looks after the matches."""
    if not self.overlap:
      result = update()
    else:
      main = torch.cuda.current_stream()

      def run():
        # Threads have their own current stream.
        with torch.cuda.stream(main):
          result = update()
          main.record_event().synchronize()
          return result

      pending = self._updater.submit(run)
      while not pending.done():
        self._poll()
        concurrent.futures.wait((pending,), timeout=0.001)
      result = pending.result()
    self._finish_publishing(wait=True)
    self.publish_weights()
    return result

  @property
  def ready(self):
    """Whether one epoch of segments is there."""
    return len(self._finished) >= self.blocks_per_epoch

  def claim_slots(self):
    """Take one epoch of segments, the earliest finished: their rows in
    `slots`."""
    if self._cuda:
      torch.cuda.current_stream().wait_stream(self._upload_stream)
    return [self._finished.popleft() for _ in range(self.blocks_per_epoch)]

  def collect_until(self, done, meanwhile):
    """Look after the matches until done(), calling meanwhile() now and
    then."""
    while not done():
      self._poll()
      meanwhile()
      # A GPU cannot wake anybody (CpuBlockUpdate does).
      self.vecenv.wait(0.0003 if self._cuda else 0.1)

  def finish_update(self, slots, weights):
    """After an update on `slots`: they are free again, and the matches act
    with `weights` (named arrays) from now on."""
    self._free(slots)
    self._go_on(weights)
    self._poll()

  def claim_training_rows(self):
    """Move one epoch of segments, the earliest finished, to the rollout
    buffers; returns their rows and a mask of them: all."""
    slots = self.claim_slots()
    index = torch.as_tensor(slots, device=self.device)
    for name, start, end, target in self._fields:
      part = self.slots[:, start:end].index_select(0, index)
      if name == 'actions':
        part = part.view(torch.int32)
      target.copy_(part.view(target.shape))
    if self._cuda:
      # Later uploads may write to these slots.
      self._upload_stream.wait_stream(torch.cuda.current_stream())
    self._free(slots)
    self._poll()
    return self._rows, self._all_rows

  def starting_memory(self, index):
    """The window-forward state that starts buffer rows `index` as collected
    (SegmentCollector.starting_memory)."""
    if not self.carry_memory:
      return {}
    return {'done': self.rollout.terminals[index],
            'lstm_h': self.segment_h[index], 'lstm_c': self.segment_c[index]}


class PpoUpdate:
  """PPO steps over the trainable rows of a rollout, eager or as a CUDA graph.

  update() stages the epoch's values, advantages, returns and trainable mask
  and takes update_epochs steps, each over the whole rollout (~1000 segments
  at 46 matches, ~0.6 GB of activations), so update_epochs is exactly the
  number of optimizer steps per rollout.  Rows and steps that are not
  trainable are masked out of every loss.  `starting_memory(index)` gives
  the state each row's segment started from (empty when memory restarts at
  every segment).

  With graph, the step is a captured CUDA graph replayed update_epochs
  times.  The main thread also serves the environments while the update
  runs; launching every kernel from Python kept it busy ~40 ms per epoch
  (collection fell from ~280k to ~140k steps/s), and capturing a new graph
  each rollout still cost ~30 ms.  So the graph reads its rows and episode
  layout from fixed buffers, and the layout has a fixed capacity per step
  (episode_pieces pads it exactly): each rollout copies its layout in and
  replays.  The graph is captured again only when a rollout needs more
  slots than the capacity, or leaves over half of it unused.  Capturing does
  not execute, so the very first step runs eagerly to create Adam's state
  first.  The optimizer must then be capturable, with its learning rate in
  a GPU tensor (set_learning_rate fills it in place).

  The loss is Eq. 6 of Sokota, Vinitsky et al., "Scalable Decision Making
  for Games of Imperfect Information" (arXiv 2511.07312): the clipped
  surrogate (plus the value loss and the optional --ent-coef bonus)
  + past_kl_coef * KL(pi || pi_data) + alpha_t * KL(pi || uniform), both
  KLs reverse (taken from the policy being trained).  pi_data is the
  distribution each stored action was sampled from (the rollout's
  acting_log_probabilities), so the past KL anchors every step of the
  update to the policy that collected the data.  The uniform KL equals
  log(actions) - entropy, an entropy bonus whose weight alpha_t =
  uniform_kl_base_coef / t**uniform_kl_power falls with t, the number of
  updates (training iterations) so far, counting the current one.  The
  weight lives in a tensor filled in place before each update, so a
  captured step reads the current value as the learning rate does.

  For the entity policy on a GPU, compile_encoder replaces forward, loss and
  backward by the kernels of ppo_kernels.  They need no episode layout, so
  their graph holds all steps of an update, is captured once and is launched
  once per rollout.
  """

  # Loss statistics accumulated on the GPU inside the step and read back
  # once, when the epoch is logged.
  LOSS_NAMES = ('policy_loss', 'value_loss', 'entropy', 'gradient_norm',
                'old_approx_kl', 'approx_kl', 'clipfrac', 'importance',
                'minibatch_transitions', 'past_kl', 'uniform_kl')

  def __init__(self, policy, optimizer, rollout, config, graph=False,
               starting_memory=None, capture_policy=None,
               compile_encoder=False):
    self.compile_encoder = bool(compile_encoder)
    self.policy = policy
    self.optimizer = optimizer
    self.rollout = rollout
    self.config = config
    self.graph = bool(graph)
    self._starting_memory = starting_memory or (lambda index: {})
    # The graph captures the uncompiled module (torch.compile adds nothing
    # inside a CUDA graph and does not capture cleanly).
    self._capture_policy = capture_policy or policy
    self.optimizer_steps = 0
    self.captures = 0
    self.last_minibatches = 1
    # Updates so far (the KL anneal's t) and the uniform-KL weight they set.
    self.updates = 0
    self.uniform_kl_weight = 0.0
    self.totals = None
    self._epoch_values = None
    self._update_graph = None
    self._update_pool = None
    self._update_capacity = None
    self._launched = torch.cuda.Event() if self.graph else None
    self._gradients = None
    if (self.compile_encoder and rollout.observations.is_cuda and
        ppo_kernels.supports(self._capture_policy)):
      assert ppo_kernels._STATISTICS == len(self.LOSS_NAMES)
      self._gradients = ppo_kernels.PpoGradients(
          self._capture_policy, rollout, config)

  def update(self, rows, values, advantages, returns, trainable):
    """Train on buffer rows `rows`; returns the loss totals (LOSS_NAMES),
    summed over all update_epochs * num_minibatches optimizer steps.  Each
    call is one training iteration of the uniform-KL anneal."""
    self._begin()
    self._stage(values, advantages, returns, trainable)
    epochs = int(self.config['update_epochs'])
    requested_mb = max(1, int(self.config.get('num_minibatches', 1)))
    num_rows = int(rows.numel())
    mb_count = min(requested_mb, max(1, num_rows))
    self.last_minibatches = mb_count
    if self._gradients is not None:
      self._update_fused(self._minibatches(rows, mb_count, epochs, True))
      return self.totals.clone()
    if mb_count == 1:
      reset = self._capture_policy.reset_flags(
          self.rollout.observations[rows], self.rollout.terminals[rows])
      if not self.graph:
        pieces = episode_pieces(reset)
        for _ in range(epochs):
          self._step(self.policy, rows, pieces)
        return self.totals.clone()
      needed = episode_batch_sizes(reset)
      capacity = self._update_capacity
      if (self._update_graph is None or
          rows.numel() != self._update_rows.numel() or
          bool((needed > capacity).any()) or
          2 * int(needed.sum()) < int(capacity.sum())):
        capacity = (torch.ceil(needed * 1.25 / 64) * 64).long().clamp_min(64)
        self._capture(rows, episode_pieces(reset, capacity))
        first = self._warmup_steps
      else:
        order, inverse, _ = episode_pieces(reset, capacity)
        self._update_rows.copy_(rows)
        self._update_order.copy_(order)
        self._update_inverse.copy_(inverse)
        first = 0
      for _ in range(first, epochs):
        self._launch()
      return self.totals.clone()

    # Shuffled minibatches of segments per epoch.
    schedule = []
    for mb_rows in self._minibatches(rows, mb_count, epochs, self.graph):
      reset = self._capture_policy.reset_flags(
          self.rollout.observations[mb_rows], self.rollout.terminals[mb_rows])
      schedule.append((mb_rows, reset))
    if not self.graph:
      for mb_rows, reset in schedule:
        self._step(self.policy, mb_rows, episode_pieces(reset))
      return self.totals.clone()
    peak_needed = torch.stack(
        [episode_batch_sizes(reset) for _, reset in schedule]).max(dim=0).values
    capacity = self._update_capacity
    first_rows, first_reset = schedule[0]
    if (self._update_graph is None or
        first_rows.numel() != self._update_rows.numel() or
        bool((peak_needed > capacity).any()) or
        2 * int(peak_needed.sum()) < int(capacity.sum())):
      capacity = (torch.ceil(peak_needed * 1.25 / 64) * 64).long().clamp_min(64)
      self._capture(first_rows, episode_pieces(first_reset, capacity))
      first = self._warmup_steps
    else:
      first = 0
    # Laid out before the first launch: uploading the capacity while a step
    # runs would wait for it, holding up the collector (see _launch).
    prepared = [(mb_rows, *episode_pieces(reset, capacity)[:2])
                for mb_rows, reset in schedule[first:]]
    for mb_rows, order, inverse in prepared:
      self._update_rows.copy_(mb_rows)
      self._update_order.copy_(order)
      self._update_inverse.copy_(inverse)
      self._launch()
    return self.totals.clone()

  def _begin(self):
    """Count an update and set the uniform KL's weight for it."""
    self.updates += 1
    self.uniform_kl_weight = max(
        float(self.config.get('uniform_kl_min_coef', 0.0)),
        self.config['uniform_kl_base_coef'] /
        self.updates ** self.config['uniform_kl_power'])

  @staticmethod
  def _minibatches(rows, count, epochs, even):
    """The rows of each optimizer step: every epoch shuffles the segments and
    cuts them into `count` parts, with `even` all of one size."""
    if count == 1:
      return [rows] * epochs
    size, result = len(rows) // count, []
    for _ in range(epochs):
      perm = rows[torch.randperm(len(rows), device=rows.device)]
      result.extend(perm[:size * count].view(count, size) if even
                    else torch.tensor_split(perm, count))
    return result

  def _update_fused(self, minibatches):
    """All steps of an update on ppo_kernels."""
    minibatches = torch.stack(minibatches)
    if not self.graph:
      self._fused_steps(minibatches)
    elif (self._update_graph is None or
          minibatches.shape != self._update_rows.shape):
      # Creates Adam's state, which must not happen in a capture.
      self._fused_steps(minibatches)
      self._update_rows = minibatches.clone()
      if self._update_pool is None:
        self._update_pool = torch.cuda.graph_pool_handle()
      graph = torch.cuda.CUDAGraph()
      with record_graph(graph, self.optimizer, pool=self._update_pool):
        self._fused_steps(self._update_rows)
      self._update_graph = graph
      self.captures += 1
    else:
      self._update_rows.copy_(minibatches)
      # Not before the last one is done (_launch).
      self._launched.synchronize()
      self._update_graph.replay()
      self._launched.record()
    self.optimizer_steps += len(minibatches)

  def _fused_steps(self, minibatches):
    parameters = list(self._capture_policy.parameters())
    for index in minibatches:
      self.optimizer.zero_grad(set_to_none=True)
      memory = self._starting_memory(index)
      statistics = self._gradients(
          self._epoch, index, memory.get('lstm_h'), memory.get('lstm_c'),
          self._uniform_kl_weight)
      norm = torch.nn.utils.clip_grad_norm_(
          parameters, self.config['max_grad_norm'])
      self.optimizer.step()
      statistics[self.LOSS_NAMES.index('gradient_norm')] = norm
      self.totals += statistics

  def _launch(self):
    """Replay the captured step once the step before it has finished.

    A graph cannot run twice at once: launched again too early, the driver
    waits for it inside the launch, holding a lock that every other thread's
    launches need, so the collector's acting would stand still meanwhile.
    """
    self._launched.synchronize()
    self._update_graph.replay()
    self._launched.record()
    self.optimizer_steps += 1

  def _stage(self, values, advantages, returns, trainable):
    """Copy the epoch into fixed buffers, which a captured step reads."""
    if self._epoch_values is None:
      self._epoch_values = torch.zeros_like(values)
      self._epoch_advantages = torch.zeros_like(values)
      self._epoch_returns = torch.zeros_like(values)
      self._epoch_weight = torch.zeros_like(values)
      self._uniform_kl_weight = torch.zeros((), device=values.device)
      self.totals = torch.zeros(len(self.LOSS_NAMES), device=values.device)
      if self._gradients is not None:
        self._epoch = SimpleNamespace(
            values=self._epoch_values, advantages=self._epoch_advantages,
            returns=self._epoch_returns, weight=self._epoch_weight,
            starts=torch.zeros_like(values, dtype=torch.bool))
    if self._gradients is not None:
      self._epoch.starts.copy_(self._capture_policy.reset_flags(
          self.rollout.observations, self.rollout.terminals))
    self._epoch_values.copy_(values)
    self._epoch_advantages.copy_(advantages)
    self._epoch_returns.copy_(returns)
    self._epoch_weight.copy_(trainable)
    self._uniform_kl_weight.fill_(self.uniform_kl_weight)
    self.totals.zero_()

  def _step(self, policy, index, pieces):
    """One PPO gradient step on the segments in `index`.

    Forward (BPTT over whole segments, using the precomputed episode_pieces
    layout of those segments), masked PPO and KL losses, backward, gradient
    clip, Adam.
    """
    config = self.config
    rollout = self.rollout
    clip = config['clip_coef']
    mask = self._epoch_weight[index]
    count = mask.sum()
    denominator = count.clamp_min(1)

    def masked_mean(values):
      return (values * mask).sum() / denominator

    # The backward pass of what was compiled is compiled with it.
    with self._capture_policy.compiled_encoder(self.compile_encoder):
      scores, new_values = policy(
          rollout.observations[index],
          {'episode_pieces': pieces, 'choices': True,
           **self._starting_memory(index)})
    # A factored action's direction and button are independent: their joint
    # log-probability, entropy and KL are the sums of their own.
    split = self._capture_policy.split_choices
    new_logprobs = entropy = past_kl = 0
    for logits, acting, taken in zip(
        split(scores.float()),
        split(rollout.acting_log_probabilities[index].flatten(0, 1)),
        self._capture_policy.split_actions(
            rollout.actions[index].flatten().long())):
      log_policy = torch.log_softmax(logits, dim=-1)
      probabilities = log_policy.exp()
      new_logprobs = new_logprobs + log_policy.gather(1, taken[:, None])
      entropy = entropy - (probabilities * log_policy).sum(-1)
      past_kl = past_kl + (probabilities * (log_policy - acting)).sum(-1)
    new_logprobs = new_logprobs.view(mask.shape)
    entropy = entropy.view(mask.shape)
    past_kl = past_kl.view(mask.shape)
    uniform_kl = math.log(self._capture_policy.action_count) - entropy
    old_values = self._epoch_values[index]
    mb_returns = self._epoch_returns[index]
    log_ratio = new_logprobs - rollout.logprobs[index]
    ratio = log_ratio.exp()

    mb_advantages = self._epoch_advantages[index].float()
    advantage_mean = masked_mean(mb_advantages)
    advantage_std = masked_mean(
        (mb_advantages - advantage_mean).square()).sqrt().clamp_min(1e-8)
    mb_advantages = (mb_advantages - advantage_mean) / advantage_std
    policy_loss = masked_mean(torch.max(
        -mb_advantages * ratio,
        -mb_advantages * ratio.clamp(1 - clip, 1 + clip)))
    clipped_values = old_values + (new_values - old_values).clamp(
        -config['vf_clip_coef'], config['vf_clip_coef'])
    value_loss = 0.5 * masked_mean(torch.max(
        (new_values - mb_returns) ** 2,
        (clipped_values - mb_returns) ** 2))
    entropy_loss = masked_mean(entropy)
    past_kl = masked_mean(past_kl)
    uniform_kl = masked_mean(uniform_kl)
    loss = (policy_loss + config['vf_coef'] * value_loss -
            config['ent_coef'] * entropy_loss +
            config['past_kl_coef'] * past_kl +
            self._uniform_kl_weight * uniform_kl)

    self.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), config['max_grad_norm'])
    self.optimizer.step()
    self.optimizer_steps += 1

    with torch.no_grad():
      self.totals += torch.stack((
          policy_loss, value_loss, entropy_loss, gradient_norm,
          masked_mean(-log_ratio),
          masked_mean((ratio - 1) - log_ratio),
          masked_mean(((ratio - 1).abs() > clip).float()),
          masked_mean(ratio),
          count, past_kl, uniform_kl)).detach()

  def _capture(self, rows, pieces):
    """Capture one PPO step reading the fixed update buffers.

    The very first capture is preceded by one real, eager step (on a side
    stream) so Adam's state and the cuBLAS/cuDNN workspaces exist; that
    step counts as the rollout's first (_warmup_steps).  Later captures
    reuse the same memory pool.
    """
    policy = self._capture_policy
    order, inverse, capacity = pieces
    self._update_rows = rows.clone()
    self._update_order = order.clone()
    self._update_inverse = inverse.clone()
    self._update_capacity = capacity
    static = (self._update_order, self._update_inverse, capacity)
    self._warmup_steps = 0
    if self._update_pool is None:
      side = torch.cuda.Stream()
      side.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(side):
        self._step(policy, self._update_rows, static)
      torch.cuda.current_stream().wait_stream(side)
      self._update_pool = torch.cuda.graph_pool_handle()
      self._warmup_steps = 1
    # Gradients are allocated inside the graph's pool during capture.
    self.optimizer.zero_grad(set_to_none=True)
    # The previous graph stays alive until the new one is captured.  It is
    # the pool's only user: dropping it first leaves the pool registered
    # with no users, and PyTorch 2.5 asserts (use_count > 0) when the next
    # capture joins it, which killed every run at its first recapture.
    previous = self._update_graph
    graph = torch.cuda.CUDAGraph()
    steps = self.optimizer_steps
    with record_graph(graph, self.optimizer, pool=self._update_pool):
      self._step(policy, self._update_rows, static)
    self.optimizer_steps = steps
    self._update_graph = graph
    del previous
    self.captures += 1


class GpuTurn:
  """One update at a time on a GPU that several trainers share.

  A GPU divides its time among processes in slices, so four updates at once
  all end when the last one does (50 ms with four trainers on an L40S); one
  after the other each takes the 18 ms it needs, and its matches get their
  weights that much sooner (+21% steps per second for the four).  The turn is
  a lock on a file named after the GPU, which a trainer that dies gives back.
  """

  def __init__(self, device):
    path = '/dev/shm/football-gpu-turn-{}-{}'.format(
        os.getuid(), torch.cuda.get_device_properties(device).uuid)
    self._file = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    weakref.finalize(self, os.close, self._file).atexit = False

  def take(self):
    fcntl.flock(self._file, fcntl.LOCK_EX)

  def give_back(self):
    fcntl.flock(self._file, fcntl.LOCK_UN)


class BlockUpdate:
  """PpoUpdate on ActorCollector's blocks where they were uploaded, all of an
  epoch's GPU work in one launch.

  The CUDA graph reads the segments out of the blocks (BlockReader), takes
  all PPO steps and puts the new weights and the loss totals in one buffer.
  The host only draws the minibatches.  There are two such graphs, taking
  turns: the next update can then be launched while one is running (one graph
  cannot run twice at once), and the GPU goes from one to the other without
  waiting for the host.
  """

  def __init__(self, ppo, collector, rollout, config):
    self.ppo, self.collector = ppo, collector
    policy = ppo._capture_policy
    self.reader = rollout_kernels.BlockReader(
        collector.vecenv.fields, collector.blocks_per_epoch, rollout,
        (collector.segment_h, collector.segment_c), policy.normalizer,
        config['gamma'], config['gae_lambda'])
    device = collector.device
    self.epoch = self.reader.epoch
    self.rows, self.blocks = self.reader.rows, collector.blocks_per_epoch
    self.epochs = int(config['update_epochs'])
    self.minibatches = min(self.rows,
                           max(1, int(config.get('num_minibatches', 1))))
    ppo.last_minibatches = self.minibatches
    ppo.totals = torch.zeros(len(PpoUpdate.LOSS_NAMES), device=device)
    ppo._epoch = self.epoch
    ppo._uniform_kl_weight = torch.zeros((), device=device)
    weights = published_weights(policy)
    self._results = [value for _, value in weights] + [ppo.totals]
    sizes = [value.numel() for value in self._results] + [1]
    steps = self.epochs * self.minibatches
    size = self.rows // self.minibatches
    self._stream = torch.cuda.Stream(device=device)
    self._logging_stream = torch.cuda.Stream(device=device)
    # Held while updates are under way.
    self._gpu, self._under_way = GpuTurn(device), 0
    self._turns, self._turn, self._ran = [], 0, False
    for _ in range(2):
      turn = SimpleNamespace(graph=None)
      # The blocks of the epoch, then the rows of every minibatch; the
      # learning rate and the uniform KL's weight.
      turn.numbers = torch.zeros(self.blocks + steps * size,
                                 dtype=torch.int64, device=device)
      turn.rates = torch.zeros(2, device=device)
      turn.results = torch.zeros(sum(sizes), device=device)
      turn.host_numbers, turn.host_rates, turn.host_results = (
          torch.zeros_like(value, device='cpu', pin_memory=True)
          for value in (turn.numbers, turn.rates, turn.results))
      parts = [part.numpy() for part in turn.host_results.split(sizes)]
      turn.weights = [(name, part)
                      for (name, _), part in zip(weights, parts)]
      turn.totals, turn.played = parts[-2:]
      self._turns.append(turn)
    # Other streams fill these buffers: not before they are zeroed.
    torch.cuda.current_stream().synchronize()

  def launch(self, learning_rate):
    """Start an update on the next epoch of segments, behind the one that is
    running, if one is.  Returns what finish() takes."""
    ppo, turn = self.ppo, self._turns[self._turn]
    if not self._under_way:
      self._gpu.take()
    self._under_way += 1
    assert self._under_way <= len(self._turns), 'every graph is in use'
    ppo._begin()
    slots = self.collector.claim_slots()
    size = self.rows // self.minibatches
    order = [torch.randperm(self.rows)[:size * self.minibatches]
             for _ in range(self.epochs)]
    turn.host_numbers.copy_(torch.cat([torch.tensor(slots), *order]))
    turn.host_rates[0] = learning_rate
    turn.host_rates[1] = ppo.uniform_kl_weight
    main = torch.cuda.current_stream()
    with torch.cuda.stream(self._stream):
      turn.numbers.copy_(turn.host_numbers, non_blocking=True)
      turn.rates.copy_(turn.host_rates, non_blocking=True)
    main.wait_stream(self._stream)
    if not (ppo.graph and self._ran):
      # The first run creates Adam's state and the libraries' workspaces,
      # which must not happen in a capture.
      self._run(turn)
      self._ran = True
    else:
      if turn.graph is None:
        self._capture(turn)
      turn.graph.replay()
    self._stream.wait_stream(main)
    with torch.cuda.stream(self._stream):
      turn.host_results.copy_(turn.results, non_blocking=True)
    self._turn = 1 - self._turn
    ppo.optimizer_steps += self.epochs * self.minibatches
    return SimpleNamespace(
        slots=slots, turn=turn, done=self._stream.record_event(),
        learning_rate=learning_rate, uniform_kl_weight=ppo.uniform_kl_weight,
        optimizer_steps=ppo.optimizer_steps)

  def _capture(self, turn):
    ppo = self.ppo
    if ppo._update_pool is None:
      ppo._update_pool = torch.cuda.graph_pool_handle()
    turn.graph = torch.cuda.CUDAGraph()
    with record_graph(turn.graph, ppo.optimizer, pool=ppo._update_pool):
      self._run(turn)
    ppo.captures += 1

  def _run(self, turn):
    ppo = self.ppo
    set_learning_rate(ppo.optimizer, turn.rates[0])
    ppo._uniform_kl_weight.copy_(turn.rates[1])
    played = self.reader(self.collector.slots, turn.numbers[:self.blocks])
    ppo.totals.zero_()
    ppo._fused_steps(turn.numbers[self.blocks:].view(
        self.epochs * self.minibatches, -1))
    with torch.no_grad():
      torch.cat([value.reshape(-1) for value in (*self._results, played)],
                out=turn.results)

  def scores(self, index):
    """The policy's scores of every choice and its values, over the segments
    `index` of the epoch launched last."""
    memory = self.ppo._starting_memory(index)
    outputs = self.ppo._gradients.forward(
        self.epoch, index, memory.get('lstm_h'), memory.get('lstm_c'))
    return outputs[..., :-1], outputs[..., -1]

  def follow(self, update, function):
    """Have function() run right behind `update`, which is done when it is:
    until then nothing may overwrite the segments function() reads."""
    update.diagnostics = function()
    self._stream.wait_stream(torch.cuda.current_stream())
    update.done = self._stream.record_event()

  def side_stream(self):
    """Context in which reading from the GPU does not wait for updates."""
    return torch.cuda.stream(self._logging_stream)

  def finish(self, update):
    """After update.done: the matches get the weights.  Returns the loss
    totals (LOSS_NAMES) and the number of steps the learner had played."""
    update.done.synchronize()
    self._under_way -= 1
    if not self._under_way:
      self._gpu.give_back()
    totals, played = update.turn.totals.copy(), int(update.turn.played[0])
    self.collector.finish_update(update.slots, update.turn.weights)
    if played == 0:
      raise RuntimeError('rollout contains no controlled agents')
    return totals, played


class CpuBlockUpdate:
  """BlockUpdate without a GPU (cpu_ppo.CpuPpo): updates run one after the
  other on a thread of their own, which has `threads` CPU cores work on them
  (0: all this process may use).  The matches play on meanwhile."""

  def __init__(self, ppo, collector, rollout, config, threads=0):
    self.ppo, self.collector, self.rollout = ppo, collector, rollout
    policy = ppo._capture_policy
    self.trainer = cpu_ppo.CpuPpo(
        policy, ppo.optimizer, collector.vecenv.fields,
        collector.blocks_per_epoch, config,
        threads or len(os.sched_getaffinity(0)))
    self.epoch, self.rows = self.trainer.epoch, self.trainer.rows
    self.epochs = int(config['update_epochs'])
    self.minibatches = min(self.rows,
                           max(1, int(config.get('num_minibatches', 1))))
    ppo.last_minibatches = self.minibatches
    assert (cpu_ppo.libgame.ENTITY_TRAINER_STATISTICS ==
            len(PpoUpdate.LOSS_NAMES))
    # Copies of the new weights for the matches, in turns: the next update may
    # be working on the policy's.
    self._weights = published_weights(policy)
    self._copies = collections.deque(
        [(name, np.empty(value.numel(), np.float32))
         for name, value in self._weights] for _ in range(2))
    self._queue = concurrent.futures.ThreadPoolExecutor(
        1, thread_name_prefix='ppo-update')

  def launch(self, learning_rate):
    """BlockUpdate.launch."""
    ppo = self.ppo
    ppo._begin()
    set_learning_rate(ppo.optimizer, learning_rate)
    size = self.rows // self.minibatches
    segments = torch.cat(
        [torch.randperm(self.rows)[:size * self.minibatches]
         for _ in range(self.epochs)]).view(-1, size).numpy()
    ppo.optimizer_steps += len(segments)
    self._copies.rotate()
    update = SimpleNamespace(
        slots=self.collector.claim_slots(), segments=segments,
        weights=self._copies[0], learning_rate=learning_rate,
        uniform_kl_weight=ppo.uniform_kl_weight,
        optimizer_steps=ppo.optimizer_steps)
    self._submit(update, lambda: self._run(update))
    return update

  def _submit(self, update, function):
    job = self._queue.submit(function)
    job.add_done_callback(lambda _: self.collector.vecenv.nudge())
    update.done = SimpleNamespace(query=job.done, synchronize=job.result)

  def _run(self, update):
    update.played = self.trainer.read(self.collector.vecenv.blocks,
                                      update.slots)
    if update.played:
      update.totals = self.trainer.update(
          update.segments, update.learning_rate, update.uniform_kl_weight)
    for (_, copy), (_, value) in zip(update.weights, self._weights):
      copy[:] = value.numpy().reshape(-1)

  def follow(self, update, function):
    """BlockUpdate.follow; the update is done when function() is."""
    def run():
      # Of what the epoch's log is made of, all that is not in `epoch`.
      fields = self.collector.vecenv.fields
      blocks = [match_actors._block_views(self.collector.vecenv.blocks[slot],
                                          fields) for slot in update.slots]
      for name in ('actions', 'rewards'):
        np.concatenate([block[name] for block in blocks],
                       out=getattr(self.rollout, name).numpy())
      update.diagnostics = function()

    first = update.done
    self._submit(update, lambda: (first.synchronize(), run()))

  def scores(self, index):
    """BlockUpdate.scores; only to be called by what follows an update."""
    outputs = self.trainer.scores(index.numpy())
    return outputs[..., :-1], outputs[..., -1]

  @staticmethod
  def side_stream():
    return contextlib.nullcontext()

  def finish(self, update):
    """BlockUpdate.finish."""
    update.done.synchronize()
    self.collector.finish_update(update.slots, update.weights)
    if update.played == 0:
      raise RuntimeError('rollout contains no controlled agents')
    return update.totals, update.played


class FootballPuffeRL(pufferl.PuffeRL):
  """PPO self-play: a SegmentCollector feeds a PpoUpdate.

  PuffeRL owns the rollout buffers, the optimizer, logging and checkpoints;
  the collector fills the buffers from matches running at their own pace
  (the vecenv must be asynchronous), and the update trains on the rows the
  learner actually played.
  """

  def __init__(self, config, vecenv, policy, logger=None,
               log_interval_seconds=1.0, overlap_collection=False,
               graph_actor=False, graph_update=False, carry_memory=False,
               compile_encoder=False, acting_lag=0.0, update_threads=0):
    acts_itself = isinstance(vecenv, match_actors.MatchActors)
    if acts_itself:
      # One segment per agent; the collector has room for the others.
      config = dict(config, batch_size=(vecenv.num_agents *
                                        config['bptt_horizon']))
    elif graph_actor and torch.device(config['device']).type == 'cuda':
      # One more match's segments: the collector's spare block.
      config = dict(config, batch_size=config['batch_size'] + (
          vecenv.driver_env.num_agents * config['bptt_horizon']))
    super().__init__(config, vecenv, policy, logger=logger)
    # What the policy chooses among (power kicks and 16 directions add to
    # the 19 default actions; factored actions are direction and button
    # pairs), for the per-action logs.
    self.action_layout = kick_hold.layout(vecenv.single_action_space.n)
    self.action_names = self.action_layout.log_names
    if not getattr(vecenv, 'is_async', False):
      raise ValueError('FootballPuffeRL collects asynchronously; build the '
                       'vecenv with async_batch_workers')
    cuda = torch.device(config['device']).type == 'cuda'
    # PufferLib's epoch-based scheduler is unused: train() sets the rate from
    # training progress (see cosine_learning_rate).  A captured update
    # replays Adam as recorded, so Adam keeps its step count on the GPU
    # (capturable) and the learning rate lives in a GPU tensor that
    # set_learning_rate fills in place.
    graph_update = bool(graph_update and cuda)
    if graph_update:
      self.optimizer = torch.optim.Adam(
          self.uncompiled_policy.parameters(),
          lr=torch.tensor(float(config['learning_rate']),
                          device=config['device']),
          betas=(config['adam_beta1'], config['adam_beta2']),
          eps=config['adam_eps'], capturable=True, fused=True)
    # The ADR randomizer that records probe results (set by main).
    self.adr = None
    self.acting_log_probabilities = torch.zeros(
        *self.logprobs.shape, self.uncompiled_policy.choice_count,
        device=self.logprobs.device)
    # One-step boundary bootstrap buffers: reward, terminal and value from
    # the step immediately after each segment's horizon - 1 action.
    segments = self.values.shape[0]
    self.bootstrap_values = torch.zeros(
        segments, dtype=self.values.dtype, device=self.values.device)
    self.bootstrap_rewards = torch.zeros(
        segments, dtype=self.rewards.dtype, device=self.rewards.device)
    self.bootstrap_terminals = torch.zeros(
        segments, dtype=self.terminals.dtype, device=self.terminals.device)
    # PuffeRL's rollout buffers, all the collector and the update share.
    rollout = SimpleNamespace(
        observations=self.observations, actions=self.actions,
        logprobs=self.logprobs,
        acting_log_probabilities=self.acting_log_probabilities,
        rewards=self.rewards, terminals=self.terminals, values=self.values,
        bootstrap_values=self.bootstrap_values,
        bootstrap_rewards=self.bootstrap_rewards,
        bootstrap_terminals=self.bootstrap_terminals)
    shared = dict(
        carry_memory=carry_memory, overlap=overlap_collection and cuda,
        on_batch=self._record_batch,
        profile=lambda name: self.profile(name, self.epoch))
    if acts_itself:
      self.collector = ActorCollector(
          vecenv, self.uncompiled_policy, rollout, config['bptt_horizon'],
          config['device'], lag=acting_lag, **shared)
    else:
      self.collector = SegmentCollector(
          vecenv, self.uncompiled_policy, rollout, config['bptt_horizon'],
          config['device'], graph_actor=graph_actor and cuda,
          amp_context=lambda: self.amp_context,
          compile_encoder=compile_encoder and cuda, **shared)
    self.ppo = PpoUpdate(
        self.policy, self.optimizer, rollout, config, graph=graph_update,
        starting_memory=self.collector.starting_memory,
        capture_policy=self.uncompiled_policy,
        compile_encoder=compile_encoder and cuda)
    self.block_update = None
    if acts_itself and self.ppo._gradients is not None and shared['overlap']:
      self.block_update = BlockUpdate(self.ppo, self.collector, rollout, config)
    elif (acts_itself and not cuda and compile_encoder and
          cpu_ppo.supports(self.uncompiled_policy, config['bptt_horizon'])):
      self.block_update = CpuBlockUpdate(
          self.ppo, self.collector, rollout, config, threads=update_threads)
    # An update launched before its epoch began (_launch_ahead).
    self._launched = None
    # Whether something outside train() reads the policy before an epoch (set
    # by main); then no update may be under way.
    self.reads_policy = lambda epoch: False
    self.active_steps = 0
    self.last_active_steps = 0
    self.last_active_log_time = time.time()
    self.evaluation_metrics = {}
    # Diagnostics are only computed on epochs that are logged, so this also
    # sets how often the trainer pays for them.
    self.log_interval_seconds = float(log_interval_seconds)
    # When the last epoch to be logged was launched.
    self._logged_at = self.last_log_time
    self.fetch_drill_stats = FetchDrillStats()
    self.outcome_stats = OutcomeStats()
    # The pool snapshots that defended probes (ADR_PROBE_OPPONENT=newest).
    self._probe_opponents = []
    self._touches = []

  def _record_batch(self, infos, steps):
    """Count a collected batch's agent steps; log its finished episodes."""
    self.global_step += steps
    if self.adr is not None:
      record_adr_probes(self.adr, infos)
    self.fetch_drill_stats.add(infos)
    self.outcome_stats.add(infos)
    for info in infos:
      if 'touches' in info:
        self._touches.append(float(info['touches']))
      if 'probe_opponent' in info:
        self._probe_opponents.append(float(info['probe_opponent']))
    for i in infos:
      for k, v in pufferlib.unroll_nested_dict(i):
        if isinstance(v, np.ndarray):
          v = v.tolist()
        elif isinstance(v, (list, tuple)):
          self.stats[k].extend(v)
        else:
          self.stats[k].append(v)

  def take_touches_per_episode(self):
    """Mean paid touches per finished episode since the last call (NaN
    before any); starts over."""
    touches, self._touches = self._touches, []
    return float(np.mean(touches)) if touches else float('nan')

  def take_probe_opponents(self):
    """The pool snapshots that defended probes since the last call
    (probe_opponent, ADR_PROBE_OPPONENT=newest): how many probes, the mean
    and lowest snapshot index; {} without any.  Starts over."""
    opponents, self._probe_opponents = self._probe_opponents, []
    if not opponents:
      return {}
    return {'probe/opponent_probes': float(len(opponents)),
            'probe/opponent_mean': float(np.mean(opponents)),
            'probe/opponent_min': float(np.min(opponents))}

  def evaluate(self):
    profile = self.profile
    profile('eval', self.epoch)
    profile('eval_misc', self.epoch, nest=True)
    if self._launched is None:
      self.collector.collect_epoch()
    profile.end()
    return self.stats

  def train(self):
    if self.block_update is not None:
      return self._train_on_blocks()
    profile = self.profile
    epoch = self.epoch
    profile('train', epoch)
    profile('train_misc', epoch, nest=True)
    config = self.config
    collector = self.collector
    done_training, log_epoch = self._schedule()
    # Before any buffer read: waits for the actor's stream.
    rows, training_rows = collector.claim_training_rows()

    rollout_values = self.values.clone()
    advantages, returns, valid = generalized_advantages(
        rollout_values, self.rewards, self.terminals,
        config['gamma'], config['gae_lambda'],
        next_values=self.bootstrap_values.clone(),
        next_rewards=self.bootstrap_rewards.clone(),
        next_terminals=self.bootstrap_terminals.clone())
    active = self.observations.flatten(2).abs().sum(dim=-1) > 0
    # Only this epoch's completed segments; the rest carry over.
    trainable = active & valid & training_rows[:, None]
    segment_index = trainable.any(dim=1).nonzero().flatten()
    if segment_index.numel() == 0:
      raise RuntimeError('rollout contains no controlled agents')

    # Statistics come only from training rollouts, never from the held-out
    # evaluation, so evaluation stays a clean measurement.
    self.uncompiled_policy.normalizer.update(self.observations[trainable])
    set_learning_rate(self.optimizer, self._learning_rate())
    # Every loss is a masked mean over the (segment, step) grid of each
    # minibatch (a fixed count, so a captured update keeps its shapes),
    # without the data-dependent shapes that force a GPU sync on every step.
    totals = collector.collect_during_update(lambda: self.ppo.update(
        rows, rollout_values, advantages, returns, trainable))

    profile('train_misc', epoch)
    self.active_steps += trainable.sum()
    losses = None
    if log_epoch:
      # Post-update health has to replay whole segments: a recurrent critic
      # scored from a zeroed hidden state is not the critic that acts.
      index = segment_index[:64]
      with torch.no_grad():
        post_logits, post_values = self.policy(
            self.observations[index],
            {'done': self.terminals[index],
             **collector.starting_memory(index)})
      diagnostics = self._diagnose(
          active, trainable, rollout_values, advantages, returns, index,
          post_logits.view(*post_values.shape, -1), post_values)
      losses = self._losses(
          diagnostics, totals.tolist(), self.ppo.optimizer_steps,
          self._learning_rate(), self.ppo.uniform_kl_weight)
    return self._end_epoch(losses, done_training)

  def _train_on_blocks(self):
    """An epoch of BlockUpdate.  Ends when the epoch's update does; by then
    the next one is usually waiting on the GPU (_launch_ahead)."""
    self.profile('train', self.epoch)
    self.profile('train_misc', self.epoch, nest=True)
    update, self._launched = self._launched or self._launch(), None
    self.collector.collect_until(update.done.query, self._launch_ahead)
    totals, played = self.block_update.finish(update)
    self.active_steps += played
    losses = None
    if update.diagnostics is not None:
      losses = self._losses(
          update.diagnostics, totals.tolist(), update.optimizer_steps,
          update.learning_rate, update.uniform_kl_weight)
    return self._end_epoch(losses, update.done_training)

  def _launch(self):
    """Launch the update of the next epoch of segments and, if that epoch is
    to be logged, what the log needs right behind it."""
    done_training, log_epoch = self._schedule()
    update = self.block_update.launch(self._learning_rate())
    update.done_training, update.diagnostics = done_training, None
    if log_epoch:
      self.block_update.follow(update, self._diagnose_blocks)
    return update

  @torch.no_grad()
  def _diagnose_blocks(self):
    """_diagnose for the update that was launched last."""
    epoch = self.block_update.epoch
    index = torch.arange(min(64, len(epoch.values)),
                         device=epoch.values.device)
    post_scores, post_values = self.block_update.scores(index)
    parts = self.uncompiled_policy.split_choices(post_scores)
    if len(parts) == 2:
      parts = (parts[0][..., :, None] + parts[1][..., None, :]).flatten(-2),
    active = epoch.weight > 0
    return self._diagnose(
        active, active, epoch.values, epoch.advantages, epoch.returns,
        index, parts[0], post_values)

  def _launch_ahead(self):
    """Let the next update follow the running one directly if its segments
    are there: unless the policy is read in between, or training is about to
    end."""
    config, following = self.config, self.epoch + 1
    if (self._launched is None and self.collector.ready and
        following % config['checkpoint_interval'] and
        not self.reads_policy(following) and
        self.global_step + 2 * config['batch_size'] <
        config['total_timesteps']):
      self._launched = self._launch()

  def _schedule(self):
    """Whether an epoch launched now is the last, and whether it is to be
    logged."""
    done_training = self.global_step >= self.config['total_timesteps']
    now = time.time()
    log_epoch = (done_training or self.global_step == 0 or
                 now > self._logged_at + self.log_interval_seconds)
    if log_epoch:
      self._logged_at = now
    return done_training, log_epoch

  def _learning_rate(self):
    if not self.config['anneal_lr']:
      return float(self.config['learning_rate'])
    return cosine_learning_rate(
        self.config['learning_rate'], self.global_step,
        self.config['total_timesteps'])

  @torch.no_grad()
  def _diagnose(self, active, trainable, values, advantages, returns, index,
                post_logits, post_values):
    """Start computing what an epoch's log needs besides the loss totals:
    `post_*` are the updated policy's on the segments `index`.  _losses waits
    for it."""
    sample = trainable[index]
    advantage_mean, advantage_variance = masked_moments(advantages, trainable)
    numbers = {
        'observation_scale_mean':
            self.uncompiled_policy.normalizer.var.sqrt().mean(),
        'pre_update_explained_variance':
            explained_variance(values, returns, trainable),
        'active_agent_fraction': active.float().mean(),
        'active_transitions': trainable.sum(),
        'active_segments': trainable.any(dim=1).sum(),
        'advantage_mean': advantage_mean,
        'advantage_std': advantage_variance.sqrt(),
        'positive_reward_fraction': masked_moments(self.rewards > 0, active)[0],
        'negative_reward_fraction': masked_moments(self.rewards < 0, active)[0],
        'post_update_explained_variance':
            explained_variance(post_values, returns[index], sample),
        **policy_diagnostics(post_logits, sample)}
    cuda = active.is_cuda
    return SimpleNamespace(
        names=tuple(numbers),
        numbers=torch.stack([value.float() for value in numbers.values()]).to(
            'cpu', non_blocking=cuda),
        actions=self.actions.to('cpu', non_blocking=cuda, copy=True),
        active=active.to('cpu', non_blocking=cuda),
        done=torch.cuda.current_stream().record_event() if cuda else None)

  def _losses(self, diagnostics, totals, optimizer_steps, learning_rate,
              uniform_kl_weight):
    """An epoch's losses/* log lines."""
    if diagnostics.done is not None:
      diagnostics.done.synchronize()
    num_minibatches = self.config['update_epochs'] * self.ppo.last_minibatches
    losses = dict(zip(diagnostics.names, diagnostics.numbers.tolist()))
    for name, value in zip(PpoUpdate.LOSS_NAMES, totals):
      losses[name] = value / num_minibatches
    losses['explained_variance'] = losses['pre_update_explained_variance']
    active_steps, now = int(self.active_steps), time.time()
    losses.update({
        'optimizer_steps': float(optimizer_steps),
        'update_captures': float(self.ppo.captures),
        'ppo_minibatches': float(num_minibatches),
        'learning_rate': learning_rate,
        'past_kl_coef': float(self.config['past_kl_coef']),
        'uniform_kl_coef': uniform_kl_weight,
        'active_SPS': (
            (active_steps - self.last_active_steps) /
            max(1e-6, now - self.last_active_log_time)),
    })
    self.last_active_steps = active_steps
    self.last_active_log_time = now

    # Fractions of the decisions (a factored policy's direction and button
    # counts each add up to the decisions).
    actions = diagnostics.actions[diagnostics.active].numpy()
    action_fractions = (self.action_layout.counts(actions) /
                        max(1, len(actions))).tolist()
    for index, name in enumerate(self.action_names):
      losses['action_{}_fraction'.format(name)] = action_fractions[index]
    losses['max_action_fraction'] = max(action_fractions)
    losses['shot_fraction'] = action_fractions[self.action_names.index('shot')]
    losses.update(self.evaluation_metrics)
    return losses

  def _end_epoch(self, losses, done_training):
    """Log an epoch (if it has `losses`) and save the policy when due."""
    self.profile.end()
    logs = None
    self.epoch += 1
    if losses is not None:
      self.losses = losses
      # The logger reads the learning rate from the GPU, which must not wait
      # for an update.
      with (self.block_update.side_stream() if self.block_update is not None
            else contextlib.nullcontext()):
        logs = self.mean_and_log()
      self.print_dashboard()
      self.stats = defaultdict(list)
      self.last_log_time = time.time()
      self.last_log_step = self.global_step
      self.profile.clear()
    if self.epoch % self.config['checkpoint_interval'] == 0 or done_training:
      self.save_checkpoint()
    return logs

  def close(self):
    if self._launched is not None:
      # The policy saved is the one after it.
      self.block_update.finish(self._launched)
      self._launched = None
      self.epoch += 1
    return super().close()


def _base_config():
  import sys
  original_argv = sys.argv
  sys.argv = [original_argv[0]]
  try:
    return dict(pufferl.load_config('default')['train'])
  finally:
    sys.argv = original_argv


def _async_batch_workers(args, num_workers):
  if args.async_batch_workers is not None:
    return args.async_batch_workers
  return max(1, num_workers // 3)


def worker_actors(args):
  """What the matches need to act for themselves (MatchActors), or None if
  the trainer acts for them: --no-worker-actors, a policy the CPU code does
  not have, or a CPU without a matrix unit."""
  if (not args.worker_actors or args.network != 'entity' or
      args.observation != 'entities' or args.frame_stack != 1 or
      args.entity_width != 64 or args.hidden_size % 32 or
      not args.factored_actions or args.direction_harmonics or
      not match_actors.supported()):
    return None
  layout = kick_hold.ActionLayout(args.directions, args.power_kicks, True)
  buttons = len(kick_hold.button_choice_names(args.power_kicks))
  return dict(
      network=match_actors.ActorNetwork(
          layers=2, hidden=args.hidden_size, directions=layout.size // buttons,
          buttons=buttons),
      horizon=args.bptt_horizon, carry_memory=args.carry_lstm_memory)


def memory_window(args):
  """Steps the training rollout keeps recurrent memory before restarting it.

  The bptt horizon, since every rollout segment starts from zero memory, or
  None with --carry-lstm-memory, where memory clears only at episode ends.
  Evaluation replays a policy with the memory it was trained with.
  """
  return None if args.carry_lstm_memory else args.bptt_horizon


def defence_memory_window(args):
  """Steps a snapshot defence keeps memory before restarting it, wherever it
  plays (training probes and evaluation pools alike).

  --frozen-defence-horizon, for a snapshot trained with another window (0:
  whole episodes); by default memory_window, the way this run trains.
  """
  if args.frozen_defence_horizon is None:
    return memory_window(args)
  return args.frozen_defence_horizon or None


class Evaluator:
  """Scores a policy on fixed ADR test scenes against a chosen defence.

  A test difficulty d draws every setting from its adr set_difficulty range,
  so the scenes depend on d and the seed alone, never on the ranges training
  has reached, and the scores compare across runs.  The defence is None (the
  policy itself), 'random' (uniform random actions), 'idle', 'bot' (the
  engine's AI at the run's shared bot difficulty) or a snapshot path.  Every
  pool has the left team attack, as the bot's engine must, so every defence
  is scored on the same scenes for the same seed (score_ranges compares the
  bot with idle defenders this way).

  One worker pool per defence is built on first use and kept until close():
  building one starts a game engine in every worker, 10-20 s apiece.  Each
  pool draws its scenes from its own shared ADR ranges, set to the requested
  difficulty before every evaluation, and every evaluation reseeds the pool
  in place, which replays exactly the episodes a fresh pool would.  Pools
  play without shaping and without probes, and rest between checks.  A
  snapshot defence keeps memory for defence_memory_window steps.  Its
  arguments are checked when it is built, so main builds it before any env
  worker starts.
  """

  def __init__(self, args, make_pool=make_vector_env, bot_difficulty=None):
    # Pools run asynchronously, so at least one worker must be left out of
    # every batch (PufferLib needs 0 < batch workers < workers).
    if args.evaluation_workers < 2:
      raise ValueError('--evaluation-workers must be at least 2')
    self.difficulties = [
        float(x) for x in args.evaluation_difficulties.split(',') if x]
    self._args = args
    self._make_pool = make_pool
    self._pools = {}
    if any(not 0 <= difficulty <= 1 for difficulty in self.difficulties):
      raise ValueError('--evaluation-difficulties must lie in [0, 1]')
    self._memory_window = memory_window(args)
    self._defence_window = defence_memory_window(args)
    # The bot difficulty the trainer's BotLadder sets (shared memory).
    self._bot_difficulty = (adr.shared_bot_difficulty()
                            if bot_difficulty is None else bot_difficulty)

  def score(self, policy, difficulty, defence=None):
    """_evaluation_metrics of at least --evaluation-episodes episodes at
    `difficulty` against `defence` (ceil(episodes / workers) per match)."""
    pool, ranges = self._pool(defence)
    # The workers read these ranges at every episode reset.
    ranges.set_difficulty(difficulty)
    return self._evaluate(
        policy, pool, self._args.evaluation_episodes,
        self._args.seed + 1000000 + int(round(1000 * difficulty)))

  def _evaluate(self, policy, pool, episodes, seed):
    if isinstance(pool, match_actors.MatchActors):
      return evaluate_on_actors(policy, pool, episodes, seed)
    return evaluate_episodes(
        policy, pool, episodes, seed,
        self._args.device, recurrent_horizon=self._memory_window,
        directions=self._args.directions,
        factored_actions=self._args.factored_actions,
        power_kicks=self._args.power_kicks)

  def score_ranges(self, policy, ranges, defence, episodes):
    """_evaluation_metrics of at least `episodes` episodes drawn from
    `ranges` (one [low, high] row per ADR setting, e.g. the ranges training
    has reached) against `defence`.  One seed whatever the defence, so two
    defences are scored on the same scenes.  The ball is placed as in
    training (--lateral-scaling), unlike the fixed test difficulties."""
    pool, pool_ranges = self._pool(defence, self._args.lateral_scaling)
    for parameter, (low, high) in zip(adr.PARAMETERS, ranges):
      pool_ranges.set_range(parameter.name, low, high)
    return self._evaluate(policy, pool, episodes, self._args.seed + 2000000)

  def _pool(self, defence, lateral_scaling='absolute'):
    """The pool playing `defence` (placing the ball by `lateral_scaling`,
    adr.ball_y) and its ADR ranges, built on first use.  Test difficulties
    always place it 'absolute', so their scores compare across runs."""
    args = self._args
    key = (defence, lateral_scaling)
    if key not in self._pools:
      shared = adr.shared_ranges()
      workers = args.evaluation_workers
      self._pools[key] = (self._make_pool(
          num_envs=workers, num_workers=workers, batch_size=workers,
          # Its own batch size, not --async-batch-workers (training's).
          reserved_cpus=0, async_batch_workers=max(1, workers // 3),
          # The matches act for themselves where training's do.
          actors=worker_actors(args),
          seed=args.seed + 1000000, frame_stack=args.frame_stack,
          sort_players=args.sort_players, observation=args.observation,
          frozen_defence_path=defence,
          frozen_defence_horizon=self._defence_window,
          adr_shared=shared, adr_probe_fraction=0.0,
          attacking_team='left', bot_difficulty=self._bot_difficulty,
          lateral_scaling=lateral_scaling,
          # Part of how the policy's actions act, so evaluation keeps it.
          kick_hold_steps=args.kick_hold_steps,
          power_kicks=args.power_kicks, directions=args.directions,
          factored_actions=args.factored_actions),
          adr.AutomaticDomainRandomization(shared=shared))
    return self._pools[key]

  def versus(self, policy, defence, name):
    """Goal rate against `defence` at every test difficulty, logged as
    `<name>/difficulty_<d>/success_rate`."""
    return {'{}/difficulty_{}/success_rate'.format(name, difficulty):
            self.score(policy, difficulty, defence)['success_rate']
            for difficulty in self.difficulties}

  def baseline(self, policy):
    """Goal rate against the base random policy at every test difficulty.

    The opponent and the scenes never change, so the numbers compare across
    runs and over time.
    """
    return self.versus(policy, RANDOM_DEFENCE, 'vs_random')

  def close(self):
    while self._pools:
      _, (pool, _) = self._pools.popitem()
      pool.close()


def adr_range_minimums(args):
  """The raised ADR lower limits the flags ask for ({} for none):
  --adr-head-start-min raises defender_head_start's."""
  if args.adr_head_start_min is None:
    return {}
  return {'defender_head_start': float(args.adr_head_start_min)}


def record_adr_probes(randomizer, infos):
  """Feed every finished ADR probe episode in `infos` to the randomizer.

  A probe's info names the setting and edge it pinned, that edge's
  generation when the probe was sampled (adr_generation; a result from an
  edge that has moved since is dropped), whether the attack scored against
  the probe defence and whether its race for the ball was feasible
  (race_feasible; infeasible probes are counted apart from the tallies);
  other episodes are skipped.  A fetch_distance probe whose fetch the
  keeper shortened (race_fetch_capped, --keeper-margin) did not test its
  edge and counts as infeasible.  Returns how many probes went into the
  tallies.
  """
  before = randomizer.recorded
  fetch = adr.PARAMETER_INDEX['fetch_distance']
  for info in infos:
    if info.get('adr_probe'):
      generation = info.get('adr_generation')
      index = int(info['adr_parameter'])
      feasible = bool(info.get('race_feasible', 1.0)) and not (
          index == fetch and info.get('race_fetch_capped', 0.0))
      randomizer.record(index, int(info['adr_edge']), info['success'],
                        feasible=feasible,
                        generation=(None if generation is None
                                    else int(generation)))
  return randomizer.recorded - before


class BotCheck:
  """When the built-in bot defends the ADR probes: is it still a good check?

  ADR judges every range edge by how often the attack scores against the
  probe defence, so a defence that no longer costs the attack anything
  lets every edge pass.  Every --bot-check-interval epochs (on evaluation
  epochs) this scores the learner's attack against the bot and against idle
  defenders on the ranges training has reached, the same scenes for both,
  and hands the two goal rates to an adr.BotLadder: once the bot's bite
  (1 - vs bot / vs idle) stays below --bot-saturation-bite for
  --bot-toothless-checks checks in a row, the ladder moves to the next bot
  difficulty, which the env workers read from `shared` at their next bot
  episode, and the probe tallies gathered against the old bot are dropped.
  """

  def __init__(self, args, evaluator, shared):
    if args.bot_check_interval < 0:
      raise ValueError('--bot-check-interval must be non-negative')
    if args.bot_check_interval % args.evaluation_interval:
      raise ValueError('--bot-check-interval must be a multiple of '
                       '--evaluation-interval')
    self._interval = args.bot_check_interval
    self._episodes = args.bot_check_episodes
    self._evaluator = evaluator
    self.ladder = adr.BotLadder(
        shared, saturation_bite=args.bot_saturation_bite,
        toothless_checks=args.bot_toothless_checks,
        minimum_idle_rate=args.bot_minimum_idle_rate)

  def due(self, epoch):
    """Whether `epoch` (an evaluation epoch) runs the check."""
    return self._interval > 0 and epoch > 0 and epoch % self._interval == 0

  def run(self, policy, randomizer):
    """One check on `randomizer`'s current ranges; returns the ladder's
    metrics (bot/difficulty, bot/bite, bot/raised, ...)."""
    ranges = randomizer.ranges()
    vs_bot, vs_idle = (
        self._evaluator.score_ranges(policy, ranges, defence,
                                     self._episodes)['success_rate']
        for defence in (BOT_DEFENCE, IDLE_DEFENCE))
    metrics = self.ladder.check(vs_bot, vs_idle)
    if metrics['bot/raised']:
      randomizer.clear_probe_results()
    return metrics


def touch_reward_scale(step, total_steps, start, anneal_end, floor=0.0):
  """The touch reward at `step`: `start`, falling linearly to `floor` at
  `anneal_end` of `total_steps` and staying there.

  It teaches going to the ball, then hands over: the touch reward is not
  potential-based, so with the default floor of 0 the run's last stretch
  trains on goals alone.  A floor keeps paying for winning the ball, since
  possession collapsed once the reward reached 0 (football-unstick-20261115).
  """
  return float(floor) + (float(start) - float(floor)) * max(
      0.0, 1.0 - step / (anneal_end * total_steps))


def pitch_scale_at(step, total_steps, ladder, start=0.0, end=0.65):
  """The pitch scale at `step` of a pitch-size curriculum (--pitch-scale-
  ladder): the ladder's first value until `start` of `total_steps`, then
  through its values in equal stretches, each blended linearly into the
  next, reaching the last at `end` of `total_steps` and staying there.

  A timetable, not a test of the policy: the pitch grows whether or not
  the smaller one was mastered (as in Puffer-Soccer, whose pitch goes
  0.35, 0.55, 0.75, 1 over the first 65% of training).  The last value
  should be 1, so the run ends on the real game.
  """
  ladder = [float(value) for value in ladder]
  begin, finish = start * total_steps, end * total_steps
  if len(ladder) == 1 or step >= finish:
    return ladder[-1]
  position = max(0.0, (step - begin) / (finish - begin)) * (len(ladder) - 1)
  index = min(int(position), len(ladder) - 2)
  return ladder[index] + (position - index) * (
      ladder[index + 1] - ladder[index])


def _scale_ladder(text):
  """--pitch-scale-ladder's value: scales separated by commas or colons
  (a colon survives `sbatch --export`, which splits on commas), '' for
  none."""
  return tuple(float(value) for value in text.replace(':', ',').split(',')
               if value.strip())


def resume_pool_size(epoch, interval):
  """How many snapshots a pool resumed at `epoch` starts with: those its
  earlier run saved before that epoch, one every `interval` epochs from
  epoch 0 (the one at `epoch` itself is saved again from the resumed
  weights).  OpponentPool.copy_from copies them; scripts/preflight.py
  checks they exist."""
  return -(-int(epoch) // int(interval))


def load_resume_state(path):
  """A --resume-state file: where an earlier run stood at one of its saved
  checkpoints, to carry on from there.

  JSON with 'checkpoint' (that epoch's model_<epoch>.pt), 'epoch',
  'global_step' (agent steps at that epoch, as logged), 'opponents' (the
  run's opponents directory, or null without a pool) and 'adr' (that
  epoch's ADR log line, see AutomaticDomainRandomization.load_metrics).
  """
  with open(path) as f:
    state = json.load(f)
  missing = {'checkpoint', 'epoch', 'global_step', 'adr'} - set(state)
  if missing:
    raise ValueError('{} lacks {}'.format(path, sorted(missing)))
  return state


def restore_latest_adam(optimizer, state, device):
  saved = torch.load(state['trainer_state'], map_location=device, weights_only=True)
  if (saved['update'] != state['epoch'] or saved['global_step'] != state['global_step']
      or saved['model_name'] != os.path.basename(state['checkpoint'])
      or saved['run_id'] != os.path.basename(os.path.dirname(state['checkpoint']))):
    raise ValueError('trainer state no longer matches the restart descriptor')
  # Saved groups bring their own settings, which must not change how Adam is
  # computed here, nor replace the rate that the update fills in place.
  own = [{name: group[name] for name in ('lr', 'capturable', 'foreach', 'fused')}
         for group in optimizer.param_groups]
  optimizer.load_state_dict(saved['optimizer_state_dict'])
  for group, settings in zip(optimizer.param_groups, own):
    rate = float(group['lr'])
    group.update(settings)
    if torch.is_tensor(group['lr']):
      group['lr'].fill_(rate)
    else:
      group['lr'] = rate
  steps = {int(v['step'].item()) for v in optimizer.state.values()}
  if steps != {state['optimizer_steps']}:
    raise ValueError('Adam step mismatch {}'.format(steps))
  for p, slot in optimizer.state.items():
    for name in ('exp_avg', 'exp_avg_sq'):
      if slot[name].shape != p.shape or slot[name].device != p.device:
        raise ValueError('Adam tensor mismatch {}'.format(name))
  print('RESTORED Adam epoch={} step={} optimizer_steps={} adr_epoch={} device={}'.format(
      state['epoch'], state['global_step'], state['optimizer_steps'],
      state['adr']['epoch'], device), flush=True)


def resume_trainer(trainer, state):
  """Put `trainer` where the earlier run stood at state['epoch']: its epoch
  and agent-step counts (checkpoint names, evaluation and snapshot timing,
  the touch reward's schedule) and its update count (the uniform-KL
  anneal's t, one update per epoch).  The optimizer starts fresh unless
  state['trainer_state'] names the run's latest trainer state (PufferLib keeps
  optimizer state only for the latest checkpoint); then Adam resumes from it."""
  trainer.epoch = int(state['epoch'])
  trainer.global_step = int(state['global_step'])
  trainer.last_log_step = trainer.global_step
  trainer.ppo.updates = int(state['epoch'])
  trainer.ppo.optimizer_steps = int(state.get('optimizer_steps', 0))
  if state.get('trainer_state'):
    restore_latest_adam(trainer.optimizer, state, trainer.config['device'])


class FetchDrillStats:
  """The fetch drill's finished episodes since its last log line.

  The drill's learning curve lives here rather than in self.stats, which is
  emptied at whatever pace the dashboard logs at.
  """

  def __init__(self):
    self._rows = []

  def add(self, infos):
    """Keep the drill's fields of each finished episode in `infos`."""
    self._rows.extend(info for info in infos if 'fetch_touched' in info)

  def summary(self):
    """Means over the episodes kept since the last call, then start over;
    None when there are none."""
    rows, self._rows = self._rows, []
    if not rows:
      return None

    def mean(key):
      return sum(float(row[key]) for row in rows) / len(rows)

    return {'episodes': len(rows), 'touch_rate': mean('fetch_touched'),
            'episode_length': mean('episode_length'),
            'held_toward': mean('fetch_held_toward'),
            'pressed_direction': mean('fetch_pressed_direction')}


class OutcomeStats:
  """What happened in the training episodes finished since the last ADR
  line (gfootball/env/episode_outcome.py), for that line:

    outcome/episodes, outcome/loose_episodes  episodes, and those that
        started with a loose ball;
    outcome/end_<ending>  share of episodes ending each way (a goal for
        either side, a timeout, a penalty / free kick / offside / corner /
        goal kick / throw-in awarded to the attack or the defence);
    outcome/first_owner_<who>  share of loose-ball starts first owned by
        an attacker, an outfield defender, the defending keeper, the
        attacking keeper or nobody;
    outcome/attack_recoveries_per_episode  the attack gaining a loose ball,
        paid by the touch reward or not (..._paid_per_episode: paid), and
        outcome/attack_dead_recoveries_per_episode those after the ball
        had been still for episode_outcome.DEAD_BALL_STEPS steps;
    outcome/attack_recovery_retained_rate  share of recoveries the attack
        still owned 5 steps later; outcome/attack_recovery_still_steps the
        mean still steps before a recovery;
    outcome/race_infeasible_rate  share of episodes whose race for the ball
        could not be built as requested (adr.RACE);
        outcome/race_fetch_capped_rate (with --keeper-margin) the share
        whose fetch distance the keeper shortened.

  Every field is also in the episode infos, which the trainer's stats log.
  touch/per_episode stays the count of touch payments.
  """

  def __init__(self):
    self._rows = []

  def add(self, infos):
    """Keep the finished episodes' outcome fields."""
    self._rows.extend(info for info in infos if 'end_game_mode' in info)

  def summary(self):
    """The fields above over the episodes kept since the last call (NaN
    where there is nothing to average), then start over; {} without any."""
    from gfootball.env import episode_outcome
    rows, self._rows = self._rows, []
    if not rows:
      return {}

    def mean(values):
      values = [float(value) for value in values]
      return sum(values) / len(values) if values else float('nan')

    def total(key):
      return sum(float(row.get(key, 0.0)) for row in rows)

    metrics = {'outcome/episodes': float(len(rows))}
    for ending in episode_outcome.ENDINGS:
      key = 'end_' + ending
      metrics['outcome/' + key] = mean(row.get(key, 0.0) for row in rows)
    loose = [row for row in rows if 'first_owner_step' in row]
    metrics['outcome/loose_episodes'] = float(len(loose))
    for who in episode_outcome.FIRST_OWNERS:
      metrics['outcome/first_owner_' + who] = mean(
          row['first_owner_' + who] for row in loose)
    recoveries = total('attack_recoveries')
    for key in ('attack_recoveries', 'attack_recoveries_paid',
                'attack_dead_recoveries'):
      metrics['outcome/{}_per_episode'.format(key)] = total(key) / len(rows)
    metrics['outcome/attack_recovery_retained_rate'] = (
        total('attack_recoveries_retained') / recoveries if recoveries
        else float('nan'))
    metrics['outcome/attack_recovery_still_steps'] = (
        sum(float(row.get('attack_recovery_still_steps', 0.0)) *
            float(row['attack_recoveries']) for row in rows) / recoveries
        if recoveries else float('nan'))
    metrics['outcome/race_infeasible_rate'] = mean(
        1.0 - float(row['race_feasible']) for row in rows
        if 'race_feasible' in row)
    capped = [float(row['race_fetch_capped']) for row in rows
              if 'race_fetch_capped' in row]
    if capped:
      # KEEPER_MARGIN: share of episodes whose fetch distance the keeper
      # shortened.
      metrics['outcome/race_fetch_capped_rate'] = mean(capped)
    waited = [row['keeper_waited_steps'] for row in loose
              if 'keeper_waited_steps' in row]
    if waited:
      # KEEPER_WAITS: steps the defending keeper was held per loose start.
      metrics['outcome/keeper_waited_steps'] = mean(waited)
    penalty = [float(row['penalty_value_reward']) for row in rows
               if 'penalty_value_reward' in row]
    if penalty:
      metrics['outcome/penalty_value_per_episode'] = mean(penalty)
    return metrics


class OpponentPool:
  """The learner's own snapshots that defend ADR probes with
  --adr-probe-defence pool.

  The pool is the ADR `opponent` setting's material (gfootball/adr.py): each
  probe is defended by the snapshot its opponent value names, the range
  over snapshot indices grows and shrinks like any other ADR range, and
  draws lean toward its newest end (--opponent-recency).  Snapshots are
  assumed to get stronger with training, so a wider range means probes
  against stronger defences.  Unlike the 'self' probe defence (one file the
  learner overwrites when it outgrows it, refresh_adr_probe_defence) the
  pool only ever grows: snapshot 0 is the starting weights, then one more
  every --opponent-snapshot-interval epochs, files <data-dir>/opponents/
  opponent_<index>.pt (puffer_env.opponent_file).  `count` is shared with
  the env workers and the trainer's randomizer, and is raised only after a
  snapshot is on disk, so no probe asks for a file that is not there yet.
  """

  def __init__(self, args):
    if args.opponent_snapshot_interval < 1:
      raise ValueError('--opponent-snapshot-interval must be positive')
    if args.opponent_recency <= 0:
      raise ValueError('--opponent-recency must be positive')
    self.directory = os.path.join(args.data_dir, 'opponents')
    self.count = adr.shared_opponent_count()
    self._interval = args.opponent_snapshot_interval
    # How many snapshots a resume copied (copy_from): start refuses a pool
    # holding fewer.
    self._resumed = 0

  def _path(self, index):
    return os.path.join(self.directory, opponent_file(index))

  def start(self, policy):
    """Save snapshot 0 (`policy`'s starting weights), or carry on with the
    snapshots a restarted run already saved.  Must run before the first env
    reset, like start_adr_probe_defence.  After copy_from, a pool holding
    fewer snapshots than the resume copied is an error: the opponent range
    would be clamped to it and the next save renumbered."""
    os.makedirs(self.directory, exist_ok=True)
    saved = 0
    while os.path.exists(self._path(saved)):
      saved += 1
    if saved < self._resumed:
      raise RuntimeError('{} holds {} snapshots in a row; the resume needs '
                         '{}'.format(self.directory, saved, self._resumed))
    if saved == 0:
      save_policy_snapshot(policy, self._path(0))
      saved = 1
    self.count.value = saved

  def copy_from(self, directory, epoch):
    """Take the snapshots another run's pool in `directory` had saved
    before `epoch` (resume_pool_size of them), to resume that run there
    (the one at `epoch` itself is saved again by save_if_due from the
    resumed weights).  Must run before start; returns how many it copied.

    Every one of them is checked, not only the first: a requeued resume
    keeps those already here and identical, and replaces any missing or
    different one (an earlier attempt killed mid-copy).  Each copy is
    written under a temporary name and renamed, so a file under a
    snapshot's name is always whole.  Snapshots past that prefix are the
    resumed run's own and are left alone.  An earlier pool lacking any of
    them is an error (FileNotFoundError), before anything is copied.
    """
    expected = resume_pool_size(epoch, self._interval)
    sources = [os.path.join(directory, opponent_file(index))
               for index in range(expected)]
    missing = [index for index, source in enumerate(sources)
               if not os.path.isfile(source)]
    if missing:
      raise FileNotFoundError(
          '{} lacks opponent snapshots {}: a resume at epoch {} needs '
          '0-{}'.format(directory, missing, epoch, expected - 1))
    os.makedirs(self.directory, exist_ok=True)
    copied = 0
    for index, source in enumerate(sources):
      target = self._path(index)
      if os.path.isfile(target) and filecmp.cmp(source, target,
                                                shallow=False):
        continue
      partial = '{}.tmp{}'.format(target, os.getpid())
      shutil.copyfile(source, partial)
      os.replace(partial, target)
      copied += 1
    self._resumed = expected
    return copied

  def due(self, epoch):
    return epoch > 0 and epoch % self._interval == 0

  def save_if_due(self, epoch, policy):
    """Add `policy` as the newest snapshot every --opponent-snapshot-interval
    epochs (not at epoch 0: start saved that one)."""
    if self.due(epoch):
      save_policy_snapshot(policy, self._path(self.count.value))
      self.count.value += 1


def start_adr_probe_defence(args, policy, probe_path):
  """Write the run's first probe defence to `probe_path`.

  'self' (the default) saves the learner's starting weights, so a run needs
  no probe file: the probe defence begins as the learner's own defence and
  refresh_adr_probe_defence replaces it as the learner outgrows it.  A
  policy file is copied, so refreshes never touch the original.  'bot',
  'random' and 'idle' write nothing; the env workers play them directly and
  they are never refreshed (the bot gets harder through BotCheck instead);
  'pool' writes nothing here either (OpponentPool.start does).

  Must run before the first env reset: the workers read the file at their
  first probe episode.
  """
  if args.adr_probe_defence in (BOT_DEFENCE, RANDOM_DEFENCE, IDLE_DEFENCE,
                                POOL_DEFENCE):
    return
  if args.adr_probe_defence == SELF_PROBE_DEFENCE:
    save_policy_snapshot(policy, probe_path)
  else:
    shutil.copyfile(args.adr_probe_defence, probe_path)


def refresh_adr_probe_defence(args, evaluator, policy, probe_path):
  """Replace the ADR probe defence with the learner once it outgrows it.

  ADR probes judge each range edge by how often the attack scores against
  the probe defence.  Random defenders cannot sense defensive settings
  (blockers, formation), and a fixed snapshot stops sensing them once the
  learner's own defence is stronger, so the ranges saturate.  This plays the
  learner's attack against the probe defence and against its own
  (self-play) defence on the same scenes, at each of the evaluator's test
  difficulties; when the probe defence concedes at least
  --adr-probe-refresh-margin more, the learner's current weights overwrite
  `probe_path` (atomically: env workers reload it at their next probe
  episode).

  Returns metrics: both success rates, averaged over the difficulties, and
  whether the defence was replaced.
  """
  rates = {'vs_probe': [], 'vs_self': []}
  for difficulty in evaluator.difficulties:
    for name, defence in (('vs_probe', probe_path), ('vs_self', None)):
      rates[name].append(
          evaluator.score(policy, difficulty, defence)['success_rate'])
  vs_probe, vs_self = float(np.mean(rates['vs_probe'])), float(
      np.mean(rates['vs_self']))
  replaced = vs_probe - vs_self >= args.adr_probe_refresh_margin
  if replaced:
    save_policy_snapshot(policy, probe_path)
  return {'adr_probe/vs_probe': vs_probe, 'adr_probe/vs_self': vs_self,
          'adr_probe/replaced': float(replaced)}


def build_parser():
  parser = argparse.ArgumentParser()
  parser.add_argument('--num-workers', type=int, default=30)
  parser.add_argument('--torch-threads', type=int, default=0,
                      help='threads for the update and the evaluation '
                           'forward; 0 leaves PyTorch alone. The launcher '
                           'pins OMP_NUM_THREADS=1 for the env workers, '
                           'which otherwise pins this process too')
  parser.add_argument('--total-timesteps', type=int, default=1_000_000_000)
  # Evaluation every --evaluation-interval epochs: the ADR ranges, the
  # random-defender score at each test difficulty and, with a snapshot probe
  # defence, the refresh check.
  parser.add_argument('--evaluation-interval', type=int, default=100)
  parser.add_argument(
      '--evaluation-play-interval', type=int, default=0,
      help='epochs between the evaluation matches (vs random defenders and '
           'vs the bot), a multiple of --evaluation-interval; the ADR line '
           'is still logged every --evaluation-interval.  0: every '
           'evaluation epoch.  Training pauses while they play.')
  parser.add_argument('--evaluation-workers', type=int, default=30,
                      help='worker processes per evaluation pool (at least '
                           '2; one pool per defence stays alive)')
  parser.add_argument('--evaluation-difficulties', default='0.25,0.5,1.0',
                      help='test difficulties (adr set_difficulty: every '
                           'setting from its start value out to this share '
                           'of the way to its limits) at which every check '
                           'scores the policy against random defenders; '
                           'empty disables')
  parser.add_argument('--evaluation-episodes', type=int, default=64,
                      help='at least this many episodes per difficulty '
                           'and defence: ceil(episodes / workers) per match')
  parser.add_argument('--anneal-lr', action=argparse.BooleanOptionalAction,
                      default=False)
  parser.add_argument('--learning-rate', type=float, default=3e-4)
  # At 0.01 the entropy bonus matched the policy-gradient term in size and
  # every run stayed within 10% of a uniform policy after 3000+ epochs.
  # Off by default: the uniform KL below is an entropy bonus already
  # (KL(pi || uniform) = log(actions) - entropy), annealed as in the paper.
  parser.add_argument('--ent-coef', type=float, default=0.0,
                      help='entropy bonus on top of the uniform KL')
  # The two KL terms of Sokota, Vinitsky et al. 2025 (arXiv 2511.07312),
  # Eq. 6, with the paper's weights (see PpoUpdate).
  parser.add_argument('--past-kl-coef', type=float, default=0.1,
                      help='weight of KL(pi || pi_data), pi_data being the '
                           'policy that collected the rollout; 0 disables')
  parser.add_argument('--uniform-kl-base-coef', type=float, default=0.05,
                      help='alpha_0 in the uniform-KL weight alpha_t = '
                           'alpha_0 / t**power, t = training iterations '
                           '(epochs) so far; 0 disables')
  parser.add_argument('--uniform-kl-power', type=float, default=0.3,
                      help='anneal power of the uniform-KL weight; 0 keeps '
                           'it constant')
  parser.add_argument('--uniform-kl-min-coef', type=float, default=0.0,
                      help='minimum floor on the annealed uniform-KL weight '
                           'max(min_coef, base / t**power); 0 disables')
  parser.add_argument('--vf-coef', type=float, default=0.5)
  parser.add_argument('--clip-coef', type=float, default=0.2)
  parser.add_argument('--gamma', type=float, default=0.99)
  parser.add_argument('--ball-potential', type=float, default=0.0,
                      help='potential-based shaping scale k: each side is '
                           'rewarded gamma*Phi(s\')-Phi(s) with Phi = k * '
                           '(1 - ball distance to the centre of the goal it '
                           'attacks), ball x on the centre line; '
                           'the other team gets exactly the negative, so '
                           'shaping is zero-sum and leaves the optimal '
                           'policy unchanged (Ng, Harada & Russell 1999); '
                           '0 disables')
  parser.add_argument('--gae-lambda', type=float, default=0.95)
  parser.add_argument('--player-potential', type=float, default=0.0,
                      help='potential-based shaping scale for the closest '
                           'teammate to the ball; added to '
                           'the ball potential with the same gamma and '
                           'zero terminal potential; 0 disables')
  parser.add_argument('--player-potential-fade-speed', type=float,
                      default=0.0,
                      help='fade the player potential out as the ball '
                           'speeds up, reaching 0 at this observed '
                           'ball-direction magnitude (dribble <~0.27, struck '
                           'ball ~1), so kicking costs no potential while a '
                           'settled loose ball still pulls players to it; '
                           'still strictly potential-based; 0 disables')
  parser.add_argument('--kick-hold-steps', type=int, default=1,
                      help='one kick press counts as this many held steps '
                           '(kick power; 1 = as the engine has it, 5 = '
                           'about full power; gfootball/env/kick_hold.py). '
                           'Evaluation pools use it too')
  parser.add_argument('--power-kicks', action=argparse.BooleanOptionalAction,
                      default=False,
                      help='add four power-kick actions (each holds its kick '
                           'for full power) next to the default quick kicks; '
                           '23 actions instead of 19 (gfootball/env/'
                           'kick_hold.py).  Evaluation pools use them too')
  parser.add_argument('--directions', type=int, choices=kick_hold.DIRECTIONS,
                      default=8,
                      help='movement (and kick-aiming) directions: 8, or 16 '
                           'with one between every two default ones, 8 more '
                           'actions (gfootball/env/football_action_set.py); '
                           '16 needs an engine built with them first on the '
                           'path.  32, 48 or 64 (with --factored-actions) '
                           'put more between those, for finer kick aim, and '
                           'need an engine built with direction angles '
                           '(gfootball/env/kick_hold.py).  Evaluation pools '
                           'use them too')
  parser.add_argument('--factored-actions',
                      action=argparse.BooleanOptionalAction, default=False,
                      help='each action is a (direction, button) pair '
                           'pressed in one step, so a kick is aimed in the '
                           'step it is made (gfootball/env/kick_hold.py); '
                           'the policy scores directions and buttons '
                           'separately.  Evaluation pools use it too')
  parser.add_argument('--direction-harmonics', type=int, default=0,
                      help='with --factored-actions: score the directions as '
                           'a Fourier series of this order over their angles, '
                           'so neighbouring directions share weights '
                           '(below directions / 2; above 16 directions the '
                           'order-16 term joins, for aim between the 16); 0 '
                           'scores each freely')
  parser.add_argument('--wide-practice-fraction', type=float, default=0.0,
                      help='share of training (non-probe) episodes whose '
                           'ball_lateral is drawn over +- 1.6 one-kick '
                           'reaches (adr.WIDE_PRACTICE_REACHES), so beyond-'
                           'reach balls are practised')
  parser.add_argument('--wide-practice-width', type=float, default=0.0,
                      help='with --wide-practice-fraction: draw those '
                           'episodes\' ball_lateral over +- this width '
                           '(clamped to its limits) instead of +- '
                           'adr.WIDE_PRACTICE_REACHES one-kick reaches; 0 '
                           '(the default) keeps the reach width')
  parser.add_argument('--lateral-scaling', default='absolute',
                      choices=adr.LATERAL_SCALINGS,
                      help="how training scenes place the ball for an ADR "
                           "ball_lateral: 'absolute' (y = ball_lateral) or "
                           "'reach' (scaled with the width one kick scores "
                           'from at the ball\'s distance, adr.ball_y), so a '
                           'lateral edge is the same difficulty near the goal '
                           'and far from it.  Test difficulties always use '
                           "'absolute'")
  parser.add_argument('--adr-probe-fraction', type=float, default=0.2,
                      help='share of episodes that probe one setting edge '
                           'against the probe defence')
  parser.add_argument('--adr-probe-defence', default=BOT_DEFENCE,
                      help="who defends ADR probes: 'bot' (the engine's "
                           'built-in AI, made harder by the bot check), '
                           "'self' (the learner's "
                           "starting weights), a policy snapshot, 'random' "
                           "(uniform random defenders) or 'idle' (no "
                           "action), or 'pool' (snapshots of the learner, "
                           'saved every --opponent-snapshot-interval epochs, '
                           'picked by the ADR opponent setting).  '
                           "'self' and a snapshot are written to "
                           '<data-dir>/adr_probe_defence.pt and replaced by '
                           'the learner when it outgrows them '
                           '(refresh_adr_probe_defence); random and idle '
                           'never change')
  parser.add_argument('--adr-probe-refresh-interval', type=int, default=1000,
                      help='epochs between checks that may replace a '
                           'snapshot probe defence; 0 never replaces it')
  parser.add_argument('--adr-probe-refresh-margin', type=float, default=0.1,
                      help='replace the probe defence once the learner '
                           'scores at least this much more against it than '
                           'against its own defence')
  parser.add_argument('--touch-reward', type=float, default=0.0,
                      help='reward for gaining the ball from a loose ball or '
                           'the other team, at most once per agent per '
                           'episode; annealed linearly to 0 by '
                           '--touch-reward-anneal-end; 0 is off')
  parser.add_argument('--touch-reward-anneal-end', type=float, default=0.8,
                      help='share of --total-timesteps at which the touch '
                           'reward reaches --touch-reward-floor')
  parser.add_argument('--touch-reward-floor', type=float, default=0.0,
                      help='where the touch reward settles after the '
                           'anneal (at most --touch-reward)')
  parser.add_argument('--touch-reward-team', default='both',
                      choices=('both', 'attack'),
                      help="who the touch reward pays: learners on either "
                           "team, or the attacking team's only")
  parser.add_argument('--pitch-scale-ladder', type=_scale_ladder, default=(),
                      help='pitch-size curriculum for the training matches: '
                           'comma- or colon-separated pitch scales (gfootball/'
                           'env/pitch.py), e.g. 0.35,0.55,0.75,1, stepped '
                           'through between --pitch-scale-start and '
                           '--pitch-scale-end of the run (pitch_scale_at); '
                           'empty (the default): full size, and the env is '
                           'built exactly as without the option.  '
                           'Evaluation is always on the full-size pitch')
  parser.add_argument('--pitch-scale-start', type=float, default=0.0,
                      help='share of --total-timesteps at which the pitch '
                           'starts to grow from the ladder\'s first value')
  parser.add_argument('--pitch-scale-end', type=float, default=0.65,
                      help='share of --total-timesteps at which the pitch '
                           'reaches the ladder\'s last value')
  parser.add_argument('--resume-state', default=None,
                      help='carry on an earlier run from one of its '
                           'checkpoints: a JSON file (load_resume_state) '
                           'with the weights, counts, ADR ranges and '
                           'opponent snapshots to start from')
  parser.add_argument('--fetch-reward', default=None, choices=FETCH_REWARDS,
                      help='play the fetch drill instead of ADR scenes: a '
                           'still ball, idle defenders, the first attacker '
                           'touch ending the episode, and this reward (see '
                           'FootballPufferEnv)')
  parser.add_argument('--opponent-snapshot-interval', type=int,
                      default=1000,
                      help="--adr-probe-defence pool: epochs between "
                           'snapshots of the learner added to the pool')
  parser.add_argument('--opponent-recency', type=float, default=3.0,
                      help='--adr-probe-defence pool: how strongly probes '
                           'lean toward the newest snapshots in the ADR '
                           'opponent range (1 uniform; 3 draws about 70%% '
                           'from its newest third)')
  parser.add_argument('--bot-check-interval', type=int, default=1000,
                      help='epochs between bot checks (BotCheck: is the '
                           'bot probe defence still costing the attack '
                           'goals?); a multiple of --evaluation-interval; '
                           '0 never raises the bot')
  parser.add_argument('--bot-check-episodes', type=int, default=128,
                      help='episodes per defence (bot and idle) per check')
  parser.add_argument('--bot-saturation-bite', type=float, default=0.2,
                      help='a check whose bite (1 - goals vs bot / goals vs '
                           'idle) is below this counts toward a harder bot')
  parser.add_argument('--bot-toothless-checks', type=int, default=2,
                      help='checks in a row below --bot-saturation-bite '
                           'before the bot gets harder')
  parser.add_argument('--bot-minimum-idle-rate', type=float, default=0.15,
                      help='checks with fewer goals than this against idle '
                           'defenders are too noisy to judge and skipped')
  parser.add_argument('--adr-buffer-size', type=int, default=64,
                      help='probe results per edge before it may move')
  parser.add_argument('--adr-low-threshold', type=float, default=0.3,
                      help='probe success at or below this shrinks the edge')
  parser.add_argument('--adr-high-threshold', type=float, default=0.6,
                      help='probe success at or above this grows the edge')
  parser.add_argument('--adr-rule', default='relative',
                      choices=adr.AutomaticDomainRandomization.RULES,
                      help='when an edge moves: relative (the default) '
                           "compares each tally with the edge's reference "
                           '(its first tally since it last moved; '
                           'one-sided two-proportion z-test at '
                           '--adr-significance): out on a significant gain '
                           'of at least --adr-min-improvement, in on a '
                           'significant decline (or after --adr-patience '
                           'tallies without a significant gain); absolute '
                           'moves it when it crosses --adr-low-threshold / '
                           '--adr-high-threshold; ratio scales thresholds '
                           'against the rolling feasible probe baseline '
                           '(--adr-high-ratio / --adr-low-ratio)')
  parser.add_argument('--adr-high-ratio', type=float, default=0.85,
                      help='ratio rule: expand an edge when its tally reaches '
                           'max(low_threshold, min(high_threshold, '
                           'high_ratio * baseline))')
  parser.add_argument('--adr-low-ratio', type=float, default=0.50,
                      help='ratio rule: shrink an edge when its tally falls '
                           'to min(low_threshold, low_ratio * baseline)')
  parser.add_argument('--adr-max-lead', type=float, default=0.0,
                      help='frontier pacing: cap how far ahead in normalized '
                           'progress [0, 1] any scene parameter may expand '
                           'above the lagging scene parameter; 0 disables')
  parser.add_argument('--penalty-value', type=float, default=0.0,
                      help='zero-sum terminal reward paid on penalty_attack '
                           '(+p attack / -p defence) in training only; '
                           'evaluation and ADR still count goals only; '
                           '0 disables')
  parser.add_argument('--fsp-defence-fraction', type=float, default=0.0,
                      help='share of non-probe training episodes where a '
                           'historical pool snapshot plays ATTACK while the '
                           'learner plays DEFENCE only (symmetric FSP); '
                           'requires --adr-probe-defence pool; 0 disables')
  parser.add_argument('--fsp-defence-recency', type=float, default=1.0,
                      help='power-law recency bias for FSP attacker snapshot '
                           'sampling (u ** (1/recency)): 1.0 is uniform, 3.0 '
                           'draws ~70%% from the newest third')
  parser.add_argument('--fsp-defence-min-snapshots', type=int, default=1,
                      help='minimum opponent pool snapshots before FSP defence '
                           'episodes activate (e.g. 5 delays until ~ep 5k)')
  parser.add_argument('--adr-significance', type=float, default=0.05,
                      help='one-sided significance level of the relative '
                           'rule')
  parser.add_argument('--adr-min-improvement', type=float, default=0.15,
                      help='relative rule: smallest significant gain in '
                           "probe success over the edge's reference that "
                           'grows the edge')
  parser.add_argument('--adr-start-full', default=(),
                      type=lambda text: tuple(n for n in text.split(',') if n),
                      help='comma-separated ADR settings that start at their '
                           'full valid range instead of their start range '
                           '(e.g. ball_lateral); they can only move inward, '
                           'and under the relative rule only on a '
                           'significant decline')
  parser.add_argument('--adr-patience', type=int, default=0,
                      help='relative rule: tallies in a row without a '
                           'significant gain before the edge shrinks; 0 '
                           '(the default) never shrinks an edge for '
                           'standing still, only for a significant decline')
  parser.add_argument('--keeper-waits', action=argparse.BooleanOptionalAction,
                      default=False,
                      help='training episodes (probes included) that open '
                           'with a race for a loose ball hold the defending '
                           'keeper idle, its row hidden from training, '
                           'until an outfield player of either side first '
                           'has the ball (needs entity observations); '
                           'evaluation keeps the keeper free')
  parser.add_argument('--keeper-margin', type=float, default=None,
                      help='training scenes (probes included) count the '
                           'defending keeper in the race for a loose ball: '
                           'the nearest attacker starts at least this much '
                           'nearer the ball than the keeper '
                           '(adr.KEEPER_MARGIN); the keeper plays normally. '
                           'A fetch_distance probe the keeper shortened is '
                           'dropped like an infeasible race.  Unset, the '
                           'keeper is ignored.  Evaluation scenes are '
                           'unchanged')
  parser.add_argument('--adr-head-start-min', type=float, default=None,
                      help='raise defender_head_start\'s lower limit to '
                           'this (e.g. 0.1): every training race then gives '
                           'the attack this head start or more over the '
                           'nearest outfield defender; resumed ranges below '
                           'it are lifted.  Evaluation scenes keep the valid '
                           'limits')
  parser.add_argument('--adr-probe-opponent', default='range',
                      choices=PROBE_OPPONENTS,
                      help='with --adr-probe-defence pool: which snapshot '
                           'defends a probe, "range" (the default) the one '
                           'its ADR opponent value names, "newest" always '
                           'the newest saved (the opponent setting is then '
                           'never probed), "oldest" the oldest in the '
                           'opponent range for probes of every other setting '
                           '(the opponent setting is still probed)')
  parser.add_argument('--update-epochs', type=int, default=4,
                      help='passes over each rollout; with --num-minibatches '
                           'M this performs update_epochs * M optimizer steps')
  parser.add_argument('--num-minibatches', type=int, default=1,
                      help='shuffled segment minibatches per update epoch; '
                           '1 trains on the whole rollout per step')
  parser.add_argument('--bptt-horizon', type=int, default=32)
  parser.add_argument('--carry-lstm-memory',
                      action=argparse.BooleanOptionalAction, default=False,
                      help='keep recurrent memory across rollout segments '
                           '(cleared only at episode ends) and train each '
                           'segment from the memory it started with, instead '
                           'of restarting memory every --bptt-horizon '
                           'steps')
  parser.add_argument('--frozen-defence-horizon', type=int, default=None,
                      help='steps a frozen evaluation or probe opponent '
                           'keeps memory before restarting it (0: whole '
                           'episodes); by default the same as this run trains '
                           'with')
  parser.add_argument('--hidden-size', type=int, default=256)
  parser.add_argument('--observation', default='simple115',
                      choices=('simple115', 'entities'),
                      help='simple115: egocentric simple115v2; entities: '
                           'context, ball and per-player rows with absolute '
                           'positions, ball owner, keepers, offside, '
                           'sticky buttons and steps left '
                           '(gfootball/env/entity_observation.py)')
  parser.add_argument('--network', default='mlp',
                      choices=('mlp', 'transformer', 'entity'),
                      help='trunk before the LSTM: a dense MLP over the '
                           'whole row, legacy transformer, or entity '
                           '(EntityEncoderV2 with raw bearings, role '
                           'embeddings and pooled teammate/opponent tokens; '
                           'needs --observation entities)')
  parser.add_argument('--entity-width', type=int, default=64,
                      help='token width for --network entity')
  parser.add_argument('--frame-stack', type=int, default=1, choices=(1, 4))
  parser.add_argument('--sort-players',
                      action=argparse.BooleanOptionalAction, default=True,
                      help='order other players by distance from the '
                           'controlled player')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
  parser.add_argument('--data-dir', default='experiments/football-ppo')
  parser.add_argument('--wandb', action=argparse.BooleanOptionalAction,
                      default=True)
  parser.add_argument('--wandb-project', default='google-football-fast-rl')
  parser.add_argument('--wandb-group', default='self-play-lstm-ppo')
  parser.add_argument('--wandb-tag', default=None)
  # Throughput.  None of these change what PPO computes.
  parser.add_argument('--envs-per-worker', type=int, default=1,
                      help='matches stepped by each worker process')
  parser.add_argument('--gpu-filler', action=argparse.BooleanOptionalAction,
                      default=True,
                      help='keep reported GPU utilization up with small '
                           'side-stream matmuls inside the trainer (Torch '
                           'warns below 75%%); replaces the external '
                           'heartbeat, which time-sliced the GPU')
  parser.add_argument('--overlap-collection',
                      action=argparse.BooleanOptionalAction, default=True,
                      help='keep collecting while the PPO update runs on the '
                           'GPU, acting with a copy of the policy synced after '
                           'every update')
  parser.add_argument('--graph-update', action=argparse.BooleanOptionalAction,
                      default=True,
                      help='capture one whole-rollout PPO step (forward, '
                           'loss, backward, clip, Adam) as a CUDA graph per '
                           'rollout and replay it update_epochs times, so the '
                           'main thread keeps serving the environments')
  parser.add_argument('--graph-actor', action=argparse.BooleanOptionalAction,
                      default=True,
                      help='replay the acting forward and sampling as one '
                           'CUDA graph during async collection')
  parser.add_argument('--worker-actors', action=argparse.BooleanOptionalAction,
                      default=True,
                      help='every match chooses its own actions in its env '
                           'worker, so the GPU only trains; needs the entity '
                           'network, factored actions and a CPU with AMX, '
                           'else the trainer acts for all matches as with '
                           '--no-worker-actors')
  parser.add_argument('--acting-lag', type=float, default=0.6,
                      help='with --worker-actors: the share of the steps of '
                           'an epoch that the policy before the current one '
                           'played, 0 to below 1.  0 learns fastest at first '
                           'and loses entropy sooner; near 1 keeps the CPUs '
                           'busiest; '
                           'the default has the data as old as when matches '
                           'that the trainer acts for play on during updates')
  parser.add_argument('--compile-encoder', action=argparse.BooleanOptionalAction,
                      default=True,
                      help='torch.compile the entity encoder where it runs '
                           'as a CUDA graph (the update and the actor); '
                           'costs about a minute at startup')
  parser.add_argument('--update-threads', type=int, default=0,
                      help='with --device cpu and --worker-actors: CPU cores '
                           'an update may use (0: all this process may, each '
                           'thread on its own; give trainers that share a '
                           'machine their own cores with taskset); '
                           '--no-compile-encoder has PyTorch compute it '
                           'instead, which takes some fifty times as long')
  parser.add_argument('--async-batch-workers', type=int, default=None,
                      help='workers per collected batch (default: a third '
                           'of the workers); matches run at their own pace, '
                           'so engine resets never stall the others')
  parser.add_argument('--compile', action=argparse.BooleanOptionalAction,
                      default=False,
                      help='torch.compile the BPTT forward pass')
  parser.add_argument('--compile-mode', default='max-autotune-no-cudagraphs')
  parser.add_argument('--log-interval-seconds', type=float, default=1.0,
                      help='log and compute diagnostics at most this often')
  parser.add_argument('--benchmark-epochs', type=int, default=0,
                      help='time this many training epochs after a warmup, '
                           'print BENCHMARK json and exit; skips evaluation')
  return parser


def _buffer_segments_per_agent(args):
  """Rollout rows per agent: matches run ahead of the epoch being trained.

  Room for the epoch being trained and one segment in progress per match,
  plus, with overlap, the segments completed while the update runs.
  """
  return 3 if getattr(args, 'overlap_collection', False) else 2


def build_config(args, num_agents):
  """Rollout buffers of whole segments per agent keep BPTT aligned with the
  rollout: an epoch trains one segment per agent, and the buffer holds two
  or three per agent (_buffer_segments_per_agent).

  `num_agents` must count every agent in every match the vecenv holds, not
  just the ones a single receive delivers.  PufferLib allocates the rollout
  buffer as segments x horizon and refuses `num_agents > segments`
  (pufferl.py: "Total agents N <= segments M"), because with more matches
  than workers any match may be the one that reports next.  Sizing this from
  a single batch is what made --envs-per-worker 2 abort at startup.
  """
  horizon = args.bptt_horizon
  config = _base_config()
  config.update({
      'adam_beta1': 0.9,
      'adam_beta2': 0.999,
      'adam_eps': 1e-5,
      'anneal_lr': args.anneal_lr,
      'batch_size': num_agents * horizon * _buffer_segments_per_agent(args),
      'bptt_horizon': horizon,
      'checkpoint_interval': 200,
      'clip_coef': args.clip_coef,
      'compile': args.compile,
      'compile_mode': args.compile_mode,
      'compile_fullgraph': False,
      'cpu_offload': False,
      'data_dir': os.path.abspath(args.data_dir),
      'device': args.device,
      'ent_coef': args.ent_coef,
      'env': 'gfootball',
      'gae_lambda': args.gae_lambda,
      'gamma': args.gamma,
      'learning_rate': args.learning_rate,
      'max_grad_norm': 0.5,
      # PuffeRL's buffer sizing uses whole-epoch minibatch_size; PpoUpdate
      # splits segments across num_minibatches per epoch.
      'minibatch_size': num_agents * horizon,
      'max_minibatch_size': num_agents * horizon,
      'num_minibatches': getattr(args, 'num_minibatches', 1),
      'optimizer': 'adam',
      'past_kl_coef': args.past_kl_coef,
      'uniform_kl_base_coef': args.uniform_kl_base_coef,
      'uniform_kl_power': args.uniform_kl_power,
      'uniform_kl_min_coef': getattr(args, 'uniform_kl_min_coef', 0.0),
      'precision': 'float32',
      'seed': args.seed,
      'torch_deterministic': False,
      'total_timesteps': args.total_timesteps,
      'update_epochs': args.update_epochs,
      'use_rnn': True,
      'vf_clip_coef': 0.2,
      'vf_coef': args.vf_coef,
  })
  for unused in ('critic_learning_rate', 'prio_alpha', 'prio_beta0',
                 'vtrace_c_clip', 'vtrace_rho_clip'):
    config.pop(unused, None)
  if config['total_timesteps'] < config['batch_size']:
    raise ValueError('total_timesteps must cover at least one rollout batch')
  return config


def benchmark(trainer, epochs, warmup=5):
  """Steady-state rollout and update time per epoch, evaluation excluded."""
  def synchronize():
    # Only the trainer's stream: the GPU filler has its own.  With
    # BlockUpdate an epoch ends with its update, and the next one is already
    # waiting for the GPU.
    if (trainer.config['device'] == 'cuda' and
        getattr(trainer, 'block_update', None) is None):
      torch.cuda.current_stream().synchronize()

  for _ in range(warmup):
    trainer.evaluate()
    trainer.train()
  rollout = update = 0.0
  steps = trainer.global_step
  collector = trainer.collector
  before = dict(collector.seconds)
  arrays = getattr(collector.vecenv, 'arrays', {})
  worked = {name: arrays[name] for name in ('busy_seconds', 'ending_seconds')
            if name in arrays}
  worked_before = {name: float(x.sum()) for name, x in worked.items()}
  for _ in range(epochs):
    synchronize()
    started = time.perf_counter()
    trainer.evaluate()
    synchronize()
    middle = time.perf_counter()
    trainer.train()
    synchronize()
    rollout += middle - started
    update += time.perf_counter() - middle
  steps = trainer.global_step - steps
  batches = max(1, collector.seconds['batches'] - before['batches'])
  per_batch = {
      '{}_ms_per_batch'.format(name):
          1e3 * (collector.seconds[name] - before[name]) / batches
      for name in ('receive', 'act', 'book')}
  if worked:
    # How busy the matches were, and what a match step costs its worker
    # (with episode ends and resets, and those alone spread over all steps).
    busy, ending = (float(worked[name].sum()) - worked_before[name]
                    for name in ('busy_seconds', 'ending_seconds'))
    match_steps = steps / collector.agents_per_env
    per_batch['match_busy'] = busy / (
        collector.num_matches * (rollout + update))
    per_batch['match_step_ms'] = 1e3 * busy / match_steps
    per_batch['match_ending_ms'] = 1e3 * ending / match_steps
  trained = (epochs * collector.blocks_per_epoch * collector.agents_per_env *
             trainer.config['bptt_horizon'])
  return {
      'trained_samples': trained,
      'trained_sps': trained / (rollout + update),
      'epochs': epochs,
      'agent_steps': steps,
      'rollout_seconds': rollout,
      'update_seconds': update,
      'sps': steps / (rollout + update),
      'rollout_sps': steps / rollout,
      'update_fraction': update / (rollout + update),
      'optimizer_steps': trainer.ppo.optimizer_steps,
      'epoch_ms': 1e3 * (rollout + update) / epochs,
      'batches_per_epoch': batches / epochs,
      'dropped_segments': collector.dropped_segments,
      'discarded_steps': collector.discarded_steps,
      **per_batch,
  }


def main():
  args = build_parser().parse_args()
  if args.device == 'cuda' and not torch.cuda.is_available():
    raise RuntimeError('CUDA training requested but no GPU is visible')
  if args.num_minibatches < 1:
    raise ValueError('--num-minibatches must be >= 1')
  if args.entity_width < 8 or args.entity_width % 4 != 0:
    raise ValueError('--entity-width must be a multiple of 4 (>= 8)')
  if not math.isfinite(args.penalty_value) or args.penalty_value < 0:
    raise ValueError('--penalty-value must be finite and non-negative')
  if not math.isfinite(args.uniform_kl_min_coef) or args.uniform_kl_min_coef < 0:
    raise ValueError('--uniform-kl-min-coef must be finite and non-negative')
  if (not math.isfinite(args.fsp_defence_fraction) or
      not 0.0 <= args.fsp_defence_fraction <= 1.0):
    raise ValueError('--fsp-defence-fraction must lie in [0, 1]')
  if not math.isfinite(args.fsp_defence_recency) or args.fsp_defence_recency <= 0:
    raise ValueError('--fsp-defence-recency must be finite and positive')
  if args.fsp_defence_min_snapshots < 1:
    raise ValueError('--fsp-defence-min-snapshots must be >= 1')
  if (args.fsp_defence_fraction > 0 and
      args.adr_probe_defence != POOL_DEFENCE):
    raise ValueError('--fsp-defence-fraction needs --adr-probe-defence pool')
  os.makedirs(args.data_dir, exist_ok=True)
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)

  # The bot's difficulty lives in shared memory: the bot check raises it,
  # env workers and evaluation pools read it.
  bot_shared = adr.shared_bot_difficulty()
  # Built first: they check their arguments before any env worker starts.
  evaluator = Evaluator(args, bot_difficulty=bot_shared)
  bot_check = (BotCheck(args, evaluator, bot_shared)
               if args.adr_probe_defence == BOT_DEFENCE else None)
  # ADR ranges live in shared memory: env workers sample from them, the
  # trainer moves them from probe results.
  adr_shared = adr.shared_ranges(full=args.adr_start_full)
  # Each edge's generation: probes carry it, so a result from an edge that
  # has moved since it was sampled is dropped (record_adr_probes).
  adr_generations = adr.shared_generations()
  # The pool of the learner's own snapshots that defends pool probes.
  opponent_pool = (OpponentPool(args)
                   if args.adr_probe_defence == POOL_DEFENCE else None)
  adr_probe_defence = args.adr_probe_defence
  snapshot_probe = adr_probe_defence not in (
      BOT_DEFENCE, RANDOM_DEFENCE, IDLE_DEFENCE, POOL_DEFENCE)
  if snapshot_probe:
    # Refreshes are checked on the evaluation epochs only, on the evaluation
    # difficulties.
    if args.adr_probe_refresh_interval % args.evaluation_interval:
      raise ValueError('--adr-probe-refresh-interval must be a multiple '
                       'of --evaluation-interval')
    if args.adr_probe_refresh_interval > 0 and not evaluator.difficulties:
      raise ValueError('refreshing a snapshot probe defence needs '
                       '--evaluation-difficulties (or '
                       '--adr-probe-refresh-interval 0)')
    # Written by start_adr_probe_defence once the policy exists.
    adr_probe_defence = os.path.join(args.data_dir, 'adr_probe_defence.pt')
  if (args.adr_probe_opponent != 'range' and
      args.adr_probe_defence != POOL_DEFENCE):
    raise ValueError('--adr-probe-opponent {} needs --adr-probe-defence '
                     'pool'.format(args.adr_probe_opponent))
  resume = (load_resume_state(args.resume_state) if args.resume_state
            else None)
  if (resume is not None and opponent_pool is not None and
      not resume.get('opponents')):
    raise ValueError('resuming with a snapshot pool needs the earlier '
                     "run's opponents directory in --resume-state")
  if args.keeper_waits and args.observation != 'entities':
    raise ValueError('--keeper-waits needs --observation entities')
  # Checks ADR arguments, --adr-head-start-min and --keeper-margin before
  # any env worker starts.
  adr.AutomaticDomainRandomization(
      low_threshold=args.adr_low_threshold,
      high_threshold=args.adr_high_threshold,
      rule=args.adr_rule,
      high_ratio=args.adr_high_ratio,
      low_ratio=args.adr_low_ratio,
      max_lead=args.adr_max_lead,
      minimums=adr_range_minimums(args))
  if args.keeper_margin is not None and not 0 <= args.keeper_margin <= 1:
    raise ValueError('--keeper-margin must lie in [0, 1]')
  touch_scale = None
  if args.touch_reward:
    if not 0 < args.touch_reward_anneal_end <= 1:
      raise ValueError('--touch-reward-anneal-end must lie in (0, 1]')
    if not 0 <= args.touch_reward_floor <= args.touch_reward:
      raise ValueError('--touch-reward-floor must lie in [0, --touch-reward]')
    touch_scale = shared_touch_scale()
    # Where the schedule stands, before the first episode pays a touch.
    touch_scale.value = touch_reward_scale(
        resume['global_step'] if resume else 0, args.total_timesteps,
        args.touch_reward, args.touch_reward_anneal_end,
        args.touch_reward_floor)
  pitch_scale = None
  if args.pitch_scale_ladder:
    for scale in args.pitch_scale_ladder:
      pitch.scales(scale)
    if not 0 <= args.pitch_scale_start < args.pitch_scale_end <= 1:
      raise ValueError('need 0 <= --pitch-scale-start < --pitch-scale-end '
                       '<= 1')
    # Shared with the env workers, which read it at every reset.
    pitch_scale = multiprocessing.RawValue('d', pitch_scale_at(
        resume['global_step'] if resume else 0, args.total_timesteps,
        args.pitch_scale_ladder, args.pitch_scale_start,
        args.pitch_scale_end))
  num_envs = args.num_workers * args.envs_per_worker
  actors = worker_actors(args)
  print('Actions are chosen {}'.format(
      'by the trainer' if actors is None else 'in the env workers'),
        flush=True)
  env = make_vector_env(
      num_envs=num_envs, num_workers=args.num_workers, batch_size=num_envs,
      async_batch_workers=_async_batch_workers(args, args.num_workers),
      actors=actors,
      reserved_cpus=0, seed=args.seed, frame_stack=args.frame_stack,
      sort_players=args.sort_players, observation=args.observation,
      # Shaping is a training signal only.  Evaluation is judged on goals,
      # so the evaluation envs are built without it.
      ball_potential_scale=args.ball_potential,
      player_potential_scale=args.player_potential,
      player_potential_fade_speed=args.player_potential_fade_speed,
      potential_gamma=args.gamma,
      penalty_value=args.penalty_value,
      fsp_defence_fraction=args.fsp_defence_fraction,
      fsp_defence_recency=args.fsp_defence_recency,
      fsp_defence_min_snapshots=args.fsp_defence_min_snapshots,
      adr_shared=adr_shared,
      adr_probe_fraction=args.adr_probe_fraction,
      adr_generations=adr_generations,
      adr_probe_defence=adr_probe_defence,
      opponent_dir=opponent_pool and opponent_pool.directory,
      adr_opponents=opponent_pool and opponent_pool.count,
      adr_opponent_recency=args.opponent_recency,
      keeper_waits=args.keeper_waits,
      keeper_margin=args.keeper_margin,
      adr_probe_opponent=args.adr_probe_opponent,
      fetch_reward=args.fetch_reward,
      touch_scale=touch_scale,
      touch_attack_only=args.touch_reward_team == 'attack',
      bot_difficulty=bot_shared,
      lateral_scaling=args.lateral_scaling,
      kick_hold_steps=args.kick_hold_steps,
      power_kicks=args.power_kicks,
      directions=args.directions,
      factored_actions=args.factored_actions,
      wide_practice_fraction=args.wide_practice_fraction,
      wide_practice_width=args.wide_practice_width,
      frozen_defence_horizon=defence_memory_window(args),
      # Only when a curriculum is on, so the env is otherwise built exactly
      # as before.
      **({} if pitch_scale is None else {'pitch_scale': pitch_scale}))
  # The launcher exports OMP_NUM_THREADS=1 so the env workers do not each
  # spawn a thread per core and thrash.  PyTorch reads that at import, which
  # also pins the update and the evaluation forward to a single core, and
  # those are the bulk of the job.  Raise it here, after the workers exist
  # (they pin themselves to one thread) so only this process widens.
  if args.torch_threads > 0:
    torch.set_num_threads(args.torch_threads)
  config = build_config(args, env.num_agents)
  print(json.dumps({
      'config': config,
      'frame_stack': args.frame_stack,
      'hidden_size': args.hidden_size,
      'entity_width': args.entity_width,
      'num_minibatches': args.num_minibatches,
      'observation': args.observation,
      'network': args.network,
      'num_workers': args.num_workers,
      'envs_per_worker': args.envs_per_worker,
      'compile': args.compile,
      'sort_players': args.sort_players,
      'evaluation_interval': args.evaluation_interval,
      'evaluation_workers': args.evaluation_workers,
      'evaluation_difficulties': args.evaluation_difficulties,
      'evaluation_episodes': args.evaluation_episodes,
      'ball_potential': args.ball_potential,
      'player_potential': args.player_potential,
      'player_potential_fade_speed': args.player_potential_fade_speed,
      'penalty_value': args.penalty_value,
      'fsp_defence_fraction': args.fsp_defence_fraction,
      'fsp_defence_recency': args.fsp_defence_recency,
      'fsp_defence_min_snapshots': args.fsp_defence_min_snapshots,
      'uniform_kl_min_coef': args.uniform_kl_min_coef,
      'adr_probe_fraction': args.adr_probe_fraction,
      'adr_buffer_size': args.adr_buffer_size,
      'adr_thresholds': [args.adr_low_threshold, args.adr_high_threshold],
      'adr_rule': args.adr_rule,
      'adr_high_ratio': args.adr_high_ratio,
      'adr_low_ratio': args.adr_low_ratio,
      'adr_max_lead': args.adr_max_lead,
      'adr_significance': args.adr_significance,
      'adr_min_improvement': args.adr_min_improvement,
      'adr_patience': args.adr_patience,
      'adr_probe_opponent': args.adr_probe_opponent,
      'adr_start_full': list(args.adr_start_full),
      'adr_probe_defence': args.adr_probe_defence,
      'lateral_scaling': args.lateral_scaling,
      'kick_hold_steps': args.kick_hold_steps,
      'power_kicks': args.power_kicks,
      'directions': args.directions,
      'factored_actions': args.factored_actions,
      'direction_harmonics': args.direction_harmonics,
      'wide_practice_fraction': args.wide_practice_fraction,
      'wide_practice_width': args.wide_practice_width,
      'adr_probe_refresh_interval': args.adr_probe_refresh_interval,
      'adr_probe_refresh_margin': args.adr_probe_refresh_margin,
      'opponent_snapshot_interval': args.opponent_snapshot_interval,
      'opponent_recency': args.opponent_recency,
      'fetch_reward': args.fetch_reward,
      'touch_reward': args.touch_reward,
      'touch_reward_anneal_end': args.touch_reward_anneal_end,
      'touch_reward_floor': args.touch_reward_floor,
      'touch_reward_team': args.touch_reward_team,
      'pitch_scale_ladder': list(args.pitch_scale_ladder),
      'pitch_scale_start': args.pitch_scale_start,
      'pitch_scale_end': args.pitch_scale_end,
      'keeper_waits': args.keeper_waits,
      'keeper_margin': args.keeper_margin,
      'adr_head_start_min': args.adr_head_start_min,
      'resume_state': args.resume_state,
      'bot_check_interval': args.bot_check_interval,
      'bot_check_episodes': args.bot_check_episodes,
      'bot_saturation_bite': args.bot_saturation_bite,
      'bot_toothless_checks': args.bot_toothless_checks,
      'bot_minimum_idle_rate': args.bot_minimum_idle_rate,
      'overlap_collection': args.overlap_collection,
      'acting_lag': args.acting_lag,
      'carry_lstm_memory': args.carry_lstm_memory,
      'frozen_defence_horizon': args.frozen_defence_horizon,
  }, sort_keys=True), flush=True)

  policy = FootballPolicy(env, hidden_size=args.hidden_size,
                          network=args.network,
                          direction_harmonics=args.direction_harmonics,
                          entity_width=args.entity_width,
                          carry_memory=args.carry_lstm_memory).to(
                              args.device)
  # Before the trainer: building it resets the env workers.
  if resume is not None:
    policy.load_state_dict(torch.load(resume['checkpoint'],
                                      map_location=args.device))
  start_adr_probe_defence(args, policy, adr_probe_defence)
  if opponent_pool is not None:
    if resume is not None:
      copied = opponent_pool.copy_from(resume['opponents'], resume['epoch'])
      print('OPPONENTS resumed {} snapshots from {} ({} copied now)'.format(
          resume_pool_size(resume['epoch'], args.opponent_snapshot_interval),
          resume['opponents'], copied), flush=True)
    opponent_pool.start(policy)
  if resume is not None:
    # Into the shared ranges before the trainer resets the env workers, so
    # no episode samples the start ranges (the opponent edge needs the
    # pool's count, set by start).
    adr.AutomaticDomainRandomization(
        shared=adr_shared, opponents=opponent_pool and opponent_pool.count
    ).load_metrics(resume['adr'])
  # --adr-head-start-min: lift the head-start range to its floor (from the
  # start range or a resumed one) before any episode samples it.
  adr_minimums = adr_range_minimums(args)
  if adr_minimums:
    lifted = adr.AutomaticDomainRandomization(
        shared=adr_shared, opponents=opponent_pool and opponent_pool.count,
        generations=adr_generations, minimums=adr_minimums
    ).enforce_minimums()
    print('ADR minimums {} (lifted: {})'.format(
        json.dumps(adr_minimums, sort_keys=True), ', '.join(lifted) or 'none'),
          flush=True)
  logger = None
  if args.wandb:
    logger = pufferl.WandbLogger({
        'wandb_project': args.wandb_project,
        'wandb_group': args.wandb_group,
        'tag': args.wandb_tag,
    })
  trainer = FootballPuffeRL(
      config, env, policy, logger=logger,
      log_interval_seconds=args.log_interval_seconds,
      overlap_collection=args.overlap_collection,
      acting_lag=args.acting_lag, update_threads=args.update_threads,
      graph_actor=args.graph_actor,
      graph_update=args.graph_update,
      carry_memory=args.carry_lstm_memory,
      compile_encoder=args.compile_encoder)
  # Probe results arrive in the episode infos the collector hands over.
  trainer.adr = adr.AutomaticDomainRandomization(
      shared=adr_shared, buffer_size=args.adr_buffer_size,
      low_threshold=args.adr_low_threshold,
      high_threshold=args.adr_high_threshold,
      rule=args.adr_rule, high_ratio=args.adr_high_ratio,
      low_ratio=args.adr_low_ratio, max_lead=args.adr_max_lead,
      significance=args.adr_significance,
      min_improvement=args.adr_min_improvement, patience=args.adr_patience,
      opponents=opponent_pool and opponent_pool.count,
      recency=args.opponent_recency, generations=adr_generations,
      minimums=adr_minimums)
  if resume is not None:
    resume_trainer(trainer, resume)
  trainer.reads_policy = lambda epoch: (
      epoch % args.evaluation_interval == 0 or
      opponent_pool is not None and opponent_pool.due(epoch))
  filler = None
  if args.gpu_filler and args.device == 'cuda':
    from gfootball.examples.gpu_filler import GpuFiller
    filler = GpuFiller().start()
  if args.benchmark_epochs:
    try:
      print('BENCHMARK ' + json.dumps(
          benchmark(trainer, args.benchmark_epochs), sort_keys=True),
          flush=True)
    except BaseException:
      import traceback
      traceback.print_exc()
      os._exit(1)
    # PufferLib's Multiprocessing close can hang at interpreter exit once the
    # workers are gone; a benchmark has nothing to save.
    os._exit(0)
  play_interval = args.evaluation_play_interval or args.evaluation_interval
  if play_interval % args.evaluation_interval:
    raise ValueError('--evaluation-play-interval must be a multiple of '
                     '--evaluation-interval')
  try:
    while trainer.global_step < config['total_timesteps']:
      if opponent_pool is not None:
        opponent_pool.save_if_due(trainer.epoch, trainer.uncompiled_policy)
      if touch_scale is not None:
        touch_scale.value = touch_reward_scale(
            trainer.global_step, config['total_timesteps'], args.touch_reward,
            args.touch_reward_anneal_end, args.touch_reward_floor)
      if pitch_scale is not None:
        pitch_scale.value = pitch_scale_at(
            trainer.global_step, config['total_timesteps'],
            args.pitch_scale_ladder, args.pitch_scale_start,
            args.pitch_scale_end)
      if trainer.epoch % args.evaluation_interval == 0:
        started = time.time()
        metrics = trainer.adr.metrics()
        if pitch_scale is not None:
          metrics['pitch/scale'] = pitch_scale.value
        if touch_scale is not None:
          metrics['touch/scale'] = touch_scale.value
          metrics['touch/per_episode'] = trainer.take_touches_per_episode()
        metrics.update(trainer.outcome_stats.summary())
        metrics.update(trainer.take_probe_opponents())
        play = trainer.epoch % play_interval == 0
        if play:
          metrics.update(evaluator.baseline(trainer.uncompiled_policy))
        if bot_check is not None:
          if bot_check.due(trainer.epoch):
            metrics.update(bot_check.run(trainer.uncompiled_policy,
                                         trainer.adr))
          metrics['bot/difficulty'] = bot_check.ladder.difficulty
        # Against the bot the probes play now (after any raise), or without
        # bot probes the bot at its starting difficulty, so every run keeps
        # a progress curve against a defence that is not its own.
        if play:
          metrics.update(evaluator.versus(trainer.uncompiled_policy,
                                          BOT_DEFENCE, 'vs_bot'))
        if (snapshot_probe and trainer.epoch > 0 and
            args.adr_probe_refresh_interval > 0 and
            trainer.epoch % args.adr_probe_refresh_interval == 0):
          metrics.update(refresh_adr_probe_defence(
              args, evaluator, trainer.uncompiled_policy, adr_probe_defence))
          if metrics['adr_probe/replaced']:
            # Keep every probe defence the run has used.
            shutil.copyfile(adr_probe_defence, os.path.join(
                args.data_dir,
                'adr_probe_defence_epoch{}.pt'.format(trainer.epoch)))
        metrics['evaluation_wall_seconds'] = time.time() - started
        trainer.evaluation_metrics = metrics
        print('ADR {}'.format(json.dumps(
            {'epoch': trainer.epoch,
             'optimizer_steps': trainer.ppo.optimizer_steps,
             **metrics}, sort_keys=True)), flush=True)
      trainer.evaluate()
      trainer.train()
      if args.fetch_reward and trainer.epoch % 50 == 0:
        summary = trainer.fetch_drill_stats.summary()
        if summary is not None:
          print('DRILL {}'.format(json.dumps(
              {'epoch': trainer.epoch, 'step': trainer.global_step,
               **summary}, sort_keys=True)), flush=True)
  finally:
    if filler is not None:
      filler.stop()
    # The model is saved first: closing the evaluation pools can hang.
    try:
      model_path = trainer.close()
      if logger is not None:
        logger.close(model_path)
      print('Saved model: {}'.format(model_path), flush=True)
    finally:
      evaluator.close()


if __name__ == '__main__':
  main()
