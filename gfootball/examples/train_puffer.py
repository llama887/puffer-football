#!/usr/bin/env python3
"""Recurrent PPO self-play training on ADR scenes (gfootball/adr.py).

One shared trunk feeds an LSTM; the actor and critic read the same recurrent
state and train under a single optimizer.  The vector env always exposes 22
agent rows, but some are hidden (a frozen probe defence, the first step of a
scene with held directions), so every loss is masked down to the rows the
learner actually played.
"""

import argparse
import contextlib
from collections import defaultdict
import filecmp
import json
import math
import multiprocessing
import os
import shutil
import time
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
from gfootball.env import kick_hold
from gfootball.env import pitch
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


def normalize_advantages(advantages):
  advantages = advantages.float()
  return ((advantages - advantages.mean()) /
          advantages.std(unbiased=False).clamp_min(1e-8))


def explained_variance(predictions, targets):
  """Fraction of return variance the critic accounts for."""
  predictions = predictions.float()
  targets = targets.float()
  target_variance = targets.var(unbiased=False)
  if target_variance == 0:
    return float('nan')
  return (1 - (targets - predictions).var(unbiased=False) /
          target_variance).item()


def policy_diagnostics(logits):
  """Small policy-health signals that expose uniform or collapsed behavior."""
  probabilities = torch.softmax(logits.float(), dim=-1)
  top_two = probabilities.topk(2, dim=-1).values
  entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(-1)
  return {
      'policy_entropy_fraction': entropy.mean() / math.log(logits.shape[-1]),
      'policy_max_abs_logit': logits.float().abs().max(),
      'policy_max_probability': top_two[:, 0].mean(),
      'policy_probability_margin': (top_two[:, 0] - top_two[:, 1]).mean(),
  }


def _evaluation_metrics(rows, action_counts, decisions, active_logits_rows,
                        recurrent_horizon, action_names=ACTION_NAMES):
  diagnostics = policy_diagnostics(torch.cat(active_logits_rows))
  action_counts = action_counts.cpu()
  decisions = max(1, int(decisions))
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


class GraphedActor:
  """forward_eval plus action sampling, replayed as one CUDA graph.

  The async collector always acts for the same number of rows, and one
  eager forward is ~35 small kernel launches for very little arithmetic.
  The graph reads the policy's parameters in place, so weight updates (the
  optimizer, or copy_ into the acting copy) need no recapture.  Outputs are
  overwritten by the next call and must be consumed before it.

  Sampling uses no RNG inside the graph: uniform noise is drawn eagerly and
  passed in, and the action is argmax(logits + Gumbel(noise)), which is an
  exact sample from softmax(logits).  A graph that consumes the default
  generator conflicts with the training graph that also does.

  Returns the action, its log-prob, the log-probabilities of every action
  (the distribution it was drawn from, which the past KL needs), the value
  and the new memory.
  """

  def __init__(self, policy, rows, observation_size, device, stream):
    hidden = policy.hidden_size
    self.policy = policy
    self.rows = rows
    self.observations = torch.zeros(rows, observation_size, device=device)
    self.hidden = torch.zeros(rows, hidden, device=device)
    self.cell = torch.zeros(rows, hidden, device=device)
    self.done = torch.zeros(rows, device=device)
    self.uniform = torch.full((rows, policy.action_count), 0.5,
                              device=device)
    # Graphs cannot be captured on the default stream.
    stream = stream or torch.cuda.Stream(device=device)
    torch.cuda.current_stream().synchronize()
    with torch.cuda.stream(stream):
      for _ in range(3):
        self._act()
    stream.synchronize()
    self.graph = torch.cuda.CUDAGraph()
    # thread_local: the GPU filler thread keeps replaying its own graph.
    with torch.cuda.graph(self.graph, stream=stream,
                          capture_error_mode='thread_local'):
      self.outputs = self._act()

  def _act(self):
    state = {'lstm_h': self.hidden, 'lstm_c': self.cell, 'done': self.done}
    with torch.no_grad():
      logits, value = self.policy.forward_eval(self.observations, state)
      log_probabilities = torch.log_softmax(logits.float(), dim=-1)
      gumbel = -torch.log(-torch.log(self.uniform.clamp(1e-20, 1 - 1e-7)))
      action = (log_probabilities + gumbel).argmax(dim=-1)
      logprob = log_probabilities.gather(1, action[:, None]).squeeze(1)
    return (action, logprob, log_probabilities, value, state['lstm_h'],
            state['lstm_c'])

  def __call__(self, observations, hidden, cell, done):
    self.observations.copy_(observations)
    self.hidden.copy_(hidden)
    self.cell.copy_(cell)
    self.done.copy_(done)
    self.uniform.uniform_()
    self.graph.replay()
    return self.outputs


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
  the past KL is taken against exactly the policy that acted.  With
  graph_actor the acting forward replays as one CUDA graph.

  `rollout` holds the buffers (observations, actions, logprobs, the acting
  policy's acting_log_probabilities over every action, rewards, terminals,
  values; one row per agent segment); `on_batch(infos, steps)`
  receives every batch's episode infos and its agent steps; `profile(name)`
  times the phases.
  """

  def __init__(self, vecenv, policy, rollout, horizon, device,
               carry_memory=False, overlap=False, graph_actor=False,
               amp_context=None, on_batch=None, profile=None):
    self.vecenv = vecenv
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
    self.graphed_actor = None
    self.acting_policy = policy
    self.acting_stream = None
    if self.overlap:
      import copy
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

  def collect_during_update(self):
    """With overlap: keep the environments busy until the update queued on
    the GPU has finished, then give the actor the new weights.  Without
    overlap there is nothing to do."""
    if not self.overlap:
      return
    finished = torch.cuda.Event()
    finished.record()
    while not finished.query():
      if self._workers_ready():
        self._collect_batch()
    self._sync_acting_policy()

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
      for target, source in zip(self.acting_policy.state_dict().values(),
                                self.policy.state_dict().values()):
        target.copy_(source)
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

  def _workers_ready(self):
    """True if recv() would return a batch without waiting."""
    vecenv = self.vecenv
    if len(vecenv.ready_workers) >= vecenv.workers_per_batch:
      return True
    waiting = vecenv.waiting_workers
    if not waiting:
      return False
    ready = np.count_nonzero(
        vecenv.buf['semaphores'][waiting] >= pufferlib.vector.MAIN)
    return len(vecenv.ready_workers) + ready >= vecenv.workers_per_batch

  def _collect_batch(self):
    """Receive one batch of matches, act for them and store the step."""
    profile = self._profile
    device = self.device
    horizon = self.horizon
    per_env = self.agents_per_env
    rollout = self.rollout

    profile('env')
    o, r, d, t, info, agent_ids, mask = self.vecenv.recv()

    profile('eval_misc')
    agent_ids = np.asarray(agent_ids)
    matches = agent_ids[::per_env] // per_env
    pending = (self.pending_block[matches] >= 0 if self._has_bootstrap
               else np.zeros(len(matches), dtype=bool))
    starting = matches[self.match_block[matches] < 0]
    fresh_matches = []
    for match in starting:
      if self.free_blocks:
        self.match_block[match] = self.free_blocks.pop()
        self.match_step[match] = 0
        fresh_matches.append(match)
    fresh_matches = np.asarray(fresh_matches, dtype=np.int64)
    recording = self.match_block[matches] >= 0
    self.discarded_steps += int((~recording).sum())

    stream = (torch.cuda.stream(self.acting_stream)
              if self.acting_stream is not None else contextlib.nullcontext())
    with stream:
      agent_index = torch.as_tensor(agent_ids, device=device)
      if len(fresh_matches):
        fresh = torch.as_tensor(
            (fresh_matches[:, None] * per_env +
             self.agent_offsets).ravel(), device=device)
        if self.carry_memory:
          # The segment continues its match's memory; keep where it started
          # so training can replay the segment from the same state.
          block_rows = torch.as_tensor(
              (self.match_block[fresh_matches][:, None] * per_env +
               self.agent_offsets).ravel(), device=device)
          self.segment_h[block_rows] = self.agent_h[fresh]
          self.segment_c[block_rows] = self.agent_c[fresh]
        else:
          # Every segment starts from zero memory, as PuffeRL's windows do.
          self.agent_h[fresh] = 0
          self.agent_c[fresh] = 0

      profile('eval_copy')
      o_device = torch.as_tensor(o).to(device)
      r = torch.as_tensor(r).to(device)
      d = torch.as_tensor(d).to(device)

      profile('eval_forward')
      with torch.no_grad(), self._amp_context():
        hidden = self.agent_h[agent_index]
        cell = self.agent_c[agent_index]
        if self.graph_actor and self.graphed_actor is None:
          self.graphed_actor = GraphedActor(
              self.acting_policy, len(agent_ids), o_device.shape[-1], device,
              self.acting_stream)
        if (self.graphed_actor is not None and
            self.graphed_actor.rows == len(agent_ids)):
          (action, logprob, log_probabilities, value, new_hidden,
           new_cell) = self.graphed_actor(o_device, hidden, cell, d)
        else:
          state = {'lstm_h': hidden, 'lstm_c': cell, 'done': d}
          logits, value = self.acting_policy.forward_eval(o_device, state)
          action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
          log_probabilities = torch.log_softmax(logits.float(), dim=-1)
          new_hidden, new_cell = state['lstm_h'], state['lstm_c']
        # Rewards are stored unclipped.  Clipping to [-1, 1] cut the terminal
        # refund of potential-based shaping (up to 2 * ball scale), so the
        # shaping stopped telescoping and changed what is optimal.

      profile('eval_copy')
      with torch.no_grad():
        self.agent_h[agent_index] = new_hidden
        self.agent_c[agent_index] = new_cell
        if pending.any():
          # Complete the boundary transition for segments that ended at
          # step horizon - 1 on the previous recv() for these matches.
          p_keep = np.repeat(pending, per_env)
          p_keep_rows = torch.as_tensor(np.flatnonzero(p_keep), device=device)
          p_rows = torch.as_tensor(
              (self.pending_block[matches[pending]][:, None] * per_env +
               self.agent_offsets).ravel(), device=device)
          rollout.bootstrap_rewards[p_rows] = r[p_keep_rows].to(
              rollout.bootstrap_rewards.dtype)
          rollout.bootstrap_terminals[p_rows] = d[p_keep_rows].to(
              rollout.bootstrap_terminals.dtype)
          rollout.bootstrap_values[p_rows] = value.flatten()[p_keep_rows].to(
              rollout.bootstrap_values.dtype)
        if recording.any():
          # Only matches holding a block are stored; the rest (no free block
          # while an update runs) act, and start a fresh segment later.
          keep = np.repeat(recording, per_env)
          keep_rows = torch.as_tensor(np.flatnonzero(keep), device=device)
          rows = torch.as_tensor(
              (self.match_block[matches[recording]][:, None] * per_env +
               self.agent_offsets).ravel(), device=device)
          steps = torch.as_tensor(np.repeat(
              self.match_step[matches[recording]], per_env), device=device)
          # Indexed writes, unlike PuffeRL's slice writes, do not cast.
          rollout.observations[rows, steps] = o_device[keep_rows].to(
              rollout.observations.dtype)
          rollout.actions[rows, steps] = action[keep_rows].to(
              rollout.actions.dtype)
          rollout.logprobs[rows, steps] = logprob[keep_rows].to(
              rollout.logprobs.dtype)
          rollout.acting_log_probabilities[rows, steps] = log_probabilities[
              keep_rows].to(rollout.acting_log_probabilities.dtype)
          rollout.rewards[rows, steps] = r[keep_rows].to(rollout.rewards.dtype)
          rollout.terminals[rows, steps] = d[keep_rows].to(
              rollout.terminals.dtype)
          rollout.values[rows, steps] = value.flatten()[keep_rows].to(
              rollout.values.dtype)
        action = action.cpu().numpy()

    if pending.any():
      for match in matches[pending]:
        self.complete_blocks.append(int(self.pending_block[match]))
        self.pending_block[match] = -1

    recorded = matches[recording]
    self.match_step[recorded] += 1
    for match in recorded[self.match_step[recorded] >= horizon]:
      if self._has_bootstrap:
        self.pending_block[match] = int(self.match_block[match])
      else:
        self.complete_blocks.append(int(self.match_block[match]))
      self.match_block[match] = -1

    profile('eval_misc')
    self._on_batch(info, int(mask.sum()))

    profile('env')
    self.vecenv.send(action)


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
  """

  # Loss statistics accumulated on the GPU inside the step and read back
  # once, when the epoch is logged.
  LOSS_NAMES = ('policy_loss', 'value_loss', 'entropy', 'gradient_norm',
                'old_approx_kl', 'approx_kl', 'clipfrac', 'importance',
                'minibatch_transitions', 'past_kl', 'uniform_kl')

  def __init__(self, policy, optimizer, rollout, config, graph=False,
               starting_memory=None, capture_policy=None):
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

  def update(self, rows, values, advantages, returns, trainable):
    """Train on buffer rows `rows`; returns the loss totals (LOSS_NAMES),
    summed over all update_epochs * num_minibatches optimizer steps.  Each
    call is one training iteration of the uniform-KL anneal."""
    self.updates += 1
    self.uniform_kl_weight = max(
        float(self.config.get('uniform_kl_min_coef', 0.0)),
        self.config['uniform_kl_base_coef'] /
        self.updates ** self.config['uniform_kl_power'])
    self._stage(values, advantages, returns, trainable)
    epochs = int(self.config['update_epochs'])
    requested_mb = max(1, int(self.config.get('num_minibatches', 1)))
    num_rows = int(rows.numel())
    mb_count = min(requested_mb, max(1, num_rows))
    self.last_minibatches = mb_count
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
        self._update_graph.replay()
        self.optimizer_steps += 1
      return self.totals.clone()

    # Shuffled minibatches of segments per epoch.
    mb_size = num_rows // mb_count
    usable = mb_size * mb_count
    schedule = []
    for _ in range(epochs):
      perm = rows[torch.randperm(num_rows, device=rows.device)]
      if self.graph or num_rows % mb_count == 0:
        chunks = perm[:usable].view(mb_count, mb_size)
      else:
        chunks = torch.tensor_split(perm, mb_count)
      for mb_rows in chunks:
        reset = self._capture_policy.reset_flags(
            self.rollout.observations[mb_rows],
            self.rollout.terminals[mb_rows])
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
    for index in range(first, len(schedule)):
      mb_rows, reset = schedule[index]
      order, inverse, _ = episode_pieces(reset, capacity)
      self._update_rows.copy_(mb_rows)
      self._update_order.copy_(order)
      self._update_inverse.copy_(inverse)
      self._update_graph.replay()
      self.optimizer_steps += 1
    return self.totals.clone()

  def _stage(self, values, advantages, returns, trainable):
    """Copy the epoch into fixed buffers, which a captured step reads."""
    if self._epoch_values is None:
      self._epoch_values = torch.zeros_like(values)
      self._epoch_advantages = torch.zeros_like(values)
      self._epoch_returns = torch.zeros_like(values)
      self._epoch_weight = torch.zeros_like(values)
      self._uniform_kl_weight = torch.zeros((), device=values.device)
      self.totals = torch.zeros(len(self.LOSS_NAMES), device=values.device)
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

    logits, new_values = policy(
        rollout.observations[index],
        {'episode_pieces': pieces, **self._starting_memory(index)})
    log_policy = torch.log_softmax(logits.float(), dim=-1)
    probabilities = log_policy.exp()
    new_logprobs = log_policy.gather(
        1, rollout.actions[index].reshape(-1, 1).long()).view(mask.shape)
    entropy = -(probabilities * log_policy).sum(-1).view(mask.shape)
    acting = rollout.acting_log_probabilities[index].reshape(
        log_policy.shape)
    past_kl = (probabilities * (log_policy - acting)).sum(-1).view(mask.shape)
    uniform_kl = math.log(log_policy.shape[-1]) - entropy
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
    # thread_local: the GPU filler thread keeps launching its own kernels.
    with torch.cuda.graph(graph, pool=self._update_pool,
                          capture_error_mode='thread_local'):
      self._step(policy, self._update_rows, static)
    self.optimizer_steps = steps
    self._update_graph = graph
    del previous
    self.captures += 1


class FootballPuffeRL(pufferl.PuffeRL):
  """PPO self-play: a SegmentCollector feeds a PpoUpdate.

  PuffeRL owns the rollout buffers, the optimizer, logging and checkpoints;
  the collector fills the buffers from matches running at their own pace
  (the vecenv must be asynchronous), and the update trains on the rows the
  learner actually played.
  """

  def __init__(self, config, vecenv, policy, logger=None,
               log_interval_seconds=0.25, overlap_collection=False,
               graph_actor=False, graph_update=False, carry_memory=False):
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
          eps=config['adam_eps'], capturable=True)
    # The ADR randomizer that records probe results (set by main).
    self.adr = None
    # The acting policy's log-probabilities over every action, per stored
    # step: the past KL's pi_data (PpoUpdate).  PuffeRL keeps only the
    # sampled action's.
    self.acting_log_probabilities = torch.zeros(
        *self.logprobs.shape, vecenv.single_action_space.n,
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
    self.collector = SegmentCollector(
        vecenv, self.uncompiled_policy, rollout, config['bptt_horizon'],
        config['device'], carry_memory=carry_memory,
        overlap=overlap_collection and cuda,
        graph_actor=graph_actor and cuda, amp_context=lambda: self.amp_context,
        on_batch=self._record_batch,
        profile=lambda name: self.profile(name, self.epoch))
    self.ppo = PpoUpdate(
        self.policy, self.optimizer, rollout, config, graph=graph_update,
        starting_memory=self.collector.starting_memory,
        capture_policy=self.uncompiled_policy)
    self.active_steps = torch.zeros((), dtype=torch.long,
                                    device=config['device'])
    self.last_active_steps = 0
    self.last_active_log_time = time.time()
    self.evaluation_metrics = {}
    # Diagnostics are only computed on epochs that are logged, so this also
    # sets how often the trainer pays for them.
    self.log_interval_seconds = float(log_interval_seconds)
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
    self.collector.collect_epoch()
    profile.end()
    return self.stats

  def train(self):
    profile = self.profile
    epoch = self.epoch
    profile('train', epoch)
    profile('train_misc', epoch, nest=True)
    config = self.config
    collector = self.collector
    done_training = (
        self.global_step >= config['total_timesteps'])
    log_epoch = (done_training or self.global_step == 0 or
                 time.time() > self.last_log_time + self.log_interval_seconds)
    losses = {}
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
    num_segments = int(segment_index.numel())
    if num_segments == 0:
      raise RuntimeError('rollout contains no controlled agents')

    # Statistics come only from training rollouts, never from the held-out
    # evaluation, so evaluation stays a clean measurement.
    self.uncompiled_policy.normalizer.update(self.observations[trainable])
    if log_epoch:
      losses['observation_scale_mean'] = float(
          self.uncompiled_policy.normalizer.var.sqrt().mean().item())
      losses['pre_update_explained_variance'] = explained_variance(
          rollout_values[trainable], returns[trainable])

    if config['anneal_lr']:
      set_learning_rate(self.optimizer, cosine_learning_rate(
          config['learning_rate'], self.global_step,
          config['total_timesteps']))
    # Every loss is a masked mean over the (segment, step) grid of each
    # minibatch (a fixed count, so a captured update keeps its shapes),
    # without the data-dependent shapes that force a GPU sync on every step.
    totals = self.ppo.update(rows, rollout_values, advantages, returns,
                             trainable)
    num_minibatches = config['update_epochs'] * self.ppo.last_minibatches

    collector.collect_during_update()

    profile('train_misc', epoch)
    self.active_steps += trainable.sum()

    if log_epoch:
      for name, value in zip(PpoUpdate.LOSS_NAMES,
                             (totals / num_minibatches).tolist()):
        losses[name] = value
      active_steps = int(self.active_steps.item())
      now = time.time()
      reward_signs = torch.stack((
          (self.rewards[active] > 0).float().mean(),
          (self.rewards[active] < 0).float().mean(),
          advantages[trainable].mean(),
          advantages[trainable].std(unbiased=False),
          active.float().mean())).tolist()
      losses.update({
          'optimizer_steps': float(self.ppo.optimizer_steps),
          'update_captures': float(self.ppo.captures),
          'ppo_minibatches': float(num_minibatches),
          'active_agent_fraction': reward_signs[4],
          'active_transitions': float(trainable.sum().item()),
          'active_segments': float(num_segments),
          'advantage_mean': reward_signs[2],
          'advantage_std': reward_signs[3],
          'positive_reward_fraction': reward_signs[0],
          'negative_reward_fraction': reward_signs[1],
          'learning_rate': float(self.optimizer.param_groups[0]['lr']),
          'past_kl_coef': float(config['past_kl_coef']),
          'uniform_kl_coef': self.ppo.uniform_kl_weight,
          'active_SPS': (
              (active_steps - self.last_active_steps) /
              max(1e-6, now - self.last_active_log_time)),
      })
      self.last_active_steps = active_steps
      self.last_active_log_time = now

      # Post-update health has to replay whole segments: a recurrent critic
      # scored from a zeroed hidden state is not the critic that acts.
      with torch.no_grad():
        index = segment_index[:min(64, num_segments)]
        sample_mask = trainable[index]
        post_logits, post_values = self.policy(
            self.observations[index],
            {'done': self.terminals[index],
             **collector.starting_memory(index)})
        post_logits = post_logits.view(*sample_mask.shape, -1)[sample_mask]
        for name, value in policy_diagnostics(post_logits).items():
          losses[name] = value.item()
        losses['post_update_explained_variance'] = explained_variance(
            post_values[sample_mask], returns[index][sample_mask])
      losses['explained_variance'] = losses['pre_update_explained_variance']

      # Fractions of the decisions (a factored policy's direction and
      # button counts each add up to the decisions).
      action_counts = self.action_layout.counts(
          self.actions[active].long().cpu().numpy())
      decisions = max(1, int(active.sum()))
      action_fractions = (action_counts / decisions).tolist()
      for index, name in enumerate(self.action_names):
        losses['action_{}_fraction'.format(name)] = action_fractions[index]
      losses['max_action_fraction'] = max(action_fractions)
      losses['shot_fraction'] = action_fractions[
          self.action_names.index('shot')]
      losses.update(self.evaluation_metrics)

    profile.end()
    logs = None
    self.epoch += 1
    if log_epoch:
      self.losses = losses
      logs = self.mean_and_log()
      self.print_dashboard()
      self.stats = defaultdict(list)
      self.last_log_time = time.time()
      self.last_log_step = self.global_step
      profile.clear()
    if self.epoch % config['checkpoint_interval'] == 0 or done_training:
      self.save_checkpoint()
    return logs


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
  play without shaping and without probes.  A snapshot defence keeps
  memory for defence_memory_window steps.  Its arguments are checked when it
  is built, so main builds it before any env worker starts.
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
    return evaluate_episodes(
        policy, pool, self._args.evaluation_episodes,
        self._args.seed + 1000000 + int(round(1000 * difficulty)),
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
    return evaluate_episodes(
        policy, pool, episodes, self._args.seed + 2000000, self._args.device,
        recurrent_horizon=self._memory_window,
        directions=self._args.directions,
        factored_actions=self._args.factored_actions,
        power_kicks=self._args.power_kicks)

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
  optimizer.load_state_dict(saved['optimizer_state_dict'])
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

  def save_if_due(self, epoch, policy):
    """Add `policy` as the newest snapshot every --opponent-snapshot-interval
    epochs (not at epoch 0: start saved that one)."""
    if epoch > 0 and epoch % self._interval == 0:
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
  parser.add_argument('--possession-potential', type=float, default=0.0,
                      help='potential-based shaping: +this to the team that '
                           'owns the ball, -this to the other, 0 when it is '
                           'loose; added to the ball potential; 0 disables')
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
  parser.add_argument('--dead-ball-touches', type=int, default=0,
                      help='with --touch-reward: up to this many more touch '
                           'payments per agent per episode, each for gaining '
                           'a dead ball (loose and still for 1 s); 0 is off')
  parser.add_argument('--touch-reward-anneal-end', type=float, default=0.8,
                      help='share of --total-timesteps at which the touch '
                           'reward reaches --touch-reward-floor')
  parser.add_argument('--match-fraction', type=float, default=0.0,
                      help='share of training (non-probe) episodes played as '
                           'a full self-play match from the kick-off '
                           '(adr.MATCH) instead of an ADR scene')
  parser.add_argument('--match-steps', type=int, default=600,
                      help='length of a --match-fraction match in steps')
  parser.add_argument('--foul-reward', type=float, default=0.0,
                      help='a scene ending in a foul pays the fouled team '
                           'this times puffer_env.foul_value (1 for a '
                           'penalty) and charges the fouling team as much; '
                           '0 leaves fouls free.  Not with --penalty-value, '
                           'which pays penalties only')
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
  parser.add_argument('--adr-buffer-size', type=int, default=256,
                      help='probe results per edge before it may move; 256 '
                           'measures a ~0.4 success rate to +-0.03 (64: '
                           '+-0.06, about the gap between an edge and the '
                           'rest of training, so edges mostly random-walked '
                           'in the 2026-11-04 runs)')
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
  parser.add_argument('--adr-mirror', default=(),
                      type=lambda text: tuple(n for n in text.split(',') if n),
                      help='comma-separated ADR settings symmetric about 0 '
                           '(ball_lateral) whose two edges share one probe '
                           'tally and move together')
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
  parser.add_argument('--async-batch-workers', type=int, default=None,
                      help='workers per collected batch (default: a third '
                           'of the workers); matches run at their own pace, '
                           'so engine resets never stall the others')
  parser.add_argument('--compile', action=argparse.BooleanOptionalAction,
                      default=False,
                      help='torch.compile the BPTT forward pass')
  parser.add_argument('--compile-mode', default='max-autotune-no-cudagraphs')
  parser.add_argument('--log-interval-seconds', type=float, default=0.25,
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
    # Only the trainer's stream: the GPU filler has its own.
    if trainer.config['device'] == 'cuda':
      torch.cuda.current_stream().synchronize()

  for _ in range(warmup):
    trainer.evaluate()
    trainer.train()
  rollout = update = 0.0
  steps = trainer.global_step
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
  collector = trainer.collector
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
  if args.foul_reward and args.penalty_value:
    raise ValueError('--foul-reward already pays the attack for a penalty; '
                     'set it or --penalty-value, not both')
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
  # Checks ADR arguments, --adr-head-start-min, --adr-mirror and
  # --keeper-margin before any env worker starts.
  adr.AutomaticDomainRandomization(
      low_threshold=args.adr_low_threshold,
      high_threshold=args.adr_high_threshold,
      rule=args.adr_rule,
      high_ratio=args.adr_high_ratio,
      low_ratio=args.adr_low_ratio,
      max_lead=args.adr_max_lead,
      minimums=adr_range_minimums(args),
      mirror=args.adr_mirror)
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
  env = make_vector_env(
      num_envs=num_envs, num_workers=args.num_workers, batch_size=num_envs,
      async_batch_workers=_async_batch_workers(args, args.num_workers),
      reserved_cpus=0, seed=args.seed, frame_stack=args.frame_stack,
      sort_players=args.sort_players, observation=args.observation,
      # Shaping is a training signal only.  Evaluation is judged on goals,
      # so the evaluation envs are built without it.
      ball_potential_scale=args.ball_potential,
      player_potential_scale=args.player_potential,
      player_potential_fade_speed=args.player_potential_fade_speed,
      possession_potential_scale=args.possession_potential,
      potential_gamma=args.gamma,
      penalty_value=args.penalty_value,
      fsp_defence_fraction=args.fsp_defence_fraction,
      fsp_defence_recency=args.fsp_defence_recency,
      fsp_defence_min_snapshots=args.fsp_defence_min_snapshots,
      adr_shared=adr_shared,
      adr_probe_fraction=args.adr_probe_fraction,
      adr_generations=adr_generations,
      # So a worker probes only edges the trainer can still move.
      adr_minimums=adr_range_minimums(args),
      adr_probe_defence=adr_probe_defence,
      opponent_dir=opponent_pool and opponent_pool.directory,
      adr_opponents=opponent_pool and opponent_pool.count,
      adr_opponent_recency=args.opponent_recency,
      keeper_waits=args.keeper_waits,
      keeper_margin=args.keeper_margin,
      adr_probe_opponent=args.adr_probe_opponent,
      fetch_reward=args.fetch_reward,
      touch_scale=touch_scale,
      dead_ball_touches=args.dead_ball_touches,
      touch_attack_only=args.touch_reward_team == 'attack',
      bot_difficulty=bot_shared,
      lateral_scaling=args.lateral_scaling,
      kick_hold_steps=args.kick_hold_steps,
      power_kicks=args.power_kicks,
      directions=args.directions,
      factored_actions=args.factored_actions,
      wide_practice_fraction=args.wide_practice_fraction,
      match_fraction=args.match_fraction,
      match_steps=args.match_steps,
      foul_reward=args.foul_reward,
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
      'possession_potential': args.possession_potential,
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
      'adr_mirror': list(args.adr_mirror),
      'adr_probe_defence': args.adr_probe_defence,
      'lateral_scaling': args.lateral_scaling,
      'kick_hold_steps': args.kick_hold_steps,
      'power_kicks': args.power_kicks,
      'directions': args.directions,
      'factored_actions': args.factored_actions,
      'direction_harmonics': args.direction_harmonics,
      'wide_practice_fraction': args.wide_practice_fraction,
      'match_fraction': args.match_fraction,
      'match_steps': args.match_steps,
      'foul_reward': args.foul_reward,
      'wide_practice_width': args.wide_practice_width,
      'adr_probe_refresh_interval': args.adr_probe_refresh_interval,
      'adr_probe_refresh_margin': args.adr_probe_refresh_margin,
      'opponent_snapshot_interval': args.opponent_snapshot_interval,
      'opponent_recency': args.opponent_recency,
      'fetch_reward': args.fetch_reward,
      'touch_reward': args.touch_reward,
      'touch_reward_anneal_end': args.touch_reward_anneal_end,
      'dead_ball_touches': args.dead_ball_touches,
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
      graph_actor=args.graph_actor,
      graph_update=args.graph_update,
      carry_memory=args.carry_lstm_memory)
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
      minimums=adr_minimums, mirror=args.adr_mirror)
  if resume is not None:
    resume_trainer(trainer, resume)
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
