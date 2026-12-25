"""Matches in worker processes that act for themselves.

With MatchWorkers the trainer chooses every action: each step of a match
sends its observations to the GPU and waits for the answer, in a batch with
other matches.  Here every match has a process that runs the policy on its own
CPU core too (libgame.EntityPolicy, a fraction of a millisecond per match
step) and plays on without asking anybody.  It writes what it played into
blocks of shared memory, a block being one training segment: `horizon` steps
of all the match's agents, with the memory it started from and the reward,
end flag and value that follow its last step.  The trainer only

* publishes new weights (`publish`), which a match takes when it is its turn: at
  a step of its segments that is the match's own (`take_turns`);
* says how far the matches may play (`allow`), so that none goes past its turn
  before the weights it should go on with are there;
* collects finished blocks (`poll`), hands them back once copied (`release`);
* holds the matches while it wants no more steps at all (`pause`).

What the learner sees is what a central actor would have recorded: the
action's log-probability and the log-probabilities of everything it was drawn
from, under the weights that chose it, step by step.
"""

import ctypes
import mmap
import multiprocessing
import os
import time
import traceback
from typing import NamedTuple

import gfootball_engine as libgame
import numpy as np

# What a match is asked to do; cleared by its process when done.
_NOTHING, _RESET, _CLOSE = range(3)
# Published weights rotate through this many places, so matches can finish a
# step on the previous ones while new ones are written.
_WEIGHT_SLOTS = 4
# Blocks per match: one being played, one to go on with, one being copied.
_BLOCKS_PER_MATCH = 3
# As many segments as a match likes (`allow`).
_NO_LIMIT = np.iinfo(np.int64).max // 2
# Keeps the sampling noise apart from the streams the env itself seeds.
_NOISE_STREAM = 0xac7


class ActorNetwork(NamedTuple):
  """The sizes of the policy that acts: EntityPolicy's arguments."""

  layers: int
  hidden: int
  directions: int
  buttons: int

  def build(self):
    return libgame.EntityPolicy(*self)


def supported():
  """Whether this machine's CPU can run the policy (EntityPolicy)."""
  return (hasattr(libgame, 'EntityPolicy') and
          libgame.entity_policy_supported())


def _shared_array(shape, dtype):
  """A page-aligned zeroed array that forked processes share."""
  count = int(np.prod(shape))
  return np.frombuffer(
      mmap.mmap(-1, max(count * np.dtype(dtype).itemsize, 1)), dtype=dtype,
      count=count).reshape(shape)


def block_fields(agents, horizon, observation_size, network):
  """The parts of a block in order, (name, shape); all are 4 bytes wide:
  int32 actions, float32 the rest."""
  steps = (agents, horizon)
  return (
      ('observations', steps + (observation_size,)),
      # Of every direction, then of every button.
      ('log_probabilities', steps + (network.directions + network.buttons,)),
      ('actions', steps), ('logprobs', steps), ('values', steps),
      # Of the step before: as in PufferLib, what came with the observation.
      ('rewards', steps), ('terminals', steps),
      # What came with the observation after the last step, and its value.
      ('bootstrap_rewards', (agents,)), ('bootstrap_terminals', (agents,)),
      ('bootstrap_values', (agents,)),
      # The memory before the first step (before end flags clear it).
      ('start_h', (agents, network.hidden)),
      ('start_c', (agents, network.hidden)))


def _block_views(block, fields):
  """The named parts of one block of memory."""
  views, start = {}, 0
  for name, shape in fields:
    end = start + int(np.prod(shape))
    part = block[start:end]
    views[name] = (part.view(np.int32) if name == 'actions' else part
                   ).reshape(shape)
    start = end
  return views


class _Stopped(Exception):
  """The trainer closed the matches or is gone."""


class _Actor:
  """One match and the policy playing it; `run` until closed."""

  def __init__(self, creator, match, shared, fields, network, horizon,
               carry_memory, wake, reports, pipe, parent):
    self.match = match
    self.shared = shared
    self.horizon = horizon
    self.carry_memory = carry_memory
    self.wake, self.reports, self.pipe = wake, reports, pipe
    self.parent = parent
    self.blocks = [_block_views(block, fields) for block in shared['blocks']]
    shapes = dict(fields)
    agents, _, observation_size = shapes['observations']
    self.agents = agents
    self.buffers = {
        'observations': np.zeros((agents, observation_size), np.float32),
        'rewards': np.zeros(agents, np.float32),
        'terminals': np.zeros(agents, bool),
        'truncations': np.zeros(agents, bool),
        'masks': np.ones(agents, bool),
        'actions': np.zeros(agents, np.int32)}
    self.env = creator(buf=self.buffers,
                       seed=int(shared['seeds'][match]))
    self.network = network.build()
    self.version = 0
    self.hidden = np.zeros(agents * network.hidden, np.float32)
    self.cell = np.zeros_like(self.hidden)
    self.previous = self.hidden.copy(), self.cell.copy()
    self.observations = self.buffers['observations'].reshape(-1)
    choices = network.directions + network.buttons
    self.actions = np.zeros(agents, np.int32)
    self.log_probabilities = np.zeros((agents, choices), np.float32)
    self.logprobs = np.zeros(agents, np.float32)
    self.values = np.zeros(agents, np.float32)
    self.rng = None

  def _sleep(self):
    if not self.wake.acquire(timeout=30) and os.getppid() != self.parent:
      raise _Stopped()

  def _reset(self):
    seed = int(self.shared['seeds'][self.match])
    self.rng = np.random.default_rng((seed, _NOISE_STREAM))
    self.buffers['rewards'][:] = 0
    self.buffers['terminals'][:] = False
    self._report(self.env.reset(seed=seed)[-1])
    self.hidden.fill(0)
    self.cell.fill(0)
    # The segment being played, its next step, and the finished one that still
    # waits for what follows its last step.
    self.block, self.step, self.ending = None, 0, None
    # How often it was this match's turn to take new weights.
    self.turns = 0

  def _report(self, infos):
    if infos:
      self.pipe.send(infos)
      self.shared['messages'][self.match] += 1

  def _serve(self):
    """Do what the trainer asks; returns once the match may go on."""
    requests, paused = self.shared['requests'], self.shared['paused']
    while True:
      request = requests[self.match]
      if request == _CLOSE:
        raise _Stopped()
      if request == _RESET:
        self._reset()
        requests[self.match] = _NOTHING
        self.reports.release()
      elif self.rng is None or paused[0] or not self.shared['version'][0]:
        self._sleep()
      else:
        return

  def _wait(self, ready):
    """Sleep until ready(); False if the trainer asks for something first."""
    while not ready():
      if self.shared['requests'][self.match] != _NOTHING:
        return False
      self._sleep()
    return True

  def _wait_for_turn(self):
    """It is this match's turn to take new weights: wait until it may go on;
    False if the match was reset instead."""
    allowed = self.shared['allowed']
    # Whoever takes them a whole segment late plays that segment before.
    late = int(self.shared['turns'][self.match]) // self.horizon
    if not self._wait(lambda: self.turns < int(allowed[0]) + late):
      return False
    self.turns += 1
    return True

  def _take_weights(self):
    """Act with the newest weights from now on; whether they are others."""
    version = int(self.shared['version'][0])
    if version == self.version:
      return False
    self.network.use(self.shared['weights'][version % _WEIGHT_SLOTS])
    self.version = version
    return True

  def _act(self):
    """Choose this step's actions."""
    published = self.shared['version']
    np.copyto(self.previous[0], self.hidden)
    np.copyto(self.previous[1], self.cell)
    uniform = self.rng.random(2 * self.agents)
    while True:
      self.network.act(
          self.observations, self.agents, self.buffers['terminals'],
          self.hidden, self.cell, uniform, self.actions,
          self.log_probabilities.reshape(-1), self.logprobs, self.values)
      # The trainer may be writing over these weights by now.
      if int(published[0]) - self.version < _WEIGHT_SLOTS - 1:
        return
      self._forget_step()
      self._take_weights()

  def _forget_step(self):
    """Back to the memory before the last _act."""
    np.copyto(self.hidden, self.previous[0])
    np.copyto(self.cell, self.previous[1])

  def _finish_segment(self):
    """Complete the last segment with what follows its last step."""
    if self.ending is None:
      return
    block = self.blocks[self.ending]
    block['bootstrap_rewards'][:] = self.buffers['rewards']
    block['bootstrap_terminals'][:] = self.buffers['terminals']
    block['bootstrap_values'][:] = self.values
    self.shared['finished'][self.ending] = time.perf_counter()
    self.ending = None
    self.reports.release()

  def _start_segment(self):
    """Take the block the trainer set aside for this match; False if the match
    was reset instead."""
    following = self.shared['next_block']
    if not self._wait(lambda: following[self.match] >= 0):
      return False
    self.block, self.step = int(following[self.match]), 0
    following[self.match] = -1
    self.reports.release()
    block = self.blocks[self.block]
    block['start_h'][:] = self.previous[0].reshape(self.agents, -1)
    block['start_c'][:] = self.previous[1].reshape(self.agents, -1)
    return True

  def _record(self):
    block, step = self.blocks[self.block], self.step
    block['observations'][:, step] = self.buffers['observations']
    block['log_probabilities'][:, step] = self.log_probabilities
    block['actions'][:, step] = self.actions
    block['logprobs'][:, step] = self.logprobs
    block['values'][:, step] = self.values
    block['rewards'][:, step] = self.buffers['rewards']
    block['terminals'][:, step] = self.buffers['terminals']
    self.step += 1
    if self.step == self.horizon:
      self.ending, self.block = self.block, None

  def run(self):
    shared, match = self.shared, self.match
    while True:
      self._serve()
      turn = int(shared['turns'][match]) % self.horizon
      opening = self.block is None
      if not opening and self.step == turn:
        if not self._wait_for_turn():
          continue
        self._take_weights()
      started = time.perf_counter()
      if opening:
        if not self.carry_memory:
          self.hidden.fill(0)
          self.cell.fill(0)
        if self.ending is None:
          self._take_weights()  # the first step since a reset
      self._act()
      acting = time.perf_counter() - started
      if opening:
        self._finish_segment()
        waited = time.perf_counter()
        if turn == 0 and not self._wait_for_turn():
          continue
        if not self._start_segment():
          continue
        again = time.perf_counter()
        started += again - waited
        if turn == 0 and self._take_weights():
          # The old weights valued the end of the last segment; the new one
          # starts with these.
          self._forget_step()
          self._act()
          acting += time.perf_counter() - again
      self._record()
      infos = self.env.step(self.actions)[-1]
      self._report(infos)
      busy = time.perf_counter() - started
      shared['acting_seconds'][match] += acting
      shared['busy_seconds'][match] += busy
      if infos:
        shared['ending_seconds'][match] += busy
      shared['steps'][match] += 1


def _use_huge_pages(size=128 << 20):
  """Let what this process allocates next come from `size` bytes of 2 MB
  pages: with 4 KB pages, looking up addresses takes a few percent of a
  match's time.  Best effort: anything beyond works as before."""
  try:
    libc = ctypes.CDLL(None)
    libc.malloc.restype = ctypes.c_void_p
    libc.malloc.argtypes = [ctypes.c_size_t]
    libc.free.argtypes = [ctypes.c_void_p]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    trim_threshold, mmap_threshold, huge_page = -1, -3, 2 << 20
    # Keep the memory in the heap, now and once it is free again.
    if (libc.mallopt(mmap_threshold, 1 << 30) and
        libc.mallopt(trim_threshold, 1 << 30)):
      memory = libc.malloc(size)
      if memory:
        start = -(-memory // huge_page) * huge_page
        length = (memory + size - start) // huge_page * huge_page
        libc.madvise(start, length, mmap.MADV_HUGEPAGE)
        libc.free(memory)
  except (AttributeError, OSError):
    pass


def _actor_process(*arguments):
  actor = None
  _use_huge_pages()
  try:
    actor = _Actor(*arguments)
    actor.run()
  except (_Stopped, KeyboardInterrupt):
    if actor is not None:
      actor.env.close()
  except BaseException:
    traceback.print_exc()
    os._exit(1)


class MatchActors:
  """`num_matches` matches, each played by a process of its own.

  Also has what PuffeRL reads of a vector env: the driver env, the spaces,
  the number of agents and async_reset.  `blocks` is the shared memory the
  segments are written to, one row per block (block_fields has the layout);
  a trainer may pin it.
  """

  is_async = True
  envs_per_worker = 1

  def __init__(self, creator, num_matches, network, horizon,
               carry_memory=False, seed=0):
    if not supported():
      raise RuntimeError('this CPU cannot run the policy in the env workers')
    self.driver_env = creator()
    self.network = ActorNetwork(*network)
    self.horizon = int(horizon)
    self.carry_memory = bool(carry_memory)
    self.num_matches = self.num_environments = int(num_matches)
    self.agents_per_match = self.driver_env.num_agents
    self.num_agents = self.num_matches * self.agents_per_match
    self.num_envs = self.agents_per_batch = self.num_agents
    self.single_observation_space = self.driver_env.single_observation_space
    self.single_action_space = self.driver_env.single_action_space
    if (self.network.directions * self.network.buttons !=
        self.single_action_space.n):
      raise ValueError('the policy and the matches have different actions')
    self.fields = block_fields(
        self.agents_per_match, self.horizon,
        int(np.prod(self.single_observation_space.shape)), self.network)
    # Loads and packs the weights that are published.
    self._packer = self.network.build()
    self.num_blocks = _BLOCKS_PER_MATCH * self.num_matches
    matches = (self.num_matches,)
    self.blocks = _shared_array(
        (self.num_blocks, sum(int(np.prod(shape)) for _, shape in self.fields)),
        np.float32)
    self.arrays = {
        'blocks': self.blocks,
        'weights': _shared_array(
            (_WEIGHT_SLOTS, self._packer.weights_size()), np.int8),
        # Weights published so far: none, no match can act.
        'version': _shared_array((1,), np.int64),
        'paused': _shared_array((1,), np.uint8),
        # The step of its segments at which each match takes new weights, and
        # how often it may do so since its reset.
        'turns': _shared_array(matches, np.int64),
        'allowed': _shared_array((1,), np.int64),
        'requests': _shared_array(matches, np.uint8),
        'seeds': _shared_array(matches, np.int64),
        # The block each match goes on with (-1: none), taken by the match.
        'next_block': _shared_array(matches, np.int64),
        # When each block was finished, by time.perf_counter() (0: it is not).
        'finished': _shared_array((self.num_blocks,), np.float64),
        # Lists of infos sent.
        'messages': _shared_array(matches, np.int64),
        'steps': _shared_array(matches, np.int64),
        # Time each match has spent so far, all of it, on choosing actions, and
        # on steps that ended an episode (and so also started the next one).
        'busy_seconds': _shared_array(matches, np.float64),
        'acting_seconds': _shared_array(matches, np.float64),
        'ending_seconds': _shared_array(matches, np.float64)}
    self.arrays['seeds'][:] = seed + np.arange(self.num_matches)
    self.arrays['next_block'][:] = -1
    self.arrays['allowed'][0] = _NO_LIMIT
    self._free = []
    self._heard = np.zeros(self.num_matches, dtype=np.int64)
    self._counted = np.zeros(self.num_matches, dtype=np.int64)
    self._reports = multiprocessing.Semaphore(0)
    self._wake = [multiprocessing.Semaphore(0)
                  for _ in range(self.num_matches)]
    pipes = [multiprocessing.Pipe(duplex=False)
             for _ in range(self.num_matches)]
    self._pipes = [receiving for receiving, _ in pipes]
    self.processes = []
    for match in range(self.num_matches):
      process = multiprocessing.Process(
          target=_actor_process, daemon=True,
          args=(creator, match, self.arrays, self.fields, self.network,
                self.horizon, self.carry_memory, self._wake[match],
                self._reports, pipes[match][1], os.getpid()))
      process.start()
      self.processes.append(process)

  def _request(self, request):
    self.arrays['requests'][:] = request
    self._wake_all()

  def _wake_all(self):
    for wake in self._wake:
      wake.release()

  def wait(self, timeout=10):
    """Sleep until some match reports or `timeout` seconds have passed."""
    if not self._reports.acquire(timeout=timeout) and timeout >= 1:
      if not all(process.is_alive() for process in self.processes):
        raise RuntimeError('an environment worker died')

  def nudge(self):
    """End a wait() that another thread of this process is in."""
    self._reports.release()

  def async_reset(self, seed=0):
    """Restart every match, match i with seed `seed + i`; segments that were
    not collected yet are lost.  They play once weights are published."""
    arrays = self.arrays
    arrays['next_block'][:] = -1
    arrays['seeds'][:] = seed + np.arange(self.num_matches)
    self._request(_RESET)
    while arrays['requests'].any():
      self.wait()
    arrays['finished'][:] = 0
    self._free = list(range(self.num_blocks))
    self._hand_out()
    self._messages()
    self._counted[:] = arrays['steps']

  def publish(self, named_arrays):
    """Act with these parameters from now on: (name, flat float32 array) pairs
    named as in the policy's state_dict."""
    from gfootball.env.puffer_policy import load_entity_network
    load_entity_network(self._packer, named_arrays)
    version = int(self.arrays['version'][0]) + 1
    if not self._packer.pack(
        self.arrays['weights'][version % _WEIGHT_SLOTS]):
      raise ValueError('the weights miss parameters')
    self.arrays['version'][0] = version
    if version == 1:
      self._wake_all()

  def take_turns(self, steps):
    """Which step of its segments a match takes new weights at, for every
    match: 0 (as before the first call), and a segment is all one policy's; s,
    and its first s steps are still the last policy's; `horizon`, and all of
    them are."""
    steps = np.asarray(steps)
    if steps.min() < 0 or steps.max() > self.horizon:
      raise ValueError('a turn is not a step of the segments')
    self.arrays['turns'][:] = steps

  def allow(self, segments):
    """Let every match play `segments` segments since its reset, and on to its
    turn to take new weights (as far as it likes, before the first call);
    there it waits for the next call."""
    self.arrays['allowed'][0] = segments
    self._wake_all()

  def pause(self, paused=True):
    """Hold every match before its next step, or let them go on."""
    if bool(self.arrays['paused'][0]) == bool(paused):
      return
    self.arrays['paused'][0] = paused
    if not paused:
      self._wake_all()

  def _hand_out(self):
    """Give every match without one a block to go on with."""
    following = self.arrays['next_block']
    for match in np.flatnonzero(following < 0):
      if not self._free:
        return
      following[match] = self._free.pop()
      self._wake[match].release()

  def _messages(self):
    infos = []
    sent = self.arrays['messages']
    for match in np.flatnonzero(sent > self._heard):
      while self._heard[match] < sent[match]:
        infos.extend(self._pipes[match].recv())
        self._heard[match] += 1
    return infos

  def poll(self):
    """What happened since the last poll: (finished blocks, the earliest
    first; episode infos; agent steps played)."""
    finished = self.arrays['finished']
    # A copy: the matches write to it meanwhile.
    blocks = np.flatnonzero(finished.copy())
    blocks = blocks[np.argsort(finished[blocks], kind='stable')].tolist()
    finished[blocks] = 0
    self._hand_out()
    steps = self.arrays['steps'].copy()
    played = int((steps - self._counted).sum()) * self.agents_per_match
    self._counted = steps
    return blocks, self._messages(), played

  def release(self, blocks):
    """Hand finished blocks back to be overwritten."""
    self._free.extend(blocks)
    self._hand_out()

  def close(self):
    if self.processes:
      self._request(_CLOSE)
      deadline = time.time() + 5
      for process in self.processes:
        process.join(timeout=max(0.1, deadline - time.time()))
        if process.is_alive():
          process.terminate()
      self.processes = []
    self.driver_env.close()
