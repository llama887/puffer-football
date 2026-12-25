"""Matches in worker processes that run at their own pace.

PufferLib's asynchronous vector env busy-waits: a worker with nothing to do
spins on its flag, so several trainers sharing one node's CPUs take time from
each other's working matches.  Here a worker sleeps on a semaphore until one
of its matches has an action, and the trainer sleeps until enough matches
have reported.  Observations, rewards and actions live in shared memory;
only episode infos are pickled.

The interface is the part of pufferlib.vector.Multiprocessing that
asynchronous callers use: async_reset(seed), then recv() and send(actions)
in turn, with agents identified by the ids recv() returns.
"""

import collections
import mmap
import multiprocessing
import os
import time
import traceback

import numpy as np
import pufferlib.spaces

# What a match is asked to do (cleared by its worker when done) ...
_NOTHING, _STEP, _RESET, _CLOSE = range(4)
# ... and what it reports back (cleared when recv() has seen it).
_REPORTED, _REPORTED_INFOS = 1, 2


def _shared_array(shape, dtype):
  """A page-aligned zeroed array that forked processes share."""
  size = int(np.prod(shape)) * np.dtype(dtype).itemsize
  return np.frombuffer(mmap.mmap(-1, max(size, 1)), dtype=dtype,
                       count=int(np.prod(shape))).reshape(shape)


def _run_worker(creator, matches, arrays, seeds, wake, reports, pipe, parent):
  """Step whichever of this worker's matches has been asked to."""
  requests, reported = arrays['requests'], arrays['reported']
  envs = {}
  for match in matches:
    arrays['masks'][match] = True
    envs[match] = creator(
        buf={name: arrays[name][match] for name in (
            'observations', 'rewards', 'terminals', 'truncations', 'masks',
            'actions')},
        seed=int(seeds[match]))
  while True:
    if not wake.acquire(timeout=30):
      if os.getppid() != parent:
        return  # The trainer is gone.
      continue
    for match in matches:
      request = requests[match]
      if request == _NOTHING:
        continue
      env = envs[match]
      started = time.perf_counter()
      if request == _STEP:
        infos = env.step(arrays['actions'][match])[-1]
      elif request == _RESET:
        infos = env.reset(seed=int(seeds[match]))[-1]
      else:
        for env in envs.values():
          env.close()
        return
      if infos:
        pipe.send((match, infos))
      busy = time.perf_counter() - started
      arrays['busy_seconds'][match] += busy
      if infos:
        arrays['ending_seconds'][match] += busy
      requests[match] = _NOTHING
      reported[match] = _REPORTED_INFOS if infos else _REPORTED
      reports.release()


def _worker_process(*arguments):
  try:
    _run_worker(*arguments)
  except KeyboardInterrupt:
    pass
  except BaseException:
    traceback.print_exc()
    os._exit(1)


class MatchWorkers:
  """`num_envs` matches over `num_workers` processes; recv() returns the
  `batch_size` matches that have waited longest, as soon as there are that
  many."""

  is_async = True

  def __init__(self, creator, num_envs, num_workers, batch_size, seed=0):
    if num_envs % num_workers:
      raise ValueError('num_envs must be a multiple of num_workers')
    if not 0 < batch_size <= num_envs:
      raise ValueError('batch_size must be between 1 and num_envs')
    self.driver_env = creator()
    self.num_environments = self.num_matches = num_envs
    self.num_workers = num_workers
    self.envs_per_worker = num_envs // num_workers
    self.batch_matches = batch_size
    self.agents_per_match = self.driver_env.num_agents
    self.num_agents = num_envs * self.agents_per_match
    self.num_envs = self.agents_per_batch = batch_size * self.agents_per_match
    self.single_observation_space = self.driver_env.single_observation_space
    self.single_action_space = self.driver_env.single_action_space
    self.observation_space = pufferlib.spaces.joint_space(
        self.single_observation_space, self.agents_per_batch)
    self.action_space = pufferlib.spaces.joint_space(
        self.single_action_space, self.agents_per_batch)

    agents = (num_envs, self.agents_per_match)
    observations = self.single_observation_space
    self.arrays = {
        'observations': _shared_array(agents + observations.shape,
                                      observations.dtype),
        'actions': _shared_array(agents + self.single_action_space.shape,
                                 np.int32),
        'rewards': _shared_array(agents, np.float32),
        'terminals': _shared_array(agents, bool),
        'truncations': _shared_array(agents, bool),
        'masks': _shared_array(agents, bool),
        'requests': _shared_array((num_envs,), np.uint8),
        'reported': _shared_array((num_envs,), np.uint8),
        # Time each match has spent stepping and resetting so far.
        'busy_seconds': _shared_array((num_envs,), np.float64),
        # The part of it spent on steps that ended an episode (and so also
        # started the next one).
        'ending_seconds': _shared_array((num_envs,), np.float64)}
    self._seeds = _shared_array((num_envs,), np.int64)
    self._seeds[:] = seed + np.arange(num_envs)
    self._agent_ids = np.arange(self.num_agents).reshape(agents)
    # Where recv() gathers its batch; a caller may put in arrays of its own
    # (pinned memory, say) with these shapes.
    self.batch = {
        name: np.zeros((self.agents_per_batch,) + self.arrays[name].shape[2:],
                       self.arrays[name].dtype)
        for name in ('observations', 'rewards', 'terminals')}

    self._reports = multiprocessing.Semaphore(0)
    self._wake = [multiprocessing.Semaphore(0) for _ in range(num_workers)]
    pipes = [multiprocessing.Pipe(duplex=False) for _ in range(num_workers)]
    self._pipes = [receiving for receiving, _ in pipes]
    self._ready = collections.deque()
    self._infos = [[] for _ in range(num_envs)]
    self._taken = None
    self.processes = []
    for worker in range(num_workers):
      start = worker * self.envs_per_worker
      process = multiprocessing.Process(
          target=_worker_process, daemon=True,
          args=(creator, range(start, start + self.envs_per_worker),
                self.arrays, self._seeds, self._wake[worker], self._reports,
                pipes[worker][1], os.getpid()))
      process.start()
      self.processes.append(process)

  def _poll(self):
    """Queue the matches that have reported since the last poll."""
    reported = self.arrays['reported']
    # A copy: the workers write to it meanwhile.
    for match in np.flatnonzero(reported.copy()):
      match = int(match)
      if reported[match] == _REPORTED_INFOS:
        # A worker's messages are in its matches' reporting order.
        pipe = self._pipes[match // self.envs_per_worker]
        source = None
        while source != match and not self._infos[match]:
          source, infos = pipe.recv()
          self._infos[source].extend(infos)
      reported[match] = _NOTHING
      self._ready.append(match)

  def _wait(self):
    """Sleep until some match reports."""
    while not self._reports.acquire(timeout=10):
      if not all(process.is_alive() for process in self.processes):
        raise RuntimeError('an environment worker died')

  def wait(self, timeout):
    """Sleep until some match reports or `timeout` seconds have passed."""
    self._reports.acquire(timeout=timeout)

  def batch_ready(self):
    """True if recv() would return without waiting."""
    if len(self._ready) < self.batch_matches:
      self._poll()
    return len(self._ready) >= self.batch_matches

  def async_reset(self, seed=0):
    """Restart every match, match i with seed `seed + i`."""
    while self.arrays['requests'].any():
      self._wait()
    self._poll()
    self._ready.clear()
    self._infos = [[] for _ in range(self.num_matches)]
    self._taken = None
    self._seeds[:] = seed + np.arange(self.num_matches)
    self._request(np.arange(self.num_matches), _RESET)

  def _request(self, matches, request):
    self.arrays['requests'][matches] = request
    for match in matches:
      self._wake[int(match) // self.envs_per_worker].release()

  def recv(self):
    """(observations, rewards, terminals, truncations, infos, agent ids,
    masks) of the next batch of matches, one row per agent.  The first three
    are only valid until the next recv()."""
    if self._taken is not None:
      raise RuntimeError('send() the actions of the last batch first')
    while not self.batch_ready():
      self._wait()
    matches = np.array([self._ready.popleft()
                        for _ in range(self.batch_matches)])
    self._taken = matches
    arrays = self.arrays
    for name, out in self.batch.items():
      source = arrays[name]
      if out.dtype == source.dtype:
        np.take(source, matches, axis=0, mode='clip', out=out.reshape(
            (len(matches),) + source.shape[1:]))
      else:
        out[:] = source[matches].reshape(out.shape)
    infos = []
    for match in matches:
      if self._infos[match]:
        infos.extend(self._infos[match])
        self._infos[match] = []
    return (self.batch['observations'], self.batch['rewards'],
            self.batch['terminals'], arrays['truncations'][matches].ravel(),
            infos, self._agent_ids[matches].ravel(),
            arrays['masks'][matches].ravel())

  def send(self, actions):
    """Give the matches of the last batch their actions."""
    matches, self._taken = self._taken, None
    if matches is None:
      raise RuntimeError('recv() a batch before sending actions')
    self.arrays['actions'][matches] = np.asarray(actions).reshape(
        (len(matches), self.agents_per_match) +
        self.single_action_space.shape)
    self._request(matches, _STEP)

  def close(self):
    if self.processes:
      deadline = time.time() + 5
      while (self.arrays['requests'].any() and time.time() < deadline and
             all(process.is_alive() for process in self.processes)):
        self._reports.acquire(timeout=0.1)
      self._request(np.arange(self.num_matches), _CLOSE)
      for process in self.processes:
        process.join(timeout=max(0.1, deadline - time.time()))
        if process.is_alive():
          process.terminate()
      self.processes = []
    self.driver_env.close()
