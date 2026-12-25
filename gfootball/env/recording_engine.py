"""Test helper: an engine that notes the actions every step sends it."""

import numpy as np

from gfootball.env import puffer_env


class RecordingEngine:
  """Stands in for one of FootballPufferEnv's engines (env._env = ...).

  `sent` has each step's action indices, however the env sent them: step()
  takes indices, step_codes() the engine's own codes, the right team's
  already turned.
  """

  def __init__(self, engine):
    self._wrapped = engine
    self.sent = []

  @property
  def unwrapped(self):
    return self

  def step(self, actions):
    self.sent.append(np.asarray(actions).copy())
    return self._wrapped.step(actions)

  def step_codes(self, codes):
    table = puffer_env._engine_code_table(  # pylint: disable=protected-access
        self._config['action_set'])
    self.sent.append(np.asarray([
        np.flatnonzero(table[agent // 11] == code)[0]
        for agent, code in enumerate(codes)]))
    return self._wrapped.unwrapped.step_codes(codes)

  def __getattr__(self, name):
    # gym's wrappers pass on every name but private ones.
    return getattr(self._wrapped.unwrapped if name.startswith('_') else
                   self._wrapped, name)
