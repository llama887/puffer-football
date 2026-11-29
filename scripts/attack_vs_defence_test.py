"""Parity of scripts/attack_vs_defence.py with the training env (engine).

The scorer and FootballPufferEnv are driven with the same scripted policy
actions on the same resets (held-direction openings, both attacking sides,
a cross-layout frozen defence and self-play): every step the 22 engine
actions, the directions pressed before them, the learner mask and the
rows each policy reads must be identical.  Run from the repo root with
the engine on PYTHONPATH: python -m scripts.attack_vs_defence_test
"""

import os
import tempfile
from types import SimpleNamespace

import gymnasium
import numpy as np

try:
  from scripts import attack_vs_defence
except ImportError:  # run from the scripts directory
  import attack_vs_defence
from gfootball import adr
from gfootball.env import entity_observation
from gfootball.env import football_action_set
from gfootball.env import kick_hold
from gfootball.env import puffer_env
from gfootball.env.puffer_policy import FootballPolicy, save_policy_snapshot

STEPS = 6


class _RecordingEngine:
  """Wraps the env's engine and records the actions step() sends."""

  def __init__(self, wrapped):
    self.wrapped = wrapped
    self.sent = None

  def step(self, actions):
    self.sent = np.asarray(actions, dtype=np.int64).copy()
    return self.wrapped.step(actions)

  def __getattr__(self, name):
    return getattr(self.wrapped, name)


def _snapshot(directory, actions):
  """A random entity-observation policy with `actions` actions."""
  path = os.path.join(directory, 'defence_{}.pt'.format(actions))
  spaces = SimpleNamespace(
      single_observation_space=gymnasium.spaces.Box(
          low=-np.inf, high=np.inf, shape=(entity_observation.SIZE,),
          dtype=np.float32),
      single_action_space=gymnasium.spaces.Discrete(actions))
  save_policy_snapshot(FootballPolicy(spaces, hidden_size=16), path)
  return path


def _check_parity(learner, steps, defence_path, held_share, seeds):
  """Plays STEPS steps from every reset seed in `seeds` in the training env
  and checks the scorer's MatchActions step for step.  Returns how many
  opening steps (held directions) were compared."""
  shared = adr.shared_ranges()
  ranges = adr.AutomaticDomainRandomization(shared=shared)
  ranges.set_range('held_share', held_share, held_share)
  ranges.set_range('fetch_distance', 0.3, 0.3)
  env = puffer_env.FootballPufferEnv(
      frame_stack=1, seed=seeds[0], observation='entities',
      adr_shared=shared, directions=learner.directions,
      factored_actions=learner.factored, power_kicks=learner.power_kicks,
      kick_hold_steps=steps, frozen_defence_path=defence_path)
  recorded = {}
  original_press = puffer_env.press_engine_directions

  def press(engine, directions):
    recorded['directions'] = np.asarray(directions, dtype=np.int64).copy()
    return original_press(engine, directions)

  read_by_defence = {}
  openings = 0
  puffer_env.press_engine_directions = press
  try:
    engine = env._env
    env._env = _RecordingEngine(engine)
    # reset(seed) puts each engine's episode counter back by its id.
    env._initial_episode_numbers[id(env._env)] = (
        env._initial_episode_numbers[id(engine)])
    if env._frozen_defence is not None:
      act = env._frozen_defence.act

      def recording_act(rows, frames):
        read_by_defence['rows'] = np.array(rows)
        return act(rows, frames)

      env._frozen_defence.act = recording_act
    for seed in seeds:
      env.reset(seed=seed)
      layout = (learner if env._episode_defence is None else
                env._episode_defence.layout)
      scene = adr.read_scene(env._engine.unwrapped._config)
      match = attack_vs_defence.MatchActions(
          learner, layout, steps, learner.directions,
          self_play=env._episode_defence is None)
      match.start(scene)
      sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)
      rng = np.random.default_rng(seed)
      opening = scene.held_directions.any()
      for step in range(STEPS):
        rows = entity_observation.build(env._raw_views, sticky)
        attack, defend = match.attack, match.defend
        # What each policy reads: training hides the learner's rows on an
        # opening step; a frozen defence reads its real rows.
        np.testing.assert_array_equal(
            match.policy_input(rows[attack], 'attack'),
            env.observations[attack])
        if env._episode_defence is None:
          np.testing.assert_array_equal(
              match.policy_input(rows[defend], 'defence'),
              env.observations[defend])
        else:
          np.testing.assert_array_equal(
              match.policy_input(rows[defend], 'defence'),
              read_by_defence['rows'])
        np.testing.assert_array_equal(match.learner_mask(),
                                      env._active_mask)
        attack_actions = rng.integers(0, learner.size, 11)
        defence_actions = rng.integers(0, layout.size, 11)
        if env._episode_defence is None:
          caller = np.zeros(22, dtype=np.int64)
          caller[attack] = attack_actions
          caller[defend] = defence_actions
        else:
          caller = np.zeros(22, dtype=np.int64)
          caller[attack] = attack_actions
          # The env's defence acted on these rows when it last observed;
          # replace its choice with the scripted one.
          env._defence_actions = defence_actions.copy()
        pressed, actions, _ = match.step(attack_actions, defence_actions)
        recorded['directions'] = np.zeros(22, dtype=np.int64)
        _, _, _, _, infos = env.step(caller)
        np.testing.assert_array_equal(env._env.sent, actions,
                                      'seed {} step {}'.format(seed, step))
        np.testing.assert_array_equal(recorded['directions'], pressed,
                                      'seed {} step {}'.format(seed, step))
        openings += int(opening and step == 0)
        if infos:
          break
        entity_observation.press_buttons(sticky, pressed)
        entity_observation.press_buttons(sticky, actions)
        np.testing.assert_array_equal(sticky, env._sticky)
  finally:
    puffer_env.press_engine_directions = original_press
    env.close()
  return openings


def test_scorer_sends_what_the_training_env_sends():
  """Held openings and plain starts, both attacking sides (seeds 0-3 attack
  one way, 8-11 the other), self-play and a cross-layout frozen defence
  (an 8-direction power-kick snapshot), with kick holds on."""
  if football_action_set.DIRECTION_ANGLES_SUPPORTED:
    learner = kick_hold.ActionLayout(48, False, factored=True)
  else:
    learner = kick_hold.ActionLayout(8, power_kicks=True)
  seeds = [0, 1, 8, 9]
  with tempfile.TemporaryDirectory() as directory:
    frozen = _snapshot(directory, 23)
    openings = 0
    for defence_path, steps, held_share in (
        (None, 2, 1.0), (frozen, 1, 1.0), (frozen, 3, 0.0), (None, 1, 0.0)):
      openings += _check_parity(learner, steps, defence_path, held_share,
                                seeds)
    assert openings == 2 * len(seeds), openings


def test_an_opening_hides_every_learner_row_and_presses_only_the_script():
  """On a held opening a learner side reads zeros, its actions are dropped
  and only the scripted directions reach the engine; a frozen defence's
  own actions stand on its rows that hold nothing."""
  layout = kick_hold.ActionLayout(8)
  held = np.zeros(22, dtype=np.int64)
  held[[2, 14]] = 3
  scene = adr.Scene(attacking_left=True, held_directions=held,
                    loose_ball=True)
  for self_play in (True, False):
    match = attack_vs_defence.MatchActions(layout, layout, 1, 8,
                                           self_play=self_play)
    match.start(scene)
    assert not match.learner_mask().any()
    rows = np.ones((11, 4), np.float32)
    assert not match.policy_input(rows, 'attack').any()
    assert match.policy_input(rows, 'defence').any() != self_play
    shots = np.full(11, kick_hold.ACTION_NAMES.index('shot'))
    pressed, actions, mask = match.step(shots, shots)
    assert not mask.any() and not pressed.any()
    expected = held.copy()
    if not self_play:
      expected[11:] = np.where(held[11:] > 0, held[11:], shots)
    np.testing.assert_array_equal(actions, expected)
    _, actions, mask = match.step(shots, shots)
    assert mask[:11].all() and mask[11:].all() == self_play
    np.testing.assert_array_equal(actions, np.full(22, shots[0]))


def test_races_split_into_attack_first_and_defender_first():
  """attack_first: the nearest attacker nearer the ball than both the
  nearest outfield defender and the defending keeper.  race_split reports
  each kind apart, first owners over loose-ball starts only."""
  race = {'attacker': 0.2, 'defender': 0.3, 'keeper': 0.25}
  assert attack_vs_defence.attack_first(race)
  assert not attack_vs_defence.attack_first(dict(race, keeper=0.15))
  assert not attack_vs_defence.attack_first(dict(race, defender=0.1))
  assert attack_vs_defence.attack_first(None) is None

  def episode(first, scored, loose_owner=None):
    outcome = {}
    if loose_owner:
      outcome = {'first_owner_step': 3.0}
      for who in ('attacker', 'defender', 'keeper', 'attack_keeper', 'none'):
        outcome['first_owner_' + who] = float(who == loose_owner)
    return {'attack_first': first, 'scored': scored, 'regained': not scored,
            'outcome': outcome}

  split = attack_vs_defence.race_split([
      episode(True, True, 'attacker'), episode(True, False),
      episode(False, False, 'keeper'), episode(None, True)])
  first, other = split['attack_first'], split['defender_first']
  assert (first['episodes'], other['episodes']) == (2, 1)
  assert abs(first['share'] - 2 / 3) < 1e-9
  assert first['scored'] == 0.5 and other['scored'] == 0.0
  assert first['loose_episodes'] == 1
  assert first['first_owner_attacker'] == 1.0
  assert other['first_owner_keeper'] == 1.0


def test_head_start_floor_lifts_the_scene_ranges():
  """--head-start-min lifts defender_head_start in every kind of scene
  range; without it the ranges are as before."""
  index = adr.PARAMETER_INDEX['defender_head_start']
  for scene in ('adr:difficulty:1.0', 'adr:start', 'adr:full'):
    plain = attack_vs_defence.scene_ranges(scene, None).ranges()[index]
    floored = attack_vs_defence.scene_ranges(scene, None, 0.1).ranges()[index]
    assert floored[0] == max(plain[0], 0.1), (scene, plain, floored)
    assert floored[1] == max(plain[1], 0.1), (scene, plain, floored)


if __name__ == '__main__':
  for name, test in sorted(dict(globals()).items()):
    if name.startswith('test_'):
      test()
      print('ok', name)
