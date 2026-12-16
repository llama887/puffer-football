"""Smoke test for the native PufferLib interface."""

import math
from types import SimpleNamespace

from absl.testing import absltest
import gymnasium
import numpy as np
import torch

from gfootball import adr
from gfootball.env import puffer_env
from gfootball.env import config
from gfootball.env import entity_observation
from gfootball.env import observation_rotation
from gfootball.env.puffer_policy import FootballPolicy, save_policy_snapshot


START = {parameter.name: parameter.start for parameter in adr.PARAMETERS}


def _scene_config(seed=0, values=None, **options):
  """A config whose scenario builds ADR scenes from `values` (default: the
  start values), with any further config `options`."""
  return config.Config(dict({
      'level': adr.SCENARIO,
      adr.VALUES: dict(values or START),
      'game_engine_random_seed': seed,
      'players': ['agent:left_players=11,right_players=11'],
  }, **options))


def _blocker_world_offsets(cfg, count):
  """Lateral world offsets (defender minus ball) of the first blockers."""
  scenario = cfg.ScenarioConfig()
  attack_right = scenario.ball_position[0] > 0
  defence = scenario.right_team if attack_right else scenario.left_team
  # AddPlayer flips both axes for the right team, so undo that for world y.
  side = -1.0 if attack_right else 1.0
  return [side * defence[1 + rank].position[1] - scenario.ball_position[1]
          for rank in range(count)]


class PufferEnvTest(absltest.TestCase):

  def test_score_reward_is_centralized_per_team(self):
    active = np.zeros(22, dtype=bool)
    active[[1, 4, 12, 18]] = True
    rewards = puffer_env.centralized_score_rewards(1, active)
    np.testing.assert_array_equal(
        rewards, [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                  0, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0])

  def test_observations_are_normalized_and_egocentric(self):
    observations = np.zeros((1, 115), dtype=np.float32)
    own_positions = observations[:, :22].reshape(1, 11, 2)
    own_directions = observations[:, 22:44].reshape(1, 11, 2)
    opponent_positions = observations[:, 44:66].reshape(1, 11, 2)
    own_positions[0, 1] = (0.5, 0.21)
    own_positions[0, 2] = (-0.5, -0.21)
    own_directions[0, 1] = (0.02, -0.01)
    opponent_positions[0, 0] = (-1, -0.42)
    opponent_positions[0, 10] = -1
    observations[0, 88:91] = (1, 0.42, 3)
    observations[0, 91:94] = (0.04, -0.02, 2)
    observations[0, 98] = 1

    puffer_env.normalize_egocentric(observations)

    np.testing.assert_array_equal(own_positions[0, 1], (0, 0))
    np.testing.assert_allclose(
        own_positions[0, 2],
        np.array((-1, -0.42)) / puffer_env._RELATIVE_POSITION_MAX)
    np.testing.assert_allclose(own_directions[0, 1], (0, 0))
    np.testing.assert_allclose(
        observations[0, 88:90],
        np.array((0.5, 0.21)) / puffer_env._RELATIVE_POSITION_MAX)
    self.assertAlmostEqual(observations[0, 90], 3 / 5.5)
    np.testing.assert_array_equal(opponent_positions[0, 10], (-1, -1))
    self.assertGreaterEqual(observations.min(), -1)
    self.assertLessEqual(observations.max(), 1)

  def test_reset_and_step_use_fixed_buffers(self):
    env = puffer_env.FootballPufferEnv(
        env_name='tests.symmetric', seed=7, frame_stack=4)
    try:
      observations, infos = env.reset()
      self.assertEqual(observations.shape, (22, 460))
      self.assertGreaterEqual(observations.min(), -1)
      self.assertLessEqual(observations.max(), 1)
      frames = observations.reshape(22, 4, 115)
      active = frames[:, :, 97:108].argmax(axis=-1)
      np.testing.assert_array_equal(
          active[:, -1], np.tile(np.arange(11), 2))
      own_positions = frames[:, :, :22].reshape(22, 4, 11, 2)
      # Players are sorted by distance from the controlled player, so the
      # controlled player is always slot 0 rather than the slot named by the
      # active-player one-hot.
      np.testing.assert_allclose(own_positions[:, :, 0], 0, atol=1e-6)
      distances = np.linalg.norm(own_positions, axis=-1)
      finite = np.where(np.isclose(distances, np.sqrt(2)), np.inf, distances)
      self.assertTrue(bool(np.all(np.diff(finite, axis=-1) >= -1e-6)))
      np.testing.assert_array_equal(observations[:, :115],
                                    observations[:, 115:230])
      self.assertEqual(infos, [])
      observations, rewards, terminals, truncations, _ = env.step(
          np.zeros(22, dtype=np.int32))
      self.assertEqual(observations.shape, (22, 460))
      self.assertEqual(rewards.shape, (22,))
      self.assertEqual(terminals.shape, (22,))
      self.assertEqual(truncations.shape, (22,))
    finally:
      env.close()

  def test_entity_observations_describe_one_world_from_both_sides(self):
    """Entity rows come from the live engine, one view per team."""
    env = puffer_env.FootballPufferEnv(
        seed=3, frame_stack=1,
        observation='entities')
    try:
      self.assertEqual(env.single_observation_space.shape,
                       (entity_observation.SIZE,))
      observations, _ = env.reset()
      height = (entity_observation.CONTEXT_FEATURES +
                entity_observation.BALL_FEATURE_INDEX['height'])
      steps_left = entity_observation.CONTEXT_FEATURE_INDEX['steps_left']
      is_self = (entity_observation.PLAYERS_START +
                 entity_observation.PLAYER_FEATURE_INDEX['is_self'])
      for _ in range(3):
        active = np.flatnonzero(observations.any(axis=1))
        self.assertGreater(len(active), 0)
        np.testing.assert_array_equal(observations[active, is_self], 1)
        left = active[active < 11]
        right = active[active >= 11]
        if len(left) and len(right):
          np.testing.assert_allclose(observations[left[0], height],
                                     observations[right[0], height], atol=1e-6)
        before = observations[active[0], steps_left]
        observations, _, terminals, _, _ = env.step(
            np.zeros(22, dtype=np.int32))
        if not terminals[0]:
          self.assertAlmostEqual(
              before - observations[active[0], steps_left],
              1 / entity_observation.STEPS_LEFT_SCALE, places=5)
    finally:
      env.close()
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(
          frame_stack=4, observation='entities')

  def test_tracked_sticky_buttons_match_the_engine(self):
    """The buttons the observation reports are the ones the engine holds."""
    env = puffer_env.FootballPufferEnv(
        seed=5, frame_stack=1,
        observation='entities')
    rng = np.random.default_rng(0)
    sticky = entity_observation.CONTEXT_FEATURE_INDEX['sticky']
    try:
      observations, _ = env.reset()
      core = env._env.unwrapped._env
      checked = 0
      for _ in range(60):
        actions = rng.integers(0, 19, size=22)
        observations, _, _, _, _ = env.step(actions)
        for agent in range(22):
          left_team = agent < 11
          engine = core.sticky_actions_state(left_team, agent % 11)
          if not left_team:
            engine = observation_rotation.rotate_sticky_actions(
                engine, env._env.unwrapped._config)
          tracked = env._sticky[agent]
          np.testing.assert_array_equal(tracked, engine, err_msg=str(agent))
          if observations[agent].any():
            np.testing.assert_array_equal(
                observations[agent, sticky:sticky +
                             entity_observation.STICKY_ACTIONS], tracked)
          checked += int(np.asarray(engine).any())
      self.assertGreater(checked, 100)
    finally:
      env.close()

  def test_unsorted_mode_keeps_the_raw_slot_order(self):
    env = puffer_env.FootballPufferEnv(
        env_name='tests.symmetric', seed=7, frame_stack=1,
        sort_players=False)
    try:
      observations, _ = env.reset()
      frames = observations.reshape(22, 115)
      active = frames[:, 97:108].argmax(axis=-1)
      own = frames[:, :22].reshape(22, 11, 2)
      # Without sorting the controlled player sits at the slot its one-hot
      # names, which is what simple115v2 does natively.
      np.testing.assert_allclose(
          own[np.arange(22), active], 0, atol=1e-6)
    finally:
      env.close()

  def test_scenes_differ_for_every_seed_and_episode(self):
    """Consecutive worker seeds through consecutive episodes are new scenes.

    Evaluation runs worker seeds s, s+1, ... through episodes 0, 1, ...  When
    a scene's randomness depended only on seed + episode, worker i's episode
    e and worker i+1's episode e-1 were the same scene (an old 256-episode
    evaluation replayed 38 scenes), so scenes are keyed on the (seed,
    episode) pair.
    """
    scenes = set()
    for seed, episode in ((100, 5), (101, 4), (102, 3), (105, 0)):
      cfg = _scene_config(seed=seed)
      cfg.NewScenario(episode)
      scenario = cfg.ScenarioConfig()
      scenes.add(tuple(round(p.position[axis], 6)
                       for team in (scenario.left_team, scenario.right_team)
                       for p in team
                       for axis in (0, 1)))
    self.assertLen(scenes, 4)

  def test_episodes_end_when_the_ball_goes_out_of_play(self):
    """With the magnet off no set-piece taker is ever designated.

    A goal kick, corner or throw-in then never restarts and the match sits
    frozen until the timeout, so the episode ends as soon as play stops.
    """
    limits = {p.name: p.maximum for p in adr.PARAMETERS}
    for values in (START, limits):
      cfg = _scene_config(values=values)
      cfg.NewScenario(0)
      self.assertTrue(cfg.ScenarioConfig().end_episode_on_out_of_play)

  def test_attackers_ahead_start_onside_and_out_of_the_shooting_lane(self):
    """attackers_ahead puts that many attackers between the ball and the goal.

    They are onside (no nearer the goal line than the second-last defender)
    and out of the shooting lane, so they never block the carrier's shot.
    """
    for seed in range(25):
      for count in (1, 2, 3):
        for distance in (0.3, 0.55):
          cfg = _scene_config(seed=seed, values=dict(
              START, ball_distance=distance, attackers_ahead=float(count)))
          cfg.NewScenario(seed % 7)
          scenario = cfg.ScenarioConfig()
          attack_right = scenario.ball_position[0] > 0
          flip = 1.0 if attack_right else -1.0
          left = [(flip * p.position[0], flip * p.position[1])
                  for p in scenario.left_team]
          right = [(-flip * p.position[0], -flip * p.position[1])
                   for p in scenario.right_team]
          attackers, defenders = (left, right) if attack_right else (
              right, left)
          ball = (flip * scenario.ball_position[0],
                  flip * scenario.ball_position[1])
          ahead = [(x, y) for x, y in attackers[1:] if x > ball[0] + 0.02]
          self.assertGreaterEqual(len(ahead), count, (count, seed))
          line = max(ball[0], sorted(x for x, _ in defenders)[-2])
          for x, y in attackers:
            self.assertLessEqual(x, line + 1e-6, (count, seed))
          for x, y in ahead:
            # The lane narrows from the posts (|y| = 0.044) to the ball.
            along = (x - ball[0]) / (1.0 - ball[0])
            centre = ball[1] * (1.0 - along)
            self.assertGreater(abs(y - centre), 0.044 * along + 0.015,
                               (count, seed))

  def test_held_directions_are_pressed_on_the_first_step_outside_training(
      self):
    """The first step of a scene with held players (ADR held_share) presses
    the held directions.

    Every row is hidden on that step, so the trainer (which skips all-zero
    rows) never learns from actions the policy did not choose and the step
    pays nothing; from the next step the policy acts on players that are
    already running, with those buttons held.
    """
    shared = adr.shared_ranges()
    adr.AutomaticDomainRandomization(shared=shared).set_range(
        'held_share', 1.0, 1.0)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=5, observation='entities', adr_shared=shared)
    try:
      observations, _ = env.reset()
      held = np.asarray(env._env.unwrapped._config[adr.HELD_DIRECTIONS])
      self.assertGreater((held > 0).sum(), 0)
      self.assertFalse(np.any(observations))
      observations, rewards, _, _, _ = env.step(np.zeros(22, dtype=np.int32))
      self.assertTrue(np.all(np.any(observations, axis=1)))
      self.assertFalse(np.any(rewards))
      sticky_names = entity_observation._STICKY_NAMES
      action_names = entity_observation._ACTION_NAMES
      for agent in np.flatnonzero(held):
        pressed = action_names[held[agent]]
        self.assertEqual(env._sticky[agent, sticky_names.index(pressed)], 1.0)
    finally:
      env.close()

  def test_reach_scaling_places_the_ball_by_its_distance(self):
    """With adr.LATERAL_SCALING 'reach' the scenario puts the ball at
    adr.ball_y of its settings; without it, at ball_lateral itself.  The env
    hands its lateral_scaling to the engine and refuses unknown ones."""
    values = dict(START, ball_lateral=0.08, ball_distance=0.3)
    for scaling in ('absolute', 'reach'):
      cfg = _scene_config(seed=3, values=values)
      if scaling == 'reach':
        cfg[adr.LATERAL_SCALING] = 'reach'
      cfg.NewScenario(0)
      ball_y = abs(cfg.ScenarioConfig().ball_position[1])
      self.assertAlmostEqual(ball_y, adr.ball_y(0.08, 0.3, scaling), places=6)
    self.assertGreater(adr.ball_y(0.08, 0.3, 'reach'), 0.08)
    with self.assertRaisesRegex(ValueError, 'lateral_scaling'):
      puffer_env.FootballPufferEnv(lateral_scaling='angle')
    env = puffer_env.FootballPufferEnv(frame_stack=1, seed=3,
                                       adr_shared=adr.shared_ranges(),
                                       lateral_scaling='reach')
    try:
      self.assertEqual(env._env.unwrapped._config[adr.LATERAL_SCALING],
                       'reach')
    finally:
      env.close()

  def test_kick_hold_and_wide_practice_reach_the_engine(self):
    """kick_hold_steps holds a policy's kick press for that many steps in
    what the engine receives; wide_practice_fraction draws training
    ball_lateral over +- WIDE_PRACTICE_REACHES one-kick reaches and marks
    the episode.  Both are off by default and refuse bad values."""
    from gfootball.env import kick_hold

    class Recording:
      def __init__(self, wrapped):
        self.wrapped, self.sent = wrapped, []

      def step(self, actions):
        self.sent.append(np.asarray(actions).copy())
        return self.wrapped.step(actions)

      def __getattr__(self, name):
        return getattr(self.wrapped, name)

    shot = kick_hold.ACTION_NAMES.index('shot')
    idle = kick_hold.ACTION_NAMES.index('idle')
    for steps, expected in ((1, [shot, idle, idle, idle]),
                            (3, [shot, shot, shot, idle])):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=5, adr_shared=adr.shared_ranges(),
          kick_hold_steps=steps)
      try:
        env.reset()
        env._engine = Recording(env._engine)
        for first in (True, False, False, False):
          actions = np.full(22, idle, dtype=np.int32)
          if first:
            actions[3] = shot
          env.step(actions)
        self.assertEqual([int(a[3]) for a in env._engine.sent[:4]], expected)
        self.assertTrue(all(int(a[4]) == idle for a in env._engine.sent[:4]))
      finally:
        env.close()
    with self.assertRaisesRegex(ValueError, 'kick hold'):
      puffer_env.FootballPufferEnv(kick_hold_steps=6)
    with self.assertRaisesRegex(ValueError, 'wide_practice_fraction'):
      puffer_env.FootballPufferEnv(wide_practice_fraction=1.5)
    width = adr.WIDE_PRACTICE_REACHES * adr.one_kick_reach(
        adr.REACH_REFERENCE_DISTANCE)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=3, adr_shared=adr.shared_ranges(),
        wide_practice_fraction=1.0)
    try:
      draws = []
      for _ in range(12):
        env.reset()
        self.assertTrue(env._wide_practice)
        draws.append(env._adr_values['ball_lateral'])
      self.assertTrue(all(abs(y) <= width for y in draws))
      self.assertGreater(max(abs(y) for y in draws), adr.one_kick_reach(0.1))
      self.assertEqual(env._adr_info()['wide_practice'], 1.0)
    finally:
      env.close()
    # wide_practice_width: over +- that width instead, clamped to the limit.
    with self.assertRaisesRegex(ValueError, 'wide_practice_width'):
      puffer_env.FootballPufferEnv(wide_practice_width=-0.1)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=3, adr_shared=adr.shared_ranges(),
        wide_practice_fraction=1.0, wide_practice_width=0.5)
    try:
      draws = []
      for _ in range(40):
        env.reset()
        draws.append(env._adr_values['ball_lateral'])
      self.assertTrue(all(abs(y) <= 0.36 for y in draws))
      self.assertGreater(max(abs(y) for y in draws), 0.25)
    finally:
      env.close()

  def test_power_kicks_extend_the_action_space_but_not_the_engine(self):
    """power_kicks adds four actions; a power shot reaches the engine as a
    shot held for kick_hold.MAX_STEPS steps, a plain shot as one step, and
    every engine action stays one of the 19 default ones."""
    from gfootball.env import kick_hold

    class Recording:
      def __init__(self, wrapped):
        self.wrapped, self.sent = wrapped, []

      def step(self, actions):
        self.sent.append(np.asarray(actions).copy())
        return self.wrapped.step(actions)

      def __getattr__(self, name):
        return getattr(self.wrapped, name)

    plain = puffer_env.FootballPufferEnv(frame_stack=1, seed=5,
                                         adr_shared=adr.shared_ranges())
    self.assertEqual(plain.single_action_space.n, kick_hold.BASE_ACTION_COUNT)
    plain.close()
    names = kick_hold.action_names(power_kicks=True)
    env = puffer_env.FootballPufferEnv(frame_stack=1, seed=5,
                                       adr_shared=adr.shared_ranges(),
                                       power_kicks=True)
    try:
      self.assertEqual(env.single_action_space.n, len(names))
      env.reset()
      env._engine = Recording(env._engine)
      shot, idle = names.index('shot'), names.index('idle')
      for step in range(kick_hold.MAX_STEPS + 1):
        actions = np.full(22, idle, dtype=np.int32)
        if step == 0:
          actions[3] = names.index('power_shot')
          actions[4] = shot
        env.step(actions)
      sent = env._engine.sent[:kick_hold.MAX_STEPS + 1]
      self.assertEqual([int(a[3]) for a in sent],
                       [shot] * kick_hold.MAX_STEPS + [idle])
      self.assertEqual([int(a[4]) for a in sent],
                       [shot] + [idle] * kick_hold.MAX_STEPS)
      self.assertTrue(all(int(a.max()) < kick_hold.BASE_ACTION_COUNT
                          for a in sent))
    finally:
      env.close()

  def test_sixteen_directions_reach_the_engine_and_the_sticky_buttons(self):
    """directions=16 puts the 8 in-between directions after the default
    actions (power kicks after them).  They reach the engine unchanged, the
    agent's sticky buttons show half of each neighbour, and the right
    team's are turned like the default ones.  An engine without them
    refuses the option."""
    from gfootball.env import football_action_set
    from gfootball.env import kick_hold

    with self.assertRaisesRegex(ValueError, 'directions must be'):
      puffer_env.FootballPufferEnv(directions=12)
    if not football_action_set.DIRECTION16_SUPPORTED:
      with self.assertRaisesRegex(ValueError, 'ENGINE_DIR'):
        puffer_env.FootballPufferEnv(directions=16)
      return

    class Recording:
      def __init__(self, wrapped):
        self.wrapped, self.sent = wrapped, []

      def step(self, actions):
        self.sent.append(np.asarray(actions).copy())
        return self.wrapped.step(actions)

      def __getattr__(self, name):
        return getattr(self.wrapped, name)

    names = kick_hold.action_names(power_kicks=True, directions=16)
    env = puffer_env.FootballPufferEnv(frame_stack=1, seed=5,
                                       adr_shared=adr.shared_ranges(),
                                       observation='entities',
                                       power_kicks=True, directions=16)
    try:
      self.assertEqual(env.single_action_space.n, len(names))
      env.reset()
      env._engine = Recording(env._engine)
      actions = np.full(22, names.index('idle'), dtype=np.int32)
      actions[3] = names.index('top_top_right')
      actions[4] = names.index('power_shot')
      actions[14] = names.index('right_top_right')
      env.step(actions)
      sent = env._engine.sent[0]
      self.assertEqual(names[sent[3]], 'top_top_right')
      self.assertEqual(names[sent[4]], 'shot')
      self.assertEqual(names[sent[14]], 'right_top_right')
      sticky_names = entity_observation._STICKY_NAMES
      held = {sticky_names[i]: float(env._sticky[3, i])
              for i in np.flatnonzero(env._sticky[3])}
      self.assertEqual(held, {'top_right': 0.5, 'top': 0.5})
    finally:
      env.close()
    flipped = {
        str(action): str(observation_rotation.flip_single_action(
            action, {'action_set': 'directions16'}))
        for action in football_action_set.action_set_dict['directions16']}
    self.assertEqual(flipped['right_top_right'], 'left_bottom_left')
    self.assertEqual(flipped['top_top_right'], 'bottom_bottom_left')
    self.assertEqual(flipped['top_top_left'], 'bottom_bottom_right')
    self.assertEqual(flipped['left_top_left'], 'right_bottom_right')
    self.assertTrue(all(flipped[flipped[name]] == name for name in flipped))

  def test_directions_between_the_sixteen_are_held_by_angle(self):
    """More than 16 directions need factored actions and an engine with
    direction angles.  A direction between the 16 is held at its angle (the
    right team's half a turn round) and shows on the sticky buttons as its
    share of each neighbour; one of the 16 still goes as its own action."""
    from types import SimpleNamespace
    from gfootball.env import football_action_set
    from gfootball.env import kick_hold

    with self.assertRaisesRegex(ValueError, 'factored'):
      puffer_env.FootballPufferEnv(directions=48)
    if not football_action_set.DIRECTION_ANGLES_SUPPORTED:
      with self.assertRaisesRegex(ValueError, 'ENGINE_DIR'):
        puffer_env.FootballPufferEnv(directions=48, factored_actions=True)
      return

    class Engine:
      def __init__(self):
        self.pressed = []

      def perform_action(self, action, left_team, player):
        self.pressed.append((int(action), left_team, player))

    core = Engine()
    engine = SimpleNamespace(unwrapped=SimpleNamespace(
        _config={'action_set': 'directions16'},
        _env=SimpleNamespace(_env=core)))
    layout = kick_hold.ActionLayout(48, False, factored=True)
    names = kick_hold.direction_choice_names(48)
    buttons = kick_hold.button_choice_names(False)
    actions = np.full(22, names.index('keep') * len(buttons))
    actions[3] = names.index('angle_7.5') * len(buttons) + buttons.index('shot')
    actions[14] = names.index('angle_7.5') * len(buttons)
    actions[5] = names.index('top_right') * len(buttons)
    directions, _ = layout.split(actions)
    puffer_env.press_engine_directions(engine, directions)
    angle = int(football_action_set.e_BackendAction.direction_angle)
    units = football_action_set.DIRECTION_ANGLE_UNITS
    self.assertEqual(core.pressed, [
        (angle + units * 7.5 / 360, True, 3),
        (int(football_action_set.e_BackendAction.top_right), True, 5),
        (angle + units * 187.5 / 360, False, 3)])

    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=5, observation='entities', directions=48,
        factored_actions=True)
    try:
      self.assertEqual(env.single_action_space.n, layout.size)
      env.reset()
      env.step(actions)
      sticky_names = entity_observation._STICKY_NAMES
      held = {sticky_names[i]: round(float(env._sticky[3, i]), 4)
              for i in np.flatnonzero(env._sticky[3])}
      self.assertEqual(held, {'right': round(5 / 6, 4),
                              'top_right': round(1 / 6, 4)})
    finally:
      env.close()

  def test_factored_actions_press_a_direction_and_a_button_in_one_step(self):
    """factored_actions=True: each action is a (direction, button) pair.
    The direction is pressed on the engine before the step's button, for
    both teams (the right team's turned like every other action), so the
    tracked sticky buttons stay the engine's and an aimed kick takes one
    step.  A power kick's hold keeps the held direction."""
    from gfootball.env import football_action_set
    from gfootball.env import kick_hold

    directions = 16 if football_action_set.DIRECTION16_SUPPORTED else 8
    layout = kick_hold.ActionLayout(directions, True, factored=True)
    direction_names = kick_hold.direction_choice_names(directions)
    button_names = kick_hold.button_choice_names(True)

    def pair(direction, button):
      return (direction_names.index(direction) * len(button_names) +
              button_names.index(button))

    class Recording:
      def __init__(self, wrapped):
        self.wrapped, self.sent = wrapped, []

      def step(self, actions):
        self.sent.append(np.asarray(actions).copy())
        return self.wrapped.step(actions)

      def __getattr__(self, name):
        return getattr(self.wrapped, name)

    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=5, observation='entities', power_kicks=True,
        directions=directions, factored_actions=True)
    rng = np.random.default_rng(0)
    try:
      self.assertEqual(env.single_action_space.n, layout.size)
      env.reset()
      core = env._env.unwrapped._env
      policy_names = kick_hold.action_names(True, directions)
      env._engine = Recording(env._engine)
      actions = np.full(22, pair('keep', 'none'), dtype=np.int64)
      actions[3] = pair('top_right', 'shot')
      actions[14] = pair('bottom_left', 'sprint')
      actions[5] = pair('top', 'power_shot')
      env.step(actions)
      sent = env._engine.sent[-1]
      self.assertEqual(policy_names[sent[3]], 'shot')
      self.assertEqual(policy_names[sent[14]], 'sprint')
      self.assertEqual(policy_names[sent[5]], 'shot')
      sticky_names = entity_observation._STICKY_NAMES
      held = [sticky_names[i] for i in np.flatnonzero(env._sticky[3])]
      self.assertEqual(held, ['top_right'])
      self.assertTrue(core.sticky_actions_state(True, 3)[
          sticky_names.index('top_right')])
      # The power kick holds for kick_hold.MAX_STEPS steps whatever the
      # agent picks, its direction included.
      actions[5] = pair('bottom', 'none')
      env.step(actions)
      self.assertEqual(policy_names[env._engine.sent[-1][5]], 'shot')
      held = [sticky_names[i] for i in np.flatnonzero(env._sticky[5])]
      self.assertEqual(held, ['top'])
      checked = 0
      for _ in range(60):
        env.step(rng.integers(0, layout.size, size=22))
        for agent in range(22):
          left_team = agent < 11
          engine = core.sticky_actions_state(left_team, agent % 11)
          if not left_team:
            engine = observation_rotation.rotate_sticky_actions(
                engine, env._env.unwrapped._config)
          # The engine reports the in-between directions after the default
          # ten buttons; the observation shows each as half of its two
          # neighbours.
          engine = np.asarray(engine, dtype=np.float32)
          expected = engine[:entity_observation.STICKY_ACTIONS].copy()
          for name, bit in zip(football_action_set.DIRECTION16_NAMES,
                               engine[entity_observation.STICKY_ACTIONS:]):
            for neighbour in entity_observation._BETWEEN[name]:
              expected[sticky_names.index(neighbour)] += 0.5 * bit
          np.testing.assert_array_equal(env._sticky[agent], expected,
                                        err_msg=str(agent))
          checked += int(engine.any())
      self.assertGreater(checked, 100)
    finally:
      env.close()

  def test_adr_values_build_the_scene_they_describe(self):
    """With adr.VALUES the scene comes from explicit settings.

    Each value is honoured: the ball's distance from the attacked goal line
    and its y, the number of goal-side blockers (fractions add one by
    chance), the nearest attacker's distance from the still ball (fetch
    distance), the nearest outfield defender's extra distance (head start),
    attackers ahead of the ball (onside, lane clear), the share of players
    holding a direction, and offside once the formation is a real match
    shape.  The start values give the start scene.
    """

    def scene(values, seed):
      cfg = _scene_config(seed=seed, values=values)
      cfg.NewScenario(seed % 7)
      scenario = cfg.ScenarioConfig()
      attack_right = scenario.ball_position[0] > 0
      flip = 1.0 if attack_right else -1.0
      left = [(flip * p.position[0], flip * p.position[1])
              for p in scenario.left_team]
      right = [(-flip * p.position[0], -flip * p.position[1])
               for p in scenario.right_team]
      attackers, defenders = (left, right) if attack_right else (right, left)
      # Everything in the attacking team's frame (x toward its goal).
      ball = (flip * scenario.ball_position[0],
              flip * scenario.ball_position[1])
      return cfg, scenario, ball, attackers, defenders

    def nearest(team, ball):
      return min(math.hypot(x - ball[0], y - ball[1]) for x, y in team)

    start = {p.name: p.start for p in adr.PARAMETERS}
    for seed in range(20):
      cfg, scenario, ball, attackers, defenders = scene(start, seed)
      self.assertAlmostEqual(ball[0], 0.9, places=6)
      self.assertAlmostEqual(nearest(attackers[1:], ball), 0.03, delta=0.01)
      self.assertEqual(cfg['goalside_blockers'], 1)
      # The start ring is squeezed up to 0.04 (the room in front of the
      # ball) ahead against the goal line;
      # nobody is placed ahead of it.
      self.assertEqual(sum(x > ball[0] + 0.05 for x, _ in attackers[1:]), 0)
      self.assertEqual(list(cfg[adr.HELD_DIRECTIONS]), [0] * 22)
      self.assertFalse(scenario.offsides)

    values = dict(start, ball_distance=0.55, ball_lateral=-0.2, blockers=2.0,
                  fetch_distance=0.4, defender_head_start=0.1,
                  attackers_ahead=2.0, formation=0.5, held_share=1.0)
    for seed in range(20):
      cfg, scenario, ball, attackers, defenders = scene(values, seed)
      self.assertAlmostEqual(ball[0], 0.45, places=6)
      # ball_lateral is a pitch y, the same for both attack directions.
      self.assertAlmostEqual(scenario.ball_position[1], -0.2, places=6)
      self.assertEqual(cfg['goalside_blockers'], 2)
      self.assertAlmostEqual(nearest(attackers[1:], ball), 0.4, delta=0.02)
      self.assertAlmostEqual(nearest(defenders[1:], ball), 0.5, delta=0.03)
      held = list(cfg[adr.HELD_DIRECTIONS])
      self.assertEqual(held[0], 0)
      self.assertEqual(held[11], 0)
      self.assertEqual(sum(h > 0 for h in held), 20)
      self.assertEqual(scenario.game_duration, 500)

    counts = []
    for seed in range(200):
      cfg, scenario, ball, attackers, defenders = scene(
          dict(start, blockers=1.5, attackers_ahead=1.5), seed)
      counts.append(cfg['goalside_blockers'])
    self.assertBetween(np.mean(counts), 1.35, 1.65)

    for seed in range(20):
      cfg, scenario, ball, attackers, defenders = scene(
          dict(start, ball_distance=0.9, formation=1.0, attackers_ahead=2.0),
          seed)
      self.assertTrue(scenario.offsides)
      second_last = sorted(x for x, _ in defenders)[-2]
      for x, _ in attackers:
        self.assertLessEqual(x, max(ball[0], second_last) + 1e-6)

  def test_races_record_requested_and_realized_distances(self):
    """The scenario records the race as requested and as built (adr.RACE):
    the nearest attacker's and nearest outfield defender's distances from
    the ball, the defending keeper's, and whether the race is feasible.
    From a ball on halfway no point of the pitch is 1.16 away (the farthest
    corner is at most 1.04), so a defender asked to start there is clipped
    closer
    and the race is infeasible (Astra B5: fetch 0.71 + head start 0.45)."""
    start = {p.name: p.start for p in adr.PARAMETERS}
    cases = (
        (start, 0.03, 0.08, True),
        (dict(start, ball_distance=0.55, ball_lateral=-0.2, blockers=2.0,
              fetch_distance=0.4, defender_head_start=0.1), 0.4, 0.5, True),
        (dict(start, ball_distance=1.0, fetch_distance=0.71,
              defender_head_start=0.45), 0.71, 1.16, False))
    for values, attacker, defender, feasible in cases:
      for seed in range(10):
        cfg = _scene_config(seed=seed, values=values)
        cfg.NewScenario(seed % 7)
        race = adr.read_scene(cfg).race
        self.assertAlmostEqual(race['requested_attacker'], attacker)
        self.assertAlmostEqual(race['requested_defender'], defender)
        self.assertEqual(race['feasible'], feasible, (values, seed, race))
        self.assertAlmostEqual(race['attacker'], attacker,
                               delta=adr.RACE_TOLERANCE)
        scenario = cfg.ScenarioConfig()
        # The engine's Vector3 indexes, it does not slice.
        ball_x, ball_y = scenario.ball_position[0], scenario.ball_position[1]
        self.assertAlmostEqual(race['keeper'],
                               math.hypot(math.copysign(1.0, ball_x) - ball_x
                                          if ball_x else 1.0, ball_y),
                               places=6)
        if feasible:
          self.assertAlmostEqual(race['defender'], defender,
                                 delta=adr.RACE_TOLERANCE)
        else:
          self.assertLess(race['defender'], 1.05)

    shared = adr.shared_ranges()
    randomizer = adr.AutomaticDomainRandomization(shared=shared)
    for name, value in cases[2][0].items():
      if name != 'opponent':
        randomizer.set_range(name, value, value)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=4, observation='entities', adr_shared=shared)
    try:
      env.reset()
      info = env._adr_info()
      self.assertEqual(info['race_feasible'], 0.0)
      self.assertAlmostEqual(info['race_requested_defender'], 1.16)
      self.assertLess(info['race_defender_distance'], 1.05)
      self.assertAlmostEqual(info['race_attacker_distance'], 0.71,
                             delta=adr.RACE_TOLERANCE)
      self.assertIn('race_keeper_distance', info)
    finally:
      env.close()

  def test_keeper_margin_puts_the_attack_nearer_than_the_keeper(self):
    """adr.KEEPER_MARGIN m: the nearest attacker starts no farther from the
    ball than the defending keeper (on its goal line) minus m, whatever the
    outfield head start, and never under the carrier's 0.03; the race
    records the fetch it was asked for and that it was shortened.  Without
    the option (or with it None) the keeper is ignored, exactly as
    before."""
    start = {p.name: p.start for p in adr.PARAMETERS}
    # A centred ball 0.2 from the goal line: the keeper is 0.2 away, so a
    # fetch of 0.6 with margin 0.1 becomes 0.1, and with head start 0.1 the
    # nearest outfield defender starts 0.2 away.
    near = dict(start, ball_distance=0.2, ball_lateral=0.0, blockers=0.0,
                fetch_distance=0.6, defender_head_start=0.1)
    cases = (
        (near, 0.1, 0.1, True, True),
        # The margin, not the head start, sets the keeper's gap.
        (dict(near, defender_head_start=0.4), 0.1, 0.1, True, True),
        (near, 0.05, 0.15, True, True),
        # 0.1 from the line the keeper is 0.1 away: the carrier starts at
        # the ball and there is no race.
        (dict(near, ball_distance=0.1), 0.1, 0.03, True, False),
        # Far out the keeper is 0.9 away: fetch 0.4 stands.
        (dict(near, ball_distance=0.9, fetch_distance=0.4), 0.1, 0.4,
         False, True),
        # The option off: the keeper is ignored.
        (near, None, 0.6, False, True),
    )
    for values, margin, attacker, capped, loose in cases:
      for seed in range(8):
        cfg = _scene_config(seed=seed, values=values,
                            **{adr.KEEPER_MARGIN: margin})
        cfg.NewScenario(seed % 7)
        scene = adr.read_scene(cfg)
        race = scene.race
        label = (values, margin, seed, race)
        self.assertAlmostEqual(race['requested_attacker'], attacker,
                               msg=label)
        self.assertAlmostEqual(race['requested_fetch'],
                               values['fetch_distance'])
        self.assertEqual(race['fetch_capped'], capped, label)
        self.assertEqual(scene.loose_ball, loose, label)
        self.assertTrue(race['feasible'], label)
        self.assertAlmostEqual(race['attacker'], attacker,
                               delta=adr.RACE_TOLERANCE)
        if margin is not None and loose:
          self.assertLessEqual(race['attacker'] + margin,
                               race['keeper'] + adr.RACE_TOLERANCE, label)
    # Off is the same scene as without the option at all.
    for seed in range(4):
      built = []
      for options in ({}, {adr.KEEPER_MARGIN: None}):
        cfg = _scene_config(seed=seed, values=near, **options)
        cfg.NewScenario(seed % 7)
        scenario = cfg.ScenarioConfig()
        # The engine's Vector3 indexes, it does not iterate.
        built.append(([(p.position[0], p.position[1])
                       for team in (scenario.left_team, scenario.right_team)
                       for p in team],
                      adr.read_scene(cfg).race))
      self.assertEqual(built[0], built[1])

    shared = adr.shared_ranges()
    randomizer = adr.AutomaticDomainRandomization(shared=shared)
    for name, value in near.items():
      if name != 'opponent':
        randomizer.set_range(name, value, value)
    for margin, capped in ((0.1, 1.0), (None, 0.0)):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=4, observation='entities', adr_shared=shared,
          keeper_margin=margin)
      try:
        env.reset()
        info = env._adr_info()
        self.assertEqual(info['race_fetch_capped'], capped)
        self.assertAlmostEqual(info['race_requested_attacker'],
                               0.1 if margin else 0.6)
      finally:
        env.close()
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(frame_stack=1, observation='entities',
                                   keeper_margin=1.5)

  def test_adr_env_draws_each_episode_from_the_live_shared_ranges(self):
    """An ADR env samples every episode from the shared ranges, so a range
    the trainer moves takes effect at the next episode in every worker."""
    shared = adr.shared_ranges()
    randomizer = adr.AutomaticDomainRandomization(shared=shared)
    randomizer.set_range('ball_distance', 0.3, 0.3)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=3,
        adr_shared=shared)
    try:
      env.reset()
      ball = env._env.unwrapped._config.ScenarioConfig().ball_position[0]
      # The engine rewrites the scenario in metres at reset (x * 54.4).
      self.assertAlmostEqual(abs(ball) / 54.4, 0.7, places=4)
      randomizer.set_range('ball_distance', 0.5, 0.5)
      env.reset()
      ball = env._env.unwrapped._config.ScenarioConfig().ball_position[0]
      self.assertAlmostEqual(abs(ball) / 54.4, 0.5, places=4)
    finally:
      env.close()
    with self.assertRaisesRegex(ValueError, 'adr_probe_fraction'):
      puffer_env.FootballPufferEnv(adr_shared=shared, adr_probe_fraction=1.5)

  def test_evaluation_scenes_replay_exactly_after_every_reseed(self):
    """An env on fixed test ranges (no probes) draws the same scenes after
    every reset(seed): an evaluation pool is reused between checks, and each
    check has to replay the episodes a freshly built pool would."""
    shared = adr.shared_ranges()
    adr.AutomaticDomainRandomization(shared=shared).set_difficulty(0.5)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=3, adr_shared=shared)

    def scenes():
      drawn = []
      for episode in range(3):
        env.reset(seed=100) if episode == 0 else env.reset()
        ball = env._env.unwrapped._config.ScenarioConfig().ball_position
        drawn.append((dict(env._adr_values), (ball[0], ball[1])))
      return drawn

    try:
      first = scenes()
      self.assertNotEqual(first[0][0], first[1][0])
      self.assertEqual(scenes(), first)
    finally:
      env.close()

  def test_adr_probe_episodes_play_random_defenders_outside_training(self):
    """A probe episode pins one setting's edge, the defending side plays
    uniform random actions with its rows hidden (so it is never trained),
    and the episode end reports the setting, the edge and the result."""
    shared = adr.shared_ranges()
    for fraction, probe in ((1.0, True), (0.0, False)):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=11,
          adr_shared=shared,
          adr_probe_fraction=fraction)
      try:
        observations, _ = env.reset()
        defending = env._defending_rows()
        attacking = slice(0, 11) if defending.start == 11 else slice(11, 22)
        self.assertEqual(not np.any(observations[defending]), probe)
        self.assertTrue(np.all(np.any(observations[attacking], axis=1)))
        infos = []
        for _ in range(800):
          _, _, terminals, _, infos = env.step(np.zeros(22, dtype=np.int32))
          if infos:
            break
        self.assertTrue(infos, 'episode must end')
        info = infos[0]
        self.assertEqual(info['adr_probe'], float(probe))
        if probe:
          self.assertIn(int(info['adr_parameter']), range(len(adr.PARAMETERS)))
          self.assertIn(int(info['adr_edge']), (adr.LOWER, adr.UPPER))
        else:
          self.assertEqual(info['adr_edge'], -1.0)
        self.assertIn('success', info)
        self.assertAlmostEqual(info['adr_ball_distance'], 0.10, places=6)
      finally:
        env.close()

  def test_probes_carry_their_edges_generation(self):
    """With the trainer's shared generations a probe reports its edge's
    generation when it was sampled (the trainer drops results from an edge
    that has moved since); without them, and outside probes, -1."""
    shared = adr.shared_ranges()
    generations = adr.shared_generations()
    np.frombuffer(generations, dtype=np.int64)[:] = np.arange(
        2 * len(adr.PARAMETERS)) + 5
    for fraction, shared_generations in ((1.0, generations), (1.0, None),
                                         (0.0, generations)):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=11, adr_shared=shared,
          adr_probe_fraction=fraction, adr_generations=shared_generations)
      try:
        env.reset()
        info = env._adr_info()
        if fraction and shared_generations is not None:
          index, edge = int(info['adr_parameter']), int(info['adr_edge'])
          self.assertEqual(info['adr_generation'], 5 + 2 * index + edge)
        else:
          self.assertEqual(info['adr_generation'], -1.0)
      finally:
        env.close()

  def test_adr_bot_probes_attack_from_the_left_against_the_built_in_ai(self):
    """With adr_probe_defence 'bot' a probe is played in a second engine
    whose right team has no agents, so the engine's own AI defends at the
    shared bot difficulty (players handed to the AI with builtin_ai do not
    defend with the magnet off).  Agents control the left team there, so
    the left team always attacks.  The bot's rows are hidden and get no
    reward, the bot really defends (its nearest player closes on the ball;
    handed over with builtin_ai they walked away from it), and a new
    difficulty applies from the next episode."""
    shared = adr.shared_ranges()
    bot = adr.shared_bot_difficulty()
    for observation in ('entities', 'simple115'):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=11, observation=observation, adr_shared=shared,
          adr_probe_fraction=1.0, adr_probe_defence='bot', bot_difficulty=bot)
      try:
        bot.value = 0.05
        observations, _ = env.reset()
        self.assertEqual(env._defending_rows(), slice(11, 22))
        self.assertFalse(np.any(observations[11:]))
        self.assertTrue(np.all(np.any(observations[:11], axis=1)))
        self.assertAlmostEqual(
            env._engine.unwrapped._config[adr.BOT_DIFFICULTY], 0.05)
        bot.value = 0.35
        nearest, infos = [], []
        for _ in range(800):
          observations, rewards, _, _, infos = env.step(
              np.zeros(22, dtype=np.int32))
          self.assertFalse(np.any(rewards[11:]))
          if infos:
            break
          self.assertFalse(np.any(observations[11:]))
          if observation == 'entities':
            view = env._raw_views[0]
            nearest.append(np.linalg.norm(
                np.asarray(view['right_team'])[1:] -
                np.asarray(view['ball'][:2]), axis=1).min())
        self.assertTrue(infos, 'episode must end')
        self.assertEqual(infos[0]['adr_probe'], 1.0)
        self.assertEqual(infos[0]['attacking_left'], 1.0)
        if observation == 'entities':
          self.assertLess(min(nearest), 0.5 * nearest[0],
                          'the bot must close on the ball')
        self.assertAlmostEqual(
            env._engine.unwrapped._config[adr.BOT_DIFFICULTY], 0.35)
      finally:
        env.close()

  def test_bot_defence_plays_every_episode_and_its_engine_starts_lazily(self):
    """frozen_defence_path 'bot' (an evaluation pool) plays every episode
    against the bot; a training env whose probes are bot probes builds the
    second engine only when its first probe comes, so an env with no
    probes never pays for it."""
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=5, observation='entities',
        frozen_defence_path='bot', adr_probe_fraction=0.0)
    try:
      for _ in range(2):
        observations, _ = env.reset()
        self.assertEqual(env._defending_rows(), slice(11, 22))
        self.assertFalse(np.any(observations[11:]))
    finally:
      env.close()
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=5, observation='entities',
        adr_probe_fraction=0.0, adr_probe_defence='bot')
    try:
      env.reset()
      self.assertIsNone(env._bot_env)
    finally:
      env.close()

  def test_pool_probes_are_defended_by_the_snapshot_the_opponent_setting_picks(
      self):
    """With adr_probe_defence 'pool' a probe episode is defended by the
    saved snapshot its `opponent` value names (opponent_dir/
    opponent_<index>.pt), rows hidden; a new range applies from the next
    episode, and the episode reports which opponent it played."""
    import os
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            low=-1, high=1, shape=(115,), dtype=np.float32),
        single_action_space=gymnasium.spaces.Discrete(19))

    def save_always(action, path):
      policy = FootballPolicy(spaces, hidden_size=16)
      with torch.no_grad():
        policy.actor.weight.zero_()
        policy.actor.bias.fill_(-50.0)
        policy.actor.bias[action] = 50.0
      save_policy_snapshot(policy, path)

    pool = self.create_tempdir('opponents').full_path
    save_always(5, os.path.join(pool, puffer_env.opponent_file(0)))
    save_always(9, os.path.join(pool, puffer_env.opponent_file(1)))
    shared = adr.shared_ranges()
    count = adr.shared_opponent_count()
    count.value = 2
    ranges = adr.AutomaticDomainRandomization(shared=shared, opponents=count)
    ranges.set_range(adr.OPPONENT, 1, 1)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=11, adr_shared=shared, adr_probe_fraction=1.0,
        adr_probe_defence='pool', opponent_dir=pool, adr_opponents=count)
    try:
      observations, _ = env.reset()
      self.assertFalse(np.any(observations[env._defending_rows()]))
      np.testing.assert_array_equal(env._defence_actions, np.full(11, 9))
      ranges.set_range(adr.OPPONENT, 0, 0)
      infos = []
      for _ in range(800):
        _, _, _, _, infos = env.step(np.zeros(22, dtype=np.int32))
        if infos:
          break
      self.assertTrue(infos, 'episode must end')
      self.assertEqual(infos[0]['adr_opponent'], 1.0)
      # The next episode (started inside that step) plays snapshot 0.
      np.testing.assert_array_equal(env._defence_actions, np.full(11, 5))
    finally:
      env.close()

  def test_newest_opponent_probes_play_the_newest_pool_snapshot(self):
    """adr_probe_opponent 'newest' (ADR_PROBE_OPPONENT=newest): every pool
    probe is defended by the newest saved snapshot whatever the opponent
    range says, reports it as probe_opponent (and adr_opponent), and never
    pins the opponent setting itself; a new snapshot takes over from the
    next probe.  'range' (the default) plays the range's snapshot."""
    import os
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            low=-1, high=1, shape=(115,), dtype=np.float32),
        single_action_space=gymnasium.spaces.Discrete(19))

    def save_always(action, path):
      policy = FootballPolicy(spaces, hidden_size=16)
      with torch.no_grad():
        policy.actor.weight.zero_()
        policy.actor.bias.fill_(-50.0)
        policy.actor.bias[action] = 50.0
      save_policy_snapshot(policy, path)

    pool = self.create_tempdir('opponents').full_path
    for index, action in enumerate((5, 9, 7, 3)):
      save_always(action, os.path.join(pool, puffer_env.opponent_file(index)))
    shared = adr.shared_ranges()
    count = adr.shared_opponent_count()
    count.value = 3
    ranges = adr.AutomaticDomainRandomization(shared=shared, opponents=count)
    ranges.set_range(adr.OPPONENT, 0, 0)
    with self.assertRaisesRegex(ValueError, 'adr_probe_opponent'):
      puffer_env.FootballPufferEnv(adr_probe_opponent='youngest')
    for mode, action, index in (('range', 5, None), ('newest', 7, 2.0)):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=11, adr_shared=shared, adr_probe_fraction=1.0,
          adr_probe_defence='pool', opponent_dir=pool, adr_opponents=count,
          adr_probe_opponent=mode)
      try:
        for _ in range(6):
          env.reset()
          np.testing.assert_array_equal(env._defence_actions,
                                        np.full(11, action))
          info = env._adr_info()
          self.assertEqual(info.get('probe_opponent'), index)
          if index is not None:
            self.assertEqual(info['adr_opponent'], index)
            self.assertNotEqual(info['adr_parameter'],
                                adr.PARAMETER_INDEX[adr.OPPONENT])
        if mode == 'newest':
          count.value = 4
          env.reset()
          np.testing.assert_array_equal(env._defence_actions, np.full(11, 3))
          self.assertEqual(env._adr_info()['probe_opponent'], 3.0)
          count.value = 3
      finally:
        env.close()
    # 'oldest': probes of every other setting play the opponent range's
    # oldest snapshot (here 1, action 9) and report it; the opponent
    # setting is still probed, at its own edges (snapshots 1 and 2).
    ranges.set_range(adr.OPPONENT, 1, 2)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=11, adr_shared=shared, adr_probe_fraction=1.0,
        adr_probe_defence='pool', opponent_dir=pool, adr_opponents=count,
        adr_probe_opponent='oldest')
    opponent = adr.PARAMETER_INDEX[adr.OPPONENT]
    try:
      pinned = set()
      for _ in range(60):
        env.reset()
        info = env._adr_info()
        if info['adr_parameter'] == opponent:
          pinned.add(info['adr_opponent'])
          continue
        np.testing.assert_array_equal(env._defence_actions, np.full(11, 9))
        self.assertEqual(info.get('probe_opponent'), 1.0)
      self.assertEqual(pinned, {1.0, 2.0})
    finally:
      env.close()

  def _run_at_the_ball(self, env, steps=400):
    """Every attacker runs at the ball until the episode ends; returns the
    rewards per step, the potentials first seen and the final infos."""
    rewards, infos = [], []
    directions = np.array([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0],
                           [1, 1], [0, 1], [-1, 1]], dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for _ in range(steps):
      view = env._raw_views[0]
      ball = np.asarray(view['ball'][:2])
      actions = np.zeros(22, dtype=np.int32)
      for agent in range(11):
        player = env._raw_views[agent]['active']
        offset = ball - np.asarray(view['left_team'][player])
        offset[1] *= 83.6 / 54.4
        actions[agent] = 1 + int(np.argmax(directions @ offset))
      _, step_rewards, _, _, infos = env.step(actions)
      rewards.append(step_rewards.copy())
      if infos:
        break
    return np.array(rewards), infos

  def test_fetch_drill_scene_is_a_still_ball_with_idle_defenders(self):
    """A drill episode is a race for a still ball: no blockers, no carrier,
    defenders idle and hidden, the left team fetching."""
    env = puffer_env.FootballPufferEnv(frame_stack=1, seed=3,
                                       observation='entities',
                                       fetch_reward='none')
    try:
      observations, _ = env.reset()
      self.assertTrue(env._attacking_left)
      self.assertTrue(env._episode_loose_ball)
      self.assertFalse(np.any(observations[11:]))
      self.assertEqual(env._adr_values['blockers'], 0.0)
      self.assertEqual(int(env._raw_views[0]['ball_owned_team']), -1)
      np.testing.assert_array_equal(env._defence_actions, np.zeros(11))
    finally:
      env.close()

  def test_fetch_drill_ends_on_the_first_touch_and_pays_by_its_reward(self):
    """The first attacker touch ends the episode.  'touch_team' pays every
    attacker 1, 'touch_agent' only the toucher, 'none' nobody."""
    expected = {'none': 0.0, 'touch_team': 11.0, 'touch_agent': 1.0}
    for reward, total in expected.items():
      env = puffer_env.FootballPufferEnv(frame_stack=1, seed=3,
                                         observation='entities',
                                         fetch_reward=reward)
      try:
        env.reset()
        rewards, infos = self._run_at_the_ball(env)
        self.assertTrue(infos, 'episode must end')
        self.assertEqual(infos[0]['fetch_touched'], 1.0)
        self.assertEqual(infos[0]['success'], 1.0)
        self.assertLess(infos[0]['episode_length'], 400)
        self.assertEqual(float(rewards[-1][:11].sum()), total)
        self.assertFalse(np.any(rewards[:, 11:]))
        self.assertFalse(np.any(rewards[:-1]))
      finally:
        env.close()

  def test_fetch_drill_potentials_are_strict(self):
    """Both potentials telescope: each attacker's discounted shaping return
    is exactly minus its starting potential, whatever is played, so shaping
    alone changes no action's true advantage.  The team potential pays every
    attacker for the nearest one's distance, the agent potential each
    attacker for its own."""
    gamma = 0.99
    for reward in ('team_potential', 'agent_potential'):
      env = puffer_env.FootballPufferEnv(frame_stack=1, seed=3,
                                         observation='entities',
                                         potential_gamma=gamma,
                                         fetch_reward=reward)
      try:
        env.reset()
        start = env._fetch_potential.copy()
        rewards, infos = self._run_at_the_ball(env)
        self.assertTrue(infos, 'episode must end')
        discounts = gamma ** np.arange(len(rewards))
        returns = (rewards[:, :11] * discounts[:, None]).sum(axis=0)
        np.testing.assert_allclose(returns, -start, atol=1e-4)
        if reward == 'team_potential':
          self.assertEqual(len(set(start.tolist())), 1)
        else:
          self.assertGreater(len(set(start.tolist())), 1)
      finally:
        env.close()

  def _touch_env(self, attacking_team, scale):
    """A race for a still ball, idle hidden defenders, no other shaping."""
    shared = adr.shared_ranges()
    ranges = adr.AutomaticDomainRandomization(shared=shared)
    ranges.set_range('fetch_distance', 0.3, 0.3)
    ranges.set_range('blockers', 0.0, 0.0)
    ranges.set_range('defender_head_start', 0.5, 0.5)
    touch_scale = puffer_env.shared_touch_scale()
    touch_scale.value = scale
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=3, observation='entities', adr_shared=shared,
        frozen_defence_path='idle', attacking_team=attacking_team,
        touch_scale=touch_scale)
    return env, touch_scale

  def _everyone_runs_at_the_ball(self, env, rows):
    """Actions sending each of `rows` at the ball, from its own team's view
    (each team's views are turned to attack +x)."""
    directions = np.array([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0],
                           [1, 1], [0, 1], [-1, 1]], dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    actions = np.zeros(22, dtype=np.int32)
    for agent in rows:
      view = env._raw_views[agent]
      offset = (np.asarray(view['ball'][:2]) -
                np.asarray(view['left_team'][view['active']]))
      offset[1] *= 83.6 / 54.4
      actions[agent] = 1 + int(np.argmax(directions @ offset))
    return actions

  def test_touch_reward_pays_the_agent_gaining_the_ball_once_per_episode(self):
    """The agent whose team gains the ball is paid the current scale, on
    either team, and no agent is paid twice in one episode however often it
    regains the ball.  The pay never counts as a goal."""
    for team, rows in (('left', range(11)), ('right', range(11, 22))):
      env, _ = self._touch_env(team, 0.5)
      try:
        env.reset()
        paid, infos = [], []
        for _ in range(500):
          actions = self._everyone_runs_at_the_ball(env, rows)
          # Anyone holding the ball kicks it away, to regain it again.
          for agent in rows:
            view = env._raw_views[agent]
            if (view['ball_owned_team'] == 0 and
                view['ball_owned_player'] == view['active']):
              actions[agent] = 11  # short pass
          _, rewards, _, _, infos = env.step(actions)
          paid.append(rewards.copy())
          if infos:
            break
        paid = np.array(paid)
        self.assertTrue(infos, 'episode must end')
        hidden = [row for row in range(22) if row not in rows]
        self.assertFalse(np.any(paid[:, hidden]))
        goal = infos[0]['score_reward'] != 0
        touches = paid[:-1] if goal else paid
        self.assertGreaterEqual(int((touches == 0.5).sum()), 1)
        self.assertLessEqual(int((touches == 0.5).sum(axis=0).max()), 1)
        self.assertEqual(infos[0]['touches'], float((touches == 0.5).sum()))
      finally:
        env.close()

  def test_touch_reward_follows_the_shared_scale_and_is_off_at_zero(self):
    """Workers read the scale at every payment, so the trainer's anneal
    reaches them; at 0 nothing is paid and no touch is counted as paid."""
    env, scale = self._touch_env('left', 0.25)
    try:
      env.reset()
      scale.value = 0.0
      paid, infos = 0.0, []
      for _ in range(500):
        actions = self._everyone_runs_at_the_ball(env, range(11))
        _, rewards, _, _, infos = env.step(actions)
        paid += float(np.abs(rewards).sum())
        if infos:
          break
      self.assertEqual(paid, 0.0)
      self.assertTrue(infos, 'episode must end')
    finally:
      env.close()

  def test_dead_ball_touches_pay_for_fetching_a_ball_everyone_left(self):
    """With dead_ball_touches 2 an agent is paid its first touch as usual,
    and up to 2 more, each for gaining a ball that sat loose and still for
    DEAD_BALL_STEPS steps; regaining a kicked (moving) ball, or one dead for
    less, pays nothing.  The episode info counts the dead-ball payments."""
    with self.assertRaisesRegex(ValueError, 'touch_scale'):
      puffer_env.FootballPufferEnv(observation='entities',
                                   dead_ball_touches=1)
    shared = adr.shared_ranges()
    touch_scale = puffer_env.shared_touch_scale()
    touch_scale.value = 0.5
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=3, observation='entities', adr_shared=shared,
        frozen_defence_path='idle', attacking_team='left',
        touch_scale=touch_scale, dead_ball_touches=2)

    def views(owner, speed=0.0):
      """Every row's view: `owner` the left player holding the ball (None:
      loose), the ball moving at `speed`; row r controls player r % 11."""
      return [{'ball_owned_team': -1 if owner is None else
                                  (0 if row < 11 else 1),
               'ball_owned_player': -1 if owner is None else owner,
               'active': row % 11,
               'ball_direction': [speed, 0.0, 0.0]} for row in range(22)]

    def pay(owner, speed=0.0):
      env._raw_views = views(owner, speed)
      return float(env._touch_rewards(np.ones(22, dtype=bool))[3])

    try:
      env.reset()
      env._reset_touches()
      dead = puffer_env.DEAD_BALL_STEPS
      paid = [pay(None) for _ in range(dead)] + [pay(3)]  # first touch
      paid += [pay(None, 0.02) for _ in range(3)] + [pay(3)]  # kicked: no
      for _ in range(3):  # dead balls: paid twice, then the cap
        paid += [pay(None) for _ in range(dead)] + [pay(3)]
      paid += [pay(None) for _ in range(dead // 2)] + [pay(3)]  # too short
      self.assertEqual([p for p in paid if p], [0.5, 0.5, 0.5])
      self.assertEqual(env._dead_touches, 2)
      self.assertEqual(env._touches, 3)
    finally:
      env.close()

  def test_touch_attack_only_never_pays_the_defence(self):
    """In self-play both teams learn.  With the defence closer to a still
    ball and only defenders running at it, the defence gains the ball: it is
    paid by default and not with touch_attack_only, which pays no row."""
    for attack_only in (False, True):
      shared = adr.shared_ranges()
      ranges = adr.AutomaticDomainRandomization(shared=shared)
      ranges.set_range('fetch_distance', 0.3, 0.3)
      ranges.set_range('blockers', 0.0, 0.0)
      ranges.set_range('defender_head_start', -0.25, -0.25)
      touch_scale = puffer_env.shared_touch_scale()
      touch_scale.value = 0.5
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=3, observation='entities', adr_shared=shared,
          attacking_team='left', touch_scale=touch_scale,
          touch_attack_only=attack_only)
      try:
        env.reset()
        paid, defence_owned = np.zeros(22), False
        for _ in range(300):
          actions = self._everyone_runs_at_the_ball(env, range(11, 22))
          _, rewards, _, _, infos = env.step(actions)
          paid += rewards
          defence_owned |= env._raw_views[11]['ball_owned_team'] == 0
          if infos or defence_owned:
            break
        self.assertTrue(defence_owned, 'the defence must reach the ball')
        if attack_only:
          self.assertFalse(np.any(paid))
        else:
          self.assertEqual(float(paid[11:].max()), 0.5)
      finally:
        env.close()

  def test_adr_probe_defence_snapshot_plays_probes_and_reloads_when_replaced(
      self):
    """With adr_probe_defence set to a snapshot, probe episodes are defended
    by that snapshot instead of random actions (its rows hidden, so it is
    never trained), training episodes stay self-play, and a snapshot replaced
    on disk takes over at the next episode: that is how the trainer
    refreshes the probe opponent."""
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            low=-1, high=1, shape=(115,), dtype=np.float32),
        single_action_space=gymnasium.spaces.Discrete(19))

    def save_always(action, path):
      policy = FootballPolicy(spaces, hidden_size=16)
      with torch.no_grad():
        policy.actor.weight.zero_()
        policy.actor.bias.fill_(-50.0)
        policy.actor.bias[action] = 50.0
      save_policy_snapshot(policy, path)

    snapshot = self.create_tempfile('probe_defence.pt').full_path
    save_always(5, snapshot)
    shared = adr.shared_ranges()
    probing = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=11,
        adr_shared=shared,
        adr_probe_fraction=1.0, adr_probe_defence=snapshot)
    try:
      observations, _ = probing.reset()
      self.assertFalse(np.any(observations[probing._defending_rows()]))
      np.testing.assert_array_equal(probing._defence_actions, np.full(11, 5))
      save_always(9, snapshot)
      probing.reset()
      np.testing.assert_array_equal(probing._defence_actions, np.full(11, 9))
      for _ in range(5):
        probing.step(np.zeros(22, dtype=np.int32))
    finally:
      probing.close()
    training = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=11,
        adr_shared=shared,
        adr_probe_fraction=0.0, adr_probe_defence=snapshot)
    try:
      observations, _ = training.reset()
      self.assertTrue(np.all(np.any(observations, axis=1)))
    finally:
      training.close()

  def test_random_frozen_defence_needs_no_snapshot(self):
    """frozen_defence_path='random' plays the defending side with uniform
    random actions (the base random policy) and loads no file."""
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=4,
        frozen_defence_path='random')
    try:
      observations, _ = env.reset()
      self.assertFalse(np.any(observations[env._defending_rows()]))
      drawn = []
      for _ in range(50):
        drawn.append(env._defence_actions.copy())
        env.step(np.zeros(22, dtype=np.int32))
      drawn = np.concatenate(drawn)
      self.assertEqual(drawn.shape, (550,))
      self.assertGreater(len(set(drawn.tolist())), 15)
      self.assertTrue(np.all((drawn >= 0) & (drawn < 19)))
    finally:
      env.close()

  def test_without_magnet_players_need_a_direction_to_move(self):
    env = puffer_env.FootballPufferEnv(frame_stack=1, seed=7)
    try:
      env.reset()
      raw_env = env._env.unwrapped._env
      initial = np.concatenate(
          [raw_env.observation()['left_team'],
           raw_env.observation()['right_team']])
      for _ in range(5):
        env.step(np.full(22, 10, dtype=np.int32))
      after_pass = np.concatenate(
          [raw_env.observation()['left_team'],
           raw_env.observation()['right_team']])
      self.assertLess(np.median(np.linalg.norm(
          after_pass - initial, axis=1)[env._active_mask]), 0.002)

      env.reset()
      initial = np.concatenate(
          [raw_env.observation()['left_team'],
           raw_env.observation()['right_team']])
      for _ in range(5):
        env.step(np.full(22, 5, dtype=np.int32))
      after_move = np.concatenate(
          [raw_env.observation()['left_team'],
           raw_env.observation()['right_team']])
      self.assertGreater(
          np.median(np.linalg.norm(
              after_move - initial, axis=1)[env._active_mask]), 0.002)
    finally:
      env.close()

  def test_two_matches_run_in_parallel(self):
    env = puffer_env.make_vector_env(
        num_envs=2, num_workers=2, batch_size=2, reserved_cpus=0,
        env_name='tests.symmetric', frame_stack=4)
    try:
      observations, _ = env.reset(seed=7)
      self.assertEqual(observations.shape, (44, 460))
      active = observations.reshape(44, 4, 115)[:, -1, 97:108].argmax(-1)
      np.testing.assert_array_equal(active, np.tile(np.arange(11), 4))
      observations, rewards, terminals, truncations, _ = env.step(
          np.zeros(44, dtype=np.int32))
      self.assertEqual(observations.shape, (44, 460))
      self.assertEqual(rewards.shape, (44,))
      self.assertEqual(terminals.shape, (44,))
      self.assertEqual(truncations.shape, (44,))
    finally:
      env.close()

  def test_lone_blocker_side_is_mirrored_at_random(self):
    """A lone blocker takes either lane, so mirror scenes are equally hard.

    It used to sit on the world -y side of the ball every time, which put it
    inside the goal mouth only for balls on the +y side: one side of the
    pitch scored 0.50 while its mirror scored 0.64-0.97.
    """
    sides = {True: set(), False: set()}
    offsets = []
    for seed in range(40):
      cfg = _scene_config(seed=seed)
      for _ in range(16):
        cfg.NewScenario()
        self.assertEqual(cfg._values['goalside_blockers'], 1)
        (offset,) = _blocker_world_offsets(cfg, 1)
        self.assertAlmostEqual(abs(offset), 0.085, delta=0.02)
        offsets.append(offset)
        sides[cfg.ScenarioConfig().ball_position[0] > 0].add(offset > 0)
    self.assertAlmostEqual(
        sum(offset > 0 for offset in offsets) / len(offsets), 0.5, delta=0.1)
    for attack_right, seen in sides.items():
      self.assertEqual(seen, {True, False}, attack_right)

  def test_bot_difficulty_sets_only_the_defending_teams_built_in_ai(self):
    """A bot_difficulty config value sets the engine AI's skill for the
    defending team only.  GRF's difficulty also scales every player's
    stats on its team (x(0.3 + 0.7 d)), agent-controlled or not, so setting
    it on both teams handicapped our attackers in every bot episode; the
    stock easy/medium/hard scenarios set only the opponent's.  The attack
    keeps the engine default (left 1.0, right 0.6), and without the value
    both defaults stay, so training scenes are unchanged."""
    cfg = _scene_config()
    cfg.NewScenario()
    default = cfg.ScenarioConfig()
    self.assertAlmostEqual(default.left_team_difficulty, 1.0)
    self.assertAlmostEqual(default.right_team_difficulty, 0.6)
    attacking_sides = set()
    for seed in range(4):
      for fixed_left in (True, False):
        cfg = _scene_config(seed=seed)
        cfg._values[adr.BOT_DIFFICULTY] = 0.05
        if fixed_left:
          cfg._values[adr.ATTACKING_TEAM] = 'left'
        for _ in range(17):
          cfg.NewScenario()
          left_attacks = cfg.ScenarioConfig().ball_position[0] > 0
          attacking_sides.add(left_attacks)
          left = cfg.ScenarioConfig().left_team_difficulty
          right = cfg.ScenarioConfig().right_team_difficulty
          if left_attacks:
            self.assertAlmostEqual(left, 1.0, places=6)
            self.assertAlmostEqual(right, 0.05, places=6)
          else:
            self.assertAlmostEqual(left, 0.05, places=6)
            self.assertAlmostEqual(right, 0.6, places=6)
    self.assertEqual(attacking_sides, {True, False})

  def test_attacking_team_can_be_fixed_to_the_left(self):
    """The attacking side normally alternates every few episodes; the
    config value ATTACKING_TEAM 'left' makes the left team attack every
    episode (the bot engine, where agents control only the left team)."""
    sides = set()
    for seed in range(3):
      cfg = _scene_config(seed=seed)
      for _ in range(17):
        cfg.NewScenario()
        sides.add(cfg.ScenarioConfig().ball_position[0] > 0)
    self.assertEqual(sides, {True, False})
    for seed in range(3):
      cfg = _scene_config(seed=seed)
      cfg._values[adr.ATTACKING_TEAM] = 'left'
      for _ in range(17):
        cfg.NewScenario()
        self.assertGreater(cfg.ScenarioConfig().ball_position[0], 0)
        self.assertFalse(cfg._values['reverse_team_processing'])

  def test_attacking_side_is_read_from_the_scenario_with_the_ball_on_halfway(
      self):
    """ball_distance 1.0 puts the ball at x = 0 for either attacking side,
    so its sign cannot say who attacks (it read 'right' for both, handing a
    left attack's rows to the defence).  read_scene takes the side the
    scenario chose, fixed or alternating, and so does the env."""
    halfway = dict(START, ball_distance=1.0)
    for team, left in (('left', True), ('right', False)):
      cfg = _scene_config(values=halfway)
      cfg._values[adr.ATTACKING_TEAM] = team
      for _ in range(3):
        cfg.NewScenario()
        self.assertEqual(abs(cfg.ScenarioConfig().ball_position[0]), 0.0)
        self.assertEqual(adr.read_scene(cfg).attacking_left, left)
    sides = set()
    for seed in range(3):
      cfg = _scene_config(seed=seed, values=halfway)
      for _ in range(17):
        cfg.NewScenario()
        scene = adr.read_scene(cfg)
        self.assertEqual(scene.attacking_left,
                         not cfg._values['reverse_team_processing'])
        sides.add(scene.attacking_left)
    self.assertEqual(sides, {True, False})

    shared = adr.shared_ranges()
    adr.AutomaticDomainRandomization(shared=shared).set_range(
        'ball_distance', 1.0, 1.0)
    for team, left in (('left', True), ('right', False)):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=2, observation='entities', adr_shared=shared,
          attacking_team=team, frozen_defence_path='idle')
      try:
        env.reset()
        self.assertEqual(env._attacking_left, left)
        # The idle defence plays the defending rows, hidden from the caller.
        defending = slice(11, 22) if left else slice(0, 11)
        attacking = slice(0, 11) if left else slice(11, 22)
        self.assertFalse(env._active_mask[defending].any())
        self.assertTrue(env._active_mask[attacking].all())
      finally:
        env.close()

  def test_second_blocker_mirrors_the_first_and_the_third_fills_the_middle(self):
    """Two blockers must leave the shot line open; only the third closes it."""
    cfg = _scene_config(values=dict(START, ball_distance=0.55, blockers=2.0))
    for _ in range(16):
      cfg.NewScenario()
      self.assertEqual(cfg._values['goalside_blockers'], 2)
      # Mirroring may swap which of the pair takes which lane.
      low, high = sorted(_blocker_world_offsets(cfg, 2))
      self.assertAlmostEqual(low, -0.085, delta=0.02)
      self.assertAlmostEqual(high, 0.085, delta=0.02)
    cfg = _scene_config(values=dict(START, ball_distance=0.55, blockers=3.0))
    cfg.NewScenario()
    self.assertEqual(cfg._values['goalside_blockers'], 3)
    self.assertAlmostEqual(_blocker_world_offsets(cfg, 3)[2], 0.0, delta=0.02)

  def test_potential_shaping_telescopes_to_minus_the_start_potential(self):
    """Ng et al. (1999): F = gamma*Phi(s') - Phi(s), Phi(absorbing) = 0.

    Discounted over any complete trajectory the shaping is -Phi(s_0),
    independent of its length, intermediate states, or terminal outcome.
    This is the return identity required for policy invariance.
    """
    gamma, scale = 0.9, 2.0
    for path in ([(0.9, 0.1), (0.95, 0.05), (1.0, 0.0)],
                 [(0.9, -0.2), (0.5, 0.0), (0.2, 0.3), (0.7, -0.1)],
                 [(0.3, 0.1)]):
      potentials = [puffer_env.ball_potential(a, y, scale) for a, y in path]
      total = 0.0
      for index in range(1, len(potentials)):
        total += gamma ** (index - 1) * puffer_env.potential_shaping(
            potentials[index - 1], potentials[index], gamma, terminal=False)
      # The episode ends: the absorbing state has zero potential.
      total += gamma ** (len(potentials) - 1) * puffer_env.potential_shaping(
          potentials[-1], potentials[-1], gamma, terminal=True)
      self.assertAlmostEqual(total, -potentials[0])
    # Progress toward the goal is paid for as it happens ...
    self.assertGreater(puffer_env.potential_shaping(
        puffer_env.ball_potential(0.9, 0.0, 1.0),
        puffer_env.ball_potential(0.95, 0.0, 1.0), 1.0, False), 0)
    # ... and moving away costs the same amount back.
    self.assertLess(puffer_env.potential_shaping(
        puffer_env.ball_potential(0.95, 0.0, 1.0),
        puffer_env.ball_potential(0.9, 0.0, 1.0), 1.0, False), 0)

  def test_ball_potential_rises_toward_the_attacked_goal_centre(self):
    """Phi = scale * (1 - distance from the ball to the attacked goal centre).

    On the centre line it is the old x-only potential (scale * advance), so
    straight attacks are shaped exactly as before.  Off the centre line it is
    lower, so carrying the ball in from the wing pays and a straight run that
    stays wide of the posts earns less than one between them.  y counts in
    x-distance units (83.6 / 54.4), like the player potential.
    """
    for advance in (-1.0, -0.3, 0.0, 0.9, 1.0):
      self.assertAlmostEqual(
          puffer_env.ball_potential(advance, 0.0, 2.0), 2.0 * advance)
    self.assertAlmostEqual(
        puffer_env.ball_potential(0.9, 0.1, 1.0),
        1.0 - np.hypot(0.1, 0.1 * 83.6 / 54.4), places=6)
    self.assertEqual(puffer_env.ball_potential(0.6, 0.2, 1.0),
                     puffer_env.ball_potential(0.6, -0.2, 1.0))
    # Moving in along the goal line toward the centre is paid for ...
    self.assertGreater(puffer_env.potential_shaping(
        puffer_env.ball_potential(0.95, 0.1, 1.0),
        puffer_env.ball_potential(0.95, 0.05, 1.0), 1.0, False), 0)
    # ... and a straight run outside the posts reaches less than one inside.
    self.assertLess(puffer_env.ball_potential(1.0, 0.06, 1.0),
                    puffer_env.ball_potential(1.0, 0.0, 1.0))

  def test_ball_shaping_is_zero_sum_between_the_teams(self):
    """Each team's ball potential is the other's negative.

    The score is zero-sum across the 22 players, so the shaping must be too:
    on every step, including the terminal correction and across an episode
    reset, all 22 rewards sum to zero.  The defence's potential is the
    attack's negated, wherever the ball is and whichever side attacks.
    """
    env = object.__new__(puffer_env.FootballPufferEnv)
    env._ball_potential_scale = 2.0
    env._player_potential_scale = 0.0
    env._player_potential_fade_speed = 0.0
    raw = np.zeros((22, 115), dtype=np.float32)
    for attacking_left in (True, False):
      env._attacking_left = attacking_left
      for ball in ((-1.0, 0.0), (-0.3, 0.2), (0.0, -0.1), (0.9, 0.06)):
        raw[0, 88:90] = ball
        attack, defence = env._potentials(raw)
        self.assertAlmostEqual(attack + defence, 0.0, places=6)
        advance = ball[0] if attacking_left else -ball[0]
        self.assertAlmostEqual(
            attack, puffer_env.ball_potential(advance, ball[1], 2.0),
            places=6)
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=7,
        ball_potential_scale=1.0,
        potential_gamma=0.997)
    try:
      env.reset()
      episodes = 0
      for _ in range(1500):
        _, rewards, terminals, _, _ = env.step(np.full(22, 5, dtype=np.int32))
        self.assertAlmostEqual(float(np.sum(rewards)), 0.0, places=4)
        episodes += int(np.asarray(terminals).any())
        if episodes == 2:
          break
      self.assertEqual(episodes, 2, 'test must cross an episode reset')
    finally:
      env.close()

  def test_closest_player_potential_geometry_and_identity_changes(self):
    """Use the ball position, physical distance, and only present players."""
    positions = np.full((11, 2), -1.0)
    ball = np.array((0.6, 0.1))
    positions[0] = (0.4, 0.1)
    positions[1] = (0.5, 0.3)  # Nearer in x, farther in physical distance.
    self.assertAlmostEqual(
        puffer_env.closest_player_potential(positions, ball, 2), -0.4)
    mirrored = -positions
    mirrored[2:] = -1  # Absent sentinel does not get mirrored.
    self.assertAlmostEqual(
        puffer_env.closest_player_potential(mirrored, -ball, 2), -0.4)
    positions[[0, 1]] = positions[[1, 0]]
    self.assertAlmostEqual(
        puffer_env.closest_player_potential(positions, ball, 2), -0.4)
    # Moving the ball onto a stationary teammate changes the potential.
    self.assertEqual(
        puffer_env.closest_player_potential(positions, positions[1], 2), 0)
    positions[0] = ball
    self.assertEqual(puffer_env.closest_player_potential(positions, ball, 2), 0)
    self.assertEqual(
        puffer_env.closest_player_potential(np.full((11, 2), -1), ball, 2), 0)

  def test_both_teams_measure_distance_to_the_same_ball(self):
    """Opponent positions and ball share row zero's absolute coordinate frame."""
    env = object.__new__(puffer_env.FootballPufferEnv)
    env._ball_potential_scale = 0.0
    env._player_potential_scale = 1.0
    env._player_potential_fade_speed = 0.0
    raw = np.zeros((22, 115), dtype=np.float32)
    raw[0, :22] = raw[0, 44:66] = -1
    raw[0, :2] = (0.4, 0.1)
    raw[0, 44:46] = (0.9, 0.1)
    raw[0, 88:90] = (0.6, 0.1)
    env._attacking_left = True
    np.testing.assert_allclose(env._potentials(raw), (-0.2, -0.3), atol=1e-6)
    env._attacking_left = False
    np.testing.assert_allclose(env._potentials(raw), (-0.3, -0.2), atol=1e-6)
    raw[0, 88:90] = (0.5, 0.1)
    np.testing.assert_allclose(env._potentials(raw), (-0.4, -0.1), atol=1e-6)

  def test_player_potential_fades_while_the_ball_is_struck(self):
    """A struck ball carries no player potential; a settled loose ball does.

    The player term is weighted by how settled the ball is, read from the
    observed ball direction, so it stays a function of the state.  Kicking
    from the feet then costs nothing (the kicker was at distance zero and the
    flying ball weighs zero), while a ball left lying far from the team still
    lowers that team's potential until someone walks to it.  A fade speed of
    zero switches the weighting off, which is the old potential.
    """
    self.assertEqual(puffer_env.settled_ball_weight(0.3, 0.0), 1.0)
    self.assertEqual(puffer_env.settled_ball_weight(0.0, 0.5), 1.0)
    self.assertAlmostEqual(puffer_env.settled_ball_weight(0.25, 0.5), 0.5)
    self.assertEqual(puffer_env.settled_ball_weight(0.8, 0.5), 0.0)
    env = object.__new__(puffer_env.FootballPufferEnv)
    env._ball_potential_scale = 0.5
    env._player_potential_scale = 1.0
    env._player_potential_fade_speed = 0.5
    env._attacking_left = True
    raw = np.zeros((22, 115), dtype=np.float32)
    raw[0, :22] = raw[0, 44:66] = -1
    raw[0, :2] = (0.4, 0.1)
    raw[0, 44:46] = (0.9, 0.1)
    raw[0, 88:90] = (0.6, 0.1)
    attack_ball = 0.5 * (1.0 - np.hypot(0.4, 0.1 * 83.6 / 54.4))
    ball = (attack_ball, -attack_ball)
    np.testing.assert_allclose(
        env._potentials(raw), (ball[0] - 0.2, ball[1] - 0.3), atol=1e-6)
    raw[0, 91] = 1.0  # struck along the pitch: the player term vanishes
    np.testing.assert_allclose(env._potentials(raw), ball, atol=1e-6)
    raw[0, 91] = 0.25  # half the fade speed: half the player term
    np.testing.assert_allclose(
        env._potentials(raw), (ball[0] - 0.1, ball[1] - 0.15), atol=1e-6)
    raw[0, 91] = 0.0
    raw[0, 92] = 0.25 * 54.4 / 83.6  # y is measured in x-distance units too
    np.testing.assert_allclose(
        env._potentials(raw), (ball[0] - 0.1, ball[1] - 0.15), atol=1e-6)

  def test_combined_potentials_telescope_across_real_episode_resets(self):
    """Both teams preserve score returns with combined or player-only shaping.

    Replay identical engine actions with shaping on/off through two complete
    episodes. Check the discounted return identity separately for each side,
    including terminal correction and potential initialisation after reset.
    Stacked observations must use their newest absolute frame, and the
    ball-speed fade of the player term must keep the identity exact.
    """
    gamma = 0.997
    for ball_scale, player_scale, stack, fade in ((1.0, 0.3, 1, 0.0),
                                                  (0.0, 1.0, 4, 0.0),
                                                  (0.585, 1.0, 1, 0.5)):
      common = dict(frame_stack=stack, seed=7)
      env = puffer_env.FootballPufferEnv(
          **common, ball_potential_scale=ball_scale,
          player_potential_scale=player_scale, potential_gamma=gamma,
          player_potential_fade_speed=fade)
      plain = puffer_env.FootballPufferEnv(**common)
      try:
        env.reset()
        plain.reset()
        for episode in range(2):
          initial = np.array([env._attack_potential, env._defence_potential])
          attacking_left = env._attacking_left
          discounted = np.zeros(2)
          for step in range(500):
            actions = np.full(22, 5, dtype=np.int32)
            _, rewards, terminals, _, infos = env.step(actions)
            _, scores, plain_terminals, _, plain_infos = plain.step(actions)
            np.testing.assert_array_equal(terminals, plain_terminals)
            difference = (rewards - scores).reshape(2, 11)
            np.testing.assert_allclose(
                difference, np.repeat(difference[:, :1], 11, axis=1), atol=1e-6)
            sides = difference[:, 0] if attacking_left else difference[::-1, 0]
            discounted += gamma ** step * sides
            if infos:
              for key in ('success', 'left_episode_return',
                          'right_episode_return', 'score_reward'):
                self.assertEqual(infos[0][key], plain_infos[0][key])
              break
          self.assertTrue(infos, 'test must reach a terminal state')
          np.testing.assert_allclose(discounted, -initial, atol=2e-6)
      finally:
        env.close()
        plain.close()

  def test_shaping_scales_reject_nonfinite_or_negative_values(self):
    """Invalid potentials must fail before constructing an engine instance."""
    for name in ('ball_potential_scale', 'player_potential_scale',
                 'player_potential_fade_speed'):
      for value in (-1, float('inf'), float('nan')):
        with self.assertRaisesRegex(ValueError, 'finite and non-negative'):
          puffer_env.FootballPufferEnv(**{name: value})

  def test_ball_shaping_rewards_both_sides_and_leaves_success_alone(self):
    scale, gamma = 1.0, 0.99
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=7,
        ball_potential_scale=scale,
        potential_gamma=gamma)
    plain = puffer_env.FootballPufferEnv(frame_stack=1, seed=7)
    try:
      env.reset()
      plain.reset()
      attacking = slice(0, 11) if env._attacking_left else slice(11, 22)
      defending = slice(11, 22) if env._attacking_left else slice(0, 11)
      start_potential = env._attack_potential
      # The ball spawns in the defenders' half: positive for the attackers.
      self.assertGreater(start_potential, 0.0)
      self.assertAlmostEqual(env._defence_potential, -start_potential)
      # Sprint toward the goal with everyone: the ball carrier advances it.
      shaped_total = 0.0
      shaped_discounted = 0.0
      infos = []
      for step in range(400):
        previous_attack = env._attack_potential
        previous_defence = env._defence_potential
        _, rewards, _, _, infos = env.step(np.full(22, 5, dtype=np.int32))
        _, plain_rewards, _, _, _ = plain.step(np.full(22, 5, dtype=np.int32))
        attack = float(rewards[attacking][0])
        defence = float(rewards[defending][0])
        # Every row on a side sees the same shaping ...
        np.testing.assert_allclose(rewards[attacking], attack, atol=1e-6)
        np.testing.assert_allclose(rewards[defending], defence, atol=1e-6)
        score = float(plain_rewards[attacking][0])
        shaped_total += attack - score
        shaped_discounted += gamma ** step * (attack - score)
        if infos:
          # The absorbing state has zero potential, so the last step refunds
          # each side exactly its own potential, whatever the final frame.
          self.assertAlmostEqual(attack - score, -previous_attack, places=5)
          self.assertAlmostEqual(defence + score, -previous_defence, places=5)
          break
        # ... and until then the two sides are shaped in exactly opposite
        # directions, so shaping is zero-sum like the score.
        self.assertAlmostEqual(
            (attack - score) + (defence + score), 0.0, places=5)
      self.assertTrue(infos)
      info = infos[0]
      # Success and the score returns are untouched by shaping.
      self.assertIn(info['success'], (0.0, 1.0))
      self.assertEqual(
          info['success'],
          float(info['left_episode_return' if env._attacking_left
                     else 'right_episode_return'] > 0))
      self.assertAlmostEqual(
          info['attacking_shaping_return'], shaped_total, places=4)
      # Telescoped: discounted, the episode's shaping is exactly
      # -Phi(s_0), whatever happened in between.
      self.assertAlmostEqual(shaped_discounted, -start_potential, places=5)
    finally:
      env.close()
      plain.close()

  def test_frozen_defence_reads_the_observation_it_was_trained_on(self):
    """A simple115 snapshot defends an entity-observation match.

    The fixed defender runs are scored against was trained on simple115,
    and every model must face the same opponent, so its rows are simple115
    whatever the learner reads: exactly the rows a simple115 match would
    give it.
    """
    torch.manual_seed(0)
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            low=-1, high=1, shape=(115,), dtype=np.float32),
        single_action_space=gymnasium.spaces.Discrete(19))
    snapshot = self.create_tempfile('simple_defence.pt').full_path
    save_policy_snapshot(FootballPolicy(spaces, hidden_size=16), snapshot)
    matches = [puffer_env.FootballPufferEnv(
        frame_stack=1, seed=11,
        frozen_defence_path=snapshot,
        observation=observation) for observation in ('entities', 'simple115')]
    try:
      (entity_rows, _), (simple_rows, _) = [m.reset() for m in matches]
      self.assertEqual(entity_rows.shape[1], entity_observation.SIZE)
      self.assertEqual(matches[0]._defending_rows(),
                       matches[1]._defending_rows())
      # Same seed and the same simple115 rows: the same defending actions.
      for _ in range(5):
        np.testing.assert_array_equal(matches[0]._defence_actions,
                                      matches[1]._defence_actions)
        for match in matches:
          match.step(np.zeros(22, dtype=np.int32))
    finally:
      for match in matches:
        match.close()

  def test_frozen_defence_plays_the_defending_side_from_a_snapshot(self):
    """The frozen side is hidden from the caller and acted in the worker."""
    torch.manual_seed(0)
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            low=-1, high=1, shape=(115,), dtype=np.float32),
        single_action_space=gymnasium.spaces.Discrete(19))
    snapshot = self.create_tempfile('frozen_defence.pt').full_path
    save_policy_snapshot(FootballPolicy(spaces, hidden_size=16), snapshot)

    class RecordingEnv:
      def __init__(self, wrapped):
        self.wrapped = wrapped
        self.sent = []

      def step(self, actions):
        self.sent.append(np.asarray(actions).copy())
        return self.wrapped.step(actions)

      def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def make():
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=7,
          frozen_defence_path=snapshot,
          frozen_defence_horizon=4)
      env._env = RecordingEnv(env._env)
      return env

    env = make()
    twin = make()
    try:
      observations, _ = env.reset()
      twin.reset()
      defending = env._defending_rows()
      attacking = slice(0, 11) if env._attacking_left else slice(11, 22)
      self.assertFalse(env._active_mask[defending].any())
      self.assertTrue(env._active_mask[attacking].all())
      self.assertFalse(np.any(observations[defending]))
      self.assertTrue(np.all(np.any(observations[attacking], axis=1)))

      raw_env = env._env.unwrapped._env
      before = np.concatenate([raw_env.observation()['left_team'],
                               raw_env.observation()['right_team']])
      requested = np.full(22, 5, dtype=np.int32)
      infos = []
      for _ in range(12):
        env.step(requested)
        twin.step(requested)
      sent = np.stack(env._env.sent)
      np.testing.assert_array_equal(sent[:, attacking], 5)
      defender_actions = sent[:, defending]
      self.assertTrue(np.any(defender_actions != 5))
      self.assertGreater(len(np.unique(defender_actions)), 1)
      # Same seed, same snapshot, same caller actions: the same defence.
      np.testing.assert_array_equal(
          defender_actions, np.stack(twin._env.sent)[:, defending])
      after = np.concatenate([raw_env.observation()['left_team'],
                              raw_env.observation()['right_team']])
      movement = np.linalg.norm(after - before, axis=1)
      self.assertGreater(movement[defending].max(), 0.002)

      for _ in range(400):
        _, _, _, _, infos = env.step(requested)
        if infos:
          break
      self.assertTrue(infos)
      self.assertIn(infos[0]['attacking_left'], (0.0, 1.0))
    finally:
      env.close()
      twin.close()

  def test_episode_infos_report_first_owner_recoveries_and_the_ending(self):
    """Instrumentation (gfootball/env/episode_outcome.py) on real episodes
    with random play: every info names exactly one ending and the last game
    mode, loose-ball starts name one first owner, and the recovery counts
    are consistent with each other and with the touch payments.  Prints,
    per ending, how far each team's nearest player stood from the ball on
    the last frame: on a set piece the awarded team's taker is at it."""
    from gfootball.env import episode_outcome
    shared = adr.shared_ranges()
    ranges = adr.AutomaticDomainRandomization(shared=shared)
    ranges.set_range('fetch_distance', 0.2, 0.4)
    ranges.set_range('ball_distance', 0.1, 0.6)
    ranges.set_range('formation', 0.0, 1.0)
    touch_scale = puffer_env.shared_touch_scale()
    touch_scale.value = 0.5
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=21, observation='entities', adr_shared=shared,
        frozen_defence_path='random', touch_scale=touch_scale)
    endings = []
    original = env._outcome.ending

    def ending(view, attack_reward):
      name = original(view, attack_reward)
      ball = np.asarray(view['ball'], dtype=np.float64)[:2]
      gaps = [round(float(np.min(np.hypot(
          *(np.asarray(view[team], dtype=np.float64) - ball).T))), 3)
              for team in ('left_team', 'right_team')]
      endings.append((name, int(view['game_mode']), gaps))
      return name

    env._outcome.ending = ending
    rng = np.random.default_rng(0)
    seen = []
    try:
      env.reset()
      for _ in range(6000):
        _, _, _, _, infos = env.step(
            rng.integers(0, env.single_action_space.n, 22))
        seen.extend(infos)
        if len(seen) >= 30:
          break
    finally:
      env.close()
    for name, mode, gaps in endings:
      print('OUTCOME_DIAG ending={} mode={} nearest left/right={}'.format(
          name, episode_outcome.GAME_MODES[mode], gaps))
    self.assertGreaterEqual(len(seen), 5)
    for info in seen:
      self.assertEqual(sum(info['end_' + name]
                           for name in episode_outcome.ENDINGS), 1.0)
      self.assertIn(info['end_game_mode'], range(7))
      recoveries = info['attack_recoveries']
      for part in ('paid', 'retained'):
        self.assertLessEqual(info['attack_recoveries_' + part], recoveries)
      self.assertLessEqual(info['attack_dead_recoveries'], recoveries)
      self.assertLessEqual(info['attack_recoveries_paid'], info['touches'])
      if info['loose_ball']:
        self.assertEqual(sum(info['first_owner_' + who]
                             for who in episode_outcome.FIRST_OWNERS), 1.0)
      else:
        self.assertNotIn('first_owner_step', info)

  def test_a_waiting_keeper_is_idle_and_hidden_until_an_outfielder_has_it(
      self):
    """keeper_waits (KEEPER_WAITS): in a race for a loose ball the
    defending keeper's row is hidden and the engine gets no action for it,
    whoever plays the defence (self-play or a worker's defence), until an
    outfield player first has the ball; from then on it plays (and in
    self-play its row is visible again).  Off, the keeper plays as usual."""

    class RecordingEnv:
      def __init__(self, wrapped):
        self.wrapped = wrapped
        self.sent = []

      def step(self, actions):
        self.sent.append(np.asarray(actions).copy())
        return self.wrapped.step(actions)

      def __getattr__(self, name):
        return getattr(self.wrapped, name)

    with self.assertRaisesRegex(ValueError, 'entity observations'):
      puffer_env.FootballPufferEnv(keeper_waits=True)
    shared = adr.shared_ranges()
    ranges = adr.AutomaticDomainRandomization(shared=shared)
    ranges.set_range('ball_distance', 0.3, 0.3)
    ranges.set_range('ball_lateral', 0.0, 0.0)
    ranges.set_range('fetch_distance', 0.1, 0.1)
    ranges.set_range('defender_head_start', 0.5, 0.5)
    directions = np.array([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0],
                           [1, 1], [0, 1], [-1, 1]], dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for waits, defence_path in ((True, None), (True, 'random'),
                                (False, None)):
      env = puffer_env.FootballPufferEnv(
          frame_stack=1, seed=8, observation='entities', adr_shared=shared,
          attacking_team='left', keeper_waits=waits,
          frozen_defence_path=defence_path)
      env._env = RecordingEnv(env._env)
      try:
        observations, _ = env.reset()
        if not waits:
          self.assertIsNone(env._keeper_row)
          self.assertTrue(env._active_mask.all())
          continue
        keeper = env._keeper_row
        self.assertIn(keeper, range(11, 22))
        player = env._raw_views[keeper]['active']
        self.assertEqual(env._raw_views[keeper]['left_team_roles'][player], 0)
        self.assertFalse(env._active_mask[keeper])
        self.assertFalse(np.any(observations[keeper]))
        start = np.array(env._raw_views[0]['right_team'][player])
        # The defence presses 'top' (the keeper too); the attack waits.
        defence_only = np.where(np.arange(22) >= 11, 3, 0)
        for _ in range(5):
          observations, _, _, _, _ = env.step(defence_only)
          self.assertEqual(env._env.sent[-1][keeper], 0)
          self.assertFalse(np.any(observations[keeper]))
        np.testing.assert_allclose(env._raw_views[0]['right_team'][player],
                                   start, atol=1e-3)
        for _ in range(80):
          view = env._raw_views[0]
          ball = np.asarray(view['ball'][:2])
          actions = np.full(22, 3, dtype=np.int64)
          for agent in range(11):
            mine = env._raw_views[agent]['active']
            offset = ball - np.asarray(view['left_team'][mine])
            offset[1] *= 83.6 / 54.4
            actions[agent] = 1 + int(np.argmax(directions @ offset))
          observations, _, _, _, infos = env.step(actions)
          self.assertFalse(infos)
          if int(env._raw_views[0]['ball_owned_team']) == 0:
            break
          self.assertEqual(env._env.sent[-1][keeper], 0)
        self.assertEqual(int(env._raw_views[0]['ball_owned_team']), 0)
        self.assertIsNone(env._keeper_row)
        self.assertGreaterEqual(env._keeper_waited, 6)
        self.assertEqual(env._active_mask[keeper], defence_path is None)
        if defence_path is None:
          self.assertTrue(np.any(observations[keeper]))
          env.step(np.full(22, 3))
          self.assertEqual(env._env.sent[-1][keeper], 3)
      finally:
        env.close()

  def test_a_snapshot_defence_plays_its_own_layout_and_kick_holds(self):
    """Astra B7: an 8-direction power-kick defender in a 48-direction match.
    Its power_long_pass is its action 19; decoded with the match's layout
    (power kicks from 27) it reached the engine as right_top_right, a run.
    Now it is a long pass, held MAX_STEPS steps at full power whatever the
    defender plays next, with a kick hold of the defence's own."""
    from gfootball.env import football_action_set
    from gfootball.env import kick_hold
    if not football_action_set.DIRECTION_ANGLES_SUPPORTED:
      self.skipTest('needs an engine with direction angles (ENGINE_DIR)')
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            low=-np.inf, high=np.inf, shape=(entity_observation.SIZE,),
            dtype=np.float32),
        single_action_space=gymnasium.spaces.Discrete(23))
    snapshot = self.create_tempfile('power_defender.pt').full_path
    save_policy_snapshot(FootballPolicy(spaces, hidden_size=16), snapshot)

    class RecordingEnv:
      def __init__(self, wrapped):
        self.wrapped = wrapped
        self.sent = []

      def step(self, actions):
        self.sent.append(np.asarray(actions).copy())
        return self.wrapped.step(actions)

      def __getattr__(self, name):
        return getattr(self.wrapped, name)

    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=3, observation='entities', directions=48,
        factored_actions=True, frozen_defence_path=snapshot,
        attacking_team='left')
    env._env = RecordingEnv(env._env)
    try:
      env.reset()
      self.assertEqual(env._episode_defence.layout,
                       kick_hold.ActionLayout(8, power_kicks=True))
      power = kick_hold.action_names(True, 8).index('power_long_pass')
      self.assertEqual(power, 19)
      env._defence_actions = np.full(11, power)
      env._episode_defence.act = lambda rows, frames: np.zeros(11, np.int64)
      keep = np.zeros(22, dtype=np.int64)
      for _ in range(kick_hold.MAX_STEPS + 1):
        env.step(keep)
      sent = np.stack(env._env.sent)[:, 11:]
      long_pass = kick_hold.ACTION_NAMES.index('long_pass')
      np.testing.assert_array_equal(sent[:kick_hold.MAX_STEPS], long_pass)
      np.testing.assert_array_equal(sent[kick_hold.MAX_STEPS], 0)
    finally:
      env.close()


  def test_foul_reward_and_penalty_value_are_not_paid_together(self):
    """foul_reward already pays the fouled attack a goal for a penalty, so
    penalty_value on top of it is refused, before any engine is built."""
    with self.assertRaisesRegex(ValueError, 'not both'):
      puffer_env.FootballPufferEnv(foul_reward=1.0, penalty_value=0.5)

  def test_penalty_value_pays_zero_sum_on_penalty_attack_without_changing_success(self):
    """PENALTY_VALUE pays +p/-p on penalty_attack termination in training only
    while keeping success strictly goals-only for ADR and evaluation."""
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(penalty_value=-0.1)
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(penalty_value=float('nan'))
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=0, observation='entities', penalty_value=0.75,
        attacking_team='left')
    try:
      self.assertEqual(env._penalty_value, 0.75)
      env.reset()
      orig_step = env._env.step
      def fake_penalty_step(actions):
        obs, reward, _done, info = orig_step(actions)
        info = dict(info, score_reward=0.0)
        return obs, 0.0, True, info
      env._env.step = fake_penalty_step
      env._outcome.ending = lambda *args, **kwargs: 'penalty_attack'
      _, rewards, terminals, _, infos = env.step(np.zeros(22, dtype=np.int64))
      self.assertTrue(terminals.all())
      self.assertEqual(len(infos), 1)
      self.assertAlmostEqual(infos[0]['penalty_value_reward'], 0.75)
      self.assertEqual(infos[0]['success'], 0.0)
      # Active attacking rows got +0.75, active defending rows got -0.75.
      self.assertTrue(np.any(np.isclose(rewards[:11], 0.75)))
      self.assertTrue(np.any(np.isclose(rewards[11:], -0.75)))
      self.assertTrue(np.all(np.isclose(rewards[:11], 0.75) |
                             np.isclose(rewards[:11], 0.0)))
      self.assertTrue(np.all(np.isclose(rewards[11:], -0.75) |
                             np.isclose(rewards[11:], 0.0)))
    finally:
      env.close()

  def test_fsp_defence_fraction_hides_attack_and_plays_pool_snapshot(self):
    """fsp_defence_fraction=1.0 plays a pool snapshot on attacking rows and
    exposes only defending rows to the learner (zero-sum symmetric FSP)."""
    import os
    from gfootball.env import defence
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(fsp_defence_fraction=-0.1)
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(fsp_defence_fraction=1.5)
    pool_dir = self.create_tempdir('fsp_pool').full_path
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            -np.inf, np.inf, (entity_observation.SIZE,), np.float32),
        single_action_space=gymnasium.spaces.Discrete(19))
    snap = os.path.join(pool_dir, puffer_env.opponent_file(0))
    save_policy_snapshot(
        FootballPolicy(spaces, hidden_size=16, network='entity',
                       entity_width=16, carry_memory=True), snap)
    opponents = adr.shared_opponent_count()
    opponents.value = 1
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=2, observation='entities',
        adr_probe_fraction=0.0, adr_probe_defence=defence.POOL,
        opponent_dir=pool_dir, adr_opponents=opponents,
        attacking_team='left', fsp_defence_fraction=1.0)
    try:
      obs, _ = env.reset()
      self.assertIsNotNone(env._episode_attack)
      self.assertIsNone(env._episode_defence)
      # Attacking rows (left = 0:11) are hidden/zeroed; defending (11:22) active.
      np.testing.assert_array_equal(obs[:11], 0.0)
      self.assertGreater(np.abs(obs[11:]).sum(), 0.0)
      # Stepping sends pool attack actions on left rows without crashing.
      next_obs, rewards, _, _, _ = env.step(np.zeros(22, dtype=np.int64))
      self.assertEqual(next_obs.shape, obs.shape)
      self.assertTrue(np.isfinite(rewards).all())
    finally:
      env.close()


  def test_fsp_defence_min_snapshots_and_recency_bias(self):
    """min_snapshots gates FSP activation; recency > 1 favors newer snapshots."""
    import os
    from gfootball.env import defence
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(fsp_defence_recency=0.0)
    with self.assertRaises(ValueError):
      puffer_env.FootballPufferEnv(fsp_defence_min_snapshots=0)
    pool_dir = self.create_tempdir('fsp_recency_pool').full_path
    spaces = SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(
            -np.inf, np.inf, (entity_observation.SIZE,), np.float32),
        single_action_space=gymnasium.spaces.Discrete(19))
    pol = FootballPolicy(spaces, hidden_size=16, network='entity',
                         entity_width=16, carry_memory=True)
    for i in range(6):
      save_policy_snapshot(pol, os.path.join(pool_dir, puffer_env.opponent_file(i)))
    opponents = adr.shared_opponent_count()
    opponents.value = 3
    env = puffer_env.FootballPufferEnv(
        frame_stack=1, seed=7, observation='entities',
        adr_probe_fraction=0.0, adr_probe_defence=defence.POOL,
        opponent_dir=pool_dir, adr_opponents=opponents,
        attacking_team='left', fsp_defence_fraction=1.0,
        fsp_defence_recency=3.0, fsp_defence_min_snapshots=5)
    try:
      # Below min_snapshots=5, FSP must stay off.
      env.reset()
      self.assertIsNone(env._episode_attack)
      # Once >= 5 snapshots exist, FSP activates and biases toward newest indices.
      opponents.value = 6
      picks = []
      orig_pool = env._pool_defence
      def record_pool(idx):
        picks.append(int(idx))
        return orig_pool(idx)
      env._pool_defence = record_pool
      for _ in range(40):
        env.reset()
        self.assertIsNotNone(env._episode_attack)
      self.assertGreater(sum(1 for i in picks if i >= 4) / len(picks), 0.5)
    finally:
      env.close()

if __name__ == '__main__':
  absltest.main()
