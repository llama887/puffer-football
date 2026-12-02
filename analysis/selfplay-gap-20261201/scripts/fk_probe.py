"""Free kicks/penalties ending self-play scenes at a difficulty: who slid
last (steps before the stop) and who owned the ball last."""
import sys, tempfile, numpy as np
sys.path.insert(0, '/scratch/wz2445/puffer-football/scripts')
import gfootball.env as fe
from gfootball import adr
from gfootball.env import defence, entity_observation, wrappers
from gfootball.examples.train_puffer import ACTION_NAMES
from attack_vs_defence import scene_ranges
ck, n, scene = sys.argv[1], int(sys.argv[2]), sys.argv[3]
env = fe.create_environment(env_name=adr.SCENARIO, representation='raw', rewards='scoring',
    logdir=tempfile.mkdtemp(), number_of_left_players_agent_controls=11, number_of_right_players_agent_controls=11,
    other_config_options={'fast_mode': True, 'real_time': False, 'game_engine_random_seed': 11})
A = defence.Defence(ck, len(ACTION_NAMES), 1, memory_window=32); D = defence.Defence(ck, len(ACTION_NAMES), 2, memory_window=32)
rng = np.random.default_rng([7, 0xad5]); ranges = scene_ranges(scene, None)
for ep in range(n):
  env.unwrapped._config[adr.VALUES] = ranges.sample(rng)
  raw = env.reset(); al = adr.read_scene(env.unwrapped._config).attacking_left
  a_rows = slice(0, 11) if al else slice(11, 22); d_rows = slice(11, 22) if al else slice(0, 11)
  A.start_episode(); D.start_episode(); sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)
  done = False; t = 0; last_slide = {'att': None, 'def': None}; last_owner = None
  while not done:
    rows = entity_observation.build(raw, sticky); frames = wrappers.Simple115StateWrapper.convert_observation(raw, True)
    act = np.zeros(22, np.int64); act[a_rows] = A.act(rows[a_rows], frames[a_rows]); act[d_rows] = D.act(rows[d_rows], frames[d_rows])
    ow = int(raw[0]['ball_owned_team'])
    if ow >= 0: last_owner = 'att' if ow == (0 if al else 1) else 'def'
    entity_observation.press_buttons(sticky, act)
    raw, r, done, _ = env.step(act.astype(np.int32)); t += 1
    if (act[a_rows] == 16).any(): last_slide['att'] = t
    if (act[d_rows] == 16).any(): last_slide['def'] = t
  gm = int(raw[0]['game_mode'])
  if gm in (3, 6):
    b = raw[0]['ball']; adv = b[0] * (1 if al else -1)
    since = {k: (t - v if v is not None else None) for k, v in last_slide.items()}
    print('ep', ep, {3: 'FK', 6: 'PEN'}[gm], 'len', t, 'adv %.2f y %.2f' % (adv, b[1]), 'last_owner', last_owner,
          'since_slide', since, 'yellow L/R', int(raw[0]['left_team_yellow_card'].sum()), int(raw[0]['right_team_yellow_card'].sum()), flush=True)
