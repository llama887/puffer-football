"""Full match (magnet off) policy vs bot: when a set piece lasts > 60 steps,
what is the policy's nearest player to the ball doing?"""
import sys, collections, numpy as np
sys.path.insert(0, '/scratch/wz2445/puffer-football/analysis/selfplay-gap-20261201/scripts')
import autopsy, tempfile
import gfootball.env as fe
from gfootball import adr
from gfootball.env import defence, entity_observation, kick_hold, wrappers
from gfootball.examples.train_puffer import ACTION_NAMES
ck = sys.argv[1]
name = autopsy._match_scenario(3000, 0.05)
env = fe.create_environment(env_name=name, representation='raw', rewards='scoring', logdir=tempfile.mkdtemp(),
    number_of_left_players_agent_controls=11, number_of_right_players_agent_controls=0,
    other_config_options={'fast_mode': True, 'real_time': False, 'game_engine_random_seed': int(sys.argv[2])})
A = defence.Defence(ck, len(ACTION_NAMES), 1, memory_window=32)
raw = env.reset(); A.start_episode(); sticky = np.zeros((22, entity_observation.STICKY_ACTIONS), np.float32)
hold = kick_hold.KickHold(11, 1, power_kicks=True, directions=8)
run = 0; mode_prev = 0; dead_run = 0; dead_reported = 0; hist = collections.deque(maxlen=60); reported = 0
for t in range(3000):
  views = [dict(v, steps_left=min(int(v['steps_left']), 300)) for v in list(raw) * 2]
  rows = entity_observation.build(views, sticky); frames = wrappers.Simple115StateWrapper.convert_observation(views, True)
  ch = A.act(rows[:11], frames[:11]); act = ch.copy(); hold.apply(act)
  o = raw[0]; ball = np.asarray(o['ball'][:2]); d = np.linalg.norm(o['left_team'] - ball, axis=1); near = int(np.argmin(d))
  dr = np.linalg.norm(o['right_team'] - ball, axis=1)
  hist.append((t, int(o['game_mode']), near, round(float(d[near]), 3), round(float(dr.min()), 3), ACTION_NAMES[int(ch[near])], int(o['ball_owned_team']), int(o['designated']), int(o['active'])))
  full = np.zeros(22, np.int64); full[:11] = act
  entity_observation.press_buttons(sticky, full)
  raw, r, done, _ = env.step(act.astype(np.int32))
  m = int(raw[0]['game_mode'])
  run = run + 1 if m != 0 else 0
  o2 = raw[0]
  still = o2['ball_owned_team'] == -1 and np.hypot(*o2['ball_direction'][:2]) < 0.002
  dead_run = dead_run + 1 if (still and m == 0) else 0
  if dead_run == 100 and dead_reported < 3:
    dead_reported += 1
    b = np.asarray(o2['ball'][:2])
    dl = np.linalg.norm(o2['left_team'] - b, axis=1); dr = np.linalg.norm(o2['right_team'] - b, axis=1)
    print('=== normal-mode dead ball 100 steps at t', t, 'ball', np.round(b, 3), 'nearest L %.3f (player %d)  nearest R %.3f' % (dl.min(), dl.argmin(), dr.min()))
    print('   nearest-left actions last 50:', dict(collections.Counter(h[5] for h in list(hist)[-50:])))
    print('   L moved last 10 steps:', np.round(np.linalg.norm(o2['left_team_direction'], axis=1).max(), 4), 'R:', np.round(np.linalg.norm(o2['right_team_direction'], axis=1).max(), 4))
    for h in list(hist)[-50::10]: print('   ', h)
  if run == 60 and reported < 4:
    reported += 1
    print('=== set piece mode', m, 'frozen at t', t, 'ball', np.round(raw[0]['ball'][:2], 3))
    acts = collections.Counter(h[5] for h in list(hist)[-50:])
    print('   nearest-left actions last 50:', dict(acts))
    for h in list(hist)[-50::7]: print('   ', h)
  if done: break
print('goals', raw[0]['score'])
