# Pitch size

The engine can play on a pitch smaller than the full-size one. The size is
chosen per scenario or per environment, read at every reset, and fixed for
the episode. Full size is the default and is bit-for-bit the engine as it was
before.

## Setting it

A pitch size is two fractions of the full-size pitch: length (x) and width
(y), each between 0.25 and 1. A single number sets both.

| Where | How |
| --- | --- |
| Any scenario, from the environment | `create_environment(..., other_config_options={'pitch_scale': 0.5})`, or `(0.5, 0.75)` for length and width |
| Inside a scenario file | `builder.SetPitchScale(0.5)` or `builder.SetPitchScale(0.5, 0.75)` |
| The training env | `FootballPufferEnv(pitch_scale=0.5)`; a shared-memory value (`multiprocessing.RawValue('d', ...)`) is read at every reset, so a trainer can change it while it runs |
| The trainer | `--pitch-scale-ladder 0.35,0.55,0.75,1 --pitch-scale-end 0.65` (launcher: `PITCH_SCALE_LADDER=0.35:0.55:0.75:1`) grows the pitch through those sizes over the first 65% of the run; evaluation stays on the full-size pitch |

A size outside the range raises `ValueError` in Python before it reaches the
engine. An engine built before pitch scaling plays full size only, and the
Python side says so (`gfootball.env.pitch.SUPPORTED`).

## What scales and what does not

| Scales with the pitch | Keeps its real size |
| --- | --- |
| Touchlines and goal lines (where the ball is out) | The goal: 7.4 m wide, 2.5 m high, and the posts, bar and net |
| Penalty area, the keeper's handling area, penalty spot | The ball and the players |
| Distance kept at a free kick and a penalty, the centre circle (by the smaller of the two scales) | Kick power, running speed, reach |
| Where restarts are taken: corners, throw-ins, goal kicks (92% of the way to the goal line), kick-off | The bot's body-scale distances: marking gap, pressing range, the range it shoots from |
| The bot's team shape: formation spots, defensive line, set-piece zones, the keeper's line | The units of observations |
| Positions written in a scenario (relative to the pitch) | |

Three points that follow from this:

- **Scenario positions are relative to the pitch.** `x = 1` is the goal line
  and `y = 0.42` the touchline at every size, for players and for the ball,
  so every scenario file and the `11_vs_11_adr` scene builder work unchanged
  and shrink with the pitch. The one thing the ADR scene keeps in real size
  is the gap between two players' bodies.
- **Observations keep their units and shape.** A position is still metres /
  54.4 along x and metres / 83.6 along y, so the goal line of a half-size
  pitch is observed at x = 0.5055 and a kick or a sprint looks the same at
  every size. The entity observation's goal and touchline offsets point at
  the lines of the current pitch. Checkpoints trained on the full pitch load
  and run on any size.
- **A saved state belongs to its pitch size.** A full-size state is byte for
  byte what it was (it carries no size), so old states still load. A smaller
  pitch adds its two scales (8 bytes) at the end, and the engine refuses to
  load a state onto a different size.

One behaviour exists only on smaller pitches: a bot player marking an
opponent keeps his target position on the pitch. The engine's marking code
counts in real metres and can aim a marker behind his own goal line; on the
full-size pitch that is rare and is left exactly as it was (changing it would
break the bit-for-bit match), on a small pitch it happened at most corners.

Length and width can be scaled separately. The sim handles that everywhere;
the drawn centre circle becomes an ellipse (the lines are a stretched
picture), while the rule uses the smaller of the two scales.

## How it is built

- `third_party/gfootball_engine/src/pitch.hpp` holds the one object that
  knows the pitch: `Pitch` (half length, half width, the two scales) and
  three helpers that scale a full-size length along x, along y, or without a
  direction. `GetPitch()` returns the pitch of the environment running on the
  current thread; `GameEnv` sets it from the scenario config at reset.
- The compile-time constants `pitchHalfW` and `pitchHalfH` are gone. Every
  one of their 256 uses in 14 files now reads `GetPitch()`, as do the
  markings that were written as bare numbers (16.5, 20.15, 11, 9.15, ...).
  A new marking or a new size needs no other change.
- Full size stays identical because nothing is recomputed differently: the
  half length and width are the old constants times a scale of exactly 1, and
  a scaled literal keeps its type (a `double` stays a `double`), so
  multiplying by 1 changes no bit. The build has no fast-math and no fused
  multiply-add, so the compiler may not reorder the arithmetic either.
- Python: `gfootball/env/pitch.py` (the setting and the lines in observation
  units), `scenario_builder.py` (`SetPitchScale`, the `pitch_scale` config
  value), `entity_observation.py` (landmarks), `puffer_env.py` (the option,
  the shaping potential's goal, episode info).

## Tests

- `scripts/pitch_identity.py` plays a fixed list of matches with two builds
  and compares everything the engine reports, to show full size is unchanged.
- `gfootball/env/pitch_scale_test.py` checks smaller pitches against values
  worked out by hand from the full-size dimensions: start positions, where the
  ball goes out, goals at the goal line and between the posts, restart
  positions, the penalty area and spot, offside, the keeper's handling area,
  the bot's positioning, observations, saved states, and the trainer's
  timetable.
