"""Tests for automatic domain randomization (gfootball/adr.py).

Pure numpy; run with `python -m gfootball.adr_test` (or pytest).
"""

import multiprocessing

import numpy as np

from gfootball import adr

# The goal posts' |y| in the pitch frame.
POST_Y = 0.044


def _fresh(**kwargs):
  return adr.AutomaticDomainRandomization(**kwargs)


def test_ranges_start_at_the_start_scene():
  """Every range starts as its start range, inside its limits: a single
  point for every setting except ball_lateral."""
  randomizer = _fresh()
  ranges = randomizer.ranges()
  assert ranges.shape == (len(adr.PARAMETERS), 2)
  for (low, high), parameter in zip(ranges, adr.PARAMETERS):
    assert (low, high) == parameter.start_range
    assert parameter.minimum <= low <= parameter.start <= high
    assert high <= parameter.maximum
    if parameter.name != 'ball_lateral':
      assert low == high == parameter.start
  values = randomizer.sample(np.random.default_rng(0))
  assert {name: value for name, value in values.items()
          if name != 'ball_lateral'} == {
              p.name: p.start for p in adr.PARAMETERS
              if p.name != 'ball_lateral'}


def test_ball_lateral_starts_wider_than_the_posts():
  """From the first episode the ball starts beside the goal mouth as well as
  in it, so a straight shot is not enough and the carrier has to angle in a
  little.  Started at a point, ADR policies learned only to go straight and
  the edge never got past the posts (2026-10-14 lateral analysis)."""
  low, high = _fresh().ranges()[adr.PARAMETER_INDEX['ball_lateral']]
  assert low < -POST_Y and high > POST_Y
  assert high - POST_Y >= 0.02 and -POST_Y - low >= 0.02
  assert high <= 0.12 and low >= -0.12  # wide, but not far out on the wing
  rng = np.random.default_rng(3)
  draws = np.array([_fresh().sample(rng)['ball_lateral']
                    for _ in range(2000)])
  outside = np.mean(np.abs(draws) > POST_Y)
  assert 0.25 < outside < 0.75, outside


def test_named_settings_can_start_at_their_limits():
  """shared_ranges(full=...) starts those settings at their valid limits and
  the rest at their start ranges; such an edge cannot move outward, and a
  first tally there only becomes its reference (relative rule)."""
  shared = adr.shared_ranges(full=('ball_lateral',))
  randomizer = _fresh(shared=shared, rule='relative', buffer_size=4)
  for (low, high), parameter in zip(randomizer.ranges(), adr.PARAMETERS):
    if parameter.name == 'ball_lateral':
      assert (low, high) == (parameter.minimum, parameter.maximum)
    else:
      assert (low, high) == parameter.start_range
  lateral = adr.PARAMETER_INDEX['ball_lateral']
  for success in (1, 1, 1, 1, 0, 0, 0, 0):
    randomizer.record(lateral, adr.UPPER, success)
  # A significant decline from the reference moves it in one step.
  assert randomizer.ranges()[lateral][1] == 0.36 - 0.02
  for name in ('opponent', 'no_such_setting'):
    try:
      adr.shared_ranges(full=(name,))
    except ValueError:
      continue
    raise AssertionError(name + ' must be refused')


def test_reach_scaling_keeps_a_lateral_value_at_the_same_one_kick_share():
  """'absolute' places the ball at y = ball_lateral; 'reach' gives that y at
  the reference distance and widens it in step with one_kick_reach further
  out, keeping the sign and the touchline margin."""
  reach = adr.one_kick_reach
  assert abs(reach(0.1) - (adr.POST_Y + 0.049)) < 1e-12
  assert adr.ball_y(0.08, 0.3) == 0.08
  assert adr.ball_y(0.08, adr.REACH_REFERENCE_DISTANCE, 'reach') == 0.08
  for distance in (0.05, 0.2, 0.3, 0.6):
    for lateral in (0.03, -0.08):
      y = adr.ball_y(lateral, distance, 'reach')
      assert np.isclose(y / reach(distance), lateral / reach(0.1))
  limit = adr.PARAMETERS[adr.PARAMETER_INDEX['ball_lateral']].maximum
  assert adr.ball_y(0.3, 1.0, 'reach') == limit
  assert adr.ball_y(-0.3, 1.0, 'reach') == -limit
  try:
    adr.ball_y(0.1, 0.3, 'angle')
  except ValueError:
    pass
  else:
    raise AssertionError('an unknown scaling must be refused')


def test_training_samples_are_uniform_over_every_current_range():
  """Non-probe episodes draw each setting uniformly within its range, so the
  easy settings already learned stay in the training mix."""
  randomizer = _fresh()
  index = adr.PARAMETER_INDEX['ball_distance']
  randomizer.set_range('ball_distance', 0.1, 0.5)
  rng = np.random.default_rng(1)
  draws = np.array([randomizer.sample(rng)['ball_distance']
                    for _ in range(4000)])
  assert draws.min() >= 0.1 and draws.max() <= 0.5
  assert abs(np.mean(draws < 0.3) - 0.5) < 0.05
  assert draws.min() < 0.12  # past (easy) tasks still drawn
  assert randomizer.ranges()[index].tolist() == [0.1, 0.5]


def test_probe_pins_one_setting_to_one_edge():
  """A probe fixes one randomly chosen setting at its lower or upper edge
  and samples the rest as usual; edges are chosen evenly (every edge that
  can move: here all but the opponent's, which needs a snapshot pool)."""
  randomizer = _fresh()
  for name in adr.PARAMETER_INDEX:
    randomizer.set_range(name, *_middle_half(name))
  rng = np.random.default_rng(2)
  chosen = np.zeros((len(adr.PARAMETERS), 2))
  for _ in range(3200):
    values, index, edge = randomizer.sample_probe(rng)
    name = adr.PARAMETERS[index].name
    assert values[name] == randomizer.ranges()[index][edge]
    for other, value in values.items():
      low, high = randomizer.ranges()[adr.PARAMETER_INDEX[other]]
      assert low <= value <= high
    chosen[index, edge] += 1
  probed = np.delete(chosen, adr.PARAMETER_INDEX[adr.OPPONENT], axis=0)
  expected = 3200 / probed.size
  assert np.all(np.abs(probed - expected) < 0.35 * expected)


def test_probes_skip_edges_that_cannot_move():
  """An edge at both its limit and its start range can never act on a
  tally, so it is not probed: from the start scene, the lower edges of the
  settings that start at their minimum.  An edge at its limit but outside
  its start range can still move inward, so it is probed."""
  dead = {(adr.PARAMETER_INDEX[name], adr.LOWER) for name in (
      'fetch_distance', 'attackers_ahead', 'formation', 'held_share')}
  rng = np.random.default_rng(6)
  probed = {tuple(_fresh().sample_probe(rng)[1:]) for _ in range(3000)}
  assert not probed & dead
  opponent = adr.PARAMETER_INDEX[adr.OPPONENT]
  assert probed == {(i, edge) for i in range(len(adr.PARAMETERS))
                    for edge in (adr.LOWER, adr.UPPER)} - dead - {
                        (opponent, adr.LOWER), (opponent, adr.UPPER)}
  wide = _fresh(shared=adr.shared_ranges(full=('ball_lateral',)))
  lateral = adr.PARAMETER_INDEX['ball_lateral']
  probed = {tuple(wide.sample_probe(rng)[1:]) for _ in range(3000)}
  assert {(lateral, adr.LOWER), (lateral, adr.UPPER)} <= probed


def test_a_mirrored_setting_shares_one_tally_and_moves_both_edges():
  """mirror=('ball_lateral',): probes at either lateral edge fill one tally,
  and its decision moves both edges a step, so the range stays symmetric.
  Only a setting symmetric about 0 can be mirrored."""
  randomizer = _fresh(buffer_size=4, low_threshold=0.3, high_threshold=0.6,
                      mirror=('ball_lateral',))
  lateral = adr.PARAMETER_INDEX['ball_lateral']
  moves = [randomizer.record(lateral, edge, 1)
           for edge in (adr.LOWER, adr.UPPER, adr.LOWER, adr.UPPER)]
  assert moves == [False, False, False, True]
  np.testing.assert_allclose(randomizer.ranges()[lateral], (-0.10, 0.10))
  for edge in (adr.UPPER, adr.UPPER, adr.LOWER, adr.LOWER):
    randomizer.record(lateral, edge, 0)
  np.testing.assert_allclose(randomizer.ranges()[lateral], (-0.08, 0.08))
  metrics = randomizer.metrics()
  assert metrics['adr/ball_lateral/low_rate'] == 0.0
  assert metrics['adr/ball_lateral/high_rate'] == 0.0
  for name in ('ball_distance', 'no_such_setting'):
    try:
      _fresh(mirror=(name,))
    except ValueError:
      continue
    raise AssertionError(name + ' must be refused')


def test_edges_grow_on_success_and_shrink_on_failure():
  """After `buffer_size` probe results at an edge: an average at or above the
  high threshold moves that edge outward one step, at or below the low
  threshold moves it inward, in between leaves it; the buffer then clears."""
  randomizer = _fresh(buffer_size=4, low_threshold=0.3, high_threshold=0.6)
  name = 'ball_distance'
  index = adr.PARAMETER_INDEX[name]
  step = adr.PARAMETERS[index].step
  randomizer.set_range(name, 0.3, 0.5)
  for success in (1, 1, 1):
    assert not randomizer.record(index, adr.UPPER, success)
  assert randomizer.ranges()[index].tolist() == [0.3, 0.5]
  assert randomizer.record(index, adr.UPPER, 0)  # 3/4 = 0.75 >= 0.6
  np.testing.assert_allclose(randomizer.ranges()[index], [0.3, 0.5 + step])
  for success in (1, 1, 1, 1):
    randomizer.record(index, adr.LOWER, success)
  np.testing.assert_allclose(randomizer.ranges()[index],
                             [0.3 - step, 0.5 + step])
  for success in (0, 0, 0, 1):  # 0.25 <= 0.3: the upper edge comes back in
    randomizer.record(index, adr.UPPER, success)
  np.testing.assert_allclose(randomizer.ranges()[index], [0.3 - step, 0.5])
  for success in (1, 0, 1, 0):  # 0.5: no change
    randomizer.record(index, adr.UPPER, success)
  np.testing.assert_allclose(randomizer.ranges()[index], [0.3 - step, 0.5])


def test_edges_respect_the_limits_and_never_cross():
  """Growing stops at each setting's valid limits, and shrinking never moves
  an edge past the other one, so a point range stays a point."""
  randomizer = _fresh(buffer_size=1)
  for index, parameter in enumerate(adr.PARAMETERS):
    for _ in range(400):
      randomizer.record(index, adr.UPPER, 1)
      randomizer.record(index, adr.LOWER, 1)
    np.testing.assert_allclose(randomizer.ranges()[index],
                               [parameter.minimum, parameter.maximum])
  start = _fresh(buffer_size=1)
  for index, parameter in enumerate(adr.PARAMETERS):
    start.record(index, adr.UPPER, 0)
    start.record(index, adr.LOWER, 0)
    assert tuple(start.ranges()[index]) == parameter.start_range


def test_edges_never_shrink_inside_the_start_range():
  """Failing edges come back in, but no further than the start range: every
  run keeps practising the start scene, and ball_lateral keeps the balls
  beside the posts even while the policy cannot score from there yet."""
  randomizer = _fresh(buffer_size=1)
  index = adr.PARAMETER_INDEX['ball_lateral']
  parameter = adr.PARAMETERS[index]
  for _ in range(3):
    randomizer.record(index, adr.UPPER, 1)
    randomizer.record(index, adr.LOWER, 1)
  low, high = randomizer.ranges()[index]
  np.testing.assert_allclose(
      [low, high], [parameter.start_range[0] - 3 * parameter.step,
                    parameter.start_range[1] + 3 * parameter.step])
  for _ in range(10):
    randomizer.record(index, adr.UPPER, 0)
    randomizer.record(index, adr.LOWER, 0)
  np.testing.assert_allclose(randomizer.ranges()[index],
                             parameter.start_range)
  # A range set (or loaded from an older run) clear of the start range
  # never jumps outward to it on a failure; it just stops moving in.
  randomizer.set_range('ball_distance', 0.3, 0.5)
  distance = adr.PARAMETER_INDEX['ball_distance']
  for _ in range(3):
    randomizer.record(distance, adr.LOWER, 0)
  np.testing.assert_allclose(randomizer.ranges()[distance], [0.3, 0.5])


def test_workers_share_the_ranges_through_shared_memory():
  """The trainer's randomizer writes ranges that a worker's randomizer built
  on the same shared array reads, without any message passing."""
  shared = adr.shared_ranges()
  # A ctypes array of doubles in shared memory, one slot per range edge.
  assert shared._type_ is type(multiprocessing.RawArray('d', 1))._type_
  assert len(shared) == 2 * len(adr.PARAMETERS)
  trainer = _fresh(shared=shared, buffer_size=1)
  worker = _fresh(shared=shared)
  index = adr.PARAMETER_INDEX['blockers']
  trainer.record(index, adr.UPPER, 1)
  np.testing.assert_allclose(worker.ranges()[index],
                             trainer.ranges()[index])
  assert worker.ranges()[index][1] > adr.PARAMETERS[index].start


def test_entropy_rises_as_ranges_widen():
  """ADR entropy (mean log width, widths floored so points are finite)
  tracks progress."""
  randomizer = _fresh(buffer_size=1)
  before = randomizer.entropy()
  assert np.isfinite(before)
  randomizer.record(adr.PARAMETER_INDEX['ball_lateral'], adr.UPPER, 1)
  assert randomizer.entropy() > before


def test_difficulty_spans_a_fixed_share_of_the_way_to_the_limits():
  """A test difficulty d fixes every range from its start range out to d of
  the way to each valid limit: 0 is the start scene, 1 every limit.  The
  same d always gives the same ranges, so scores compare across runs."""
  randomizer = _fresh()
  randomizer.set_difficulty(0.0)
  for (low, high), parameter in zip(randomizer.ranges(), adr.PARAMETERS):
    assert (low, high) == parameter.start_range
  randomizer.set_difficulty(1.0)
  for (low, high), parameter in zip(randomizer.ranges(), adr.PARAMETERS):
    assert (low, high) == (parameter.minimum, parameter.maximum)
  randomizer.set_difficulty(0.25)
  for (low, high), parameter in zip(randomizer.ranges(), adr.PARAMETERS):
    np.testing.assert_allclose(
        [low, high],
        [parameter.start_range[0] -
         0.25 * (parameter.start_range[0] - parameter.minimum),
         parameter.start_range[1] +
         0.25 * (parameter.maximum - parameter.start_range[1])])
  for bad in (-0.1, 1.5):
    try:
      randomizer.set_difficulty(bad)
    except ValueError:
      continue
    raise AssertionError('difficulty {} accepted'.format(bad))


def test_logged_metrics_restore_the_ranges():
  """The ADR log line (metrics) is the one format for ranges: training
  writes it, scoring scripts load a run's ranges back from it."""
  trainer = _fresh()
  trainer.set_range('blockers', 0.4, 3.2)
  trainer.set_range('ball_lateral', -0.06, 0.04)
  logged = trainer.metrics()
  assert logged['adr/blockers/low'] == 0.4
  assert logged['adr/entropy'] == trainer.entropy()
  reader = _fresh()
  reader.load_metrics(logged)
  np.testing.assert_array_equal(reader.ranges(), trainer.ranges())


def test_a_pinned_probe_reads_one_snapshot_of_the_ranges():
  """The trainer moves edges while env workers sample: a probe's pinned
  edge and its other values must come from the same ranges."""
  randomizer = _fresh()
  randomizer.set_range('blockers', 1.0, 2.0)
  live = adr.AutomaticDomainRandomization(shared=randomizer.shared)

  class MovingRng:
    """Draws like numpy, but the trainer moves an edge mid-sample."""

    def __init__(self):
      self._rng = np.random.default_rng(0)

    def uniform(self, low, high):
      randomizer.set_range('blockers', 1.0, 4.0)
      return self._rng.uniform(low, high)

    def integers(self, high):
      return self._rng.integers(high)

  values = live.sample_pinned(MovingRng(), adr.PARAMETER_INDEX['blockers'],
                              adr.UPPER)
  assert values['blockers'] == 2.0, values['blockers']


def test_clearing_probe_results_starts_every_edge_afresh():
  """Results recorded against an old probe defence are dropped, so the next
  edge move is decided only by results against the new one."""
  randomizer = _fresh(buffer_size=4)
  index = adr.PARAMETER_INDEX['blockers']
  for _ in range(3):
    randomizer.record(index, adr.UPPER, 1)
  randomizer.clear_probe_results()
  assert not randomizer.record(index, adr.UPPER, 1)
  assert randomizer.ranges()[index][1] == adr.PARAMETERS[index].start


def _tally(randomizer, index, edge, successes, size):
  """Record one full tally: `successes` of `size` probe results succeed.
  Returns whether the tally moved the edge."""
  moved = False
  for i in range(size):
    moved = randomizer.record(index, edge, int(i < successes))
  return moved


def _relative(**kwargs):
  options = dict(buffer_size=8, rule='relative', significance=0.05,
                 min_improvement=0.3, patience=3)
  options.update(kwargs)
  return _fresh(**options)


def test_relative_rule_grows_an_edge_on_a_huge_significant_gain():
  """Each full tally is compared with the edge's reference tally (one-sided
  two-proportion z-test).  A gain that is significant and at least
  min_improvement moves the edge outward; the first tally at a position
  (and the first after a move) becomes the reference."""
  randomizer = _relative()
  index = adr.PARAMETER_INDEX['blockers']
  step = adr.PARAMETERS[index].step
  assert not _tally(randomizer, index, adr.UPPER, 2, 8)  # reference only
  assert _tally(randomizer, index, adr.UPPER, 8, 8)  # +0.75, significant
  np.testing.assert_allclose(randomizer.ranges()[index], [1.0, 1.0 + step])
  # The first tally at the new position is lower, but only a reference.
  assert not _tally(randomizer, index, adr.UPPER, 3, 8)
  metrics = randomizer.metrics()
  assert metrics['adr/blockers/high_rate'] == 3 / 8
  assert metrics['adr/blockers/high_stale'] == 0


def test_relative_rule_leaves_small_or_insignificant_gains():
  """A significant gain below min_improvement, or any gain that is not
  significant, leaves the edge where it is."""
  randomizer = _relative(min_improvement=0.6)
  index = adr.PARAMETER_INDEX['blockers']
  assert not _tally(randomizer, index, adr.UPPER, 3, 8)
  assert not _tally(randomizer, index, adr.UPPER, 7, 8)  # +0.5: too small
  randomizer = _relative()
  assert not _tally(randomizer, index, adr.UPPER, 2, 8)
  assert not _tally(randomizer, index, adr.UPPER, 4, 8)  # not significant
  assert randomizer.ranges()[index][1] == 1.0


def test_relative_rule_compares_with_a_fixed_reference_until_the_edge_moves():
  """The reference is the first tally at the edge's position and stays put
  until the edge moves: steady small gains (1/8 -> 3/8 -> 5/8) are never
  significant tally to tally, but 5/8 against the reference 1/8 is, so
  the edge grows."""
  randomizer = _relative(patience=10)
  index = adr.PARAMETER_INDEX['blockers']
  for successes in (1, 3):
    assert not _tally(randomizer, index, adr.UPPER, successes, 8)
  assert _tally(randomizer, index, adr.UPPER, 5, 8)
  randomizer = _relative(min_improvement=0.35)
  _tally(randomizer, index, adr.UPPER, 2, 8)
  _tally(randomizer, index, adr.UPPER, 4, 8)
  assert _tally(randomizer, index, adr.UPPER, 8, 8)  # +0.75 over 2/8: grows


def test_relative_rule_rebases_an_edge_that_cannot_move():
  """A decision the edge cannot act on (a decline at the start range) makes
  that tally the new reference: 5/8 after a blocked drop from 6/8 to 1/8
  is a gain over 1/8, not a shortfall against 6/8."""
  randomizer = _relative(patience=0)
  index = adr.PARAMETER_INDEX['blockers']
  _tally(randomizer, index, adr.UPPER, 6, 8)
  assert not _tally(randomizer, index, adr.UPPER, 1, 8)  # blocked inward
  assert _tally(randomizer, index, adr.UPPER, 5, 8)


def test_relative_rule_shrinks_an_edge_that_gets_worse():
  randomizer = _relative()
  index = adr.PARAMETER_INDEX['blockers']
  _tally(randomizer, index, adr.UPPER, 1, 8)
  assert _tally(randomizer, index, adr.UPPER, 8, 8)  # grows to 1.2
  _tally(randomizer, index, adr.UPPER, 8, 8)  # reference at 1.2
  assert _tally(randomizer, index, adr.UPPER, 1, 8)  # significant drop
  assert randomizer.ranges()[index][1] == 1.0


def test_relative_rule_shrinks_an_edge_that_stops_improving():
  """`patience` tallies in a row without a significant gain move the edge
  inward; a significant gain of any size restarts the count."""
  randomizer = _relative(patience=3, min_improvement=0.6)
  index = adr.PARAMETER_INDEX['blockers']
  randomizer.set_range('blockers', 1.0, 2.0)
  _tally(randomizer, index, adr.UPPER, 3, 8)  # reference
  assert not _tally(randomizer, index, adr.UPPER, 3, 8)  # stale 1
  assert not _tally(randomizer, index, adr.UPPER, 7, 8)  # small gain: 0
  assert randomizer.metrics()['adr/blockers/high_stale'] == 0
  assert not _tally(randomizer, index, adr.UPPER, 6, 8)  # stale 1
  assert not _tally(randomizer, index, adr.UPPER, 6, 8)  # stale 2
  assert _tally(randomizer, index, adr.UPPER, 6, 8)  # stale 3: inward
  step = adr.PARAMETERS[index].step
  np.testing.assert_allclose(randomizer.ranges()[index], [1.0, 2.0 - step])


def test_relative_rule_without_patience_never_shrinks_for_standing_still():
  """patience=0 turns the stagnation rule off: an edge only shrinks on a
  significant decline, however many flat tallies come in a row."""
  randomizer = _relative(patience=0)
  index = adr.PARAMETER_INDEX['blockers']
  randomizer.set_range('blockers', 1.0, 2.0)
  for _ in range(12):
    assert not _tally(randomizer, index, adr.UPPER, 4, 8)
  assert randomizer.ranges()[index][1] == 2.0
  assert _tally(randomizer, index, adr.UPPER, 0, 8)  # significant decline
  assert _fresh(rule='relative').metrics()['adr/blockers/high_stale'] == 0


def test_relative_rule_keeps_an_edge_that_cannot_move():
  """At the start range a decline or stagnation cannot move the edge in;
  the count restarts and that tally is the next reference."""
  randomizer = _relative(patience=2)
  index = adr.PARAMETER_INDEX['blockers']
  _tally(randomizer, index, adr.UPPER, 4, 8)
  assert not _tally(randomizer, index, adr.UPPER, 4, 8)
  assert not _tally(randomizer, index, adr.UPPER, 4, 8)  # stale 2, floor
  assert randomizer.metrics()['adr/blockers/high_stale'] == 0
  assert randomizer.ranges()[index][1] == 1.0


def test_relative_rule_ignores_tallies_with_nothing_to_compare():
  """Two tallies that both succeed (or both fail) every time carry no
  variance to test: no gain, no decline."""
  randomizer = _relative(patience=10)
  index = adr.PARAMETER_INDEX['blockers']
  for _ in range(3):
    assert not _tally(randomizer, index, adr.UPPER, 8, 8)


def test_clearing_probe_results_also_forgets_the_references():
  """After a probe-defence change the old tallies say nothing about the
  new defence: the next full tally is only a reference."""
  randomizer = _relative()
  index = adr.PARAMETER_INDEX['blockers']
  _tally(randomizer, index, adr.UPPER, 1, 8)
  randomizer.clear_probe_results()
  assert not _tally(randomizer, index, adr.UPPER, 8, 8)


def test_decision_rule_arguments_are_checked():
  for kwargs in ({'rule': 'bogus'}, {'rule': 'relative', 'significance': 0},
                 {'rule': 'relative', 'significance': 0.6},
                 {'rule': 'relative', 'min_improvement': -0.1},
                 {'rule': 'relative', 'min_improvement': 1.5},
                 {'rule': 'relative', 'patience': -1}):
    try:
      _fresh(**kwargs)
    except ValueError:
      continue
    raise AssertionError('{} accepted'.format(kwargs))


def test_opponent_setting_is_idle_without_a_snapshot_pool():
  """Without a pool of opponent snapshots the opponent setting stays at
  snapshot 0, is never probed and is not part of the test difficulty."""
  randomizer = _fresh()
  index = adr.PARAMETER_INDEX[adr.OPPONENT]
  rng = np.random.default_rng(4)
  probed = {randomizer.sample_probe(rng)[1] for _ in range(2000)}
  assert index not in probed
  assert len(probed) == len(adr.PARAMETERS) - 1
  assert randomizer.sample(rng)[adr.OPPONENT] == 0.0
  randomizer.set_difficulty(1.0)
  assert tuple(randomizer.ranges()[index]) == (0.0, 0.0)


def test_opponent_range_grows_only_over_saved_snapshots():
  """The opponent range is a range of snapshot indices; its upper edge can
  reach the newest saved snapshot and no further, and follows the pool as
  it grows."""
  count = adr.shared_opponent_count()
  assert count.value == 1
  count.value = 3
  randomizer = _fresh(buffer_size=1, opponents=count)
  index = adr.PARAMETER_INDEX[adr.OPPONENT]
  for _ in range(6):
    randomizer.record(index, adr.UPPER, 1)
  assert tuple(randomizer.ranges()[index]) == (0.0, 2.0)
  count.value = 5
  for _ in range(6):
    randomizer.record(index, adr.UPPER, 1)
  assert tuple(randomizer.ranges()[index]) == (0.0, 4.0)
  rng = np.random.default_rng(5)
  assert index in {randomizer.sample_probe(rng)[1] for _ in range(2000)}


def test_opponent_sampling_leans_toward_the_newest_snapshots():
  """Opponents are whole snapshot indices drawn from the range with more
  weight on the newest: about 70% from its newest third (recency 3), but
  the oldest still appear."""
  count = adr.shared_opponent_count()
  count.value = 9
  randomizer = _fresh(opponents=count, recency=3.0)
  randomizer.set_range(adr.OPPONENT, 0, 8)
  rng = np.random.default_rng(6)
  draws = np.array([randomizer.sample(rng)[adr.OPPONENT]
                    for _ in range(6000)])
  assert np.all(draws == np.round(draws))
  assert draws.min() == 0 and draws.max() == 8
  assert abs(np.mean(draws >= 6) - 0.7) < 0.05
  pinned = randomizer.sample_pinned(rng, adr.PARAMETER_INDEX[adr.OPPONENT],
                                    adr.LOWER)
  assert pinned[adr.OPPONENT] == 0.0


def test_logs_from_before_the_opponent_setting_still_load():
  logged = _fresh().metrics()
  del logged['adr/opponent/low'], logged['adr/opponent/high']
  reader = _fresh()
  reader.load_metrics(logged)
  assert tuple(reader.ranges()[adr.PARAMETER_INDEX[adr.OPPONENT]]) == (0, 0)


def test_bot_ladder_starts_easy_and_shares_its_difficulty():
  """The ladder starts at the easy bot (0.05) and writes the current
  difficulty to shared memory, which every env worker reads."""
  shared = adr.shared_bot_difficulty()
  ladder = adr.BotLadder(shared=shared)
  assert ladder.difficulty == adr.BOT_LADDER[0] == 0.05
  assert shared.value == 0.05
  assert list(adr.BOT_LADDER) == sorted(adr.BOT_LADDER)
  assert adr.BOT_LADDER[-1] <= 1.0


def test_bot_ladder_steps_up_after_consecutive_toothless_checks():
  """Bite = 1 - goals vs bot / goals vs idle defenders on the same scenes.
  Two checks in a row with bite below 0.2 mean the bot barely costs the
  attack anything, so the ladder moves to the next bot and restarts its
  count; a biting check in between restarts the count."""
  shared = adr.shared_bot_difficulty()
  ladder = adr.BotLadder(shared=shared)
  metrics = ladder.check(vs_bot=0.45, vs_idle=0.5)  # bite 0.1
  assert np.isclose(metrics['bot/bite'], 0.1)
  assert metrics['bot/raised'] == 0.0 and metrics['bot/toothless_checks'] == 1
  ladder.check(vs_bot=0.2, vs_idle=0.5)  # bite 0.6: count restarts
  ladder.check(vs_bot=0.45, vs_idle=0.5)
  assert ladder.difficulty == 0.05
  metrics = ladder.check(vs_bot=0.48, vs_idle=0.5)
  assert metrics['bot/raised'] == 1.0
  assert ladder.difficulty == adr.BOT_LADDER[1] == shared.value
  assert metrics['bot/difficulty'] == adr.BOT_LADDER[1]
  assert metrics['bot/toothless_checks'] == 0
  assert ladder.check(vs_bot=0.45, vs_idle=0.5)['bot/raised'] == 0.0


def test_bot_ladder_skips_checks_too_noisy_to_judge():
  """With few goals even against idle defenders the bite ratio is noise:
  such a check neither counts toward stepping up nor restarts the count."""
  ladder = adr.BotLadder(shared=adr.shared_bot_difficulty())
  ladder.check(vs_bot=0.45, vs_idle=0.5)
  metrics = ladder.check(vs_bot=0.05, vs_idle=0.1)
  assert np.isnan(metrics['bot/bite'])
  assert metrics['bot/toothless_checks'] == 1
  assert ladder.check(vs_bot=0.45, vs_idle=0.5)['bot/raised'] == 1.0
  # No goals at all against idle defenders: nothing to divide by.
  lenient = adr.BotLadder(shared=adr.shared_bot_difficulty(),
                          minimum_idle_rate=0.0)
  assert np.isnan(lenient.check(vs_bot=0.0, vs_idle=0.0)['bot/bite'])


def test_bot_ladder_stops_at_the_hardest_bot():
  ladder = adr.BotLadder(shared=adr.shared_bot_difficulty())
  for _ in range(4 * len(adr.BOT_LADDER)):
    ladder.check(vs_bot=0.5, vs_idle=0.5)
  assert ladder.difficulty == adr.BOT_LADDER[-1]


def _middle_half(name):
  parameter = adr.PARAMETERS[adr.PARAMETER_INDEX[name]]
  span = parameter.maximum - parameter.minimum
  return (parameter.minimum + 0.25 * span, parameter.minimum + 0.75 * span)


def test_infeasible_probes_are_counted_apart_from_the_tallies():
  """A probe whose race for the ball was infeasible tested an easier scene
  than its pinned values say: it is counted per edge and never enters a
  tally, so it cannot move the edge."""
  randomizer = _fresh(buffer_size=2)
  index = adr.PARAMETER_INDEX['fetch_distance']
  for _ in range(3):
    assert not randomizer.record(index, adr.UPPER, 1, feasible=False)
  assert randomizer.ranges()[index][1] == adr.PARAMETERS[index].start
  metrics = randomizer.metrics()
  assert metrics['adr/probes_infeasible'] == 3
  assert metrics['adr/fetch_distance/high_infeasible'] == 3
  assert metrics['adr/fetch_distance/low_infeasible'] == 0
  assert metrics['adr/probes_recorded'] == 0
  randomizer.record(index, adr.UPPER, 1)
  assert randomizer.record(index, adr.UPPER, 1)
  assert randomizer.ranges()[index][1] > adr.PARAMETERS[index].start
  assert randomizer.metrics()['adr/probes_recorded'] == 2


def test_a_raised_minimum_floors_a_range():
  """minimums (--adr-head-start-min): enforce_minimums lifts a range below
  the floor (the start range, or one resumed from a run without it) and
  starts its edges' next generation; set_range clamps to the floor; the
  low edge never moves below it and the high edge moves in no further
  than it; evaluation difficulties keep the valid limits; other settings
  are untouched."""
  index = adr.PARAMETER_INDEX['defender_head_start']
  randomizer = _fresh(buffer_size=2, minimums={'defender_head_start': 0.1})
  start = adr.PARAMETERS[index].start
  assert list(randomizer.ranges()[index]) == [start, start]
  assert randomizer.enforce_minimums() == ['defender_head_start']
  assert list(randomizer.ranges()[index]) == [0.1, 0.1]
  assert randomizer.generation(index, adr.LOWER) == 1
  assert randomizer.generation(index, adr.UPPER) == 1
  assert randomizer.enforce_minimums() == []
  randomizer.set_range('defender_head_start', -0.5, 0.5)
  assert list(randomizer.ranges()[index]) == [0.1, 0.5]
  randomizer.set_range('defender_head_start', -0.5, -0.2)
  assert list(randomizer.ranges()[index]) == [0.1, 0.1]
  randomizer.set_range('defender_head_start', 0.1, 0.3)
  for _ in range(4):
    randomizer.record(index, adr.LOWER, 1)
  assert randomizer.ranges()[index][0] == 0.1
  for _ in range(20):
    randomizer.record(index, adr.UPPER, 0)
  assert abs(randomizer.ranges()[index][1] - 0.1) < 1e-9
  other = adr.PARAMETER_INDEX['blockers']
  assert list(randomizer.ranges()[other]) == [adr.PARAMETERS[other].start] * 2
  randomizer.set_difficulty(1.0)
  assert randomizer.ranges()[index][0] == adr.PARAMETERS[index].minimum
  # Without minimums nothing changes.
  plain = _fresh()
  assert plain.enforce_minimums() == []
  plain.set_range('defender_head_start', -0.5, 0.5)
  assert list(plain.ranges()[index]) == [-0.5, 0.5]
  for bad in ({'opponent': 0.0}, {'no_such_setting': 0.0},
              {'defender_head_start': 0.9}):
    try:
      _fresh(minimums=bad)
    except ValueError:
      continue
    raise AssertionError('accepted {}'.format(bad))


def test_results_from_an_edge_that_has_moved_since_are_dropped():
  """Astra B6, two workers: both sample ball_lateral's upper edge at 0.18.
  Worker A's results fill a tally that moves the edge to 0.20; worker B's
  0.18 episode finishes afterwards.  Each probe carries its edge's
  generation from sampling time, so B's result is dropped (and counted)
  instead of opening the 0.20 tally, which only probes sampled at 0.20
  fill."""
  shared = adr.shared_ranges()
  generations = adr.shared_generations()
  assert len(generations) == 2 * len(adr.PARAMETERS)
  trainer = _fresh(shared=shared, generations=generations, buffer_size=4)
  worker_a = _fresh(shared=shared, generations=generations)
  worker_b = _fresh(shared=shared, generations=generations)
  index = adr.PARAMETER_INDEX['ball_lateral']
  trainer.set_range('ball_lateral', -0.18, 0.18)
  rng = np.random.default_rng(0)
  late = worker_b.probe(rng, index, adr.UPPER)
  assert late.values['ball_lateral'] == 0.18 and late.generation == 0
  moved = False
  for _ in range(4):
    probe = worker_a.probe(rng, index, adr.UPPER)
    assert probe.generation == 0
    moved = trainer.record(probe.index, probe.edge, 1,
                           generation=probe.generation)
  assert moved
  np.testing.assert_allclose(trainer.ranges()[index], [-0.18, 0.20])
  assert worker_b.generation(index, adr.UPPER) == 1
  assert worker_b.generation(index, adr.LOWER) == 0
  assert not trainer.record(late.index, late.edge, 0,
                            generation=late.generation)
  assert trainer.metrics()['adr/probes_dropped_stale'] == 1
  fresh = worker_b.probe(rng, index, adr.UPPER)
  assert fresh.generation == 1
  np.testing.assert_allclose(fresh.values['ball_lateral'], 0.20)
  # Had the late result counted, the third of these would fill the tally.
  for _ in range(3):
    assert not trainer.record(index, adr.UPPER, 1,
                              generation=fresh.generation)
  assert trainer.record(index, adr.UPPER, 1, generation=fresh.generation)
  np.testing.assert_allclose(trainer.ranges()[index], [-0.18, 0.22])
  # A probe sampled without shared generations is never stale; dropping
  # every tally (a new probe defence) starts a new generation everywhere.
  assert _fresh().probe(rng).generation == -1
  trainer.clear_probe_results()
  assert worker_a.generation(index, adr.UPPER) == 3
  assert worker_a.generation(index, adr.LOWER) == 1


def test_probes_can_leave_settings_out():
  """probe(exclude=...) never pins the named settings (ADR_PROBE_OPPONENT=
  newest leaves the opponent out); without it the opponent is probed once
  the pool holds two snapshots, with the same draws as before."""
  count = adr.shared_opponent_count()
  count.value = 3
  randomizer = _fresh(opponents=count)
  opponent = adr.PARAMETER_INDEX[adr.OPPONENT]
  rng = np.random.default_rng(3)
  assert opponent in {randomizer.probe(rng).index for _ in range(500)}
  assert opponent not in {
      randomizer.probe(rng, exclude=(adr.OPPONENT,)).index
      for _ in range(500)}
  first, again = (np.random.default_rng(9), np.random.default_rng(9))
  assert (randomizer.probe(first)[1:3] ==
          randomizer.sample_probe(again)[1:])


def test_ratio_rule_scales_with_baseline_rate():
  """rule='ratio' scales expand/shrink thresholds against the rolling feasible
  probe baseline so ball_lateral still expands when global scoring sits at
  ~35% (below a fixed 0.40 absolute threshold)."""
  randomizer = _fresh(buffer_size=4, rule='ratio', low_threshold=0.20,
                      high_threshold=0.50, high_ratio=0.85, low_ratio=0.50)
  lateral = adr.PARAMETER_INDEX['ball_lateral']
  dist = adr.PARAMETER_INDEX['ball_distance']
  step = adr.PARAMETERS[lateral].step
  # Establish a ~0.35 baseline across other parameters.
  for i in range(40):
    randomizer.record(dist, adr.UPPER, 1 if i % 3 == 0 else 0)
  base = randomizer.metrics()['adr/baseline_rate']
  assert 0.30 <= base <= 0.40, base
  # 3/4 = 0.75 or 2/4 = 0.50; test 0.35-ish threshold via buffer_size=10
  r2 = _fresh(buffer_size=10, rule='ratio', low_threshold=0.15,
              high_threshold=0.50, high_ratio=0.85, low_ratio=0.50)
  for i in range(100):
    r2.record(dist, adr.UPPER, 1 if i % 10 < 3 else 0)  # 0.30 baseline
  start_high = r2.ranges()[lateral][1]
  # 3/10 = 0.30 >= max(0.15, min(0.50, 0.85 * 0.30 = 0.255)) => expands!
  for i in range(10):
    r2.record(lateral, adr.UPPER, 1 if i < 3 else 0)
  np.testing.assert_allclose(r2.ranges()[lateral][1], start_high + step)
  # 1/10 = 0.10 <= min(0.15, 0.50 * 0.30 = 0.15) => shrinks back!
  for i in range(10):
    r2.record(lateral, adr.UPPER, 1 if i == 0 else 0)
  np.testing.assert_allclose(r2.ranges()[lateral][1], start_high)


def test_max_lead_prevents_first_mover_race():
  """max_lead caps how far any scene parameter can expand ahead of the
  lagging scene parameter in normalized progress, while excluding opponent."""
  count = adr.shared_opponent_count()
  count.value = 5
  randomizer = _fresh(buffer_size=1, rule='absolute', low_threshold=0.2,
                      high_threshold=0.4, max_lead=0.35, opponents=count)
  formation = adr.PARAMETER_INDEX['formation']
  opponent = adr.PARAMETER_INDEX[adr.OPPONENT]
  # Try to expand formation 20 times while all other params stay at start.
  for _ in range(20):
    randomizer.record(formation, adr.UPPER, 1)
  form_p = adr.PARAMETERS[formation]
  form_span = form_p.maximum - form_p.minimum
  form_prog = (randomizer.ranges()[formation][1] - randomizer.ranges()[formation][0]) / form_span
  # Must stop once normalized progress exceeds min_progress + 0.35 (<= 0.35 + one step).
  assert form_prog <= 0.35 + form_p.step / form_span + 1e-9, form_prog
  # Opponent is excluded from scene frontier pacing and can expand freely.
  for _ in range(10):
    randomizer.record(opponent, adr.UPPER, 1)
  assert randomizer.ranges()[opponent][1] >= 4.0
  # Advancing all lagging scene parameters unlocks formation again.
  for idx, p in enumerate(adr.PARAMETERS):
    if p.name != adr.OPPONENT and idx != formation:
      for _ in range(20):
        randomizer.record(idx, adr.LOWER, 1)
        randomizer.record(idx, adr.UPPER, 1)
  before = randomizer.ranges()[formation][1]
  randomizer.record(formation, adr.UPPER, 1)
  assert randomizer.ranges()[formation][1] > before


if __name__ == '__main__':
  for test_name, test in sorted(globals().items()):
    if test_name.startswith('test_'):
      test()
      print('ok', test_name)
