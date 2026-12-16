"""Automatic domain randomization (ADR): what every training scene is.

OpenAI, "Solving Rubik's Cube with a Robot Hand" (2019), Section 5: every
randomized setting has its own range [low, high].  Training episodes draw
each setting uniformly within its current range, so what has already been
learned stays in the mix.  Probe episodes pin one randomly chosen setting at
one of its two edges and record whether the episode succeeded.  Once an
edge has a full tally of `buffer_size` results, a decision rule may move it
one step:
  absolute  the tally's average at or above `high_threshold` moves the edge
            outward, at or below `low_threshold` inward (OpenAI's rule);
  relative  each tally is compared with the edge's reference tally
            (one-sided two-proportion z-test at `significance`): the first
            tally at the edge's position, kept until the edge moves, so
            slow steady gains add up against a fixed target instead of
            each being too small to show tally to tally.  A gain that is
            significant and at least `min_improvement` moves the edge
            outward; a smaller or insignificant gain leaves it; a
            significant decline moves it inward, and so (when `patience`
            is above 0) do `patience` tallies in a row without a
            significant gain.  After a move the next tally is the new
            reference; a decision the edge cannot act on (at a limit or
            the start range) makes that tally the reference.  An edge
            grows when the policy is clearly better at it than when it got
            there, not when it crosses a fixed success rate, and gives
            ground when the policy slips.
Ranges therefore grow where the policy copes and shrink where it does not,
each setting on its own.  A setting named in `mirror` (ball_lateral: the
pitch is the same on both sides) keeps one tally for its two edges and moves
them together, so it decides on half the probes per edge.

The `opponent` setting is a range of indices into a pool of saved snapshots
of the learner (the probe defence 'pool', see FootballPufferEnv), oldest 0.
Its upper limit is the newest snapshot saved so far (shared_opponent_count,
which the trainer raises as it saves them) rather than a fixed maximum, and
it is drawn with more weight on the newest end of its range (`recency`).
Without a pool it stays at snapshot 0 and is never probed.

The ranges all start at the start scene (a carrier at the ball 0.1 from the
goal line, one blocker): single points, except ball_lateral, which starts
wider than the goal posts so the carrier has to angle in from the first
episode.  An edge moves outward no further than the setting's valid limits
and inward no further than its start range.  The ranges live in a
shared-memory array (`shared_ranges`): the trainer's randomizer records
probe results and moves edges, and every env worker's randomizer, built on
the same array, samples from the current ranges with no message passing.
The scenario (SCENARIO) turns a sampled set of values into a scene.  Evaluation scenes use fixed ranges instead
(`set_difficulty`), the same for every run.
"""

import collections
import math
import multiprocessing
import statistics

import numpy as np

LOWER, UPPER = 0, 1
# The gfootball scenario that builds a scene from a set of ADR values.  It
# reads them from the config value VALUES and writes what it built for the
# episode into ATTACKING_LEFT, HELD_DIRECTIONS and LOOSE_BALL (see
# read_scene).
SCENARIO = '11_vs_11_adr'
VALUES = 'adr_values'
HELD_DIRECTIONS = 'held_directions'
LOOSE_BALL = 'loose_ball'
# Also written by the scenario: the race for the ball as requested and as
# built (read_scene): a dict of the nearest attacker's and nearest outfield
# defender's requested and realized distances from the ball, the defending
# keeper's, and whether the race was feasible.  A race is infeasible when
# the pitch has no in-play point at a requested distance (the player was
# clipped onto the pitch, closer) or a realized distance is more than
# RACE_TOLERANCE off the requested one (the overlap relaxation alone moves a
# player up to about a player-width, 0.025); ADR does not count such probes.
RACE = 'race'
RACE_TOLERANCE = 0.03
# Optional config value: a margin m counts the defending keeper in the race
# for a loose ball (KEEPER_MARGIN, training scenes only).  The keeper stays
# on its goal line and plays, so the nearest attacker starts no farther from
# the ball than the keeper's distance minus m (and no nearer than the
# carrier's fetch_distance minimum): the attack is nearer the ball than the
# keeper by m or more.  A fixed margin rather than the drawn
# defender_head_start (up to 0.5), which turned about 29% of loose-ball
# scenes into a carrier at the ball (2026-11-29).  The race record then also
# says whether fetch_distance had to be shortened ('fetch_capped'); a
# fetch_distance probe whose race was shortened did not test its edge, and
# the trainer drops it like an infeasible one.  Unset or None, the keeper is
# ignored (the evaluation scenes, and every run before 2026-11-29).
KEEPER_MARGIN = 'keeper_margin'
# Optional config value: the engine AI's skill (0-1) for the defending team,
# the built-in bot (ADR probes and scripts/attack_vs_defence.py).  The
# engine also scales every player's stats on a team by its difficulty, so
# the attacking team keeps its engine default.  Unset, the engine defaults
# stay (left 1.0, right 0.6).
BOT_DIFFICULTY = 'bot_difficulty'
# Optional config value: 'left' or 'right' fixes which team attacks every
# episode.  Unset, the attacking side alternates.  The bot engine, where
# agents control only the left team, fixes it to 'left'.
ATTACKING_TEAM = 'attacking_team'
# Written by the scenario: whether the left team attacks this episode
# (read_scene).  The ball's x cannot say: at ball_distance 1.0 it is 0 for
# either side.
ATTACKING_LEFT = 'attacking_left'
# Optional config value: how the scenario turns ball_lateral into the ball's
# y.  'absolute' (the default): y is ball_lateral.  'reach': ball_lateral is
# the y at REACH_REFERENCE_DISTANCE from the goal line, scaled with the width
# one kick can still score from at the ball's distance (ball_y), so a range
# edge is the same difficulty near the goal and far from it.
LATERAL_SCALING = 'lateral_scaling'
LATERAL_SCALINGS = ('absolute', 'reach')
# The goal posts' |y|.
POST_Y = 0.044
# With the magnet off a kick goes along the pressed direction: straight, or
# diagonal at about 37 degrees (long passes add a forward offset), which
# moves the ball tan(37 deg) / (83.6 / 54.4) = 0.49 in y per unit of x.  So
# from `distance` before the goal line one kick scores from |y| up to about
# POST_Y + ONE_KICK_SLOPE * distance (2026-10-14 lateral analysis).
ONE_KICK_SLOPE = 0.49
# ball_distance's start value: under 'reach' scaling ball_lateral is the y
# at this distance.
REACH_REFERENCE_DISTANCE = 0.10


# Wide practice (FootballPufferEnv wide_practice_fraction): ball_lateral
# drawn uniformly over +- this many one-kick reaches at the reference
# distance, so about 40% of those scenes are beyond one kick (with 'reach'
# scaling, at every distance).
WIDE_PRACTICE_REACHES = 1.6


def one_kick_reach(distance):
  """The widest |y| one straight or diagonal kick scores from, at `distance`
  from the attacked goal line."""
  return POST_Y + ONE_KICK_SLOPE * float(distance)


def ball_y(lateral, distance, scaling='absolute'):
  """The ball's y for a scene's ball_lateral and ball_distance.

  'reach' scales ball_lateral by one_kick_reach(distance) /
  one_kick_reach(REACH_REFERENCE_DISTANCE): a ball at the one-kick limit near
  the goal sits at the one-kick limit far from it too.  Clamped to
  ball_lateral's limits, which keep the ball off the touchlines.
  """
  if scaling not in LATERAL_SCALINGS:
    raise ValueError('{} must be one of {}, got {!r}'.format(
        LATERAL_SCALING, LATERAL_SCALINGS, scaling))
  y = float(lateral)
  if scaling == 'reach':
    y *= one_kick_reach(distance) / one_kick_reach(REACH_REFERENCE_DISTANCE)
  limit = PARAMETERS[PARAMETER_INDEX['ball_lateral']].maximum
  return max(-limit, min(limit, y))


# The bot's difficulties, easiest first (GRF's stock easy / medium / hard
# scenarios use 0.05 / 0.6 / 0.95).  BotLadder moves up one at a time.
BOT_LADDER = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)

# Optional ADR value: a positive number of steps makes the episode a full
# match from the kick-off (11_vs_11_adr _build_match) instead of a scene;
# the other settings are ignored.  FootballPufferEnv sets it for its
# match_fraction of episodes.
MATCH = 'match'

# A probe episode (AutomaticDomainRandomization.probe): its values, the
# setting and edge it pins and that edge's generation when it was sampled.
Probe = collections.namedtuple(
    'Probe', ('values', 'index', 'edge', 'generation'))

# What the scenario built for an episode (read_scene).
Scene = collections.namedtuple(
    'Scene', ('attacking_left', 'held_directions', 'loose_ball', 'race',
              'match'),
    defaults=(None, False))


class ADRParameter(collections.namedtuple(
    'ADRParameter',
    ('name', 'minimum', 'maximum', 'start', 'step', 'start_spread'),
    defaults=(0.0,))):
  """One randomized setting: valid limits, start value, step per edge move.

  `start_spread` widens the start from a point to start +- start_spread.
  """

  @property
  def start_range(self):
    """(low, high) every run starts from; edges never shrink inside it."""
    return (self.start - self.start_spread, self.start + self.start_spread)


# Valid limits, the starting value and the step per edge move.
PARAMETERS = (
    # Distance from the attacked goal line to the ball.
    ADRParameter('ball_distance', 0.05, 1.0, 0.10, 0.045),
    # Ball y across the pitch.  Starts at +-0.08, beyond the posts (|y|
    # 0.044): from a point at 0, policies learned only a straight shot and
    # the edge never got past the posts (2026-10-14 lateral analysis).
    ADRParameter('ball_lateral', -0.36, 0.36, 0.0, 0.02, start_spread=0.08),
    # Goal-side blockers; fractional values add one more by chance.
    ADRParameter('blockers', 0.0, 5.0, 1.0, 0.2),
    # Distance from the still ball to the nearest attacker (0.03: the
    # carrier at the ball).
    ADRParameter('fetch_distance', 0.03, 0.9, 0.03, 0.05),
    # Nearest defender's distance minus the nearest attacker's.
    ADRParameter('defender_head_start', -0.5, 0.5, 0.05, 0.05),
    # Attackers placed between the ball and the goal, onside and clear of
    # the shooting lane; fractional values add one more by chance.
    ADRParameter('attackers_ahead', 0.0, 3.0, 0.0, 0.25),
    # The attackers other than the carriers: 0 rings them round the ball, 1
    # puts them in a real match formation.  Defenders always start in their
    # kick-off formation (the blockers and the race for the ball aside).
    ADRParameter('formation', 0.0, 1.0, 0.0, 0.05),
    # Share of outfield players that start holding a random direction.
    ADRParameter('held_share', 0.0, 1.0, 0.0, 0.1),
    # Which saved snapshot of our own policy defends a probe (probe defence
    # 'pool'), oldest 0.  The upper limit is the newest saved snapshot
    # (shared_opponent_count), not `maximum`.
    ADRParameter('opponent', 0.0, 0.0, 0.0, 1.0),
)
OPPONENT = 'opponent'
PARAMETER_INDEX = {parameter.name: i for i, parameter in enumerate(PARAMETERS)}
# Widths below this count as this for the entropy, so a point is finite.
_ENTROPY_FLOOR = 1e-3


def _uniform_values(ranges, rng):
  """Each setting uniform in its row of `ranges` (a point gives itself)."""
  return {parameter.name: float(rng.uniform(low, high)) if high > low
          else float(low)
          for parameter, (low, high) in zip(PARAMETERS, ranges)}


def shared_generations():
  """Every range edge's generation, in shared memory: how many times the
  trainer's randomizer has moved it (or dropped its probe results,
  clear_probe_results).  A worker reads it when it samples a probe, the
  probe carries it through its episode info, and record drops a result
  whose edge has moved since: its scene tested the old edge.  Without it
  two workers probing ball_lateral's upper edge at 0.18 could each finish
  after the other's tally had moved the edge to 0.20, and the later result
  went into the 0.20 tally (Astra B6)."""
  return multiprocessing.RawArray('q', 2 * len(PARAMETERS))


def shared_opponent_count():
  """How many opponent snapshots the pool holds, in shared memory: the
  trainer raises it after saving each one, every randomizer reads it as the
  opponent setting's upper limit (count - 1).  Starts at 1 (snapshot 0)."""
  return multiprocessing.RawValue('i', 1)


def shared_ranges(full=()):
  """A shared-memory array holding every range, initialised to the start
  ranges, except the settings named in `full`, which start at their valid
  limits (the opponent's limit moves, so it cannot be one).

  A setting started at its limits can only move inward, and no further than
  its start range; under the relative rule that takes a significant decline
  from its first tally, so in practice it stays at its limits.
  """
  for name in full:
    if name not in PARAMETER_INDEX or name == OPPONENT:
      raise ValueError('cannot start {!r} at its limits'.format(name))
  array = multiprocessing.RawArray('d', 2 * len(PARAMETERS))
  view = np.frombuffer(array, dtype=np.float64).reshape(len(PARAMETERS), 2)
  for i, parameter in enumerate(PARAMETERS):
    view[i] = ((parameter.minimum, parameter.maximum)
               if parameter.name in full else parameter.start_range)
  return array


class AutomaticDomainRandomization:
  """The ADR ranges, how episodes sample them, and how probes move them.

  Build one in the trainer (it records probe results) and one per env worker
  on the same `shared` array (they only sample).  Without `shared` it keeps
  its own private ranges, which is what tests use.
  """

  RULES = ('absolute', 'relative', 'ratio')

  def __init__(self, shared=None, buffer_size=256, low_threshold=0.3,
               high_threshold=0.6, rule='absolute', significance=0.05,
               min_improvement=0.15, patience=0, opponents=None,
               recency=3.0, generations=None, minimums=None,
               high_ratio=0.85, low_ratio=0.5, max_lead=0.0, mirror=()):
    # minimums: {setting name: raised lower limit}, e.g. a floor on
    # defender_head_start (--adr-head-start-min) so the attack always starts
    # nearer a loose ball.  The setting's low edge never moves below it, its
    # start range is raised to it, and enforce_minimums lifts ranges
    # already below it.  Only this randomizer's decisions use it:
    # set_difficulty keeps the valid limits, so evaluation scenes stay the
    # same for every run.
    self._minimums = {}
    for name, value in (minimums or {}).items():
      if name not in PARAMETER_INDEX or name == OPPONENT:
        raise ValueError('cannot raise the minimum of {!r}'.format(name))
      parameter = PARAMETERS[PARAMETER_INDEX[name]]
      if not parameter.minimum <= float(value) <= parameter.maximum:
        raise ValueError('{} minimum must lie in [{}, {}]'.format(
            name, parameter.minimum, parameter.maximum))
      self._minimums[PARAMETER_INDEX[name]] = float(value)
    if not 0 <= low_threshold < high_threshold <= 1:
      raise ValueError('need 0 <= low_threshold < high_threshold <= 1')
    if buffer_size < 1:
      raise ValueError('buffer_size must be positive')
    if rule not in self.RULES:
      raise ValueError('rule must be one of {}'.format(self.RULES))
    if not 0 < significance < 0.5:
      raise ValueError('significance must be in (0, 0.5)')
    if not 0 <= min_improvement <= 1:
      raise ValueError('min_improvement must be in [0, 1]')
    if patience < 0:
      raise ValueError('patience must be non-negative (0: off)')
    if recency <= 0:
      raise ValueError('recency must be positive')
    for name in mirror:
      parameter = PARAMETERS[PARAMETER_INDEX.get(name, -1)]
      if (parameter.name != name or parameter.minimum != -parameter.maximum
          or parameter.start != 0):
        raise ValueError('cannot mirror {!r}: its limits and start range '
                         'must be symmetric about 0'.format(name))
    # Settings whose two edges share one tally (kept under UPPER) and move
    # together.
    self._mirrored = frozenset(PARAMETER_INDEX[name] for name in mirror)
    if not 0 <= low_ratio < high_ratio <= 2.0:
      raise ValueError('need 0 <= low_ratio < high_ratio <= 2.0')
    if not 0 <= max_lead <= 1.0:
      raise ValueError('max_lead must be in [0, 1] (0: off)')
    self._shared = shared if shared is not None else shared_ranges()
    self._ranges = np.frombuffer(self._shared, dtype=np.float64).reshape(
        len(PARAMETERS), 2)
    # Every edge's generation (shared_generations), shared with the trainer
    # or private; only shared ones are reported with probes (probe).
    self._shared_generations = generations
    self._shares_generations = generations is not None
    self._generations = (
        np.frombuffer(generations, dtype=np.int64).reshape(len(PARAMETERS), 2)
        if generations is not None else
        np.zeros((len(PARAMETERS), 2), dtype=np.int64))
    self._buffer_size = int(buffer_size)
    self._low_threshold = float(low_threshold)
    self._high_threshold = float(high_threshold)
    self._rule = rule
    self._high_ratio = float(high_ratio)
    self._low_ratio = float(low_ratio)
    self._max_lead = float(max_lead)
    # Rolling window of recent feasible non-opponent probe outcomes for the
    # 'ratio' rule: estimates the current probe-defence solvability rate on the
    # active ranges so harder defence or scene settings do not freeze lagging
    # parameters like ball_lateral below a fixed global threshold.
    self._baseline_window = collections.deque(
        maxlen=max(4 * self._buffer_size, 128))
    # One-sided z a difference must exceed to count as significant.
    self._critical_z = statistics.NormalDist().inv_cdf(1.0 - significance)
    self._min_improvement = float(min_improvement)
    # The opponent pool's size (shared_opponent_count) or None without one,
    # and how strongly opponents lean toward the newest snapshots.
    self._opponents = opponents
    self._recency = float(recency)
    self._patience = int(patience)
    self._buffers = [[[], []] for _ in PARAMETERS]
    # Per edge: the last full tally's average, and (relative rule) the
    # reference tally as (successes, count) or None (none yet, or the edge
    # just moved), and how many tallies in a row lacked a significant gain.
    self._last_rates = [[math.nan, math.nan] for _ in PARAMETERS]
    self._reference = [[None, None] for _ in PARAMETERS]
    self._stale = [[0, 0] for _ in PARAMETERS]
    # Probe results counted into tallies, and (per edge) those dropped
    # because their race was infeasible (record).
    self._recorded = 0
    self._infeasible = [[0, 0] for _ in PARAMETERS]
    # Probe results dropped because their edge moved after they were
    # sampled (record's generation).
    self._outdated = 0

  @property
  def shared(self):
    return self._shared

  def ranges(self):
    """A copy of the current [low, high] per setting, in PARAMETERS order."""
    return self._ranges.copy()

  def _maximum(self, index):
    """A setting's upper limit: its `maximum`, except the opponent's, which
    is the newest saved snapshot (0 without a pool)."""
    parameter = PARAMETERS[index]
    if parameter.name == OPPONENT:
      return (float(max(0, self._opponents.value - 1)) if self._opponents
              else 0.0)
    return parameter.maximum

  def _minimum(self, index):
    """A setting's lower limit: its `minimum`, or the raised one this
    randomizer was given (`minimums`)."""
    return max(PARAMETERS[index].minimum,
               self._minimums.get(index, PARAMETERS[index].minimum))

  def _start_range(self, index):
    """The setting's start range, raised to its lower limit (`minimums`)."""
    start_low, start_high = PARAMETERS[index].start_range
    floor = self._minimum(index)
    return max(start_low, floor), max(start_high, floor)

  def enforce_minimums(self):
    """Lift every range that reaches below its raised lower limit
    (`minimums`) up to it: a start range, or ranges resumed from a run
    without the limit.  A lifted edge starts its next generation, so probes
    sampled before are dropped.  Returns the names of the settings lifted."""
    lifted = []
    for index in sorted(self._minimums):
      floor = self._minimum(index)
      low, high = self._ranges[index]
      if low >= floor:
        continue
      self._ranges[index] = (floor, max(high, floor))
      self._generations[index][LOWER] += 1
      if high < floor:
        self._generations[index][UPPER] += 1
      lifted.append(PARAMETERS[index].name)
    return lifted

  def set_range(self, name, low, high):
    """Set one range directly (tests and restarts), clamped to its limits.
    A range wholly below a raised lower limit (`minimums`) becomes that
    limit."""
    index = PARAMETER_INDEX[name]
    low = max(PARAMETERS[index].minimum, float(low))
    high = min(self._maximum(index), float(high))
    if low > high:
      raise ValueError('low must not exceed high')
    floor = self._minimum(index)
    self._ranges[index] = (max(low, floor), max(high, floor))

  def set_difficulty(self, difficulty):
    """Fix every range at a test difficulty, for evaluation scenes.

    Difficulty d spans each setting from its start range out to d of the way
    to each valid limit: 0 is the start scene, 1 every limit.  Unlike the
    ranges training reaches, these depend on d alone, so a score at a given
    d compares across runs and over time.
    """
    if not 0 <= difficulty <= 1:
      raise ValueError('difficulty must be in [0, 1]')
    for i, parameter in enumerate(PARAMETERS):
      start_low, start_high = parameter.start_range
      self._ranges[i] = (
          start_low - difficulty * (start_low - parameter.minimum),
          start_high + difficulty * (parameter.maximum - start_high))

  def sample(self, rng):
    """Values for a training episode: each setting uniform in its range
    (the opponent leaning toward its newest snapshots)."""
    ranges = self.ranges()
    values = _uniform_values(ranges, rng)
    values[OPPONENT] = self._opponent(ranges, rng)
    return values

  def _opponent(self, ranges, rng):
    """A whole snapshot index in the opponent range, newest favoured: the
    position in the range is u ** (1 / recency) of the way up (recency 3:
    about 70% from the newest third)."""
    low, high = ranges[PARAMETER_INDEX[OPPONENT]]
    count = int(round(high - low)) + 1
    position = min(count - 1, int(
        rng.uniform(0.0, 1.0) ** (1.0 / self._recency) * count))
    return float(low + position)

  def sample_probe(self, rng):
    """Values for a probe episode, and which setting and edge it tests
    (probe without its generation)."""
    values, index, edge, _ = self.probe(rng)
    return values, index, edge

  def probe(self, rng, index=None, edge=None, exclude=()):
    """A probe episode (Probe): its values, the setting and edge it tests
    and that edge's generation.

    One edge, chosen uniformly among the edges that can still move
    (_movable), is pinned (or the given `index` and `edge`); the rest are
    sampled as for training.  The lower edges that start at their limit
    (fetch_distance, attackers_ahead, formation, held_share) can never act
    on a tally, and took a quarter of all probes when every edge was probed
    (2026-11-04 runs).  The opponent setting takes part only once the pool
    holds more than one snapshot.  Settings named in `exclude` are never
    pinned (ADR_PROBE_OPPONENT=newest leaves the opponent out: its probes
    all play the newest snapshot).  The generation is read before the
    ranges, so an edge the trainer moves in between makes the probe stale
    (record drops it) rather than mislabelled; it is -1 unless the
    generations are shared with the trainer (shared_generations).
    """
    if index is None:
      edges = [(i, side) for i, parameter in enumerate(PARAMETERS)
               if parameter.name not in exclude
               for side in (LOWER, UPPER) if self._movable(i, side)]
      index, edge = edges[int(rng.integers(len(edges)))]
    generation = (int(self._generations[index][edge])
                  if self._shares_generations else -1)
    return Probe(self.sample_pinned(rng, index, edge), index, edge,
                 generation)

  def generation(self, index, edge):
    """How many times an edge has moved (or had its results dropped)."""
    return int(self._generations[index][edge])

  @property
  def generations(self):
    """The shared generations array (shared_generations), or None."""
    return self._shared_generations

  @property
  def recorded(self):
    """How many probe results have gone into tallies (record)."""
    return self._recorded

  def _movable(self, index, edge):
    """Whether an edge has room to move: outward short of the setting's
    limit, or inward while it is outside the start range (_move's bounds)."""
    start_low, start_high = self._start_range(index)
    low, high = self._ranges[index]
    if edge == LOWER:
      return low > self._minimum(index) or low < min(start_low, high)
    return high < self._maximum(index) or high > max(start_high, low)

  def sample_pinned(self, rng, index, edge):
    """Values with setting `index` at `edge` (LOWER or UPPER) of its range
    and the rest sampled as for training: a probe's scene, with the
    setting and edge picked at random by sample_probe or by hand
    (scripts/attack_vs_defence.py --scene adr:pin:...).

    Every value comes from one copy of the ranges: the trainer may move an
    edge while a worker samples, and the probe must test the edge it pins.
    """
    ranges = self.ranges()
    values = _uniform_values(ranges, rng)
    values[OPPONENT] = self._opponent(ranges, rng)
    values[PARAMETERS[index].name] = float(ranges[index][edge])
    return values

  def record(self, index, edge, success, feasible=True, generation=None):
    """Add one probe result at a setting's edge; move the edge when due.

    A result whose `generation` (the edge's when the probe was sampled,
    probe) is not the edge's current one tested an edge that has moved
    since: it is counted (metrics `adr/probes_dropped_stale`) and dropped.
    None or -1 (a probe sampled without shared generations) is never
    stale.  A probe whose race for the ball was infeasible (`feasible`
    False, see RACE) tested an easier scene than its pinned values
    describe: it is counted per edge (metrics `adr/probes_infeasible`) and
    otherwise dropped.

    When the edge's tally is full, the decision rule (see the module
    docstring) says outward, inward or stay.  An edge moves outward no
    further than the setting's limit and inward no further than its start
    range, so every run keeps practising the start scene.  Under the
    relative rule an edge that moves takes its next tally as its new
    reference, an edge blocked at a limit or the start range takes this
    tally, and any decision restarts the count of tallies without a gain.  Returns True when this
    result triggered a move.  A mirrored setting's probes at either edge go
    into one tally, and a decision moves both edges.
    """
    if (generation is not None and int(generation) >= 0 and
        int(generation) != int(self._generations[index][edge])):
      self._outdated += 1
      return False
    if not feasible:
      self._infeasible[index][edge] += 1
      return False
    self._recorded += 1
    if PARAMETERS[index].name != OPPONENT:
      self._baseline_window.append(float(success))
    # The generation and the race are the pinned edge's own; the tally is
    # the shared one.
    mirrored = index in self._mirrored
    if mirrored:
      edge = UPPER
    buffer = self._buffers[index][edge]
    buffer.append(float(success))
    if len(buffer) < self._buffer_size:
      return False
    successes, count = sum(buffer), len(buffer)
    buffer.clear()
    self._last_rates[index][edge] = successes / count
    if mirrored:
      self._last_rates[index][LOWER] = successes / count
    if self._rule == 'absolute':
      outward = self._absolute_decision(successes / count)
    elif self._rule == 'ratio':
      outward = self._ratio_decision(successes / count)
    else:
      outward = self._relative_decision(index, edge, successes, count)
    if outward is None:
      return False
    moved = self._move(index, edge, outward)
    if mirrored:
      self._move(index, LOWER, outward)
    if self._rule == 'relative':
      self._stale[index][edge] = 0
      self._reference[index][edge] = (None if moved else
                                      (successes, count))
    return moved

  def _absolute_decision(self, average):
    """True (outward), False (inward) or None, by the fixed thresholds."""
    if average >= self._high_threshold:
      return True
    if average <= self._low_threshold:
      return False
    return None

  def _ratio_decision(self, average):
    """True (outward), False (inward) or None, scaling thresholds with the
    current rolling baseline probe solvability rate."""
    if len(self._baseline_window) < self._buffer_size:
      return self._absolute_decision(average)
    base = sum(self._baseline_window) / len(self._baseline_window)
    expand = max(self._low_threshold,
                 min(self._high_threshold, self._high_ratio * base))
    shrink = min(self._low_threshold, self._low_ratio * base)
    if average >= expand:
      return True
    if average <= shrink:
      return False
    return None

  def _progress(self, index):
    """Normalized expansion progress in [0, 1] for setting `index`, or None
    if the setting has no room beyond its start range."""
    start_low, start_high = self._start_range(index)
    max_extra = ((self._maximum(index) - self._minimum(index)) -
                 (start_high - start_low))
    if max_extra <= 1e-9:
      return None
    low, high = self._ranges[index]
    return max(0.0, min(1.0, ((high - low) - (start_high - start_low)) /
                        max_extra))

  def _relative_decision(self, index, edge, successes, count):
    """True (outward), False (inward) or None: this tally against the
    edge's reference tally by a one-sided two-proportion z-test.

    Outward on a significant gain of at least min_improvement; inward on a
    significant decline, or (patience above 0) after `patience` tallies in
    a row without a significant gain; otherwise stay (a smaller significant
    gain restarts that count).  Without a reference (the first tally at a
    position) this one becomes the reference; otherwise the reference is
    left as it is (record replaces it after a decision).
    """
    reference = self._reference[index][edge]
    if reference is None:
      self._reference[index][edge] = (successes, count)
      return None
    old_successes, old_count = reference
    gain = successes / count - old_successes / old_count
    pooled = (successes + old_successes) / (count + old_count)
    spread = math.sqrt(pooled * (1.0 - pooled) *
                       (1.0 / count + 1.0 / old_count))
    z = gain / spread if spread > 0 else 0.0
    if z >= self._critical_z:
      if gain >= self._min_improvement:
        return True
      self._stale[index][edge] = 0
      return None
    if z <= -self._critical_z:
      return False
    self._stale[index][edge] += 1
    if self._patience and self._stale[index][edge] >= self._patience:
      return False
    return None

  def _move(self, index, edge, outward):
    """Move one edge a step; returns whether it actually moved.  A move
    starts the edge's next generation (after the range is written, so a
    worker that reads the new generation also reads the new range)."""
    parameter = PARAMETERS[index]
    if outward and self._max_lead > 0 and parameter.name != OPPONENT:
      own = self._progress(index)
      progresses = [
          p for i, param in enumerate(PARAMETERS)
          if param.name != OPPONENT
          for p in (self._progress(i),) if p is not None]
      if own is not None and progresses and (
          own - min(progresses) >= self._max_lead - 1e-9):
        return False
    start_low, start_high = self._start_range(index)
    low, high = self._ranges[index]
    # Moving in stops at the start range; an edge already inside it (set by
    # hand or loaded from an older run) stays put rather than jump out.
    if edge == UPPER:
      high = (min(self._maximum(index), high + parameter.step) if outward
              else max(low, min(high, start_high), high - parameter.step))
    else:
      low = (max(self._minimum(index), low - parameter.step) if outward
             else min(high, max(low, start_low), low + parameter.step))
    moved = (low, high) != tuple(self._ranges[index])
    self._ranges[index] = (low, high)
    if moved:
      self._generations[index][edge] += 1
    return moved

  def clear_probe_results(self):
    """Drop every edge's unfinished tally of probe results, and (relative
    rule) every reference tally and count of tallies without a gain.

    For when the probe defence changes (BotLadder): results against the old
    one say nothing about the new one, so each edge starts a fresh tally and
    its next full tally is only a reference.  Every edge also starts a new
    generation, so probes still running against the old defence are
    dropped when they finish rather than seeding the fresh tallies.
    """
    self._generations += 1
    for edges in self._buffers:
      for buffer in edges:
        buffer.clear()
    self._baseline_window.clear()
    self._reference = [[None, None] for _ in PARAMETERS]
    self._stale = [[0, 0] for _ in PARAMETERS]

  def entropy(self):
    """ADR entropy: mean log range width (nats per setting)."""
    widths = np.maximum(self._ranges[:, 1] - self._ranges[:, 0],
                        _ENTROPY_FLOOR)
    return float(np.mean(np.log(widths)))

  def metrics(self):
    """Both edges of every range and the entropy, as the trainer logs them
    (`adr/<setting>/low`, `adr/<setting>/high`, `adr/entropy`), and per edge
    the last full tally's success rate (`adr/<setting>/<edge>_rate`; NaN
    before the first) and the relative rule's count of tallies in a row
    without a significant gain (`.../<edge>_stale`).  Also the probe results
    counted into tallies so far (`adr/probes_recorded`), those dropped
    because their edge had moved since they were sampled
    (`adr/probes_dropped_stale`) and those dropped as infeasible, in all
    (`adr/probes_infeasible`) and per edge (`.../<edge>_infeasible`)."""
    metrics = {'adr/entropy': self.entropy(),
               'adr/probes_recorded': float(self._recorded),
               'adr/probes_dropped_stale': float(self._outdated),
               'adr/probes_infeasible': float(sum(map(sum, self._infeasible)))}
    if self._rule == 'ratio':
      metrics['adr/baseline_rate'] = (
          sum(self._baseline_window) / len(self._baseline_window)
          if self._baseline_window else math.nan)
    if self._opponents is not None:
      metrics['adr/opponent_snapshots'] = float(self._opponents.value)
    for i, (parameter, (low, high)) in enumerate(zip(PARAMETERS,
                                                     self._ranges)):
      metrics['adr/{}/low'.format(parameter.name)] = float(low)
      metrics['adr/{}/high'.format(parameter.name)] = float(high)
      for edge, name in ((LOWER, 'low'), (UPPER, 'high')):
        metrics['adr/{}/{}_rate'.format(parameter.name, name)] = float(
            self._last_rates[i][edge])
        metrics['adr/{}/{}_stale'.format(parameter.name, name)] = float(
            self._stale[i][edge])
        metrics['adr/{}/{}_infeasible'.format(parameter.name, name)] = float(
            self._infeasible[i][edge])
    return metrics

  def load_metrics(self, metrics):
    """Set every range from logged metrics (a training log's ADR line); a
    setting missing from an older log keeps its start range."""
    for parameter in PARAMETERS:
      start_low, start_high = parameter.start_range
      self.set_range(parameter.name,
                     metrics.get('adr/{}/low'.format(parameter.name),
                                 start_low),
                     metrics.get('adr/{}/high'.format(parameter.name),
                                 start_high))


def shared_bot_difficulty():
  """The bot's current difficulty in shared memory, starting at the easiest
  rung of BOT_LADDER: the trainer's BotLadder writes it, every env worker
  reads it when it starts a bot episode."""
  return multiprocessing.RawValue('d', BOT_LADDER[0])


class BotLadder:
  """Which built-in bot defends the ADR probes, and when to make it harder.

  ADR moves its edges by how often the attack scores against the probe
  defence, so that defence is the check every edge is judged by.  A defence
  that no longer costs the attack anything is a bad check: every edge
  passes and the ranges widen whatever the defence settings.  `check`
  measures the bot's bite, 1 - goals against the bot / goals against idle
  defenders on the same scenes (the run's current ADR ranges): 0 means the
  bot is no better than standing still.  After `toothless_checks` checks in
  a row with bite below `saturation_bite`, the ladder moves to the next
  difficulty of BOT_LADDER and writes it to `shared` for the env workers;
  the trainer then clears the probe tallies (clear_probe_results).  A check
  whose idle goal rate is zero or below `minimum_idle_rate` is too noisy to
  judge and changes nothing.  The ladder never steps back down.
  """

  def __init__(self, shared, levels=BOT_LADDER, saturation_bite=0.2,
               toothless_checks=2, minimum_idle_rate=0.15):
    if list(levels) != sorted(levels) or not levels:
      raise ValueError('levels must be non-empty and increasing')
    if toothless_checks < 1:
      raise ValueError('toothless_checks must be positive')
    self._shared = shared
    self._levels = tuple(float(level) for level in levels)
    self._saturation_bite = float(saturation_bite)
    self._needed = int(toothless_checks)
    self._minimum_idle_rate = float(minimum_idle_rate)
    self._level = 0
    self._toothless = 0
    self._shared.value = self._levels[0]

  @property
  def difficulty(self):
    return self._levels[self._level]

  def check(self, vs_bot, vs_idle):
    """Judge one check's goal rates; step up when the bot has saturated.

    Returns the metrics to log: `bot/difficulty` (after any step),
    `bot/level`, `bot/bite` (NaN when skipped), both goal rates, the count
    of toothless checks in a row and whether this check raised the bot.
    """
    bite = float('nan')
    raised = False
    if vs_idle > 0 and vs_idle >= self._minimum_idle_rate:
      bite = 1.0 - vs_bot / vs_idle
      self._toothless = self._toothless + 1 if (
          bite < self._saturation_bite) else 0
      if (self._toothless >= self._needed and
          self._level + 1 < len(self._levels)):
        self._level += 1
        self._toothless = 0
        self._shared.value = self.difficulty
        raised = True
    return {'bot/difficulty': self.difficulty,
            'bot/level': float(self._level),
            'bot/bite': bite,
            'bot/vs_bot': float(vs_bot),
            'bot/vs_idle': float(vs_idle),
            'bot/toothless_checks': float(self._toothless),
            'bot/raised': float(raised)}


def read_scene(config):
  """What the scenario built for the episode just reset into `config`: which
  side attacks, the direction each agent holds on the first step (0: none),
  whether the opening is a race for a still ball, and the race as requested
  and as built (RACE; None from a scenario that does not record it)."""
  values = config._values
  match = bool((values.get(VALUES) or {}).get(MATCH))
  attacking_left = values.get(ATTACKING_LEFT)
  if attacking_left is None:
    # A scenario that does not say: the ball starts in the attacked half.
    attacking_left = config.ScenarioConfig().ball_position[0] > 0
  return Scene(
      # A match's ball starts on the centre spot; the left team is its
      # reference side.
      attacking_left=match or bool(attacking_left),
      held_directions=np.asarray(values.get(HELD_DIRECTIONS, [0] * 22),
                                 dtype=np.int64),
      loose_ball=bool(values.get(LOOSE_BALL, False)),
      # A match has no race; the config may still hold the last scene's.
      race=None if match else values.get(RACE),
      match=match)
