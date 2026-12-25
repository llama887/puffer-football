"""The recurrent football policy, importable without the training loop.

Both the trainer and the environment workers need this network: the trainer
to learn it, the workers to run a frozen copy of it as the defending side
during evaluation and ADR probes.  Keeping it here avoids importing the whole
PPO loop (and PufferLib's trainer) inside every environment process.
"""

import contextlib
import copy
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import pufferlib.pytorch

import gfootball_engine as libgame

from gfootball.env import entity_kernels
from gfootball.env import entity_observation as entity
from gfootball.env import kick_hold

# The direction-score order added above 16 directions (FootballPolicy): one
# period per 22.5-degree sector between two of the 16 named directions.
SECTOR_ORDER = kick_hold.NAMED_DIRECTIONS


class RunningNormalizer(torch.nn.Module):
  """Per-feature running standardization of observations.

  simple115v2 is wildly unbalanced for this task: measured on the curriculum,
  the twenty-one other players' relative positions carry ~8x the magnitude and
  ~5x the variance of the ball's relative position, which is the one feature
  that actually matters.  Standardizing each feature puts them on equal footing
  so the first layer does not have to learn a 8x weight ratio to compensate.
  """

  def __init__(self, size, epsilon=1e-4, clip=10.0):
    super().__init__()
    self.clip = clip
    self.register_buffer('mean', torch.zeros(size))
    self.register_buffer('var', torch.ones(size))
    self.register_buffer('count', torch.full((), float(epsilon)))

  @torch.no_grad()
  def update(self, observations):
    """Chan et al. parallel variance update from one rollout."""
    batch = observations.reshape(-1, observations.shape[-1]).float()
    if batch.shape[0] < 2:
      return
    batch_count = batch.new_tensor(float(batch.shape[0]))
    batch_mean = batch.mean(0)
    batch_var = batch.var(0, unbiased=False)
    delta = batch_mean - self.mean
    total = self.count + batch_count
    combined = (self.var * self.count + batch_var * batch_count +
                delta.square() * self.count * batch_count / total)
    self.mean.copy_(self.mean + delta * batch_count / total)
    self.var.copy_(combined / total)
    self.count.copy_(total)

  def forward(self, observations):
    normalized = (observations - self.mean) * torch.rsqrt(self.var + 1e-8)
    return normalized.clamp(-self.clip, self.clip)


class EntityEncoder(torch.nn.Module):
  """Attention over the players, the ball and the context of an entity row.

  The flat MLP sees 22 players as fixed slots and has to learn the same
  relationship (am I closer to the ball than my marker, who is open, who is
  offside) once per slot.  Here every entity is embedded by one shared
  projection per kind, and two pre-norm self-attention layers let every
  token read every other present token, so a relationship learned for one
  player applies to all of them, and absent players are masked out of
  attention.  The result is the same for any order of the other players.

  Output: the context, ball and own-player tokens and the mean of the
  present player tokens, projected to `output_size` for the LSTM.  Its
  input is the normalized row, plus the raw row for the present flags
  (the normalizer would move them off 0/1).

  Size and precision are set by cost: a whole-rollout step is ~780k tokens
  per layer and memory-bound, and has to stay near the ~260 ms it takes to
  collect a rollout.  On an L40S one step takes 136 ms at width 64 in
  float32, 47 ms at width 32 with bfloat16 autocast on the GPU (28 ms with
  one layer).  The output returns to float32 for the LSTM; on the CPU
  (frozen opponents) everything stays float32.
  """

  def __init__(self, output_size, width=32, layers=2, heads=4):
    super().__init__()
    self.context = torch.nn.Linear(entity.CONTEXT_FEATURES, width)
    self.ball = torch.nn.Linear(entity.BALL_FEATURES, width)
    self.player = torch.nn.Linear(entity.PLAYER_FEATURES, width)
    # Layers are called one by one: nn.TransformerEncoder would turn the
    # padding mask into nested tensors, which a CUDA graph cannot capture.
    self.blocks = torch.nn.ModuleList(
        torch.nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=2 * width, dropout=0.0,
            batch_first=True, norm_first=True)
        for _ in range(layers))
    self.norm = torch.nn.LayerNorm(width)
    self.output = torch.nn.Sequential(
        pufferlib.pytorch.layer_init(torch.nn.Linear(4 * width, output_size)),
        torch.nn.ReLU(),
        torch.nn.LayerNorm(output_size))

  def forward(self, normalized, observations):
    with torch.autocast('cuda', dtype=torch.bfloat16,
                        enabled=normalized.is_cuda):
      return self._attend(normalized, observations).float()

  def _attend(self, normalized, observations):
    rows = normalized.shape[0]
    players = normalized[:, entity.PLAYERS_START:].reshape(
        rows, entity.PLAYERS, entity.PLAYER_FEATURES)
    tokens = torch.cat((
        self.context(normalized[:, :entity.CONTEXT_FEATURES])[:, None],
        self.ball(normalized[:, entity.CONTEXT_FEATURES:
                             entity.PLAYERS_START])[:, None],
        self.player(players)), dim=1)
    present = observations[:, entity.PLAYERS_START:].reshape(
        rows, entity.PLAYERS, entity.PLAYER_FEATURES)[
            ..., entity.PLAYER_FEATURE_INDEX['present']] > 0.5
    # The context and ball tokens are always there, so no row attends to
    # nothing.  True marks a key to ignore.
    ignore = torch.cat((present.new_zeros(rows, 2), ~present), dim=1)
    for block in self.blocks:
      tokens = block(tokens, src_key_padding_mask=ignore)
    tokens = self.norm(tokens)
    weights = present.unsqueeze(-1).to(tokens.dtype)
    pooled = ((tokens[:, 2:] * weights).sum(dim=1) /
              weights.sum(dim=1).clamp_min(1.0))
    return self.output(torch.cat(
        (tokens[:, 0], tokens[:, 1], tokens[:, 2], pooled), dim=-1))


class EntityEncoderV2(torch.nn.Module):
  """Entity attention directly on physical/geometric entity observations.

  Fixes three architectural pathologies of legacy EntityEncoder:
  1. Bypasses per-slot RunningNormalizer(364), which zeroed out constant-per-slot
     binary flags (teammate, is_self, present) and scrambled shared spatial
     coordinates by 3-4x across distance-sorted player slots.
  2. Adds learned entity-role embeddings (self, teammate GK/outfield, opponent
     GK/outfield) and exact true-aspect-ratio world bearings (to goal centre,
     both goal posts, goal mouth aperture, ball, and ball-to-goal line) while
     keeping the environment observation layout unchanged at 364 floats.
  3. Widens attention (default width=64) and pools teammates and opponents
     separately with both mean and max reductions (7 * width -> output_size).
  """

  _POST_Y = 0.044
  _PITCH_X = float(entity.PITCH_SIZE[0])
  _PITCH_Y = float(entity.PITCH_SIZE[1])

  def __init__(self, output_size, width=64, layers=2, heads=4):
    super().__init__()
    self.width = int(width)
    self.context = torch.nn.Linear(entity.CONTEXT_FEATURES + 8, width)
    self.ball = torch.nn.Linear(entity.BALL_FEATURES + 6, width)
    self.player = torch.nn.Linear(entity.PLAYER_FEATURES + 4, width)
    # 0=self, 1=teammate_gk, 2=teammate_outfield, 3=opponent_gk, 4=opponent_outfield
    self.role_embedding = torch.nn.Embedding(5, width)
    self.blocks = torch.nn.ModuleList(
        torch.nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=2 * width, dropout=0.0,
            batch_first=True, norm_first=True)
        for _ in range(layers))
    self.norm = torch.nn.LayerNorm(width)
    self.output = torch.nn.Sequential(
        pufferlib.pytorch.layer_init(torch.nn.Linear(7 * width, output_size)),
        torch.nn.ReLU(),
        torch.nn.LayerNorm(output_size))
    self._compiled = None
    self._use_compiled = False

  def forward(self, observations):
    if self._use_compiled:
      if observations.is_cuda and entity_kernels.supports(self):
        return entity_kernels.encode(self, observations)
      if self._compiled is None:
        self._compiled = torch.compile(self._encode, dynamic=False)
      return self._compiled(observations)
    return self._encode(observations)

  @contextlib.contextmanager
  def compiled(self, enabled=True):
    """Run the encoder on fused kernels inside this context.

    The network is memory-bound on a GPU: an activation is written and read
    back by every small kernel.  entity_kernels has the default shape written
    out in a few of them; any other goes through torch.compile, which fuses
    most.  Only fixed-shape callers that run the same batch size over and
    over (the PPO step, the acting graph) are worth the compile time, so it
    is not the default.
    """
    previous, self._use_compiled = self._use_compiled, bool(enabled)
    try:
      yield
    finally:
      self._use_compiled = previous

  def __deepcopy__(self, memo):
    """A copy that compiles for itself: compiled code reads the weights of
    the module it was made from."""
    compiled, self._compiled = self._compiled, None
    try:
      copied = self.__class__.__new__(self.__class__)
      memo[id(self)] = copied
      copied.__dict__.update(copy.deepcopy(self.__dict__, memo))
      return copied
    finally:
      self._compiled = compiled

  def _encode(self, observations):
    """Encoded rows in float32.  On a GPU the attention runs in bfloat16
    throughout (weights cast once, layer norms included): under autocast
    the layer norms and the residual stream stay float32, which costs twice
    the time in memory traffic and is not measurably more exact."""
    dtype = torch.bfloat16 if observations.is_cuda else torch.float32
    return self._attend(*self._build_features(observations),
                        dtype=dtype).float()

  def _build_features(self, observations):
    """Build clamped physical inputs + true-aspect-ratio bearings in float32."""
    rows = observations.shape[0]
    raw = observations.float()
    ctx = raw[:, :entity.CONTEXT_FEATURES].clamp(-10.0, 10.0)
    # steps_left is divided by 100 in entity_observation (range ~[0, 7]);
    # bring it to O(1) without modifying raw observations in place.
    steps_idx = entity.CONTEXT_FEATURE_INDEX['steps_left']
    ctx = torch.cat((
        ctx[:, :steps_idx],
        ctx[:, steps_idx:steps_idx + 1] * (1.0 / 3.0),
        ctx[:, steps_idx + 1:]), dim=-1)
    goal_idx = entity.CONTEXT_FEATURE_INDEX['attacked_goal']
    gx = raw[:, goal_idx] * self._PITCH_X
    gy = raw[:, goal_idx + 1] * self._PITCH_Y
    eps2 = 1e-8
    g_dist = torch.sqrt(gx * gx + gy * gy + eps2)
    g_ux, g_uy = gx / g_dist, gy / g_dist
    tp_y = gy + self._POST_Y
    bp_y = gy - self._POST_Y
    tp_d = torch.sqrt(gx * gx + tp_y * tp_y + eps2)
    bp_d = torch.sqrt(gx * gx + bp_y * bp_y + eps2)
    tp_ux, tp_uy = gx / tp_d, tp_y / tp_d
    bp_ux, bp_uy = gx / bp_d, bp_y / bp_d
    # Signed sine of the angular goal mouth width seen from self.
    goal_aperture = (bp_ux * tp_uy - bp_uy * tp_ux).clamp(-1.0, 1.0)
    ctx_in = torch.cat((
        ctx,
        torch.stack((g_dist.clamp(0.0, 3.0), g_ux, g_uy,
                     tp_ux, tp_uy, bp_ux, bp_uy, goal_aperture), dim=-1),
    ), dim=-1)

    ball = raw[:, entity.CONTEXT_FEATURES:entity.PLAYERS_START].clamp(-10.0, 10.0)
    b_ox = entity.BALL_FEATURE_INDEX['offset_x']
    bx = raw[:, entity.CONTEXT_FEATURES + b_ox] * self._PITCH_X
    by = raw[:, entity.CONTEXT_FEATURES + b_ox + 1] * self._PITCH_Y
    b_dist = torch.sqrt(bx * bx + by * by + eps2)
    b_ux, b_uy = bx / b_dist, by / b_dist
    bgx = gx - bx
    bgy = gy - by
    bg_dist = torch.sqrt(bgx * bgx + bgy * bgy + eps2)
    bg_ux, bg_uy = bgx / bg_dist, bgy / bg_dist
    ball_in = torch.cat((
        ball,
        torch.stack((b_dist.clamp(0.0, 3.0), b_ux, b_uy,
                     bg_dist.clamp(0.0, 3.0), bg_ux, bg_uy), dim=-1),
    ), dim=-1)

    players_raw = raw[:, entity.PLAYERS_START:].reshape(
        rows, entity.PLAYERS, entity.PLAYER_FEATURES)
    p_idx = entity.PLAYER_FEATURE_INDEX
    present = players_raw[..., p_idx['present']] > 0.5
    is_mate = players_raw[..., p_idx['teammate']] > 0.5
    is_self = players_raw[..., p_idx['is_self']] > 0.5
    is_gk = players_raw[..., p_idx['goalkeeper']] > 0.5
    px = players_raw[..., p_idx['offset_x']] * self._PITCH_X
    py = players_raw[..., p_idx['offset_y']] * self._PITCH_Y
    p_dist = torch.sqrt(px * px + py * py + eps2)
    p_ux, p_uy = px / p_dist, py / p_dist
    pbx = players_raw[..., p_idx['ball_offset_x']] * self._PITCH_X
    pby = players_raw[..., p_idx['ball_offset_y']] * self._PITCH_Y
    pb_dist = torch.sqrt(pbx * pbx + pby * pby + eps2)
    pb_ux, pb_uy = pbx / pb_dist, pby / pb_dist
    present_f = present.float().unsqueeze(-1)
    player_in = torch.cat((
        players_raw.clamp(-10.0, 10.0),
        torch.stack((p_ux, p_uy, pb_ux, pb_uy), dim=-1),
    ), dim=-1) * present_f

    role_id = torch.where(
        is_self, 0,
        torch.where(is_mate,
                    torch.where(is_gk, 1, 2),
                    torch.where(is_gk, 3, 4)))
    return ctx_in, ball_in, player_in, role_id, present, is_mate, is_self

  def _attend(self, ctx_in, ball_in, player_in, role_id, present, is_mate,
              is_self, dtype):
    """The pre-norm transformer over the tokens, written out.

    The same function of the same parameters as running self.blocks (whose
    modules hold them): two TransformerEncoderLayers with a padding mask.
    """
    def linear(module, values):
      return F.linear(values, module.weight.to(dtype), module.bias.to(dtype))

    def norm(module, values):
      return F.layer_norm(values, module.normalized_shape,
                          module.weight.to(dtype), module.bias.to(dtype),
                          module.eps)

    rows, width = ctx_in.shape[0], self.width
    count = 2 + present.shape[1]
    # The role embedding as one-hot inputs of the player projection: the
    # backward pass of a lookup scatters every token into five rows.
    roles = role_id.unsqueeze(-1) == torch.arange(
        self.role_embedding.num_embeddings, device=role_id.device)
    player_tokens = F.linear(
        torch.cat((player_in.to(dtype), roles.to(dtype)), dim=-1),
        torch.cat((self.player.weight,
                   self.role_embedding.weight.T), dim=1).to(dtype),
        self.player.bias.to(dtype)) * present.unsqueeze(-1).to(dtype)
    tokens = torch.cat((
        linear(self.context, ctx_in.to(dtype))[:, None],
        linear(self.ball, ball_in.to(dtype))[:, None],
        player_tokens), dim=1)
    # Added to the attention scores: absent players are never attended to.
    # The context and ball tokens are always there.
    attendable = torch.cat((present.new_ones(rows, 2), present), dim=1)
    ignore = torch.zeros(rows, 1, 1, count, dtype=dtype,
                         device=tokens.device).masked_fill(
                             ~attendable[:, None, None], float('-inf'))
    for block in self.blocks:
      attention = block.self_attn
      heads = attention.num_heads
      projected = F.linear(norm(block.norm1, tokens),
                           attention.in_proj_weight.to(dtype),
                           attention.in_proj_bias.to(dtype))
      query, key, value = projected.view(
          rows, count, 3, heads, width // heads).permute(
              2, 0, 3, 1, 4).unbind(0)
      scores = (torch.matmul(query, key.transpose(-1, -2)) *
                (width // heads) ** -0.5 + ignore)
      attended = torch.matmul(torch.softmax(scores, dim=-1), value)
      tokens = tokens + linear(attention.out_proj, attended.transpose(
          1, 2).reshape(rows, count, width))
      tokens = tokens + linear(block.linear2, F.relu(
          linear(block.linear1, norm(block.norm2, tokens))))
    tokens = norm(self.norm, tokens)
    p_tok = tokens[:, 2:]

    def masked_mean(mask):
      w = mask.unsqueeze(-1).to(dtype)
      return (p_tok * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def masked_max(mask):
      has_any = mask.any(dim=1, keepdim=True)
      values = p_tok.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
      return torch.where(has_any, values, torch.zeros_like(values))

    self_tok = masked_mean(present & is_self)
    mate_mask = present & is_mate & ~is_self
    opp_mask = present & ~is_mate
    pooled = torch.cat((
        tokens[:, 0], tokens[:, 1], self_tok,
        masked_mean(mate_mask), masked_max(mate_mask),
        masked_mean(opp_mask), masked_max(opp_mask)), dim=-1)
    return norm(self.output[2], F.relu(linear(self.output[0], pooled)))


def _piece_steps(done):
  """Each grid position's episode piece, its step within it, and the piece's
  rank by length (longest first); positions are segment * horizon + step."""
  segments, horizon = done.shape
  total = segments * horizon
  starts = done.bool().clone()
  starts[:, 0] = True
  starts = starts.flatten()
  positions = torch.arange(total, device=done.device)
  piece = starts.long().cumsum(0) - 1
  piece_start = torch.cummax(
      torch.where(starts, positions, torch.zeros_like(positions)), 0).values
  step_in_piece = positions - piece_start
  lengths = torch.bincount(piece, minlength=total)
  rank = torch.empty_like(lengths)
  rank[torch.argsort(-lengths, stable=True)] = positions
  return step_in_piece, rank[piece]


def episode_batch_sizes(done):
  """How many episode pieces are still running at each step, on the CPU.

  The packed-sequence batch sizes episode_pieces needs for `done`; reading
  them is a host sync.  A caller that keeps a fixed layout checks these fit
  its capacity before calling episode_pieces with that capacity.
  """
  step_in_piece, _ = _piece_steps(done)
  return torch.bincount(step_in_piece, minlength=done.shape[1]).cpu()


def episode_pieces(done, batch_sizes=None):
  """Reorder a (segments, horizon) window into packed episode pieces.

  A training window holds several episodes whenever an episode ends inside
  it, and memory restarts from zero at each end (done[:, t] clears it before
  step t, as in the rollout).  Cutting every segment at its episode ends
  gives variable-length pieces that each start from zero memory, which is
  exactly what cuDNN's packed-sequence LSTM runs in one call.

  `batch_sizes` (CPU, one count per step, non-increasing) is the packed
  layout's number of slots per step; by default exactly
  episode_batch_sizes(done), which costs a host sync.  A larger capacity
  (every step at least what `done` needs) gives the same result: spare slots
  read the zero row FootballPolicy.forward appends and their outputs are
  never read, and packed sequences never mix.  A fixed capacity lets a
  captured CUDA graph serve many rollouts, and needs no sync here.

  Returns `order`, for each packed row the grid position it reads (the
  zero row, index segments * horizon, for spare slots); `inverse`, the
  packed row of each grid position; and `batch_sizes`.
  """
  segments, horizon = done.shape
  total = segments * horizon
  step_in_piece, rank = _piece_steps(done)
  if batch_sizes is None:
    batch_sizes = torch.bincount(step_in_piece, minlength=horizon).cpu()
    batch_sizes = batch_sizes[batch_sizes > 0]
  capacity = batch_sizes.to(done.device)
  first_slot = torch.cumsum(capacity, 0) - capacity
  inverse = first_slot[step_in_piece] + rank
  order = torch.full((int(batch_sizes.sum()),), total, dtype=torch.long,
                     device=done.device)
  order[inverse] = torch.arange(total, device=done.device)
  return order, inverse, batch_sizes


class FootballPolicy(torch.nn.Module):
  """Shared trunk into an LSTM, then an actor head and a value head.

  The trunk is `network`: 'mlp', two dense layers over the whole row (any
  observation), or 'transformer', EntityEncoder's attention over the
  players and ball (entity observations only).  The recurrence is one
  nn.LSTM layer.  Acting advances it one step at a time with the fused LSTM
  cell (forward_eval); training runs whole windows through cuDNN as packed
  episode pieces (forward).  Both use the same weights and give the same
  numbers.

  The actor head follows the env's kick_hold.ActionLayout (read from its
  action count).  A flat layout gets one score per action (`actor`).  A
  factored one, whose actions are (direction, button) pairs, gets a
  direction score (`actor_direction`) and a button score (`actor_button`),
  and a pair's logit is their sum: the joint softmax over action_count
  actions is then exactly two independent choices, so sampling, log-probs
  and the KL terms work on it unchanged.  With `direction_harmonics` M > 0
  the scores of the directions themselves (keep and release are scored on
  their own) are a Fourier series of order M over the direction angles,
  so neighbouring directions share weights; 0 scores each direction
  freely.  With more than 16 directions the series also has the order-16
  term (SECTOR_ORDER), whose period is the 22.5 degrees between two of the
  16 named directions: it scores where a direction sits between them the
  same way all round, so the policy can aim a kick between two of them
  without the low orders having to peak sharply.  Either way the logits
  come out as one row of action_count.
  """

  is_continuous = False

  def __init__(self, env, hidden_size=256, network='mlp',
               direction_harmonics=0, entity_width=64, carry_memory=False):
    super().__init__()
    observation_size = int(np.prod(env.single_observation_space.shape))
    self.hidden_size = hidden_size
    self.network = network
    self.entity_width = int(entity_width)
    self.freeze_inactive_rnn = network == 'entity'
    self.normalizer = RunningNormalizer(observation_size)
    if network == 'entity':
      if observation_size != entity.SIZE:
        raise ValueError('the entity encoder reads entity observations '
                         '({} features), got {}'.format(
                             entity.SIZE, observation_size))
      self.encoder = EntityEncoderV2(hidden_size, width=self.entity_width)
      self.register_buffer('memory_carried',
                           torch.tensor(int(bool(carry_memory))))
    elif network == 'transformer':
      if observation_size != entity.SIZE:
        raise ValueError('the transformer reads entity observations '
                         '({} features), got {}'.format(
                             entity.SIZE, observation_size))
      self.encoder = EntityEncoder(hidden_size)
    elif network == 'mlp':
      self.encoder = torch.nn.Sequential(
          pufferlib.pytorch.layer_init(
              torch.nn.Linear(observation_size, hidden_size)),
          torch.nn.ReLU(),
          pufferlib.pytorch.layer_init(
              torch.nn.Linear(hidden_size, hidden_size)),
          torch.nn.ReLU(),
          torch.nn.LayerNorm(hidden_size),
      )
    else:
      raise ValueError("network must be 'mlp', 'transformer' or 'entity'")
    self.rnn = torch.nn.LSTM(hidden_size, hidden_size)
    for name, parameter in self.rnn.named_parameters():
      if 'bias' in name:
        torch.nn.init.constant_(parameter, 0)
      else:
        torch.nn.init.orthogonal_(parameter, 1.0)
    self.action_count = int(env.single_action_space.n)
    layout = kick_hold.layout(self.action_count)
    self.factored = layout.factored
    direction_harmonics = int(direction_harmonics)
    if direction_harmonics and not self.factored:
      raise ValueError('direction harmonics need factored actions')
    if not 0 <= 2 * direction_harmonics < layout.directions:
      raise ValueError('direction harmonics must be in [0, {})'.format(
          layout.directions // 2))
    if self.factored:
      # Saved with the weights, so a snapshot rebuilds its own head.
      self.register_buffer('factored_action_count',
                           torch.tensor(self.action_count))
      self.register_buffer('direction_harmonics',
                           torch.tensor(direction_harmonics))
      angles = torch.as_tensor(kick_hold.direction_angles(layout.directions),
                               dtype=torch.float32)
      orders = list(range(1, direction_harmonics + 1))
      if (direction_harmonics and
          layout.directions > kick_hold.NAMED_DIRECTIONS and
          SECTOR_ORDER not in orders):
        orders.append(SECTOR_ORDER)
      # (directions, 2 * orders + 1): 1, cos(m a), sin(m a) for each order.
      basis = [torch.ones_like(angles)] + [
          function(order * angles)
          for order in orders
          for function in (torch.cos, torch.sin)]
      self.register_buffer('direction_basis', torch.stack(basis, -1),
                           persistent=False)
      # keep and release, then one score per direction or per coefficient.
      direction_scores = 2 + (len(basis) if direction_harmonics
                              else layout.directions)
      self.actor_direction = pufferlib.pytorch.layer_init(
          torch.nn.Linear(hidden_size, direction_scores), std=0.01)
      self.button_count = len(
          kick_hold.button_choice_names(layout.power_kicks))
      self.actor_button = pufferlib.pytorch.layer_init(
          torch.nn.Linear(hidden_size, self.button_count), std=0.01)
    else:
      self.actor = pufferlib.pytorch.layer_init(
          torch.nn.Linear(hidden_size, self.action_count), std=0.01)
    self.critic = pufferlib.pytorch.layer_init(
        torch.nn.Linear(hidden_size, 1), std=1.0)

  def compiled_encoder(self, enabled=True):
    """Context in which the entity encoder runs compiled (EntityEncoderV2);
    does nothing for the other networks."""
    if self.network != 'entity':
      return contextlib.nullcontext()
    return self.encoder.compiled(enabled)

  def _recurrent_state(self, state, rows, reference):
    hidden = state.get('lstm_h')
    cell = state.get('lstm_c')
    if hidden is None or cell is None:
      hidden = reference.new_zeros(rows, self.hidden_size, dtype=torch.float32)
      cell = torch.zeros_like(hidden)
    return hidden.float(), cell.float()

  @staticmethod
  def _reset_finished(hidden, cell, done):
    """Zero the recurrent state of any row whose episode just ended."""
    if done is None:
      return hidden, cell
    keep = (~done.bool()).to(hidden.dtype).unsqueeze(-1)
    return hidden * keep, cell * keep

  def reset_flags(self, observations, done):
    """Step-level memory-reset flags matching forward_eval.

    With freeze_inactive_rnn (network='entity'), zeroed warmup/inactive rows
    do not advance LSTM state, so the first active step after an inactive row
    starts from zero memory just as forward_eval keeps zero across the warmup.
    """
    done_bool = done.bool()
    if not self.freeze_inactive_rnn:
      return done_bool
    inactive = observations.flatten(2).abs().sum(dim=-1) == 0
    prev_inactive = torch.zeros_like(inactive)
    prev_inactive[:, 1:] = inactive[:, :-1]
    return done_bool | prev_inactive

  def split_choices(self, scores):
    """The scores of each choice an action is made of, from the scores
    forward returns with state['choices']: directions and buttons, or for a
    flat head the actions themselves."""
    if not self.factored:
      return (scores,)
    return scores.split((scores.shape[-1] - self.button_count,
                         self.button_count), dim=-1)

  def split_actions(self, actions):
    """The choices that make up each action, in split_choices' order."""
    if not self.factored:
      return (actions,)
    return (torch.div(actions, self.button_count, rounding_mode='floor'),
            actions % self.button_count)

  @property
  def choice_count(self):
    """How many scores split_choices splits: action_count for a flat head."""
    return (self.action_count // self.button_count + self.button_count
            if self.factored else self.action_count)

  def _actor(self, hidden, choices=False):
    """Logits over every action (action_count): the flat head's, or for a
    factored head the direction score plus the button score of every pair,
    in kick_hold's pair order (direction * buttons + button).  With `choices`
    a factored head's direction scores followed by its button scores
    instead: the same distribution in far fewer numbers."""
    if not self.factored:
      return self.actor(hidden)
    direction = self.actor_direction(hidden)
    if self.direction_basis.shape[1] > 1:
      direction = torch.cat(
          (direction[..., :2], direction[..., 2:] @ self.direction_basis.T),
          dim=-1)
    button = self.actor_button(hidden)
    if choices:
      return torch.cat((direction, button), dim=-1)
    return (direction.unsqueeze(-1) + button.unsqueeze(-2)).flatten(-2)

  def heads(self):
    """(weight, bias) of a single linear layer that gives the scores of
    split_choices and, last, the value."""
    layers = [(self.critic.weight, self.critic.bias)]
    if self.factored:
      layers.insert(0, (self.actor_button.weight, self.actor_button.bias))
      weight, bias = self.actor_direction.weight, self.actor_direction.bias
      basis = self.direction_basis
      if basis.shape[1] > 1:
        weight = torch.cat((weight[:2], basis @ weight[2:]))
        bias = torch.cat((bias[:2], basis @ bias[2:]))
      layers.insert(0, (weight, bias))
    else:
      layers.insert(0, (self.actor.weight, self.actor.bias))
    return tuple(torch.cat(parts) for parts in zip(*layers))

  def _encode(self, observations):
    """Trunk features of flat (rows, features) observations."""
    if self.network == 'entity':
      return self.encoder(observations)
    normalized = self.normalizer(observations)
    if self.network == 'transformer':
      return self.encoder(normalized, observations)
    return self.encoder(normalized)

  def forward_eval(self, observations, state):
    """Advance one environment step for every agent row.

    Used for acting (the trainer's collector, evaluation, frozen defenders),
    where each row carries its own memory in `state` from step to step.
    With state['choices'] the scores are those of split_choices.
    torch.lstm_cell is the fused kernel LSTMCell runs, so a CUDA graph of
    this step captures cleanly.
    """
    observations = observations.float()
    hidden, cell = self._recurrent_state(
        state, observations.shape[0], observations)
    hidden, cell = self._reset_finished(hidden, cell, state.get('done'))
    encoded = self._encode(observations)
    new_hidden, new_cell = torch.lstm_cell(
        encoded, (hidden, cell), self.rnn.weight_ih_l0, self.rnn.weight_hh_l0,
        self.rnn.bias_ih_l0, self.rnn.bias_hh_l0)
    if self.freeze_inactive_rnn:
      inactive = observations.abs().sum(dim=-1, keepdim=True) == 0
      hidden = torch.where(inactive, hidden, new_hidden)
      cell = torch.where(inactive, cell, new_cell)
    else:
      hidden, cell = new_hidden, new_cell
    state['lstm_h'] = hidden
    state['lstm_c'] = cell
    return (self._actor(hidden, state.get('choices', False)),
            self.critic(hidden).squeeze(-1))

  def forward(self, observations, state=None):
    """Backprop through time over (segments, horizon) training windows.

    Every window starts from zero memory unless state['lstm_h'] and
    ['lstm_c'] give each window's starting memory (one row per window, the
    actor's memory when its segment began, for rollouts that carry memory
    across segments).  Memory clears wherever state['done'] marks an episode
    start, so only the piece that opens a window reads the starting memory,
    and a window whose first step starts an episode begins from zero.  The
    window is cut into episode pieces (episode_pieces) and run as one packed
    cuDNN LSTM call instead of a Python loop of `horizon` small cell
    kernels; the result equals stepping forward_eval through the window.  A
    caller that runs the same windows repeatedly passes
    state['episode_pieces'] (the episode_pieces of its done flags) to skip
    recomputing the layout and its host sync; with starting memory it still
    passes 'done' too, which is then only read for each window's first step.
    With state['choices'] the scores are those of split_choices.
    """
    if observations.dim() == 2:
      return self.forward_eval(observations, dict(state or {}))
    state = dict(state or {})
    segments, horizon = observations.shape[:2]
    encoded = self._encode(
        observations.float().reshape(segments * horizon, -1))
    done = state.get('done')
    pieces = state.get('episode_pieces')
    if pieces is None:
      if done is None:
        done = encoded.new_zeros(segments, horizon)
      pieces = episode_pieces(self.reset_flags(observations, done))
    starting_hidden = state.get('lstm_h')
    starting_cell = state.get('lstm_c')
    if starting_hidden is not None:
      if done is None:
        raise ValueError("starting memory needs state['done'] to clear the "
                         'windows that open on an episode start')
      starting_hidden, starting_cell = self._reset_finished(
          starting_hidden, starting_cell, done[:, 0])
    order, inverse, batch_sizes = pieces
    # One zero row for the spare slots of a padded layout to read.
    padded = torch.cat((encoded, encoded.new_zeros(1, encoded.shape[1])))
    memory = None
    if starting_hidden is not None:
      # The first batch_sizes[0] packed rows are every piece's first step, in
      # piece order, which is the order nn.LSTM reads initial states in.  A
      # piece opens its window iff its first step is a window's step 0.
      first = order[:int(batch_sizes[0])]
      opens_window = ((first % horizon == 0) &
                      (first < segments * horizon)).unsqueeze(-1)
      window = torch.where(opens_window.squeeze(-1),
                           torch.div(first, horizon, rounding_mode='floor'), 0)
      memory = tuple(
          (start.index_select(0, window) * opens_window).to(
              padded.dtype).unsqueeze(0)
          for start in (starting_hidden, starting_cell))
    packed, _ = self.rnn(torch.nn.utils.rnn.PackedSequence(
        padded.index_select(0, order), batch_sizes), memory)
    hidden = packed.data.index_select(0, inverse)
    return (self._actor(hidden, state.get('choices', False)),
            self.critic(hidden).view(segments, horizon))


# Checkpoints before the packed cuDNN forward held the recurrence as an
# LSTMCell named `cell`.  nn.LSTM keeps exactly those tensors in the same
# gate order under rnn.*_l0, so those checkpoints load after a key rename.
_LSTM_CELL_KEYS = {
    'cell.weight_ih': 'rnn.weight_ih_l0',
    'cell.weight_hh': 'rnn.weight_hh_l0',
    'cell.bias_ih': 'rnn.bias_ih_l0',
    'cell.bias_hh': 'rnn.bias_hh_l0',
}


def upgrade_state_dict(state_dict):
  """Rename an LSTMCell-era checkpoint onto this policy's nn.LSTM names."""
  if 'cell.weight_hh' not in state_dict:
    return state_dict
  return {_LSTM_CELL_KEYS.get(key, key): value
          for key, value in state_dict.items()}


def hidden_size_from_state_dict(state_dict):
  """Recover the LSTM width so a checkpoint loads without its command line."""
  return int(upgrade_state_dict(state_dict)['rnn.weight_hh_l0'].shape[1])


def network_from_state_dict(state_dict):
  """Recover the trunk ('mlp', 'transformer' or 'entity') from a checkpoint."""
  if 'encoder.role_embedding.weight' in state_dict:
    return 'entity'
  if any(key.startswith('encoder.blocks.') for key in state_dict):
    return 'transformer'
  return 'mlp'


def save_policy_snapshot(policy, path):
  """Write a CPU copy of the weights that any process can load.

  The file is written beside `path` and renamed over it, so env workers
  that reload a snapshot while the trainer replaces it (the ADR probe
  defence) never read a half-written file.
  """
  partial = '{}.tmp{}'.format(path, os.getpid())
  torch.save({key: value.detach().cpu()
              for key, value in policy.state_dict().items()}, partial)
  os.replace(partial, path)


def action_count_from_state_dict(state_dict):
  """How many actions a checkpoint's head chooses among: a factored head
  saves it, a flat head has one actor row per action."""
  if 'factored_action_count' in state_dict:
    return int(state_dict['factored_action_count'])
  return int(state_dict['actor.weight'].shape[0])


def snapshot_action_layout(path):
  """The kick_hold.ActionLayout of a snapshot's action head.  A
  16-direction snapshot plays the engine's 'directions16' action set, so it
  needs an engine built with them."""
  state_dict = torch.load(path, map_location='cpu', weights_only=True)
  return kick_hold.layout(action_count_from_state_dict(state_dict))


def snapshot_memory_window(path, default=32):
  """The memory window a snapshot was trained with: None if it recorded
  memory_carried=1 (whole-episode carried LSTM state), else `default`."""
  if path in ('random', 'idle') or str(path).startswith('bot:'):
    return default
  state_dict = torch.load(path, map_location='cpu', weights_only=True)
  return None if int(state_dict.get('memory_carried', 0)) else default


def load_frozen_policy(path, env):
  """Load a snapshot for inference only, on the CPU, single threaded."""
  state_dict = torch.load(path, map_location='cpu', weights_only=True)
  # Built for the observation the snapshot was trained on, which can differ
  # from `env`'s (a simple115 opponent in an entity-observation match).
  # Its action head too: 19 default actions, more with power kicks or 16
  # directions, or factored pairs with their direction harmonics
  # (kick_hold.layout).
  actions = (action_count_from_state_dict(state_dict)
             if 'actor.weight' in state_dict or
             'factored_action_count' in state_dict
             else env.single_action_space.n)
  spaces = SimpleNamespace(
      single_observation_space=SimpleNamespace(
          shape=tuple(state_dict['normalizer.mean'].shape)),
      single_action_space=SimpleNamespace(n=actions))
  network = network_from_state_dict(state_dict)
  entity_width = (int(state_dict['encoder.role_embedding.weight'].shape[1])
                  if network == 'entity' else 64)
  carry_memory = bool(int(state_dict.get('memory_carried', 0)))
  policy = FootballPolicy(
      spaces, hidden_size=hidden_size_from_state_dict(state_dict),
      network=network,
      direction_harmonics=int(state_dict.get('direction_harmonics', 0)),
      entity_width=entity_width, carry_memory=carry_memory)
  policy.load_state_dict(upgrade_state_dict(state_dict))
  policy.eval()
  for parameter in policy.parameters():
    parameter.requires_grad_(False)
  return policy


class PolicyPlayer:
  """Plays a recurrent policy for `matches` matches of `rows` agent rows,
  with the memory and sampling it is replayed with everywhere outside the
  training collector.

  Memory: every row keeps its LSTM state; a match's rows restart from zero
  every `memory_window` of that match's own steps, the way training restarts
  memory at every rollout segment regardless of episode ends (None: never,
  for a policy trained with carried memory), on rows the caller marks done
  (the env reset them), and when the caller clears a match (an episode
  start).  Sampling: argmax(logits + Gumbel noise) with the noise keyed on
  (seed, match, that match's step), so a match gets the same actions
  whichever other matches share its batch and in whatever order they report.
  Players that may meet the same (seed, match, step), like an evaluated
  policy and its pool's frozen defence, take different `stream` tags so
  their noise stays independent.
  """

  def __init__(self, policy, matches, rows, memory_window, seed,
               device='cpu', stream=0):
    if memory_window is not None and memory_window < 1:
      raise ValueError('memory_window must be positive or None')
    self.policy = policy
    self._rows = int(rows)
    self._memory_window = memory_window
    self._device = device
    self._stream = int(stream)
    self._hidden = torch.zeros(int(matches) * self._rows, policy.hidden_size,
                               device=device)
    self._cell = torch.zeros_like(self._hidden)
    self._steps = np.zeros(int(matches), dtype=np.int64)
    self.reset(seed)

  def reset(self, seed):
    """Restart the sampling stream from `seed`, every clock and all memory."""
    self._seed = int(seed)
    self._steps[:] = 0
    self._hidden.zero_()
    self._cell.zero_()

  def clear(self, match):
    """Start one match's rows from zero memory (its episode starts)."""
    rows = slice(match * self._rows, (match + 1) * self._rows)
    self._hidden[rows] = 0
    self._cell[rows] = 0

  def act(self, observations, match_ids, done=None):
    """Actions and logits for the rows of `match_ids`, in that order.

    `observations` holds `rows` rows per listed match; `done` (optional,
    one flag per row) marks rows whose episode has just been reset.
    """
    match_ids = np.asarray(match_ids, dtype=np.int64)
    if self._memory_window is not None:
      for match in match_ids[self._steps[match_ids] %
                             self._memory_window == 0]:
        self.clear(int(match))
    index = torch.as_tensor(
        (match_ids[:, None] * self._rows + np.arange(self._rows)).ravel(),
        device=self._device)
    state = {'lstm_h': self._hidden[index], 'lstm_c': self._cell[index],
             'done': (None if done is None else
                      torch.as_tensor(np.asarray(done), device=self._device))}
    with torch.no_grad():
      logits, _ = self.policy.forward_eval(
          torch.as_tensor(observations, device=self._device), state)
      self._hidden[index] = state['lstm_h']
      self._cell[index] = state['lstm_c']
      noise = np.empty((len(match_ids), self._rows, logits.shape[-1]),
                       dtype=np.float32)
      for position, match in enumerate(match_ids):
        key = (self._seed, int(match), int(self._steps[match]))
        if self._stream:
          key += (self._stream,)
        uniform = np.random.default_rng(key).random(noise.shape[1:])
        noise[position] = -np.log(-np.log(
            np.clip(uniform, 1e-12, 1 - 1e-12)))
      actions = (logits.float() + torch.as_tensor(
          noise.reshape(-1, logits.shape[-1]), device=self._device)).argmax(
              dim=-1)
    self._steps[match_ids] += 1
    return actions, logits


def entity_network(state_dict):
  """An unloaded libgame.EntityPolicy (src/entity_policy.hpp) of a policy's
  sizes, or None where it cannot act for that policy: it needs a CPU with a
  matrix unit, the default entity encoder and freely scored factored
  actions."""
  if (network_from_state_dict(state_dict) != 'entity' or
      'factored_action_count' not in state_dict or
      int(state_dict.get('direction_harmonics', 0)) or
      state_dict['encoder.role_embedding.weight'].shape[1] != 64 or
      hidden_size_from_state_dict(state_dict) % 32 or
      not hasattr(libgame, 'EntityPolicy') or
      not libgame.entity_policy_supported()):
    return None
  layers = len({key.split('.')[2] for key in state_dict
                if key.startswith('encoder.blocks.')})
  return libgame.EntityPolicy(
      layers, hidden_size_from_state_dict(state_dict),
      len(state_dict['actor_direction.bias']),
      len(state_dict['actor_button.bias']))


def load_entity_network(network, named_arrays):
  """Give an EntityPolicy its parameters, (name, flat float32 array) pairs
  named as in the state_dict; what it has no use for is skipped."""
  for name, values in named_arrays:
    if (name.startswith(('encoder.', 'rnn.', 'actor_', 'critic.')) and
        not network.load(name, values)):
      raise ValueError('unexpected parameter {}'.format(name))


class EntityPlayer:
  """A frozen entity-encoder snapshot playing one side of one match on the
  engine's own CPU implementation (entity_network).

  Env workers play every probe episode's frozen side.  This does what a
  PolicyPlayer of one match does (memory, memory window, seeded sampling) in
  about a tenth of the time.  Its scores differ from PyTorch's float32 ones
  by bfloat16 rounding, like the trainer's own acting on the GPU, and its
  noise is another stream: a direction and a button are drawn on their own,
  which is the same distribution as one draw among all pairs.
  """

  def __init__(self, network, state_dict, rows, memory_window, seed,
               stream=0):
    if memory_window is not None and memory_window < 1:
      raise ValueError('memory_window must be positive or None')
    self.observation_size = int(state_dict['normalizer.mean'].numel())
    self.action_count = action_count_from_state_dict(state_dict)
    self._rows = int(rows)
    self._memory_window = memory_window
    self._stream = int(stream)
    self._network = network
    load_entity_network(network, (
        (name, np.ascontiguousarray(value.numpy(), np.float32).reshape(-1))
        for name, value in state_dict.items() if value.is_floating_point()))
    if not network.finish():
      raise ValueError('the snapshot misses parameters')
    self._hidden = np.zeros(
        self._rows * hidden_size_from_state_dict(state_dict), np.float32)
    self._cell = np.zeros_like(self._hidden)
    self._restart = np.zeros(self._rows, dtype=bool)
    # The rest of what the network reports, for a learner; not used here.
    choices = (len(state_dict['actor_direction.bias']) +
               len(state_dict['actor_button.bias']))
    self._log_probabilities = np.empty(self._rows * choices, np.float32)
    self._logprobs = np.empty(self._rows, np.float32)
    self._values = np.empty(self._rows, np.float32)
    self.reset(seed)

  def reset(self, seed):
    """Restart the sampling stream from `seed`, the clock and all memory."""
    self._rng = np.random.default_rng((int(seed), self._stream))
    self._steps = 0
    self.clear()

  def clear(self, match=0):
    """Start from zero memory (an episode starts)."""
    self._hidden.fill(0)
    self._cell.fill(0)

  def act(self, observations):
    """Actions for the side's rows."""
    if (self._memory_window is not None and
        self._steps % self._memory_window == 0):
      self.clear()
    self._steps += 1
    actions = np.empty(self._rows, dtype=np.int32)
    self._network.act(
        np.ascontiguousarray(observations, np.float32).reshape(-1),
        self._rows, self._restart, self._hidden, self._cell,
        self._rng.random(2 * self._rows), actions, self._log_probabilities,
        self._logprobs, self._values)
    return actions
