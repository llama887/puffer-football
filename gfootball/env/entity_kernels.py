"""EntityEncoderV2 written out as a few GPU kernels, forward and backward.

The encoder is a small network over very many tokens (~1.5M per epoch), so on
a GPU its cost is reading and writing activations, not arithmetic: run
operator by operator, even compiled, it spends its time streaming tens of
megabytes per kernel.  This version computes the same function of the same
parameters without that traffic: each residual branch of a layer (layer norm,
then attention or the feed-forward layers, matrix products included) is one
kernel that takes a few rows of tokens at a time through all of it in
registers and shared memory (layer_kernels.cu).  Between the forward and the
backward pass only the tokens that enter each branch are kept; the backward
kernels work out the other activations again.  What comes before and after
the layers is ordinary bfloat16 matrix products with a kernel for everything
between two of them (entity_kernels.cu).

Precision is that of autocast: activations and the terms of matrix products
are bfloat16, sums are float32.

`encode(encoder, observations)` is EntityEncoderV2._encode for CUDA rows and
is differentiable with respect to the parameters (not the observations).  The
kernels are compiled once per process with NVRTC, which ships with PyTorch.
"""

import os
import threading

import torch

from gfootball.env import entity_observation as entity

TOKENS = 2 + entity.PLAYERS
WIDTH = 64
HEADS = 4
CONTEXT_INPUTS = entity.CONTEXT_FEATURES + 8
BALL_INPUTS = entity.BALL_FEATURES + 6
ROLES = 5
PLAYER_INPUTS = entity.PLAYER_FEATURES + 4 + ROLES
OUTPUT = 256
# Rows whose layer norm and bias gradients a warp of a backward kernel adds up.
_ROWS_PER_WARP = 4
# Of layer_kernels.cu: rows a thread block works on at once, its threads, and
# the shared memory of a backward pass through attention (AttentionRoom).
_GROUP = 2
_LANES = 32
_BRANCH_WARPS = 8
_BRANCH_THREADS = _BRANCH_WARPS * _LANES
_ATTENTION_ROOM = 2 * (10 * _GROUP * TOKENS * WIDTH + 8 * TOKENS * 32 +
                       8 * WIDTH)

_KERNELS = ('features', 'embed', 'pool', 'pool_backward', 'embed_backward',
            'finish', 'finish_backward', 'attention', 'attention_backward',
            'feed_forward', 'feed_forward_backward', 'add_parts')


class _Kernels:
  """The compiled kernels on one device."""

  _compiled = {}
  _lock = threading.Lock()

  @classmethod
  def get(cls):
    key = torch.cuda.current_device()
    with cls._lock:
      if key not in cls._compiled:
        cls._compiled[key] = cls()
      return cls._compiled[key]

  def __init__(self):
    from torch.cuda import _utils
    # Warps per thread block.
    self.warps = 2
    # Activations are read and written in 16-byte groups of eight.
    assert CONTEXT_INPUTS % 8 == BALL_INPUTS % 8 == PLAYER_INPUTS % 8 == 0
    context, ball = entity.CONTEXT_FEATURE_INDEX, entity.BALL_FEATURE_INDEX
    player = entity.PLAYER_FEATURE_INDEX
    defines = {
        'TOKENS': TOKENS, 'HEADS': HEADS, 'OUT': OUTPUT,
        'ROWS_PER_WARP': _ROWS_PER_WARP, 'ROW': entity.SIZE,
        'CONTEXT': entity.CONTEXT_FEATURES, 'CONTEXT_IN': CONTEXT_INPUTS,
        'BALL': entity.BALL_FEATURES, 'BALL_IN': BALL_INPUTS,
        'PLAYER': entity.PLAYER_FEATURES, 'PLAYER_IN': PLAYER_INPUTS,
        'STEPS_LEFT': context['steps_left'], 'GOAL': context['attacked_goal'],
        'BALL_X': ball['offset_x'], 'PRESENT': player['present'],
        'TEAMMATE': player['teammate'], 'IS_SELF': player['is_self'],
        'GOALKEEPER': player['goalkeeper'], 'OFFSET_X': player['offset_x'],
        'OFFSET_Y': player['offset_y'],
        'BALL_OFFSET_X': player['ball_offset_x'],
        'BALL_OFFSET_Y': player['ball_offset_y'],
        'PITCH_X': '((float){:.9g})'.format(float(entity.PITCH_SIZE[0])),
        'PITCH_Y': '((float){:.9g})'.format(float(entity.PITCH_SIZE[1])),
        'POST_Y': '0.044f', 'LANES': _LANES, 'GROUP': _GROUP,
        'WARPS': _BRANCH_WARPS, 'ATTENTION_ROOM': _ATTENTION_ROOM,
    }
    source = ''.join('#define {} {}\n'.format(*item)
                     for item in defines.items())
    for name in ('entity_kernels.cu', 'layer_kernels.cu'):
      with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             name)) as handle:
        source += handle.read()
    binary, _ = _utils._nvrtc_compile(source, _KERNELS[0],
                                       nvcc_options=['-ftz=true'])
    module = _utils._cuda_load_module(binary, list(_KERNELS))
    for name in _KERNELS:
      setattr(self, name, module[name])
    self.attention_backward.set_shared_memory_config(_ATTENTION_ROOM)
    self._processors = (
        torch.cuda.get_device_properties().multi_processor_count)

  def blocks(self, rows):
    """How many thread blocks share the rows of a branch: one per
    multiprocessor, as their registers fill it."""
    return min(self._processors, -(-rows // _GROUP))

  def launch_branch(self, name, rows, args):
    """Run a kernel of layer_kernels.cu over `rows`."""
    getattr(self, name)(
        grid=(self.blocks(rows), 1, 1), block=(_BRANCH_THREADS, 1, 1),
        args=[*args, rows],
        shared_mem=_ATTENTION_ROOM if name == 'attention_backward' else 0)

  def add_up(self, parts):
    """The sum of the rows of `parts`, in float32."""
    count, size = parts.shape
    total = torch.empty(size, device=parts.device)
    self.add_parts(grid=(-(-size // 256), 1, 1), block=(256, 1, 1),
                   args=[parts, total, count, size])
    return total

  def launch(self, name, rows, per_warp, args, warps=None):
    """Run a kernel over `rows`, `per_warp` of them to a warp."""
    warps = warps or self.warps
    getattr(self, name)(grid=(-(-rows // (per_warp * warps)), 1, 1),
                        block=(32 * warps, 1, 1), args=args)

  def attributes(self):
    """Registers per lane, code size and memory of each kernel (tuning aid:
    local memory means spilled registers)."""
    import ctypes
    from torch.cuda import _utils
    library = _utils._get_gpu_runtime_library()
    result = {}
    for name in _KERNELS:
      value = ctypes.c_int()
      result[name] = {}
      for label, code in (('registers', 4), ('shared', 1), ('local', 3)):
        library.cuFuncGetAttribute(
            ctypes.byref(value), code, getattr(self, name).func)
        result[name][label] = value.value
    return result


def supports(encoder):
  """Whether `encoder` has the shape these kernels are written for."""
  return (encoder.width == WIDTH and len(encoder.blocks) > 0 and
          encoder.output[0].out_features == OUTPUT and
          all(block.self_attn.num_heads == HEADS and
              block.linear1.out_features == 2 * WIDTH
              for block in encoder.blocks))


def _parameters(encoder):
  """The encoder's parameters by role: (matrices, vectors)."""
  matrices, vectors = {}, {}
  # The embeddings' biases stay first: one kernel writes all three gradients.
  for name in ('context', 'ball', 'player'):
    matrices[name] = getattr(encoder, name).weight
    vectors[name] = getattr(encoder, name).bias
  matrices['role'] = encoder.role_embedding.weight
  for index, block in enumerate(encoder.blocks):
    attention = block.self_attn
    matrices['qkv', index] = attention.in_proj_weight
    vectors['qkv', index] = attention.in_proj_bias
    for name, layer in (('mix', attention.out_proj), ('up', block.linear1),
                        ('down', block.linear2)):
      matrices[name, index] = layer.weight
      vectors[name, index] = layer.bias
    for name, layer in (('norm1', block.norm1), ('norm2', block.norm2)):
      vectors[name, index, 'gain'] = layer.weight
      vectors[name, index, 'bias'] = layer.bias
  matrices['output'] = encoder.output[0].weight
  vectors['output'] = encoder.output[0].bias
  for name, layer in (('norm', encoder.norm), ('final', encoder.output[2])):
    vectors[name, 'gain'] = layer.weight
    vectors[name, 'bias'] = layer.bias
  return matrices, vectors


def _split(flat, like):
  """Views of a flat tensor with the names and shapes of `like`."""
  parts, at = {}, 0
  for name, value in like.items():
    parts[name] = flat[at:at + value.numel()].view(value.shape)
    at += value.numel()
  return parts


def _flat(values):
  return torch.cat([value.reshape(-1) for value in values.values()])


class _Pass:
  """Forward (and backward, with `keep`) over rows.

  Kept for the backward pass are the inputs, the tokens that enter every
  residual branch and the pooled tokens; the kernels of layer_kernels.cu work
  out everything else again.
  """

  def __init__(self, layers, matrices, vectors, rows, keep):
    self.kernels = _Kernels.get()
    self.layers, self.rows, self.keep = layers, rows, keep
    # Matrix products read their bias in bfloat16, the kernels in float32.
    flat = _flat(vectors)
    self.vectors = _split(flat, vectors)
    self.biases = _split(flat.bfloat16(), vectors)
    self.matrices = _split(_flat(matrices).bfloat16(), matrices)
    # The role embedding is the last inputs of the player projection.
    self.matrices['player'] = torch.cat(
        (self.matrices['player'], self.matrices.pop('role').T), dim=1)
    self.device = flat.device
    self.context = self._buffer(rows, CONTEXT_INPUTS)
    self.ball = self._buffer(rows, BALL_INPUTS)
    self.players = self._buffer(rows * TOKENS, PLAYER_INPUTS)
    self.masks = torch.empty((rows, 4), dtype=torch.int32, device=self.device)
    # Before every branch and after the last.
    self.tokens = [self._buffer(rows * TOKENS, WIDTH)
                   for _ in range(2 * layers + 1 if keep else 1)]
    self.pooled = self._buffer(rows, 7 * WIDTH)

  def _buffer(self, *shape):
    return torch.empty(shape, dtype=torch.bfloat16, device=self.device)

  def _product(self, name, inputs, relu=False):
    """A linear layer, its bias and ReLU fused into the matrix product."""
    if relu:
      return torch._addmm_activation(
          self.biases[name], inputs, self.matrices[name].T, use_gelu=False)
    return torch.addmm(self.biases[name], inputs, self.matrices[name].T)

  def _norm(self, *name):
    return self.vectors[(*name, 'gain')], self.vectors[(*name, 'bias')]

  def _linear(self, name, index):
    return self.matrices[name, index], self.vectors[name, index]

  def _tokens(self, number):
    return self.tokens[number if self.keep else 0]

  def forward(self, observations, encoded, origins=None, index=None):
    """Of the rows in `observations`, or of the segments `index`, step by
    step, each of which starts at origins[index[i]] (in numbers).  Where two
    rows after each other have no player (agents nobody plays), what comes out
    means nothing."""
    kernels, rows, masks = self.kernels, self.rows, self.masks
    if origins is None:
      # Null pointers.
      origins = index = torch.empty(0, device=self.device)
    kernels.launch('features', rows, 1, [
        observations, origins, index, self.context, self.ball, self.players,
        masks, len(index), rows])
    kernels.launch('embed', rows, 1, [
        self._product('context', self.context),
        self._product('ball', self.ball),
        self._product('player', self.players), masks, self._tokens(0), rows])
    for index in range(self.layers):
      kernels.launch_branch('attention', rows, [
          self._tokens(2 * index), self._tokens(2 * index + 1),
          *self._norm('norm1', index), *self._linear('qkv', index),
          *self._linear('mix', index), masks])
      kernels.launch_branch('feed_forward', rows, [
          self._tokens(2 * index + 1), self._tokens(2 * index + 2),
          *self._norm('norm2', index), *self._linear('up', index),
          *self._linear('down', index), masks])
    kernels.launch('pool', rows, 1, [
        self.tokens[-1], self.pooled, *self._norm('norm'), masks, rows])
    self.hidden = self._product('output', self.pooled, relu=True)
    kernels.launch('finish', rows, 1, [
        self.hidden, encoded, *self._norm('final'), rows])

  def backward(self, encoded_grad):
    """(matrices, vectors): the gradients by parameter name."""
    kernels, rows, masks = self.kernels, self.rows, self.masks
    matrices, vectors, each = self.matrices, self.vectors, _ROWS_PER_WARP
    matrix_grads, vector_grads = {}, {}

    # Every warp or block of a backward kernel leaves the sum over its rows;
    # `add_up` adds them.
    # (All warps of a thread block leave one, also those without rows.)
    warps = kernels.warps * -(-rows // (each * kernels.warps))
    ends = {name: vectors[name] for name in (
        ('final', 'gain'), ('final', 'bias'), 'output', ('norm', 'gain'),
        ('norm', 'bias'), 'context', 'ball', 'player')}
    size = sum(value.numel() for value in ends.values())
    end_parts = torch.empty((warps, size), device=self.device)
    part = _split(end_parts[0], ends)

    hidden_grad = self._buffer(rows, OUTPUT)
    kernels.launch('finish_backward', rows, each, [
        encoded_grad, self.hidden, vectors['final', 'gain'], hidden_grad,
        part['final', 'gain'], part['final', 'bias'], part['output'], size,
        rows])
    matrix_grads['output'] = torch.mm(hidden_grad.T, self.pooled).float()
    grad = self._buffer(rows * TOKENS, WIDTH)
    kernels.launch('pool_backward', rows, each, [
        torch.mm(hidden_grad, matrices['output']), self.tokens[-1],
        *self._norm('norm'), masks, grad, part['norm', 'gain'],
        part['norm', 'bias'], size, rows])

    for index in reversed(range(self.layers)):
      for branch, norm, first, second in (
          ('feed_forward_backward', 'norm2', 'up', 'down'),
          ('attention_backward', 'norm1', 'qkv', 'mix')):
        tokens = self.tokens[2 * index + (norm == 'norm2')]
        first, second = (first, index), (second, index)
        shapes = {(norm, index, 'gain'): vectors[norm, index, 'gain'],
                  (norm, index, 'bias'): vectors[norm, index, 'bias'],
                  first: matrices[first], (*first, 'bias'): vectors[first],
                  second: matrices[second], (*second, 'bias'): vectors[second]}
        size_here = sum(value.numel() for value in shapes.values())
        parts = torch.empty((kernels.blocks(rows), size_here),
                            device=self.device)
        kernels.launch_branch(branch, rows, [
            tokens, grad, *self._norm(norm, index), matrices[first],
            vectors[first], matrices[second], masks,
            *_split(parts[0], shapes).values(), size_here])
        got = _split(kernels.add_up(parts), shapes)
        for name in (first, second):
          matrix_grads[name] = got[name]
          vector_grads[name] = got[(*name, 'bias')]
        for name in ('gain', 'bias'):
          vector_grads[norm, index, name] = got[norm, index, name]

    kernels.launch('embed_backward', rows, each, [
        grad, part['context'], size, masks, rows])
    vector_grads.update(_split(kernels.add_up(end_parts), ends))
    by_row = grad.view(rows, TOKENS * WIDTH)
    matrix_grads['context'] = torch.mm(
        by_row[:, :WIDTH].T, self.context).float()
    matrix_grads['ball'] = torch.mm(
        by_row[:, WIDTH:2 * WIDTH].T, self.ball).float()
    # In parts: cuBLAS spreads a batch of products over the GPU better than
    # one product with a small result.
    joint = torch.bmm(
        grad.view(TOKENS, rows, WIDTH).transpose(1, 2),
        self.players.view(TOKENS, rows, PLAYER_INPUTS)).sum(
            0, dtype=torch.float32)
    matrix_grads['player'] = joint[:, :-ROLES].contiguous()
    matrix_grads['role'] = joint[:, -ROLES:].T.contiguous()
    return matrix_grads, vector_grads


class _Encode(torch.autograd.Function):

  @staticmethod
  def forward(ctx, observations, options, *parameters):
    matrix_names, vector_names, layers, keep = options
    split = len(matrix_names)
    rows = observations.shape[0]
    encoded = observations.new_empty((rows, OUTPUT))
    run = _Pass(layers, dict(zip(matrix_names, parameters[:split])),
                dict(zip(vector_names, parameters[split:])), rows, keep)
    run.forward(observations, encoded)
    ctx.options, ctx.run = options, run if keep else None
    return encoded

  @staticmethod
  @torch.autograd.function.once_differentiable
  def backward(ctx, encoded_grad):
    matrix_names, vector_names, *_ = ctx.options
    # The activations go with it: a second backward pass is not possible.
    run, ctx.run = ctx.run, None
    matrices, vectors = run.backward(encoded_grad.float().contiguous())
    return (None, None, *(matrices[name] for name in matrix_names),
            *(vectors[name] for name in vector_names))


def encode(encoder, observations):
  """EntityEncoderV2._encode(observations) on the GPU: float32 rows."""
  matrices, vectors = _parameters(encoder)
  keep = torch.is_grad_enabled() and any(
      value.requires_grad for value in (*matrices.values(), *vectors.values()))
  options = tuple(matrices), tuple(vectors), len(encoder.blocks), keep
  return _Encode.apply(observations.detach().float().contiguous(), options,
                       *matrices.values(), *vectors.values())


class Run:
  """The encoder forward and then backward over `rows` observations without
  autograd: backward sets the parameters' gradients (not without `keep`)."""

  def __init__(self, encoder, rows, keep=True):
    self._parameters = _parameters(encoder)
    self._pass = _Pass(len(encoder.blocks), *(
        {name: value.detach() for name, value in group.items()}
        for group in self._parameters), rows, keep)
    self._rows = rows

  def forward(self, observations, origins=None, index=None):
    encoded = torch.empty((self._rows, OUTPUT), device=observations.device)
    self._pass.forward(observations, encoded, origins, index)
    return encoded

  def backward(self, encoded_grad):
    for parameters, grads in zip(self._parameters,
                                 self._pass.backward(encoded_grad)):
      for name, parameter in parameters.items():
        parameter.grad = grads[name]
