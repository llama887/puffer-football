"""The hand-written networks must stay well ahead of PyTorch, on this machine
and with as many threads.  Skips what needs an AMX CPU or a GPU without one.
"""

import sys
import time

import numpy as np
import torch

from gfootball.env import cpu_ppo_test as made_up
from gfootball.env import entity_kernels
from gfootball.env import match_actors
from gfootball.env.puffer_policy import load_entity_network
from gfootball.examples import train_puffer

AGENTS, THREADS, SECONDS = made_up.AGENTS, 3, 4
TIMES_FASTER = {'acting on a CPU core': 6, 'gradients on the CPU': 5,
                'encoder gradients on the GPU': 1}


def quickest(function):
  best, end = float('inf'), time.perf_counter() + SECONDS
  while time.perf_counter() < end:
    started = time.perf_counter()
    function()
    best = min(best, time.perf_counter() - started)
  return best


def acting():
  torch.set_num_threads(1)
  policy = made_up._policy().eval()
  network = made_up.NETWORK.build()
  load_entity_network(network, [
      (name, value.float().flatten().numpy())
      for name, value in train_puffer.published_weights(policy)])
  weights = match_actors._shared_array((network.weights_size(),), np.int8)
  network.pack(weights)
  network.use(weights)
  rows = made_up._observations(AGENTS)
  own = (rows.numpy().reshape(-1), AGENTS, np.zeros(AGENTS, bool),
         np.zeros(AGENTS * 256, np.float32), np.zeros(AGENTS * 256, np.float32),
         np.full(2 * AGENTS, 0.5), np.zeros(AGENTS, np.int32),
         np.zeros(AGENTS * 60, np.float32), np.zeros(AGENTS, np.float32),
         np.zeros(AGENTS, np.float32))
  state = {'lstm_h': torch.zeros(AGENTS, 256),
           'lstm_c': torch.zeros(AGENTS, 256), 'choices': True,
           'done': torch.zeros(AGENTS)}
  with torch.no_grad():
    return (quickest(lambda: policy.forward_eval(rows, dict(state))),
            quickest(lambda: network.act(*own)))


def cpu_gradients():
  torch.set_num_threads(THREADS)
  policy = made_up._policy()
  matches = 8
  blocks, taken = made_up._blocks(policy, matches), list(range(matches))
  rollout, memory = made_up._rollout(blocks, taken)
  epoch = made_up._epoch(rollout, policy)
  index = torch.arange(matches * AGENTS)
  ppo = train_puffer.PpoUpdate(
      policy, made_up._Keep(policy.parameters(), lr=0.0), rollout,
      dict(made_up.CONFIG, update_epochs=1, num_minibatches=1),
      starting_memory=memory)
  trainer = made_up._trainer(policy, matches, THREADS)
  trainer.read(blocks, taken)
  return (quickest(lambda: ppo.update(index, *epoch)),
          quickest(lambda: trainer.gradient(index.numpy(), 0.0)))


def gpu_gradients():
  encoder = made_up._policy().cuda().encoder
  parameters = [value for value in encoder.parameters() if value.requires_grad]
  rows = made_up._observations(8192).cuda()
  gradient = torch.randn(8192, 256, device='cuda')

  def work(encode):
    torch.autograd.grad(encode(rows), parameters, gradient, allow_unused=True)
    torch.cuda.synchronize()

  return (quickest(lambda: work(encoder._encode)),
          quickest(lambda: work(lambda x: entity_kernels.encode(encoder, x))))


def main():
  measured = dict(zip(TIMES_FASTER, (acting, cpu_gradients, gpu_gradients)))
  slow = False
  for name, needed in TIMES_FASTER.items():
    if not (torch.cuda.is_available() if 'GPU' in name else
            match_actors.supported()):
      print('skip {}: not on this machine'.format(name), flush=True)
      continue
    pytorch, own = measured[name]()
    slow |= pytorch < needed * own
    print('{} {}: {:.3f} ms, PyTorch {:.3f} ms: {:.1f} times faster, at least '
          '{} needed'.format('ok  ' if pytorch >= needed * own else 'FAIL', name,
                             1e3 * own, 1e3 * pytorch, pytorch / own, needed),
          flush=True)
  sys.exit(slow)


if __name__ == '__main__':
  main()
