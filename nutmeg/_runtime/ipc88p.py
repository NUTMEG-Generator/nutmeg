"""Test 88 ladder run shape (2xA100 GPU node, 17 Nov 2026): gradient all-reduce for DDP ranks that SHARE GPUs.

NCCL refuses two ranks on one CUDA device ('Duplicate GPU detected'), and a socket / gloo all-reduce of K's 13M-float
gradient costs 0.15-0.30 s per update on the node. With SC_IPC_REDUCE=1 the two per-update gradient all-reduces of the
trainer (K's flat gradient, C's concatenated gradient) go through CUDA-IPC shared buffers instead:

  every rank owns two device buffers per gradient (slots 0 / 1, used alternately), opened once by every other rank through
  torch's CUDA IPC (the mechanism procbuild already uses for batches);
  per update: copy the local gradient into this update's slot, torch.cuda.synchronize, one tiny collective on a CPU tensor
  (the barrier: every rank's slot now holds its gradient), then x = slot(rank 0) + slot(rank 1) + ... in rank order.

Same sum as dist.all_reduce up to float32 summation order (fixed rank order here, so replicas stay bitwise equal: the
trainer's SYNC check verifies it). Slot alternation makes one barrier enough: a rank rewrites slot b two updates later,
after every reader has passed the next barrier, which it reaches only after a synchronize that completes its reads.
Off (default): dist.all_reduce, i.e. the trainer as before."""
import os

import torch
import torch.distributed as dist

_INST = {}


class IpcAllReduce:
    def __init__(self, x):
        import torch.multiprocessing.reductions as RD
        self.world, self.rank = dist.get_world_size(), dist.get_rank()
        self.bufs = [torch.zeros_like(x), torch.zeros_like(x)]
        mine = [RD.reduce_tensor(b)[1] for b in self.bufs]            # rebuild_cuda_tensor arguments (IPC handles)
        allh = [None] * self.world
        dist.all_gather_object(allh, mine)
        self.peers = [[self.bufs[k] if q == self.rank else RD.rebuild_cuda_tensor(*allh[q][k]) for k in (0, 1)]
                      for q in range(self.world)]
        for q in range(self.world):
            for k in (0, 1):
                assert self.peers[q][k].shape == x.shape and self.peers[q][k].dtype == x.dtype
        self.k = 0
        self.tok = torch.zeros(1, dtype=torch.float64)                # CPU tensor: the per-update barrier
        dist.barrier()                                                # every rank has opened every buffer

    def __call__(self, x):
        b = self.k & 1
        self.k += 1
        self.bufs[b].copy_(x)
        torch.cuda.synchronize(x.device)
        dist.all_reduce(self.tok)
        p0 = self.peers[0][b]
        x.copy_(p0 if p0.device == x.device else p0.to(x.device))
        for q in range(1, self.world):
            pq = self.peers[q][b]
            x.add_(pq if pq.device == x.device else pq.to(x.device))


def on():
    return os.environ.get('SC_IPC_REDUCE', '0') == '1'


def all_reduce(x, key):
    """dist.all_reduce(x) (sum, in place), through the shared buffers when SC_IPC_REDUCE=1. key names the gradient."""
    if not on():
        dist.all_reduce(x)
        return
    r = _INST.get(key)
    if r is None:
        r = _INST[key] = IpcAllReduce(x)
    r(x)
