"""Test 93: entry point of a G4 histogram solve (one process per GPU; torchrun or a single process).
    env SC_P93_ARM=<G4 arm> SC_P93_POOL=<glob> SC_D93_TARGET=<npz> SC_P93_OUT=<dir> SC_P93_TAG=<tag> [SC_R93=...] [SC_GN_*=...] \
        python -m torch.distributed.run --nproc_per_node=N drv93.py
Needs the G4 runtime on the path (source final_common.sh; the open-remnant source pin first on PYTHONPATH, SC_S91 = that pin)."""
import json
import os
import sys
import time

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main():
    E = lambda k, d=None: os.environ.get(k, d)
    world = int(E('WORLD_SIZE', '1'))
    rank, local = int(E('RANK', '0')), int(E('LOCAL_RANK', '0'))
    ddp = world > 1
    if E('SC_G93_DET', '0') == '1':                      # equality replays (22 Nov): deterministic kernels, no TF32, fixed seed
        torch.use_deterministic_algorithms(True, warn_only=E('SC_G93_DET_WARN', '1') == '1')
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = False, False
        torch.manual_seed(930093)
    if E('SC_P93_DEVICE', 'cuda') == 'cuda' and torch.cuda.is_available():
        torch.cuda.set_device(local)
        dev = torch.device(f'cuda:{local}')
    else:
        dev = torch.device('cpu')
    if ddp:
        dist.init_process_group('nccl' if dev.type == 'cuda' else 'gloo')
    out, tag = E('SC_P93_OUT'), E('SC_P93_TAG')
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)

    def say(kind, *a):
        if rank == 0:
            print(time.strftime('%H:%M:%S'), tag, kind, *a, flush=True)
    from open_remnant91.integration import load_arm
    import gn93
    t0 = time.time()
    ctx, info = load_arm(E('SC_P93_ARM'), str(dev))
    info['path'] = E('SC_P93_ARM')
    W = gn93.Pool93(E, ctx, dev, rank, world, ddp, say)
    say('POOL93', json.dumps(dict(W.rec, seconds=round(time.time() - t0, 1))))
    gn93.run93(W, E, info, say, out, tag, rank)
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
