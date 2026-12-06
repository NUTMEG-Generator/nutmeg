"""Shared setup for the K91 gates, using the production producer and trainer installs."""
import importlib
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get('SC_RUN91', HERE.parent))
SPIKE_RUN = RUN.parent / 'test90_direct_fit'


def result_path(path):
    path = Path(path)
    return path if path.is_absolute() else HERE / path


def atomic_json(path, record):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=1, allow_nan=False) + '\n')
    temp.replace(path)


def digest(t):
    import hashlib
    if t is None:
        return None
    raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


class Runtime:
    def __init__(self, trainer='trainsc91', device='cpu'):
        for path in (os.environ['SC_S88'], os.environ['SC_S90'], str(HERE)):
            if path not in sys.path:
                sys.path.insert(0, path)
        sys.path.append(os.environ.get('E65', str(RUN.parent / 'test76_initial_tokens/eval76')))
        self.device = torch.device(device)
        self.T = importlib.import_module(trainer)
        import check65
        import cfg33
        import t29
        import k88parts
        import bld65
        self.C = cfg33
        self.FS, self.GF = check65.installs(self.T, cfg33)
        k88parts.install_data(self.FS, t29)
        bld65.attach_stream(self.FS)
        self.m, self.table = t29.build_m(self.device)
        self.rule = cfg33.rule_of(self.T.CONFIG)
        self.switch = cfg33.switch_of(self.T.CONFIG)

    def model(self, checkpoint=None, seed=1):
        import cfg62
        import check88
        torch.manual_seed(seed)
        mdl, _ = self.T.build_model(self.m, 2, 2, seed=seed, head_width=2)
        mdl.to(self.device)
        check88.stab(mdl)
        cfg62.attach_species(mdl, self.device)
        if checkpoint is not None:
            obj = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
            import mdl65
            sd = mdl65.ema_state(mdl, obj)
            if 'chart91_tag' in mdl.state_dict() and 'chart91_tag' not in sd:
                # Matched reference parameters, for gates only.
                sd = dict(sd, chart91_tag=mdl.chart91_tag)
            mdl.load_state_dict(sd, strict=True)
        return mdl.eval()

    def inputs(self, rows):
        if not bool((rows['initial_p4'][:, 0, 0] < 9).all()):
            raise ValueError('row outside the registered projectile-energy support')
        M = int(rows['slot_mask'].sum(1).max())
        bt, enc, M = self.FS.enc_inputs_mb(self.m, self.table, rows, M)
        return bt, enc, M

    def geometry(self, bt, M):
        return self.GF.geometry(bt, M, self.rule, switch=self.switch)
