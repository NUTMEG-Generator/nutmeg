"""Test 90: holdout histograms on the readout rows, as a MONITOR (switch SC_HOLD90=<spec npz>; user's go 18 Nov 2026).

The readout rows (G2's own draws) already carry, per fitted measurement, the histogram bin of each row (row field h77), so the
model's shares in the fitted histograms come from density ratios without generating. The same rows get a second row field h90
[N, NMh] for the HOLDOUT measurements (hold90.sh: the same lab -> H5 -> incidence chain as h77, with the holdout target set),
and the spec file gives their target shares. Hold.l1(r) then returns the holdout error of the current model, per measurement,
from the ratios r the readout has computed anyway: one number per step or per readout instead of one per 15-minute generation.

Monitor only: nothing here enters a loss, a controller or a step (the fit code never reads h90).
Stated limit: this is the reweighting estimate. It is honest while the model is close to the base; how close is measured by
gn90's SC_GN_MODE=rd, which evaluates saved arms whose errors on fresh draws are known."""
import numpy as np
import torch


class Hold:
    def __init__(self, W, path, red):
        z = np.load(path)
        assert 'h90' in W.rows, 'SC_HOLD90 needs readout tables with the row field h90 (nersc/hold90.sh)'
        self.dev, self.red = W.dev, red
        self.h = W.rows['h90'].long()
        self.meas = torch.as_tensor(z['meas'], dtype=torch.long, device=W.dev)
        self.T = torch.as_tensor(z['target'], dtype=torch.float64, device=W.dev)
        self.ids = [str(x) for x in z['meas_ids']]
        self.NM, self.F = int(self.meas.max()) + 1, int(self.T.numel())
        assert self.h.shape[1] == self.NM and int(self.h.max()) < self.F, (tuple(self.h.shape), self.NM, self.F)
        self.okh = self.h >= 0

    @torch.no_grad()
    def sums(self, r):
        """Weighted counts per holdout bin under row weights r (r of this rank; ranks reduced)."""
        num = torch.zeros(self.F, dtype=torch.float64, device=self.dev).index_add_(0, self.h[self.okh], r.double()[:, None].expand_as(self.h)[self.okh])
        self.red(num)
        return num

    def l1_of(self, num):
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=self.dev)
        den = z(self.NM).index_add_(0, self.meas, num)
        H = num / den[self.meas].clamp_min(1e-300)
        return [float(x) for x in z(self.NM).index_add_(0, self.meas, (H - self.T).abs())]

    @torch.no_grad()
    def l1(self, r):
        """Per holdout measurement: sum over bins of |share under row weights r - target share|."""
        return self.l1_of(self.sums(r))


def from_env(W, E, red):
    p = E('SC_HOLD90', '')
    return Hold(W, p, red) if p else None
