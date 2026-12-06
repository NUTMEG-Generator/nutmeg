"""K91 coordinate likelihood and azimuth heads, scoped to a K90 instance."""
import math

import torch
from torch import nn

import chart91
import flow91
import nll91
import pret31 as P
import tmol91
import vm91


class Likelihood91:
    _lse91 = staticmethod(nll91.finite_logsumexp)
    _vm_log91 = staticmethod(vm91.log_vm_mix91)
    _free91 = staticmethod(vm91.free_vm91)
    _equivariant91 = staticmethod(vm91.equivariant_vm91)
    _nll51 = nll91.chain()
    _terms61 = nll91.groups()
    dir_params = nll91.angular_params('dir_params', 'return cpar, equivariant_vm(', 'return cpar, self._equivariant91(')
    psi_params = nll91.angular_params('psi_params', 'return free_vm(', 'return self._free91(')
    phi_params = nll91.angular_params('phi_params', 'return equivariant_vm(o.unflatten(-1, (self.vm, 8))',
                                      'return self._equivariant91(o.unflatten(-1, (self.plain_vm91, 8))')

    @staticmethod
    def _grid91(head, g, x, lo, hi, left, right, width):
        import c2f91
        return c2f91.log_prob_xi(head, g, x, lo, hi, left=left, right=right, width=width)

    def _z91(self, g, relative, origin, lo, hi):
        scale = self.scale[0].double()
        logits, loc, ls = P.mol_split(self.head_z(g), self.components)
        params = logits, loc.double() - self.std_z(origin)[..., None], ls
        return tmol91.log_prob(relative / scale, params, lo / scale, hi / scale) - scale.log()

    def _c91(self, g, zs, cs, logY, lo, hi, ok=None):
        low, high = self.std_c(lo), self.std_c(hi)
        if ok is not None:
            low, high = torch.where(ok, low, -1.0), torch.where(ok, high, 1.0)
        params = P.mol_split(self.head_c(self.c_input(g, zs, logY)), self.components)
        return tmol91.log_prob(cs, params, low, high) - self.scale[1].double().log()

    def _pair_logf(self, h, Q, Qlo, Qhi, t, psi, fixed, tlo, thi, q_phys, lo_phys, hi_phys, left, right, width):
        lq, valid = self._grid91(self.q_head, h, Q, Qlo, Qhi, left, right, width)
        qf = P.qfeat(q_phys, lo_phys, hi_phys)
        et = torch.where(fixed, 0.0, t)
        low, high = torch.where(fixed, -1.0, tlo), torch.where(fixed, 1.0, thi)
        ly = tmol91.log_prob(et, self.y_params(h, qf), low, high)
        lpsi = self._vm_log91(psi, *self.psi_params(h, qf, et))
        return torch.where(valid, lq, -torch.inf) + torch.where(fixed, 0.0, ly) + lpsi, None

    def _dir_logf(self, h, role, u, phi, c, logY, refp, refr, extra):
        ref, refw = P.ref_vec(refp, refr)
        cs = self.std_c(c)
        cpar, ppar = self.dir_params(h, role, logY, refw, extra, ref, cs=cs)
        lo, hi = chart91.polar_window(logY.exp(), self.chart91_scales['e'])
        lc = tmol91.log_prob(cs, cpar, self.std_c(lo), self.std_c(hi)) - self.scale[1].double().log()
        return lc + self._vm_log91(phi, *ppar)

    def _split_logf(self, gt, zs, cs, logY, refp, refr, phi, lo, hi):
        lc = self._c91(gt, zs, cs, logY, lo, hi)
        ref, refw = P.ref_vec(refp, refr)
        pool = gt.new_zeros(len(gt), 2)
        if self.phi_flow_on:
            return lc + self.flow_logp(gt, zs, cs, ref, refw, pool, phi)
        return lc + self._vm_log91(phi, *self.phi_params(gt, zs, cs, ref, refw, pool))

    def flow_logp(self, g, zs, cs, ref, refw, pool, phi):
        if self.az91_mode == 'none':
            return super().flow_logp(g, zs, cs, ref, refw, pool, phi)
        raw, alpha = self.flow_raw(g, zs, cs, ref, refw, pool)
        return flow91.log_prob(phi.flatten(), raw.reshape(-1, raw.shape[-1]), alpha.flatten(),
                               self.flow_K, self.flow_L, shift_rule='stag', min_width=P.flow30.MIN_W).reshape_as(phi)


def _register_policy_tag(mdl, key, version):
    mdl.register_buffer(key, mdl.loc.new_tensor(version, dtype=torch.int64))

    def check_tag(module, state, prefix, local, strict, missing, unexpected, errors):
        tag = state.get(prefix + key)
        if not isinstance(tag, torch.Tensor) or tag.ndim or tag.dtype != torch.int64 or int(tag) != version:
            errors.append(f'invalid {key} for the checkpoint policy')

    mdl.register_load_state_dict_pre_hook(check_tag)


def install(mdl, record, seed=9101):
    from sampler91 import Sampler91
    if not getattr(mdl, 'k90', False) or getattr(mdl, 'chart91_scales', None) is not None:
        raise ValueError('K91 installs once on a K90 model')
    if mdl.clusters or not mdl.no_tr or mdl.z_mode != 'mol_dep_c2f':
        raise ValueError('K91 expects K90 O65B with the standard free and dependent heads')
    base = type(mdl)
    mdl.__class__ = type(base.__name__ + 'K91', (Likelihood91, Sampler91, base), dict(__module__=__name__))
    mdl.chart91_scales = dict(record['chart91']['scales'])
    mdl.az91_mode = record['az91']['mode']
    mdl.plain_vm91 = mdl.vm
    if mdl.az91_mode == 'vm':
        count = record['az91']['components']
        last = mdl.phi_head[-1]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            output = nn.Linear(last.in_features, count * 8, device='cpu', dtype=last.weight.dtype)
            with torch.no_grad():
                output.weight.mul_(0.1)
                bias = output.bias.view(count, 8)
                angle = torch.arange(count, dtype=bias.dtype) * (2 * math.pi / count)
                bias[:, 6] = angle.cos()
                bias[:, 7] = angle.sin()
                if torch.unique(bias[:, 6:8], dim=0).shape[0] != count:
                    raise ValueError('V2 component directions coincide at initialization')
        mdl.phi_head[-1] = output.to(last.weight.device)
        mdl.plain_vm91 = count
        mdl.phi_flow_on = False
        del mdl.phi_flow
    mdl.register_buffer('chart91_tag', mdl.loc.new_tensor(1, dtype=torch.int64))
    if 'topology91' in record:
        from night_draws import exact_topology
        exact_topology.validate(record['topology91'])
        _register_policy_tag(mdl, 'topology91_tag', record['topology91']['version'])
    if 'open_remnant91' in record:
        _register_policy_tag(mdl, 'open_remnant91_tag', record['open_remnant91']['version'])
    if 'precision91' in record:
        from night_chart import precision
        precision.model(mdl, record['precision91'])
        _register_policy_tag(mdl, 'precision91_tag', record['precision91']['version'])
    if 'chooser91' in record:
        from night_chart import chooser
        chooser.install(mdl, record['chooser91'])
        _register_policy_tag(mdl, 'chooser91_tag', record['chooser91']['version'])
    return mdl
