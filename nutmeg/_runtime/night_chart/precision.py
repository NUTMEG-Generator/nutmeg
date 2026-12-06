"""Versioned experimental learned-K91 numerical policy, with native weights."""
from __future__ import annotations

import os
from types import MethodType

RECORD = dict(version=1, logistic="two_endpoint_distances",
              grid="two_endpoint_distances_and_partner_log_width")
RECORD2 = dict(RECORD, version=2, recoil="carried_invariant_excess",
               remnant="supported_mass_shell_rounding",
               scorer="measured_positive_massive_remnant")
RECORD3 = dict(RECORD2, version=3, suffix="exclusive_remaining_masses",
               scorer="strict_measured_massive_remnant")
RECORD4 = dict(RECORD3, version=4, zero_floor="sampled_rest_energy",
               scorer="strict_measured_variable_remnant")
RECORD5 = dict(RECORD4, version=5, scorer="measured_terminal_pair_on_invalid_prefix")
RECORD6 = dict(RECORD5, version=6, terminal_photon="known_mass_shell_energy")
RECORD7 = dict(RECORD6, version=7, internal_zero_floor="sampled_rest_energy")
RECORD8 = dict(RECORD7, version=8, comoving="soft_kinetic_inequality")
RECORD9 = dict(RECORD8, version=9, group_excess="scaled_subnormal_single_leaf")
_POLICIES = {"1": RECORD, "2": RECORD2, "3": RECORD3, "4": RECORD4, "5": RECORD5, "6": RECORD6, "7": RECORD7, "8": RECORD8, "9": RECORD9}


def parse(env=None):
    env = os.environ if env is None else env
    if env.get("SC_PARTNER_WIDTH91", "reference") != "reference":
        raise ValueError("SC_PARTNER_WIDTH91 is an evaluation-only override for existing K91 checkpoints")
    value = env.get("SC_PRECISION91", "0")
    if value not in ("0", *_POLICIES):
        raise ValueError("SC_PRECISION91 must be 0, 1, 2, 3, 4, 5, 6, 7, 8 or 9")
    if value != "0" and env.get("SC_CHART91") != "1":
        raise ValueError("SC_PRECISION91 requires learned K91")
    return None if value == "0" else dict(_POLICIES[value])


def validate(record):
    if (not isinstance(record, dict) or record not in _POLICIES.values()
            or type(record.get("version")) is not int):
        raise ValueError("Unknown learned K91 precision policy")


def validate_partner_width(mode, record):
    if mode not in ("reference", "broad_clip_v1"):
        raise ValueError("K91 partner width must be reference or broad_clip_v1")
    if mode == "broad_clip_v1" and record != RECORD9:
        raise ValueError("K91 broad_clip_v1 partner width requires precision policy 9")
    return mode


def partner_width_mode(record, env=None, *, checkpoint_mode=None):
    env = os.environ if env is None else env
    override = env.get("SC_PARTNER_WIDTH91")
    if override is not None and checkpoint_mode is not None and override != checkpoint_mode:
        raise ValueError("SC_PARTNER_WIDTH91 conflicts with the checkpoint's partner_width91")
    mode = override if override is not None else checkpoint_mode
    return validate_partner_width("reference" if mode is None else mode, record)


def geometry(record, *, partner_width="reference"):
    validate(record)
    validate_partner_width(partner_width, record)
    from night_chart import partner
    undo_partner = partner.install_geometry(broad_clip=partner_width == "broad_clip_v1")
    if record["version"] == 1:
        return undo_partner
    try:
        from night_draws import support
        undo_support = support.install(include_zero=record["version"] >= 4,local_terminal=record["version"] >= 5)
    except BaseException:
        undo_partner()
        raise

    undo_floor = None
    if record["version"] >= 3:
        try:
            from night_draws import terminal_floor
            undo_floor = terminal_floor.install(include_zero=record["version"] >= 4)
        except BaseException:
            undo_support()
            undo_partner()
            raise

    undo_soft = None
    if record["version"] >= 8:
        try:
            from night_draws import soft_partner
            undo_soft = soft_partner.install()
        except BaseException:
            if undo_floor is not None:
                undo_floor()
            undo_support()
            undo_partner()
            raise

    undo_xs = None
    if record["version"] >= 9:
        try:
            from night_draws import group_xs
            undo_xs = group_xs.install_geometry()
        except BaseException:
            undo_soft()
            if undo_floor is not None:
                undo_floor()
            undo_support()
            undo_partner()
            raise

    def undo():
        try:
            if undo_xs is not None:
                undo_xs()
            if undo_soft is not None:
                undo_soft()
            if undo_floor is not None:
                undo_floor()
            undo_support()
        finally:
            undo_partner()

    return undo


def model(model, record):
    validate(record)
    from night_chart import partner, sampler

    if "precision91" in model.__dict__:
        raise ValueError("Learned K91 precision policy already installed")
    if "_grid91" in model.__dict__ or "_partner_win91" in model.__dict__ or "_sample_bounded91" in model.__dict__:
        raise ValueError("Learned K91 precision policy collides with another instance override")
    if record["version"] >= 2 and "_sample63" in model.__dict__:
        raise ValueError("Learned K91 carry policy collides with an existing sampler override")
    undo_sampler = sampler.install(model, full_grid=True)
    original_grid = model._grid91

    def grid(*args):
        return partner.score_grid(original_grid, *args)

    model._grid91 = grid
    model._partner_win91 = MethodType(partner.window, model)
    model._sample_bounded91 = partner.sample_bounded
    model.precision91 = dict(record)

    undo_recoil = None
    undo_xs = None

    def undo():
        try:
            if undo_xs is not None:
                undo_xs()
            if undo_recoil is not None:
                undo_recoil()
        finally:
            del model._sample_bounded91, model._partner_win91, model._grid91, model.precision91
            undo_sampler()

    if record["version"] >= 2:
        try:
            from night_draws import recoil
            undo_recoil = recoil.install(model, carry=True, encode=True,zero_floor=record["version"] >= 4,
                                        photon_shell=record["version"] >= 6,
                                        internal_zero=record["version"] >= 7)
        except BaseException:
            undo()
            raise
    if record["version"] >= 9:
        try:
            from night_draws import group_xs
            undo_xs = group_xs.install_model(model)
        except BaseException:
            undo()
            raise
    return undo
