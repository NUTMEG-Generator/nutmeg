"""Opt-in CUDA inverse-map experiments. Importing this module installs nothing."""
from __future__ import annotations

import argparse
from contextvars import ContextVar
from functools import lru_cache
import json
import math
from pathlib import Path

import torch

import chart91

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None
    _polar_kernel = _shifted_kernel = None
else:
    @triton.jit
    def _polar_kernel(left_ptr, right_ptr, y_ptr, out_ptr, n, E: tl.constexpr, BLOCK: tl.constexpr):
        ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = ix < n
        left = tl.load(left_ptr + ix, valid, other=0)
        right = tl.load(right_ptr + ix, valid, other=0)
        Y = tl.load(y_ptr + ix, valid, other=0)
        toward_left = left <= right
        lo = tl.full((BLOCK,), -400.0, tl.float64)
        hi = tl.full((BLOCK,), 400.0, tl.float64)
        for _ in range(90):
            u = 0.5 * (lo + hi)
            s = 1.0 / (1.0 + libdevice.exp(-2.0 * u))
            t = 1.0 / (1.0 + libdevice.exp(2.0 * u))
            near = tl.where(toward_left, s, t)
            far = tl.where(toward_left, t, s)
            distance = libdevice.log1p(near / E) + libdevice.log1p(near / (far + E)) + Y * near
            move_right = tl.where(toward_left, distance < left, distance > right)
            lo = tl.where(move_right, u, lo)
            hi = tl.where(move_right, hi, u)
        tl.store(out_ptr + ix, 0.5 * (lo + hi), valid)

    @triton.jit
    def _logaddexp(a, b):
        same_inf = (a == b) & (tl.abs(a) == float("inf"))
        result = tl.maximum(a, b) + libdevice.log1p(libdevice.exp(-tl.abs(a - b)))
        return tl.where(same_inf, a, result)

    @triton.jit
    def _log_fraction(x, log_scale):
        return -_logaddexp(0.0, log_scale - libdevice.log(x))

    @triton.jit
    def _log_hprime(x, scale, log_scale, a):
        log_ratio = _log_fraction(x, log_scale)
        return a * tl.where(a == 0, 0.0, log_ratio) + libdevice.log1p(a * (scale / (x + scale)))

    @triton.jit
    def _h_difference(left, width, scale, log_scale, a):
        right = left + width
        denominator = tl.where(right == 0, 1.0, right)
        frac = tl.minimum(width / denominator, 1.0)
        log_ratio = libdevice.log1p(-frac)
        log_shape = libdevice.log1p(-tl.minimum(frac * (scale / (left + scale)), 1.0))
        log_h_ratio = log_ratio + a * tl.where(a == 0, 0.0, log_shape)
        hright = right * libdevice.exp(a * tl.where(a == 0, 0.0, _log_fraction(right, log_scale)))
        return tl.where(a == 0, width, hright * (-libdevice.expm1(log_h_ratio)))

    @triton.jit
    def _h_inverse(y, scale, log_scale, a):
        log_y = libdevice.log(y)
        ln2 = 0.6931471805599453
        log_low = tl.where(y > 0, log_y, 0.0)
        log_high = tl.minimum(
            _logaddexp(log_y, libdevice.log(a) + log_scale),
            tl.where(
                y <= scale * libdevice.exp(-a * ln2),
                (log_y + a * (log_scale + ln2)) / (1.0 + a),
                float("inf"),
            ),
        )
        log_high = tl.where(y > 0, log_high, 0.0)
        log_low = tl.maximum(log_low, tl.where(y > 0, (log_y + a * log_scale) / (1 + a), 0.0))
        x_log = log_high
        for _ in range(10):
            ratio = _logaddexp(0.0, log_scale - x_log)
            residual = x_log - a * ratio - log_y
            slope = 1 + a * (1.0 / (1.0 + libdevice.exp(x_log - log_scale)))
            x_log = tl.minimum(tl.maximum(x_log - residual / slope, log_low), log_high)
        quadratic = 0.5 * y + libdevice.hypot(0.5 * y, libdevice.sqrt(y) * libdevice.sqrt(scale))
        value = tl.where(a == 1, quadratic, libdevice.exp(x_log))
        return tl.where((y == 0) | (a == 0), y, value)

    @triton.jit
    def _shifted_kernel(
        left_ptr, y_ptr, scale_ptr, a_ptr, upper_ptr, out_ptr, n,
        SHIFTED: tl.constexpr, LEFT_SCALAR: tl.constexpr, Y_SCALAR: tl.constexpr,
        SCALE_SCALAR: tl.constexpr, A_SCALAR: tl.constexpr, UPPER_SCALAR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = ix < n
        y = tl.load(y_ptr + tl.where(Y_SCALAR, 0, ix), valid, other=0)
        scale = tl.load(scale_ptr + tl.where(SCALE_SCALAR, 0, ix), valid, other=1)
        a = tl.load(a_ptr + tl.where(A_SCALAR, 0, ix), valid, other=0)
        log_scale = libdevice.log(scale)
        width = _h_inverse(y, scale, log_scale, a)
        if SHIFTED:
            left = tl.load(left_ptr + tl.where(LEFT_SCALAR, 0, ix), valid, other=0)
            upper = tl.load(upper_ptr + tl.where(UPPER_SCALAR, 0, ix), valid, other=0)
            tangent = libdevice.exp(libdevice.log(y) - _log_hprime(left, scale, log_scale, a))
            tangent = tl.where(left > 0, tangent, float("inf"))
            hi = tl.minimum(tl.minimum(upper, width), tangent)
            lo = tl.minimum(tl.maximum(y, 0.0), hi)
            width = hi
            for _ in range(12):
                residual = _h_difference(left, width, scale, log_scale, a) - y
                hi = tl.where(residual > 0, width, hi)
                lo = tl.where(residual <= 0, width, lo)
                proposal = width - residual * libdevice.exp(-_log_hprime(left + width, scale, log_scale, a))
                proposal_ok = (tl.abs(proposal) < float("inf")) & (proposal >= lo) & (proposal <= hi)
                width = tl.where(proposal_ok, proposal, 0.5 * lo + 0.5 * hi)
            width = tl.where(y == 0, y, width)
        tl.store(out_ptr + ix, width, valid)


def supported(left, right, Y, e):
    values = (left, right, Y)
    return (
        _polar_kernel is not None
        and left.is_cuda
        and left.numel() > 0
        and all(v.device == left.device and v.dtype == torch.float64 for v in values)
        and all(v.shape == left.shape and v.is_contiguous() for v in values)
        and not (torch.is_grad_enabled() and any(v.requires_grad for v in values))
        and isinstance(e, (float, int))
        and not isinstance(e, bool)
        and math.isfinite(e)
        and e > 0
    )


def _run(left, right, Y, e):
    if not supported(left, right, Y, e):
        raise ValueError("CUDA polar benchmark requires contiguous matching fp64 CUDA inputs and a scalar offset")
    result = torch.empty_like(left)
    block = 128
    with torch.cuda.device(left.device):
        _polar_kernel[(triton.cdiv(left.numel(), block),)](
            left, right, Y, result, left.numel(), float(e), block,
            num_warps=4, enable_fp_fusion=False,
        )
    return result


@lru_cache(maxsize=64)
def _device_scalar(value, device):
    return torch.tensor(value, dtype=torch.float64, device=device)


def _shift_eligible(y, values):
    if _shifted_kernel is None or not y.is_cuda or y.dtype != torch.float64:
        return False
    tensors = [v for v in values if isinstance(v, torch.Tensor)]
    if torch.is_grad_enabled() and any(v.requires_grad for v in tensors):
        return False
    shapes = {v.shape for v in tensors if v.ndim}
    return len(shapes) <= 1 and all(
        v.device == y.device and v.dtype == torch.float64 and v.is_contiguous() and v.numel() > 0
        for v in tensors
    ) and all(isinstance(v, (float, int, torch.Tensor)) for v in values)


def _run_shift(left, y, scale, a, upper, *, shifted):
    inputs = (left, y, scale, a, upper)
    values = tuple(v if isinstance(v, torch.Tensor) else _device_scalar(float(v), y.device) for v in inputs)
    shape = next((v.shape for v in values if v.ndim), y.shape)
    result = torch.empty(shape, dtype=torch.float64, device=y.device)
    block = 128
    with torch.cuda.device(y.device):
        _shifted_kernel[(triton.cdiv(result.numel(), block),)](
            *values, result, result.numel(), shifted, *(v.ndim == 0 for v in values), block,
            num_warps=4, enable_fp_fusion=False,
        )
    return result


def _run_h_inverse(y, scale, a):
    return _run_shift(0.0, y, scale, a, 0.0, shifted=False)


def _run_inverse_difference(left, y, scale, a, upper):
    return _run_shift(left, y, scale, a, upper, shifted=True)


_reference_shifted = ContextVar("fast91_reference_shifted", default=False)


def install(mode="polar"):
    """Choose independent CUDA wrappers and return a process-local undo closure."""
    if mode not in ("polar", "shifted", "both"):
        raise ValueError(f"unknown CUDA inverse benchmark mode: {mode!r}")
    patched = []
    if mode in ("polar", "both"):
        original_polar = chart91.polar_inverse_distances

        def polar_inverse_distances(left, right, Y, e):
            if supported(left, right, Y, e):
                return _run(left, right, Y, e)
            return original_polar(left, right, Y, e)

        patched.append(("polar_inverse_distances", original_polar, polar_inverse_distances))

    if mode in ("shifted", "both"):
        original_h = chart91.h_inverse
        original_shifted = chart91._inverse_difference

        def h_inverse(y, scale, a):
            if not _reference_shifted.get() and _shift_eligible(y, (y, scale, a)):
                return _run_h_inverse(y, scale, a)
            return original_h(y, scale, a)

        def inverse_difference(left, diff, scale, a, upper):
            if _shift_eligible(diff, (left, diff, scale, a, upper)):
                return _run_inverse_difference(left, diff, scale, a, upper)
            token = _reference_shifted.set(True)
            try:
                return original_shifted(left, diff, scale, a, upper)
            finally:
                _reference_shifted.reset(token)

        patched.extend((("h_inverse", original_h, h_inverse),
                        ("_inverse_difference", original_shifted, inverse_difference)))

    for name, _, wrapper in patched:
        setattr(chart91, name, wrapper)

    def restore():
        for name, _, wrapper in patched:
            if getattr(chart91, name) is not wrapper:
                raise RuntimeError("Restore CUDA inverse wrappers in reverse install order")
        for name, original, _ in reversed(patched):
            setattr(chart91, name, original)

    return restore


def _inputs(n, e, device):
    # T2 Y support plus smaller and larger Y. Independently supplied distances
    # preserve a pole gap even when the other distance rounds to the full span.
    ix = torch.arange(n, device=device, dtype=torch.int64)
    ys = torch.tensor([1e-250, 1e-8, 1e-3, 1.0, 100.0, 1e4, 1e200], dtype=torch.float64, device=device)
    Y = ys[ix % len(ys)]
    k = torch.div(ix, len(ys), rounding_mode="floor").double()
    u = torch.where(k.remainder(3) == 0, -345 * k.remainder(53) / 52,
                    torch.where(k.remainder(3) == 1, 345 * k.remainder(47) / 46,
                                (k.remainder(43) / 42 - 0.5) * 20))
    left, right = chart91.polar_distances(u, Y, e)
    left = torch.where(ix.remainder(31) == 0, 0.0, left)
    right = torch.where(ix.remainder(37) == 0, 0.0, right)
    # Compare physically rounded logit samples as well as independent gaps.
    lo, hi = chart91.polar_window(Y, e)
    c, *_ = chart91.polar(u, Y, e)
    left = torch.where(ix.remainder(4) == 1, c - lo, left)
    right = torch.where(ix.remainder(4) == 1, hi - c, right)
    return left.contiguous(), right.contiguous(), Y.contiguous(), e


def _elapsed(f, args, repeat):
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(repeat):
        f(*args)
    last.record()
    last.synchronize()
    return first.elapsed_time(last) / repeat


def compare(shapes, repeats, device, e):
    ref = chart91.polar_inverse_distances
    rows = []
    for n in shapes:
        args = _inputs(n, e, device)
        expected = ref(*args)
        actual = _run(*args)
        second = _run(*args)
        if not torch.equal(actual, second):
            raise AssertionError(f"fused polar inverse is not deterministic for shape {n}")
        left, right, Y, e = args
        lp, rp = chart91.polar_distances(actual, Y, e)
        lo, ro = chart91.polar_distances(expected, Y, e)
        c0, c1 = chart91.polar_window(Y, e)
        abs_u = (actual - expected).abs()
        physical = (torch.sigmoid(2 * actual) - torch.sigmoid(2 * expected)).abs()
        complement = (torch.sigmoid(-2 * actual) - torch.sigmoid(-2 * expected)).abs()
        coordinate = torch.maximum((lp - lo).abs(), (rp - ro).abs()) / (c1 - c0)
        # Compare the correct nearest chart endpoint exactly on the zero-gap
        # fixtures as well as physically measurable error on interior samples.
        edge = torch.where(left <= right, left, right) == 0
        exact_edges = (actual[edge] == expected[edge]).all()
        row = dict(size=n, dtype="float64", repeat=repeats,
                   max_u_error=float(abs_u.max()),
                   max_physical_relative_window_error=float(torch.maximum(physical, complement).max()),
                   max_chart_relative_window_error=float(coordinate.max()),
                   all_finite=bool(torch.isfinite(actual).all()),
                   exact_zero_gap_edges=bool(exact_edges),
                   bitwise_equal=bool(torch.equal(actual, expected)))
        row["reference_ms"] = _elapsed(ref, args, repeats)
        row["fused_ms"] = _elapsed(_run, args, repeats)
        row["speedup"] = row["reference_ms"] / row["fused_ms"]
        row["pass"] = row["all_finite"] and row["exact_zero_gap_edges"] and (
            row["max_physical_relative_window_error"] <= 1e-12
            and row["max_chart_relative_window_error"] <= 1e-12
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def _shift_inputs(n, device, *, scalar):
    ix = torch.arange(n, device=device, dtype=torch.int64)
    dt = torch.float64
    # Mix the production scales/exponents and both signs of the tradeoff
    # between absolute and shifted roots, including subnormal forward masses.
    if scalar:
        scale, a = 2e-7, 5.0
    else:
        radii = torch.tensor([1e-12, 1e-9, 2e-7, 1e-4, 0.001, 1.0], device=device, dtype=dt)
        powers = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 5.0, 7.0], device=device, dtype=dt)
        scale = radii[ix % len(radii)]
        a = powers[(ix // len(radii)) % len(powers)]
    exponent = ((ix * 97 + 3) % 3233).double() / 10 - 323
    width = torch.exp(exponent * math.log(10.0))
    offsets = torch.tensor([0.0, 1e-303, 1e-14, 1e-7, 0.03, 2.0, 100.0], device=device, dtype=dt)
    left = offsets[(ix // 13) % len(offsets)]
    upper = torch.where(ix % 23 == 2, width * 0.8, torch.maximum(width * 4, torch.full_like(width, 1e-300)))
    y = chart91.h_difference(left, width, scale, a)
    y = torch.where(ix % 41 == 0, 0.0, y)
    return left, y, scale, a, upper


def _inverse_errors(expected, actual):
    """Relative error for normal outputs, exact integer ULP error for subnormals."""
    magnitude = torch.maximum(expected.abs(), actual.abs())
    normal = magnitude >= torch.finfo(expected.dtype).tiny
    relative = torch.where(normal, (expected - actual).abs() / torch.where(normal, magnitude, 1.0), 0.0)
    # A positive FP64 value below tiny encodes its exact number of minimum
    # subnormals in the significand. Count those directly. Dividing by the
    # minimum subnormal as a Python scalar can lower to an overflowing
    # reciprocal and turn an exact match into 0 * inf = NaN on CUDA.
    e = expected.abs().contiguous().view(torch.int64)
    a = actual.abs().contiguous().view(torch.int64)
    e = torch.where(normal, 0, e)
    a = torch.where(normal, 0, a)
    ulps = torch.where((expected < 0) == (actual < 0), (e - a).abs(), e + a)
    return relative, ulps


def _check_inverse_errors(device):
    # Zero, same sign, opposite signs, and the first normal value.
    u = math.ulp(0.0)
    tiny = torch.finfo(torch.float64).tiny
    expected = torch.tensor([0.0, u, -u, tiny, 1.0], dtype=torch.float64, device=device)
    actual = torch.tensor([0.0, 3 * u, u, tiny, 1.0], dtype=torch.float64, device=device)
    rel, ulps = _inverse_errors(expected, actual)
    torch.testing.assert_close(rel, torch.zeros_like(rel), atol=0, rtol=0)
    torch.testing.assert_close(ulps, torch.tensor([0, 2, 2, 0, 0], device=device), atol=0, rtol=0)


def compare_shifted(shapes, repeats, device):
    rows = []
    for n in shapes:
        for scalar in (False, True):
            args = _shift_inputs(n, device, scalar=scalar)
            for label, ref, fused, inputs in (
                ("shifted", chart91._inverse_difference, _run_inverse_difference, args),
                ("unshifted", chart91.h_inverse, _run_h_inverse, args[1:4]),
            ):
                expected = ref(*inputs)
                actual = fused(*inputs)
                if not torch.equal(actual, fused(*inputs)):
                    raise AssertionError(f"{label} inverse is not deterministic for shape {n}")
                relative, subnormal_ulp = _inverse_errors(expected, actual)
                zero_input = args[1] == 0
                row = dict(
                    family=label, size=n, parameters="scalar" if scalar else "vector",
                    bitwise_equal=bool(torch.equal(expected, actual)),
                    all_finite=bool(torch.isfinite(actual).all()),
                    exact_zero=bool((actual[zero_input] == expected[zero_input]).all()),
                    max_normal_relative_error=float(relative.max()),
                    max_subnormal_ulp_error=int(subnormal_ulp.max()),
                )
                row["reference_ms"] = _elapsed(ref, inputs, repeats)
                row["fused_ms"] = _elapsed(fused, inputs, repeats)
                row["speedup"] = row["reference_ms"] / row["fused_ms"]
                row["pass"] = (
                    row["all_finite"] and row["exact_zero"]
                    and row["max_normal_relative_error"] <= 1e-12
                    and row["max_subnormal_ulp_error"] <= 2
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--shapes", nargs="+", type=int, default=[1, 7, 32, 127, 128, 513, 1024, 1024, 4096])
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--offset", type=float, default=1e-11)
    parser.add_argument("--cpu-fallback-only", action="store_true")
    parser.add_argument("--family", choices=("polar", "shifted", "both"), default="polar")
    args = parser.parse_args()
    if args.repeats < 1 or min(args.shapes) < 1 or not math.isfinite(args.offset) or args.offset <= 0:
        parser.error("positive shapes, repeats and offset are required")
    ref = chart91.polar_inverse_distances
    ref_shifted, ref_h = chart91._inverse_difference, chart91.h_inverse
    cpu = _inputs(1024, args.offset, torch.device("cpu"))
    cpu_shift = _shift_inputs(1024, torch.device("cpu"), scalar=False)
    polar = args.family in ("polar", "both")
    shifted = args.family in ("shifted", "both")
    _check_inverse_errors(torch.device("cpu"))
    old_rng = torch.random.get_rng_state()
    restore = install(mode=args.family)
    try:
        torch.testing.assert_close(chart91.polar_inverse_distances(*cpu), ref(*cpu), atol=0, rtol=0)
        torch.testing.assert_close(chart91._inverse_difference(*cpu_shift), ref_shifted(*cpu_shift), atol=0, rtol=0)
        torch.testing.assert_close(chart91.h_inverse(*cpu_shift[1:4]), ref_h(*cpu_shift[1:4]), atol=0, rtol=0)
        assert torch.equal(old_rng, torch.random.get_rng_state())
    finally:
        restore()
    assert chart91.polar_inverse_distances is ref and chart91._inverse_difference is ref_shifted and chart91.h_inverse is ref_h
    if args.cpu_fallback_only:
        print("CPU reference fallbacks, RNG state and restore verified", flush=True)
        return 0
    if not torch.cuda.is_available() or triton is None:
        parser.error("CUDA and Triton are required for the fused comparison")
    device = torch.device("cuda")
    torch.cuda.init()
    rng = torch.cuda.get_rng_state(device)
    _check_inverse_errors(device)
    rows = compare(args.shapes, args.repeats, device, args.offset) if polar else []
    if shifted:
        rows += compare_shifted(args.shapes, args.repeats, device)
    restore = install(mode=args.family)
    try:
        if polar:
            args0 = _inputs(127, args.offset, device)
            torch.testing.assert_close(chart91.polar_inverse_distances(*args0), _run(*args0), atol=0, rtol=0)
            unsupported = tuple(x.reshape(127, 1).expand(127, 2) for x in args0[:3]) + args0[3:]
            assert not supported(*unsupported)
            torch.testing.assert_close(chart91.polar_inverse_distances(*unsupported), ref(*unsupported), atol=0, rtol=0)
        if shifted:
            args0 = _shift_inputs(127, device, scalar=True)
            torch.testing.assert_close(chart91._inverse_difference(*args0), _run_inverse_difference(*args0), atol=0, rtol=0)
            torch.testing.assert_close(chart91.h_inverse(*args0[1:4]), _run_h_inverse(*args0[1:4]), atol=0, rtol=0)
            unsupported = tuple(x.reshape(127, 1).expand(127, 2) if isinstance(x, torch.Tensor) else x for x in args0)
            assert not _shift_eligible(unsupported[1], unsupported)
            torch.testing.assert_close(chart91._inverse_difference(*unsupported), ref_shifted(*unsupported), atol=0, rtol=0)
    finally:
        restore()
    assert torch.equal(rng, torch.cuda.get_rng_state(device))
    report = dict(cuda=torch.cuda.get_device_name(device), torch=torch.__version__, family=args.family,
                  triton=triton.__version__, cases=rows, passed=all(row["pass"] for row in rows))
    if args.out:
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
