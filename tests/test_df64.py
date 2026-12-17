# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""df64 (double-float) arithmetic validation: GPU results against host fp64 references."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from engine.backend.compute.device import create_slang_session

pytestmark = pytest.mark.gpu

SHADER = Path(__file__).parent / "shaders" / "df64_validate.slang"


def _pack_pair(x: np.ndarray) -> np.ndarray:
    """float64 values as interleaved hi/lo float32 pairs (the df64 storage layout)."""
    hi = x.astype(np.float32)
    lo = (x - hi.astype(np.float64)).astype(np.float32)
    out = np.empty((x.size, 2), dtype=np.float32)
    out[:, 0] = hi.ravel()
    out[:, 1] = lo.ravel()
    return out.reshape(-1)


def _unpack_pair(raw: np.ndarray) -> np.ndarray:
    pairs = raw.reshape(-1, 2).astype(np.float64)
    return pairs[:, 0] + pairs[:, 1]


def test_df64_ops_match_fp64_reference(gpu_device) -> None:
    device = gpu_device
    rng = np.random.default_rng(2026)
    n = 64
    # Wide dynamic range: keypoint-like [0.1, 4000], tiny residuals, near-cancellation pairs.
    a = np.concatenate([
        rng.uniform(0.1, 4000.0, n // 2),
        rng.uniform(1e-8, 1e-3, n // 2),
    ])
    b = np.concatenate([
        rng.uniform(0.1, 4000.0, n // 2),
        rng.uniform(1e-8, 1e-3, n // 2),
    ])
    # A few exact-cancellation traps: b = -a forces carry propagation through the pair.
    a[-4:] = [1.5, 1234.5678, 1e-6, 299792458.0]
    b[-4:] = [1.5000000000001, -1234.5677, 9e-7, 2.5]

    input_arr = np.zeros(n * 4, dtype=np.float32)
    input_arr.reshape(n, 4)[:, 0:2] = _pack_pair(a).reshape(n, 2)
    input_arr.reshape(n, 4)[:, 2:4] = _pack_pair(b).reshape(n, 2)

    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    inp = device.create_buffer(size=input_arr.nbytes, usage=usage, memory_type=spy.MemoryType.device_local)
    inp.copy_from_numpy(input_arr)
    out = device.create_buffer(size=n * 5 * 2 * 4, usage=usage, memory_type=spy.MemoryType.device_local)
    device.wait_for_idle()

    # df64's error-free transforms need precise fp mode; compile in a dedicated session.
    own = device.slang_session.desc.compiler_options
    session = device.create_slang_session(compiler_options=spy.SlangCompilerOptions({
        "include_paths": own.include_paths,
        "floating_point_mode": spy.SlangFloatingPointMode.precise,
    }))
    program = session.load_program(str(SHADER), ["df64_validate"])
    kernel = device.create_compute_kernel(program)
    kernel.dispatch(thread_count=[n, 1, 1], input=inp, output=out)
    device.wait_for_idle()

    got = _unpack_pair(out.to_numpy().view(np.float32).reshape(-1)).reshape(n, 5)
    ref = np.stack([a + b, a * b, a / b, a - b, np.sqrt(np.abs(a)) * np.sign(a)], axis=1)
    # sqrt of negative inputs is defined as 0 in the kernel; clip the reference the same way.
    ref[:, 4] = np.where(a > 0, np.sqrt(a), 0.0)

    # Cancellation amplifies input rounding: near-cancelling pairs cannot do better than
    # the operands' own representation error (even exact fp64 arithmetic cannot: the inputs
    # themselves are rounded). Tolerance scales with operand magnitude, not just result.
    op_scale = np.maximum(np.abs(a), np.abs(b))
    for op_idx, name in enumerate(("add", "mul", "div", "sub", "sqrt")):
        g, r = got[:, op_idx], ref[:, op_idx]
        scale = np.maximum(np.abs(r), op_scale if name in ("add", "sub") else np.abs(r))
        rel = np.abs(g - r) / np.maximum(scale, 1e-300)
        worst = rel.max()
        # df64 carries ~48 bits: relative error must stay near 2^-46, far beyond fp32's 2^-24.
        assert worst < 1e-13, f"{name}: worst relative error {worst:.3e} (fp32 floor would be ~1e-7)"
        # and it must be much better than fp32 could do at all:
        fp32_rel = np.abs(r.astype(np.float32).astype(np.float64) - r) / np.maximum(scale, 1e-300)
        assert worst < fp32_rel.max() or fp32_rel.max() < 1e-13, \
            f"{name}: df64 error {worst:.3e} not better than fp32 storage {fp32_rel.max():.3e}"

def test_df64_constructors_comparisons_and_conversions(gpu_device) -> None:
    """The semantics regressions: small whole numbers must construct exactly at runtime
    (or 1/3 turns into a division by a zero high limb), NaN comparisons are false as in
    fp64, and the truncating int conversions follow double->int toward zero. The operands
    arrive in buffers: compile-time constants would be folded, testing nothing."""
    device = gpu_device
    # One input pair: a NaN (hi NaN, lo 0) for the comparison cases.
    input_arr = np.array([np.nan, 0.0], dtype=np.float32)
    ints_arr = np.array([1, 3, 2, 7, 6, 1000000, 11, 5], dtype=np.uint32)
    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    inp = device.create_buffer(size=input_arr.nbytes, usage=usage, memory_type=spy.MemoryType.device_local)
    inp.copy_from_numpy(input_arr)
    ints = device.create_buffer(size=ints_arr.nbytes, usage=usage, memory_type=spy.MemoryType.device_local)
    ints.copy_from_numpy(ints_arr)
    out = device.create_buffer(size=32 * 4, usage=usage, memory_type=spy.MemoryType.device_local)
    device.wait_for_idle()

    own = device.slang_session.desc.compiler_options
    session = device.create_slang_session(compiler_options=spy.SlangCompilerOptions({
        "include_paths": own.include_paths,
        "floating_point_mode": spy.SlangFloatingPointMode.precise,
    }))
    program = session.load_program(str(SHADER), ["df64_validate_semantics"])
    kernel = device.create_compute_kernel(program)
    kernel.dispatch(thread_count=[1, 1, 1], input=inp, ints=ints, output=out)
    device.wait_for_idle()

    raw = out.to_numpy().view(np.float32)
    pairs = _unpack_pair(raw[:10])
    # Small whole numbers construct exactly: the divisions and products are the fp64 values.
    expected = [1.0 / 3.0, 4.0, 42.0, 1e-6, -8.0]
    for got, ref, name in zip(pairs, expected, ("1/3", "2+2", "7*6", "1/1e6", "3-11")):
        assert np.isfinite(got), f"{name}: not finite ({got}) — integer construction broken"
        assert abs(got - ref) <= 1e-13 * max(abs(ref), 1e-300), f"{name}: {got} != {ref}"

    # NaN comparisons all false; the true-true controls prove the harness itself works.
    flags = raw[10:19]
    want = [0, 0, 0, 0, 1, 1, 0, 0, 0]
    names = ["nan<=1", "nan>=1", "1<=nan", "1>=nan", "1<=1", "1>=1", "nan<1", "nan>1", "nan==nan"]
    for got, w, name in zip(flags, want, names):
        assert got == float(w), f"{name}: expected {bool(w)}, got {bool(got)}"

    # Truncating conversions toward zero.
    conv = raw[19:24]
    for got, ref, name in zip(conv, (3, -3, 3, 2, -2), ("int(11/3)", "int(-11/3)", "uint(11/3)", "int(5/2)", "int(-5/2)")):
        assert got == float(ref), f"{name}: expected {ref}, got {got}"


def test_df64_eigenvector_with_vanishing_off_diagonals(gpu_device) -> None:
    """Jacobi drives the off-diagonal entries to the bottom of fp32's range, where dividing by
    them gives NaN: the triangulation then lost a hypothesis and took a worse point."""
    device = gpu_device
    rng = np.random.default_rng(139)
    n = 4096
    # As from triangulation: three clear eigenvalues and a small one, of the point sought.
    axes = np.linalg.qr(rng.normal(size=(n, 4, 4)))[0]
    values = np.stack([10.0 ** rng.uniform(-9, -6, n), *rng.uniform(0.5, 200.0, (3, n))], axis=1)
    matrices = np.einsum("nik,nk,njk->nij", axes, values, axes)
    # And the entry itself, on every pair of axes the solver rotates.
    for i, tiny in enumerate((1.2e-38, -2.4e-38, 1e-37, 1e-30, 1e-20, 1e-10)):
        matrices[i] = np.diag([2.0, 150.0, 30.0, 1e-7])
        matrices[i][np.triu_indices(4, 1)] = tiny
    upper = np.triu_indices(4)
    packed = _pack_pair(matrices[:, upper[0], upper[1]].reshape(-1)).copy()

    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    inp = device.create_buffer(size=packed.nbytes, usage=usage, memory_type=spy.MemoryType.device_local)
    inp.copy_from_numpy(packed)
    out = device.create_buffer(size=n * 4 * 2 * 4, usage=usage, memory_type=spy.MemoryType.device_local)
    session = device.create_slang_session(compiler_options=spy.SlangCompilerOptions({
        "include_paths": device.slang_session.desc.compiler_options.include_paths,
        "floating_point_mode": spy.SlangFloatingPointMode.precise,
    }))
    kernel = device.create_compute_kernel(session.load_program(str(SHADER.with_name("df64_eigen.slang")), ["df64_eigen"]))
    kernel.dispatch(thread_count=[n, 1, 1], input=inp, output=out, count=n)
    device.wait_for_idle()

    got = _unpack_pair(out.to_numpy().view(np.float32).reshape(-1)).reshape(n, 4)
    bad = np.flatnonzero(~np.isfinite(got).all(1))
    assert len(bad) == 0, f"{len(bad)} of {n} eigenvectors are not finite, first {bad[:8]}"
    assert (got[:, 3] == 1.0).all()
    # As unit vectors: the dehomogenized point grows without limit as w goes to 0.
    vector = np.column_stack([got[:, :3], np.ones(n)])
    vector /= np.linalg.norm(vector, axis=1, keepdims=True)
    expected = np.linalg.eigh(matrices, UPLO="U")[1][:, :, 0]
    expected *= np.where(expected[:, 3:] < 0, -1.0, 1.0)
    assert np.abs(vector - expected).max() < 1e-10


@pytest.mark.parametrize("mode, tolerance", [("SFM_NO_DOUBLE", 1e-3), ("SFM_DF64", 1e-9)])
def test_match_eigenvector_without_doubles(gpu_device, mode, tolerance) -> None:
    """The two-view refinement on cards without doubles: theta squared overflows as Jacobi
    converges, and in plain float the square root made NaN of it, so every refinement was lost."""
    device = gpu_device
    rng = np.random.default_rng(9)
    n = 256
    axes = np.linalg.qr(rng.normal(size=(n, 9, 9)))[0]
    values = np.column_stack([rng.uniform(0.0, 0.01, n), rng.uniform(1.0, 200.0, (n, 8))])
    matrices = np.einsum("nik,nk,njk->nij", axes, values, axes)
    df64 = mode == "SFM_DF64"
    data = _pack_pair(matrices.reshape(-1)) if df64 else matrices.astype(np.float32).reshape(-1)
    size = 8 if df64 else 4

    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    inp = device.create_buffer(size=data.nbytes, struct_size=size, usage=usage, memory_type=spy.MemoryType.device_local)
    inp.copy_from_numpy(data)
    out = device.create_buffer(size=n * 9 * size, struct_size=size, usage=usage, memory_type=spy.MemoryType.device_local)
    session = create_slang_session(device, {mode: "1"})
    kernel = device.create_compute_kernel(session.load_program(str(SHADER.with_name("match_eigen.slang")), ["match_eigen"]))
    kernel.dispatch(thread_count=[n, 1, 1], input=inp, output=out, count=n)
    device.wait_for_idle()

    raw = out.to_numpy().view(np.float32).reshape(-1)
    got = (_unpack_pair(raw) if df64 else raw.astype(np.float64)).reshape(n, 9)
    bad = np.flatnonzero(~np.isfinite(got).all(1))
    assert len(bad) == 0, f"{len(bad)} of {n} eigenvectors are not finite"
    expected = np.linalg.eigh(matrices)[1][:, :, 0]
    expected *= np.sign((got * expected).sum(1, keepdims=True))
    assert np.abs(got - expected).max() < tolerance
