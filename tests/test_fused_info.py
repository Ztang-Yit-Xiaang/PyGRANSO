"""The norms and sums of a termination check on CUDA as kernels (``torchInfoKernel``).

They must give the bits of the tensor operations they replace, for the special
values those operations treat separately, and, through a whole solve, the bits
of pinned OSQP C.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import paired_settings, pinned_dll_path
from test_pinned_double_sparse_input import (
    _assert_same,
    _problem,
    _StoredSession,
    _torch_solve,
)

import pygranso.private.torchCUDAKernel as cuda_kernel
import pygranso.private.torchInfoKernel as info_kernel
import pygranso.private.torchOSQP as torch_osqp
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
    pytest.mark.skipif(
        not pinned_dll_path().is_file(), reason="pinned OSQP C library is unavailable"
    ),
]

SPECIAL = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-16, -1e-16, 1e-15, -3e-15, 1e30, -1e30])


def _bits(value):
    return np.ascontiguousarray(value.detach().cpu().numpy().astype("<f8")).tobytes()


def _vector(rng, size, kind):
    values = rng.standard_normal(size)
    if kind == "zeros":
        values = rng.choice(np.array([0.0, -0.0]), size)
    elif kind == "special":
        mask = rng.random(size) < 0.4
        values = np.where(mask, rng.choice(SPECIAL, size), values)
    elif kind == "large":
        values = values * 10.0 ** rng.integers(-12, 13, size)
    return torch.tensor(values, dtype=torch.float64, device="cuda")


def test_kernels_are_available_on_this_machine():
    v = torch.ones(3, dtype=torch.float64, device="cuda")
    assert info_kernel.info_norms(v, v, v, v, v, None, None) is not None
    assert info_kernel.objective_terms(v, v, v, v, v, v, 1e26, 1e-15) is not None


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("kind", ["normal", "zeros", "special", "large"])
@pytest.mark.parametrize("shape", [(1, 1), (7, 3), (3, 7), (40, 40), (300, 513), (1000, 2)])
def test_norms_match_the_tensor_operations(shape, kind, scaled, monkeypatch):
    n, m = shape
    rng = np.random.default_rng(n * 31 + m + len(kind))
    Px, ATy, q = (_vector(rng, n, kind) for _ in range(3))
    Ax, z = (_vector(rng, m, kind) for _ in range(2))
    Dinv = _vector(rng, n, "normal").abs() + 0.1 if scaled else None
    Einv = _vector(rng, m, "normal").abs() + 0.1 if scaled else None
    cost_inverse = torch.tensor(3.7, dtype=torch.float64, device="cuda") if scaled else 1.0

    def results():
        normalizers = torch_osqp._termination_normalizers(Ax, Px, ATy, q, z, Dinv, Einv, cost_inverse)
        plain = torch_osqp._residual_normalizers(None, q, None, None, z, None, products=(Ax, Px, ATy))
        return [_bits(torch.as_tensor(v)) for v in (*normalizers, *plain)]

    def residuals():
        # _residuals with given products; its scaling argument is replaced by the inverses used here
        if scaled:
            monkeypatch.setattr(torch_osqp, "_scaling_inverses", lambda scaling: (Dinv, Einv, cost_inverse))
        values, normalizers = torch_osqp._residuals(
            None, q, None, None, z, None, 1e-3, 1e-3,
            scaling={} if scaled else None, return_normalizers=True, products=(Ax, Px, ATy),
        )
        return [_bits(torch.as_tensor(v)) for v in (*values, *normalizers)]

    calls = []
    original = info_kernel.info_norms
    monkeypatch.setattr(info_kernel, "info_norms", lambda *a: calls.append(1) or original(*a))
    monkeypatch.setattr(torch_osqp, "FUSED_INFO", True)
    fused = results() + residuals()
    assert len(calls) == 3  # every function went through the kernel
    monkeypatch.setattr(torch_osqp, "FUSED_INFO", False)
    assert fused == results() + residuals()
    assert len(calls) == 3


@pytest.mark.parametrize("bounds", ["finite", "mixed", "infinite"])
@pytest.mark.parametrize("kind", ["normal", "zeros", "special", "large"])
@pytest.mark.parametrize("shape", [(1, 1), (7, 3), (3, 7), (40, 40), (511, 513), (1000, 2)])
def test_objective_terms_match_the_tensor_operations(shape, kind, bounds, monkeypatch):
    n, m = shape
    rng = np.random.default_rng(n * 17 + m + len(kind) + len(bounds))
    Px, q, x = (_vector(rng, n, kind) for _ in range(3))
    y = _vector(rng, m, kind)
    lower = -rng.random(m) - 0.5
    upper = rng.random(m) + 0.5
    if bounds != "finite":
        share = 0.3 if bounds == "mixed" else 1.0
        lower = np.where(rng.random(m) < share, -1e30, lower)
        upper = np.where(rng.random(m) < share, 1e30, upper)
    if bounds == "mixed":
        lower = np.where(rng.random(m) < 0.2, 0.0, lower)   # a bound at zero
        upper = np.where(rng.random(m) < 0.2, -0.0, upper)
    l = torch.tensor(lower, dtype=torch.float64, device="cuda")
    u = torch.tensor(upper, dtype=torch.float64, device="cuda")
    cost = torch.tensor(0.37, dtype=torch.float64, device="cuda")

    def values():
        out = torch_osqp._compute_obj_val_dual_gap(None, q, l, u, x, y, cost, 1e-3, 1e-3, Px=Px)
        return {key: _bits(torch.as_tensor(value)) for key, value in out.items()}

    calls = []
    original = info_kernel.objective_terms
    monkeypatch.setattr(info_kernel, "objective_terms", lambda *a: calls.append(1) or original(*a))
    monkeypatch.setattr(torch_osqp, "FUSED_INFO", True)
    fused = values()
    assert calls == [1]
    monkeypatch.setattr(torch_osqp, "FUSED_INFO", False)
    assert fused == values()
    assert calls == [1]


@pytest.mark.parametrize("polishing", [0, 1])
@pytest.mark.parametrize("seed", range(8))
def test_whole_solve_matches_pinned_c_with_and_without_the_info_kernels(seed, polishing, monkeypatch):
    data, stored = _problem(seed)
    c, t = paired_settings(polishing=polishing)
    with _StoredSession(data, stored, monkeypatch, **c) as session:
        reference = session.solve()
    calls = []
    norms, terms = info_kernel.info_norms, info_kernel.objective_terms
    monkeypatch.setattr(info_kernel, "info_norms", lambda *a: calls.append("n") or norms(*a))
    monkeypatch.setattr(info_kernel, "objective_terms", lambda *a: calls.append("o") or terms(*a))
    for fused in (True, False):
        monkeypatch.setattr(torch_osqp, "FUSED_INFO", fused)
        del calls[:]
        x, info = _torch_solve(data, stored, "csc", "cuda", t, TorchOSQPWorkspace())
        _assert_same(reference, x, info)
        if fused:
            assert "n" in calls and "o" in calls
        else:
            assert calls == []


def test_generated_code_has_no_fused_multiply_add():
    v = torch.ones(3, dtype=torch.float64, device="cuda")
    assert info_kernel.info_norms(v, v, v, v, v, v, v) is not None
    text = cuda_kernel.ptx("cuda", info_kernel.SOURCE)
    assert text is not None
    assert "fma" not in text
    assert text.count("mul.rn.f64") >= 11
    assert text.count("add.rn.f64") >= 2
    assert text.count("sub.rn.f64") >= 1


@pytest.mark.parametrize("lengths", [(1,), (0, 3, 0), (511, 512, 513), (5, 2000, 1, 700)])
def test_several_ordered_sums_match_the_single_sum(lengths):
    import pygranso.private.torchCSC as torch_csc

    rng = np.random.default_rng(sum(lengths))
    values = rng.standard_normal(sum(lengths)) * 10.0 ** rng.integers(-9, 9, sum(lengths))
    values[::7] = -0.0
    terms = torch.tensor(values, dtype=torch.float64, device="cuda")
    bounds = np.concatenate(([0], np.cumsum(lengths)))
    pointers = torch.tensor(bounds, dtype=torch.int64, device="cuda")
    together = torch_csc.chain_sums(terms, pointers)
    assert together is not None and together.shape == (len(lengths),)
    for index, (first, last) in enumerate(zip(bounds, bounds[1:])):
        acc = 0.0
        for v in values[first:last].tolist():
            acc = acc + v
        assert _bits(together[index]) == _bits(torch.tensor(acc, dtype=torch.float64))
        if last > first:
            assert _bits(together[index]) == _bits(torch_csc.chain_sum(terms[first:last]))
