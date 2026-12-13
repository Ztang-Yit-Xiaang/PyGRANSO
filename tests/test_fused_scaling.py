"""``scale_data`` on CUDA as kernels (``torchScalingKernel``).

A pass must give the bits of the tensor operations of ``_scale_data`` for the
values those treat separately (norms below 1e-4 and above 1e4, empty rows and
columns, signed zeros, infinities), and, through a whole solve, the bits of
pinned OSQP C.  Float64 only.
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
import pygranso.private.torchOSQP as torch_osqp
import pygranso.private.torchScalingKernel as scaling_kernel
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchCSC import CSCMatrix

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
    pytest.mark.skipif(
        not pinned_dll_path().is_file(), reason="pinned OSQP C library is unavailable"
    ),
]


def _bits(value):
    return np.ascontiguousarray(value.detach().cpu().numpy().astype("<f8")).tobytes()


def _data(n, m, kind, seed):
    rng = np.random.default_rng(seed)
    P = np.triu(rng.standard_normal((n, n)) * (rng.random((n, n)) < 0.3))
    A = rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.3)
    q = rng.standard_normal(n)
    if kind == "small":
        P, A, q = P * 1e-7, A * 1e-6, q * 1e-9
    elif kind == "large":
        P, A, q = P * 1e7, A * 1e9, q * 1e12
    elif kind == "mixed":
        P = P * 10.0 ** rng.integers(-9, 9, P.shape)
        A = A * 10.0 ** rng.integers(-9, 9, A.shape)
        q = q * 10.0 ** rng.integers(-9, 9, n)
    elif kind == "empty":
        P[:, ::3] = 0.0
        A[:, ::3] = 0.0          # columns without any entry
        A[::2, :] = 0.0          # rows without any entry
        q[::4] = -0.0
    elif kind == "infinite":
        if n > 1 and m > 1:
            A[m // 2, n // 2] = np.inf
            P[0, n - 1] = -np.inf
    tensor = lambda v: torch.tensor(v, dtype=torch.float64, device="cuda")
    return CSCMatrix.from_dense(tensor(P)), tensor(q), CSCMatrix.from_dense(tensor(A))


def test_kernels_are_available_on_this_machine():
    P, q, A = _data(5, 4, "normal", 0)
    assert scaling_kernel.applies(P, q, A)
    D, E = torch.ones(5, dtype=torch.float64, device="cuda"), torch.ones(4, dtype=torch.float64, device="cuda")
    assert scaling_kernel.Pass(P, A, q.clone(), D, E).ready


@pytest.mark.parametrize("passes", [1, 2, 10])
@pytest.mark.parametrize("kind", ["normal", "small", "large", "mixed", "empty", "infinite"])
@pytest.mark.parametrize("shape", [(1, 1), (6, 3), (3, 6), (40, 25), (130, 260)])
def test_scale_data_matches_the_tensor_operations(shape, kind, passes, monkeypatch):
    n, m = shape
    P, q, A = _data(n, m, kind, n * 13 + m + len(kind))
    kept = [_bits(v) for v in (P.values, A.values, q)]
    calls = []
    original = scaling_kernel.Pass.run
    monkeypatch.setattr(scaling_kernel.Pass, "run", lambda self, *a: calls.append(1) or original(self, *a))

    def scaled(fused):
        monkeypatch.setattr(torch_osqp, "FUSED_SCALING", fused)
        D, E, cost, P_s, A_s, q_s = torch_osqp._scale_data(P, q, A, passes)
        assert P_s.pattern is P.pattern and A_s.pattern is A.pattern
        return [_bits(v) for v in (D, E, cost, P_s.values, A_s.values, q_s)]

    fused = scaled(True)
    assert len(calls) == passes
    assert fused == scaled(False)
    assert len(calls) == passes
    # The inputs are not changed.
    assert kept == [_bits(v) for v in (P.values, A.values, q)]


@pytest.mark.parametrize("polishing", [0, 1])
@pytest.mark.parametrize("seed", range(8))
def test_whole_solve_matches_pinned_c_with_and_without_the_scaling_kernels(seed, polishing, monkeypatch):
    data, stored = _problem(seed)
    c, t = paired_settings(polishing=polishing)
    with _StoredSession(data, stored, monkeypatch, **c) as session:
        reference = session.solve()
    calls = []
    original = scaling_kernel.Pass.run
    monkeypatch.setattr(scaling_kernel.Pass, "run", lambda self, *a: calls.append(1) or original(self, *a))
    for fused in (True, False):
        monkeypatch.setattr(torch_osqp, "FUSED_SCALING", fused)
        del calls[:]
        x, info = _torch_solve(data, stored, "csc", "cuda", t, TorchOSQPWorkspace())
        _assert_same(reference, x, info)
        assert len(calls) == (c["scaling"] if fused else 0)


def test_generated_code_has_no_fused_multiply_add():
    P, q, A = _data(5, 4, "normal", 0)
    D, E = torch.ones(5, dtype=torch.float64, device="cuda"), torch.ones(4, dtype=torch.float64, device="cuda")
    assert scaling_kernel.Pass(P, A, q.clone(), D, E).ready
    text = cuda_kernel.ptx("cuda", scaling_kernel.SOURCE)
    assert text is not None
    assert "fma" not in text
    assert text.count("mul.rn.f64") >= 7
    assert text.count("sqrt.rn.f64") >= 2
    # 1.0 / x is emitted as the rounded reciprocal instruction.
    assert text.count("div.rn.f64") + text.count("rcp.rn.f64") >= 2
