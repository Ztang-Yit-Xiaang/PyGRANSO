"""The compiled vector.c loops give the bits of the tensor forms in torchOSQP.

Float64 on the CPU only.  The tensor forms are the reference: the other test
modules compare them with the pinned C library.
"""

import itertools

import numpy as np
import pytest
import torch
from pinned_osqp_c_session import paired_settings

from pygranso.private import torchOSQP as direct
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace

pytest.importorskip("pygranso.private.torchVectorCompiled")

SPECIAL = [0.0, -0.0, 1.0, -1.0, 1e16, -1e16, 1e-320, -1e-320, 1e308, -1e308,
           float("inf"), float("-inf"), float("nan")]


def _bits(tensor):
    return tensor.detach().numpy().tobytes()


def _vectors():
    rng = np.random.default_rng(0)
    for size in (1, 2, 7, 64, 1000):
        yield torch.tensor(rng.standard_normal(size))
        # Values that cancel, so that the order of the additions matters.
        yield torch.tensor(rng.choice([1e16, -1e16, 1.0, -1.0, 3.0, 0.0, -0.0], size=size))
    yield torch.zeros(5, dtype=torch.float64)
    yield -torch.zeros(5, dtype=torch.float64)
    for values in itertools.product(SPECIAL, repeat=2):
        yield torch.tensor(values, dtype=torch.float64)


def _both(monkeypatch, function, *arguments):
    results = []
    for use in (True, False):
        monkeypatch.setattr(direct, "COMPILED_VECTOR_OPS", use)
        assert all(direct._compiled_vector(a) == use for a in arguments)
        results.append(function(*arguments))
    first, second = results
    assert first.dtype == second.dtype == torch.float64
    assert first.shape == second.shape == torch.Size([])
    return first, second


def test_infinity_norm_has_the_bits_of_the_tensor_form(monkeypatch):
    for vector in _vectors():
        first, second = _both(monkeypatch, direct._inf_norm, vector)
        assert _bits(first) == _bits(second)


def test_dot_product_has_the_bits_of_the_tensor_form(monkeypatch):
    vectors = list(_vectors())
    by_size = {}
    for vector in vectors:
        by_size.setdefault(vector.numel(), []).append(vector)
    for group in by_size.values():
        for a, b in itertools.product(group[:12], repeat=2):
            first, second = _both(monkeypatch, direct._dot, a, b)
            # NaN payloads are not compared: both forms return a NaN.
            if torch.isnan(first) or torch.isnan(second):
                assert torch.isnan(first) and torch.isnan(second)
            else:
                assert _bits(first) == _bits(second)


def test_other_inputs_keep_the_tensor_form():
    assert not direct._compiled_vector(torch.ones(3, dtype=torch.float32))
    assert not direct._compiled_vector(torch.ones((2, 2), dtype=torch.float64))
    assert not direct._compiled_vector(torch.zeros(0, dtype=torch.float64))
    assert direct._inf_norm(torch.zeros(0, dtype=torch.float64)).item() == 0.0
    assert direct._inf_norm(torch.ones(3, dtype=torch.float32)).dtype == torch.float32


@pytest.mark.parametrize("scaling", [0, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_solver_gives_the_same_bits_with_and_without_the_compiled_vector_loops(monkeypatch, scaling, seed):
    rng = np.random.default_rng(seed)
    n, m = 13, 10
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    args = [torch.tensor(v, dtype=torch.float64) for v in (P, rng.standard_normal(n), A, center - 1.0, center + 1.0)]
    settings = paired_settings(scaling=scaling)[1] | {"return_state": False}
    results = []
    for use in (True, False):
        monkeypatch.setattr(direct, "COMPILED_VECTOR_OPS", use)
        x, info = direct.solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())
        results.append((x, info))
    (x1, i1), (x2, i2) = results
    assert i1["status_val"] == i2["status_val"] and i1["admm_iterations"] == i2["admm_iterations"]
    assert _bits(x1) == _bits(x2) and _bits(i1["public_y"]) == _bits(i2["public_y"])
    for key in ("objective", "dual_objective", "duality_gap", "primal_residual", "dual_residual", "rho_estimate"):
        assert np.float64(i1[key]).tobytes() == np.float64(i2[key]).tobytes(), key
