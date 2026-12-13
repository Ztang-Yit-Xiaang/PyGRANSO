"""Fewer calls around the compiled loops: ``as_array`` and the reused
reciprocals of the scaling.

``torchCSC.as_array`` gives the NumPy view that ``detach().numpy()`` gave.
``torchOSQP._scaling_inverses`` takes ``D.reciprocal()``, ``E.reciprocal()``
and ``cost.reciprocal()`` once per scaling.  Neither changes a value, so every
solve must give the same bits with ``REUSE_SCALING_INVERSES`` on and off, and
the bits of the pinned C library.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import pinned_dll_path
from pinned_osqp_c_session import PinnedOSQPSession, paired_settings

import pygranso.private.torchOSQP as direct
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchCSC import as_array
from pygranso.private.torchOSQP import solve_torch_osqp_direct

needs_dll = pytest.mark.skipif(
    pinned_dll_path() is None, reason="the pinned OSQP C library is not available"
)
INFO_FLOATS = (
    "objective", "dual_objective", "duality_gap", "primal_residual", "dual_residual",
    "eps_primal", "eps_dual", "eps_duality_gap", "rel_kkt_error", "rho_estimate",
)
INFO_COUNTS = ("status_val", "admm_iterations", "factorization_count", "rho_updates")


def _bits(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value, dtype="<f8")).tobytes()


def test_as_array_is_the_view_that_detach_numpy_gave():
    vector = torch.tensor([1.5, -0.0, float("nan"), 3.0], dtype=torch.float64)
    array = as_array(vector)
    assert array.flags.c_contiguous and np.shares_memory(array, vector.numpy())
    assert array.tobytes() == vector.detach().numpy().tobytes()

    with_grad = vector.clone().requires_grad_(True)
    array = as_array(with_grad)
    assert np.shares_memory(array, with_grad.detach().numpy())
    assert array.tobytes() == vector.numpy().tobytes()

    every_other = torch.arange(10, dtype=torch.float64)[::2]
    array = as_array(every_other)
    assert array.flags.c_contiguous
    assert array.tobytes() == np.ascontiguousarray(every_other.detach().numpy()).tobytes()

    empty = torch.zeros(0, dtype=torch.float64)
    assert as_array(empty).size == 0


def _scaling(seed, n=5, m=4):
    rng = np.random.default_rng(seed)
    return {
        "D": torch.tensor(10.0 ** rng.uniform(-3, 3, n)),
        "E": torch.tensor(10.0 ** rng.uniform(-3, 3, m)),
        "cost": torch.tensor(10.0 ** rng.uniform(-3, 3)),
    }


def _assert_reciprocals(inverses, scaling):
    for value, key in zip(inverses, ("D", "E", "cost"), strict=True):
        assert _bits(value) == _bits(scaling[key].reciprocal())


def test_scaling_inverses_are_the_reciprocals_and_are_taken_once(monkeypatch):
    monkeypatch.setattr(direct, "_INVERSES", None)
    first = _scaling(0)
    inverses = direct._scaling_inverses(first)
    _assert_reciprocals(inverses, first)
    # The same three tensors, also through a copy of the mapping: no new tensors.
    again = direct._scaling_inverses(dict(first))
    assert all(a is b for a, b in zip(inverses, again, strict=True))

    # Other tensors with equal contents are other objects: taken again.
    equal = {key: value.clone() for key, value in first.items()}
    other = direct._scaling_inverses(equal)
    assert all(a is not b for a, b in zip(inverses, other, strict=True))
    _assert_reciprocals(other, equal)

    # One of the three replaced, then the first three again.
    second = dict(first, E=first["E"] * 2.0)
    _assert_reciprocals(direct._scaling_inverses(second), second)
    _assert_reciprocals(direct._scaling_inverses(first), first)

    # A change in place is seen.
    kept = direct._scaling_inverses(first)
    first["D"].mul_(3.0)
    changed = direct._scaling_inverses(first)
    assert changed[0] is not kept[0]
    _assert_reciprocals(changed, first)


def test_scaling_inverses_are_taken_every_time_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(direct, "_INVERSES", None)
    monkeypatch.setattr(direct, "REUSE_SCALING_INVERSES", False)
    scaling = _scaling(1)
    first, second = direct._scaling_inverses(scaling), direct._scaling_inverses(scaling)
    assert all(a is not b for a, b in zip(first, second, strict=True))
    _assert_reciprocals(first, scaling)
    _assert_reciprocals(second, scaling)


def _problem(seed, n=8, m=6):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    return P, rng.standard_normal(n), A, center - 1.0, center + 1.0


def _solve(P, q, A, l, u, settings, workspace):
    def tensor(value):
        return None if value is None else torch.tensor(value, dtype=torch.float64)

    return solve_torch_osqp_direct(tensor(P), tensor(q), tensor(A), tensor(l), tensor(u), settings, workspace)


CONFIGURATIONS = [
    {},
    {"scaling": 0},
    {"scaled_termination": 1},
    {"check_termination": 1},
    {"check_termination": 7, "adaptive_rho_interval": 10, "eps_abs": 1e-7, "eps_rel": 1e-7},
]


def _sequence(seed, settings):
    """Solves on two workspaces in turn, so that the kept reciprocals change
    owner between solves, with a matrix update that changes the scaling."""

    P, q, A, l, u = _problem(seed)
    P2, q2, A2, l2, u2 = _problem(seed + 50)
    one, two = TorchOSQPWorkspace(), TorchOSQPWorkspace()
    return [
        _solve(P, q, A, l, u, settings, one),
        _solve(P2, q2, A2, l2, u2, settings, two),
        _solve(None, -q, None, l, u, settings, one),
        _solve(None, -q2, None, l2 - 0.5, u2, settings, two),
        _solve(P * 4.0, q, A * 0.25, l, u, settings, one),
        _solve(None, q[::-1].copy(), None, l, u + 0.5, settings, one),
        _solve(None, q2, None, l2, u2, settings, two),
    ]


@pytest.mark.parametrize("overrides", CONFIGURATIONS)
@pytest.mark.parametrize("seed", [0, 1])
def test_solves_give_the_same_bits_with_the_switch_on_and_off(monkeypatch, seed, overrides):
    settings = paired_settings(**overrides)[1] | {"return_state": False}
    results = {}
    for reuse in (True, False):
        monkeypatch.setattr(direct, "REUSE_SCALING_INVERSES", reuse)
        monkeypatch.setattr(direct, "_INVERSES", None)
        results[reuse] = _sequence(seed, settings)
    for (x1, i1), (x2, i2) in zip(results[True], results[False], strict=True):
        assert _bits(x1) == _bits(x2)
        assert _bits(i1["public_y"]) == _bits(i2["public_y"])
        for key in INFO_FLOATS:
            assert _bits([i1[key]]) == _bits([i2[key]]), key
        for key in INFO_COUNTS:
            assert i1[key] == i2[key], key


@needs_dll
@pytest.mark.parametrize("overrides", CONFIGURATIONS)
@pytest.mark.parametrize("seed", [0, 1])
def test_interleaved_workspaces_match_the_pinned_c_library(seed, overrides):
    c_settings, settings = paired_settings(**overrides)
    settings = settings | {"return_state": False}
    P, q, A, l, u = _problem(seed)
    P2, q2, A2, l2, u2 = _problem(seed + 50)
    one, two = TorchOSQPWorkspace(), TorchOSQPWorkspace()
    with PinnedOSQPSession(P, q, A, l, u, **c_settings) as first, \
            PinnedOSQPSession(P2, q2, A2, l2, u2, **c_settings) as second:
        steps = [
            (first, one, (P, q, A, l, u), None),
            (second, two, (P2, q2, A2, l2, u2), None),
            (first, one, (None, -q, None, l, u), {"q": -q, "l": l, "u": u}),
            (second, two, (None, -q2, None, l2 - 0.5, u2), {"q": -q2, "l": l2 - 0.5, "u": u2}),
            (first, one, (None, q[::-1].copy(), None, l, u + 0.5), {"q": q[::-1].copy(), "l": l, "u": u + 0.5}),
            (second, two, (None, q2, None, l2, u2), {"q": q2, "l": l2, "u": u2}),
        ]
        for session, workspace, arguments, update in steps:
            if update is not None:
                assert session.update(**update) == 0
            c = session.solve()
            x, info = _solve(*arguments, settings, workspace)
            assert info["status_val"] == c["status_val"]
            assert info["admm_iterations"] == c["iter"]
            assert _bits(x.reshape(-1)) == _bits(c["x"])
            assert _bits(info["public_y"]) == _bits(c["y"])
