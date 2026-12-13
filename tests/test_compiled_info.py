"""The compiled info functions give the bits of the tensor forms and of C.

``COMPILED_INFO`` replaces, for float64 vectors on the CPU, the separate norm
and dot-product calls of ``_residuals``, ``_termination_normalizers``,
``_residual_normalizers`` and ``_compute_obj_val_dual_gap`` by one compiled
function each (``torchVectorCompiled.info_norms`` and ``objective_terms``).
Every value they return must be the bits of the tensor forms, and solves must
be the bits of the pinned C library.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import pinned_dll_path
from pinned_osqp_c_session import PinnedOSQPSession, paired_settings

import pygranso.private.torchOSQP as direct
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct

pytestmark = pytest.mark.skipif(
    direct.compiled_vector is None, reason="Numba is not installed"
)
needs_dll = pytest.mark.skipif(
    pinned_dll_path() is None, reason="the pinned OSQP C library is not available"
)
INFO_FLOATS = (
    "objective", "dual_objective", "duality_gap", "primal_residual", "dual_residual",
    "eps_primal", "eps_dual", "eps_duality_gap", "scaled_duality_gap",
    "eps_scaled_duality_gap", "rel_kkt_error", "rho_estimate", "rho_bar",
)
INFO_COUNTS = ("status_val", "admm_iterations", "factorization_count", "rho_updates")
SPECIAL = [0.0, -0.0, 1e-15, -1e-15, 9e-16, -9e-16, 1e-300, 1.0, -1.0, 3.0, -3.0, 1e26, -1e26, 1e30, -1e30,
           float("inf"), -float("inf"), float("nan")]


def _bits(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value, dtype="<f8")).tobytes()


def _tensor(values):
    return torch.tensor(np.asarray(values, dtype=np.float64))


def _three_ways(monkeypatch, function, *args, **kwargs):
    """The result with the compiled info functions, with the compiled single
    norms and dot products, and with the tensor forms."""

    results = []
    for info, vector in ((True, True), (False, True), (False, False)):
        monkeypatch.setattr(direct, "COMPILED_INFO", info)
        monkeypatch.setattr(direct, "COMPILED_VECTOR_OPS", vector)
        results.append(function(*args, **kwargs))
    return results


def _flat(result):
    """Every scalar of a result of the four functions, in a fixed order."""

    if isinstance(result, dict):
        return [result[key] for key in sorted(result)]
    values = []
    for item in result:
        values.extend(item if isinstance(item, tuple) else [item])
    return values


def _assert_same_bits(results):
    reference = _flat(results[-1])
    for result in results[:-1]:
        values = _flat(result)
        assert len(values) == len(reference)
        for value, expected in zip(values, reference, strict=True):
            assert torch.is_tensor(value) and value.dtype == torch.float64 and value.ndim == 0
            assert _bits(value) == _bits(expected)


def _vectors(seed, n, m, special):
    rng = np.random.default_rng(seed)

    def draw(size):
        values = rng.standard_normal(size) * 10.0 ** rng.integers(-3, 4, size)
        if special and size:
            where = rng.random(size) < 0.5
            values[where] = rng.choice(SPECIAL, int(where.sum()))
        return _tensor(values)

    scaling = {
        "D": _tensor(10.0 ** rng.uniform(-2, 2, n)),
        "E": _tensor(10.0 ** rng.uniform(-2, 2, m)),
        "cost": _tensor(10.0 ** rng.uniform(-2, 2)),
    }
    return {
        "Ax": draw(m), "z": draw(m), "y": draw(m), "l": draw(m), "u": draw(m),
        "Px": draw(n), "ATy": draw(n), "q": draw(n), "x": draw(n),
    }, scaling


@pytest.mark.parametrize("special", [False, True])
@pytest.mark.parametrize("n,m", [(7, 5), (5, 9), (1, 1), (6, 0), (64, 48)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_four_functions_give_the_bits_of_the_tensor_forms(monkeypatch, seed, n, m, special):
    v, scaling = _vectors(seed, n, m, special)
    products = (v["Ax"], v["Px"], v["ATy"])
    eps_abs, eps_rel = 1e-3, 1e-4
    for chosen in (None, scaling):
        _assert_same_bits(_three_ways(
            monkeypatch, direct._residuals, None, v["q"], None, v["x"], v["z"], v["y"],
            eps_abs, eps_rel, scaling=chosen, return_normalizers=True, products=products,
        ))
        Dinv = None if chosen is None else chosen["D"].reciprocal()
        Einv = None if chosen is None else chosen["E"].reciprocal()
        cost_inverse = 1.0 if chosen is None else chosen["cost"].reciprocal()
        _assert_same_bits(_three_ways(
            monkeypatch, direct._termination_normalizers,
            v["Ax"], v["Px"], v["ATy"], v["q"], v["z"], Dinv, Einv, cost_inverse,
        ))
    _assert_same_bits(_three_ways(
        monkeypatch, direct._residual_normalizers, None, v["q"], None, v["x"], v["z"], v["y"], products,
    ))
    for cost in (torch.ones((), dtype=torch.float64), scaling["cost"]):
        _assert_same_bits(_three_ways(
            monkeypatch, direct._compute_obj_val_dual_gap,
            None, v["q"], v["l"], v["u"], v["x"], v["y"], cost, eps_abs, eps_rel, Px=v["Px"],
        ))


def test_the_cone_projection_and_the_deadzone_follow_the_c_branches(monkeypatch):
    # One entry per branch of OSQPVectorf_project_polar_reccone, with y on both
    # sides of zero and at the deadzone of OSQPVectorf_round_to_zero.
    big = 1e30
    edge = 1e26  # OSQP_INFTY * OSQP_MIN_SCALING: not above it, so finite
    rows = [(l, u, y) for l in (-big, -edge, -2.0) for u in (big, edge, 2.0)
            for y in (0.5, -0.5, 0.0, -0.0, 1e-15, -1e-15, 9e-16, -9e-16)]
    l, u, y = (_tensor(column) for column in zip(*rows, strict=True))
    n = 4
    x, q, Px = _tensor([1.0, -2.0, 3.0, 0.5]), _tensor([0.25, 1.0, -1.0, 2.0]), _tensor([2.0, 0.0, -1.0, 4.0])
    results = _three_ways(
        monkeypatch, direct._compute_obj_val_dual_gap,
        None, q, l, u, x, y, torch.ones((), dtype=torch.float64), 1e-3, 1e-4, Px=Px,
    )
    _assert_same_bits(results)
    assert x.numel() == n and torch.isfinite(results[0]["duality_gap"])


def test_the_compiled_functions_are_not_used_while_a_function_is_replaced(monkeypatch):
    v, scaling = _vectors(4, 6, 5, False)
    calls = []
    original = direct._inf_norm

    def record(value):
        calls.append(value.numel())
        return original(value)

    direct._residuals(
        None, v["q"], None, v["x"], v["z"], v["y"], 1e-3, 1e-4, scaling=scaling,
        products=(v["Ax"], v["Px"], v["ATy"]),
    )
    monkeypatch.setattr(direct, "_inf_norm", record)
    direct._residuals(
        None, v["q"], None, v["x"], v["z"], v["y"], 1e-3, 1e-4, scaling=scaling,
        products=(v["Ax"], v["Px"], v["ATy"]),
    )
    assert len(calls) == 7


def test_other_devices_and_dtypes_keep_the_tensor_forms(monkeypatch):
    v, _ = _vectors(5, 6, 5, False)
    assert direct._info_arrays((v["q"], v["x"])) is not None
    assert direct._info_arrays((v["q"], v["x"][:-1])) is None
    assert direct._info_arrays((v["q"].to(torch.float32),)) is None
    assert direct._info_arrays((v["q"].reshape(2, 3),)) is None
    monkeypatch.setattr(direct, "COMPILED_INFO", False)
    assert direct._info_arrays((v["q"], v["x"])) is None


def _problem(seed, n=8, m=6):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    l, u = center - 1.0, center + 1.0
    l[0], u[1] = -1e30, 1e30
    l[2] = u[2]
    return P, rng.standard_normal(n), A, l, u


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
    {"max_iter": 30, "eps_abs": 1e-12, "eps_rel": 1e-12},
]


@pytest.mark.parametrize("overrides", CONFIGURATIONS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_solves_give_the_bits_of_the_tensor_forms(monkeypatch, seed, overrides):
    P, q, A, l, u = _problem(seed)
    settings = paired_settings(**overrides)[1] | {"return_state": False}
    results = {}
    for compiled in (True, False):
        monkeypatch.setattr(direct, "COMPILED_INFO", compiled)
        workspace = TorchOSQPWorkspace()
        results[compiled] = [
            _solve(P, q, A, l, u, settings, workspace),
            _solve(None, -q, None, l, u, settings, workspace),
            _solve(None, q[::-1].copy(), None, l - 0.5, u + 0.5, settings, workspace),
        ]
    for (x1, i1), (x2, i2) in zip(results[True], results[False], strict=True):
        assert _bits(x1) == _bits(x2)
        assert _bits(i1["public_y"]) == _bits(i2["public_y"])
        for key in INFO_FLOATS:
            assert _bits([i1[key]]) == _bits([i2[key]]), key
        for key in INFO_COUNTS:
            assert i1[key] == i2[key], key


@needs_dll
@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("overrides", CONFIGURATIONS)
@pytest.mark.parametrize("seed", [0, 1])
def test_solves_match_the_pinned_c_library(monkeypatch, seed, overrides, compiled):
    monkeypatch.setattr(direct, "COMPILED_INFO", compiled)
    P, q, A, l, u = _problem(seed)
    c_settings, settings = paired_settings(**overrides)
    settings = settings | {"return_state": False}
    workspace = TorchOSQPWorkspace()
    with PinnedOSQPSession(P, q, A, l, u, **c_settings) as reference:
        assert reference.setup_code == 0
        c = reference.solve()
        x, info = _solve(P, q, A, l, u, settings, workspace)
        updates = [(-q, l, u), (q[::-1].copy(), l - 0.5, u + 0.5)]
        for q2, l2, u2 in [(None, None, None), *updates]:
            if q2 is not None:
                assert reference.update(q=q2, l=l2, u=u2) == 0
                c = reference.solve()
                x, info = _solve(None, q2, None, l2, u2, settings, workspace)
            assert info["status_val"] == c["status_val"]
            assert info["admm_iterations"] == c["iter"]
            assert _bits(x.reshape(-1)) == _bits(c["x"])
            assert _bits(info["public_y"]) == _bits(c["y"])
            for key, c_key in (("objective", "obj_val"), ("primal_residual", "prim_res"), ("dual_residual", "dual_res")):
                if c_key in c:
                    assert _bits([info[key]]) == _bits([c[c_key]]), key
