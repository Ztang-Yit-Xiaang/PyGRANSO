"""The compiled ADMM iteration gives the bits of the separate tensor operations.

Float64 on the CPU only.  The reference is ``build_kkt_rhs`` -> ``LDLSolve`` ->
``recover_z_tilde`` -> ``admm_vector_update`` of torchOSQP, which the other
test modules compare with the pinned C library.
"""

import itertools

import numpy as np
import pytest
import torch

import pygranso.private.torchQDLDLSolve as qdldl_solve
from pinned_osqp_c_session import paired_settings
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchLinearSolve import TorchLinearSolveError
from pygranso.private.torchOSQP import (
    admm_vector_update,
    build_kkt_rhs,
    recover_z_tilde,
    solve_torch_osqp_direct,
)
from pygranso.private.torchQDLDL import ldl_solve

compiled = pytest.importorskip("pygranso.private.torchQDLDLCompiled")


def _bits(values):
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64)).tobytes()


def _reference(x, z, y, q, sigma, rho_inv, rho, l, u, alpha, factors, perm):
    """The four steps of the solve loop, by the functions of torchOSQP."""

    n = x.numel()
    rhs = build_kkt_rhs(x, z, y, q, sigma, rho_inv)
    Lp, Li, Lx, Dinv = factors
    solution = torch.tensor(
        [float(v) for v in ldl_solve(rhs.tolist(), Lp, Li, Lx, Dinv, perm)],
        dtype=torch.float64,
    )
    z_tilde = recover_z_tilde(rhs[n:], solution[n:], rho_inv)
    return admm_vector_update(
        solution[:n], x, z_tilde, z, y, rho, l, u, alpha,
        rho_inv_vec=rho_inv, return_delta_y=True,
    )


def _compiled(x, z, y, q, sigma, rho_inv, rho, l, u, alpha, factors, perm):
    Lp, Li, Lx, Dinv = factors
    arrays = [t.numpy() for t in (x, z, y, q)] + [sigma] + [
        t.numpy() for t in (rho_inv, rho, l, u)
    ]
    return compiled.admm_step(
        *arrays, alpha,
        np.asarray(Lp, dtype=np.int64), np.asarray(Li, dtype=np.int64),
        np.asarray(Lx, dtype=np.float64), np.asarray(Dinv, dtype=np.float64),
        np.asarray(perm, dtype=np.int64),
    )


SPECIAL = [0.0, -0.0, 1.0, -1.0, 2.5, -2.5, float("inf"), float("-inf")]


def test_projection_ties_and_signed_zeros_match_the_tensor_form():
    # K = -I with no x block: the solution is -rhs, z_tilde = rhs - rhs = +0 and,
    # with alpha = 1 and rho_inv = 1, the projected value is y itself.  Every
    # combination of the values below then meets the two comparisons of
    # OSQPVectorf_ew_bound_vec, ties and signed zeros included.
    finite = [v for v in SPECIAL if np.isfinite(v)]
    cases = list(itertools.product(finite, SPECIAL, SPECIAL))
    m = len(cases)
    y = torch.tensor([c[0] for c in cases], dtype=torch.float64)
    l = torch.tensor([c[1] for c in cases], dtype=torch.float64)
    u = torch.tensor([c[2] for c in cases], dtype=torch.float64)
    z = torch.tensor(np.random.default_rng(0).standard_normal(m))
    empty = torch.zeros(0, dtype=torch.float64)
    ones = torch.ones(m, dtype=torch.float64)
    factors = ([0] * (m + 1), [], [], [-1.0] * m)
    perm = list(range(m))
    for rho_value in (1.0, 0.1, 3.0):
        rho = torch.full((m,), rho_value, dtype=torch.float64)
        expected = _reference(empty, z, y, empty, 1e-6, ones, rho, l, u, 1.0, factors, perm)
        code, *mine = _compiled(empty, z, y, empty, 1e-6, ones, rho, l, u, 1.0, factors, perm)
        assert code == 0
        for got, want in zip(mine, expected):
            assert _bits(got) == _bits(want.numpy())
    # The projected value really was y for the finite bounds.
    assert _bits(expected[1][:1].numpy()) == _bits(
        torch.where(torch.where(y > l, y, l) < u, torch.where(y > l, y, l), u)[:1].numpy()
    )


def _solved_workspace(seed, n=9, m=7):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    args = [torch.tensor(v, dtype=torch.float64) for v in (P, rng.standard_normal(n), A, center - 1.0, center + 1.0)]
    return args, paired_settings()[1] | {"return_state": False}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("alpha", [1.0, 1.6, 0.5])
def test_step_on_real_factors_matches_the_tensor_form(seed, alpha):
    args, settings = _solved_workspace(seed)
    workspace = TorchOSQPWorkspace()
    solve_torch_osqp_direct(*args, settings, workspace)
    solver = workspace.linear_solver
    Lp, Li, Lx, _, Dinv = solver.factors
    n, m = args[1].numel(), args[3].numel()
    rng = np.random.default_rng(seed + 50)
    vector = lambda size: torch.tensor(rng.standard_normal(size))  # noqa: E731
    for trial in range(4):
        x, q, z, y = vector(n), vector(n), vector(m), vector(m)
        rho = torch.tensor(rng.uniform(0.01, 10.0, m))
        rho_inv = rho.reciprocal()
        l = vector(m) - 1.0
        u = l + torch.tensor(rng.uniform(0.0, 2.0, m))
        if trial == 3:
            x, z, y = -torch.zeros(n, dtype=torch.float64), torch.zeros(m, dtype=torch.float64), -torch.zeros(m, dtype=torch.float64)
            q = torch.zeros(n, dtype=torch.float64)
        expected = _reference(x, z, y, q, 1e-6, rho_inv, rho, l, u, alpha, (Lp, Li, Lx, Dinv), solver.permutation)
        count = solver.solve_count
        got = solver.admm_step(x, z, y, q, 1e-6, rho_inv, rho, l, u, alpha)
        assert got is not None and solver.solve_count == count + 1
        for mine, want in zip(got[:4], expected):
            assert _bits(mine.numpy()) == _bits(want.numpy())
        assert got[4]["solve_count"] == count + 1


def test_non_finite_values_raise_as_solve_does():
    args, settings = _solved_workspace(3)
    workspace = TorchOSQPWorkspace()
    solve_torch_osqp_direct(*args, settings, workspace)
    solver = workspace.linear_solver
    n, m = args[1].numel(), args[3].numel()
    ones_n, ones_m = torch.ones(n, dtype=torch.float64), torch.ones(m, dtype=torch.float64)
    bad = ones_n.clone()
    bad[2] = float("nan")
    count = solver.solve_count
    with pytest.raises(ValueError, match="right-hand side contains NaN or Inf"):
        solver.admm_step(bad, ones_m, ones_m, ones_n, 1e-6, ones_m, ones_m, -ones_m, ones_m, 1.6)
    with pytest.raises(ValueError, match="right-hand side contains NaN or Inf"):
        solver.solve(build_kkt_rhs(bad, ones_m, ones_m, ones_n, 1e-6, ones_m))
    # A finite right-hand side whose solution overflows.
    huge = torch.full((n,), 1e308, dtype=torch.float64)
    try:
        solver.solve(build_kkt_rhs(huge, ones_m, ones_m, -huge, 1e300, ones_m))
        overflow = False
    except (TorchLinearSolveError, ValueError) as error:
        overflow = type(error)
    if overflow:
        with pytest.raises(overflow):
            solver.admm_step(huge, ones_m, ones_m, -huge, 1e300, ones_m, ones_m, -ones_m, ones_m, 1.6)
    assert solver.solve_count == count


@pytest.mark.parametrize("seed", [0, 1])
def test_solver_gives_the_same_bits_with_and_without_the_compiled_step(monkeypatch, seed):
    args, settings = _solved_workspace(seed, n=14, m=11)
    results = []
    for use in (True, False):
        monkeypatch.setattr(qdldl_solve, "COMPILED_STEP", use)
        workspace = TorchOSQPWorkspace()
        x, info = solve_torch_osqp_direct(*args, settings, workspace)
        results.append((x, info, workspace.linear_solver.solve_count))
    (x1, i1, c1), (x2, i2, c2) = results
    assert c1 == c2 and i1["admm_iterations"] == i2["admm_iterations"]
    assert i1["status_val"] == i2["status_val"]
    assert _bits(x1.numpy()) == _bits(x2.numpy())
    assert _bits(i1["public_y"].numpy()) == _bits(i2["public_y"].numpy())
    for key in ("objective", "primal_residual", "dual_residual", "rho_estimate"):
        assert _bits([i1[key]]) == _bits([i2[key]])
    assert i1["latest_linear_diagnostics"] == i2["latest_linear_diagnostics"]


def test_step_is_not_used_when_solve_is_replaced_or_values_are_float32(monkeypatch):
    args, settings = _solved_workspace(4)
    workspace = TorchOSQPWorkspace()
    solve_torch_osqp_direct(*args, settings, workspace)
    solver = workspace.linear_solver
    n, m = args[1].numel(), args[3].numel()
    ones_n, ones_m = torch.ones(n, dtype=torch.float64), torch.ones(m, dtype=torch.float64)
    call = lambda a, b: solver.admm_step(a, b, b, a, 1e-6, b, b, -b, b, 1.6)  # noqa: E731
    assert call(ones_n, ones_m) is not None
    assert call(ones_n.float(), ones_m.float()) is None
    original = qdldl_solve.QDLDLSolver.solve
    monkeypatch.setattr(qdldl_solve.QDLDLSolver, "solve", lambda self, rhs, **kw: original(self, rhs, **kw))
    assert call(ones_n, ones_m) is None
