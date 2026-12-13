"""The iterations between two info updates run in one compiled call.

In ``osqp_solve`` an iteration that is not iteration 1, a termination check, a
rho-update iteration or the last one only runs the ADMM step and reads the
clock.  Running those iterations in one call must give the bits of running
them one call at a time.  Float64 on the CPU only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_session import paired_settings

import pygranso.private.torchQDLDLSolve as qdldl_solve
from pygranso.private import torchOSQP as direct
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace

pytest.importorskip("pygranso.private.torchQDLDLCompiled")

INFO_FLOATS = ("objective", "dual_objective", "duality_gap", "primal_residual",
               "dual_residual", "rho_estimate", "rel_kkt_error")


def _bits(values):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()


def _problem(seed, n=11, m=9):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    return [torch.tensor(v, dtype=torch.float64)
            for v in (P, rng.standard_normal(n), A, center - 1.0, center + 1.0)]


def test_next_info_iteration_is_the_next_iteration_with_an_info_update():
    for max_iter in (1, 2, 7, 60):
        for check in (0, 1, 5, 25):
            for mode, interval in ((0, 0), (0, 10), (1, 0), (1, 1), (1, 10), (1, 35), (3, 4)):
                def info(iteration):
                    return (
                        iteration == 1
                        or iteration == max_iter
                        or (check > 0 and iteration % check == 0)
                        or (mode != 0 and bool(interval) and iteration % interval == 0)
                    )
                for iteration in range(1, max_iter + 1):
                    expected = next(i for i in range(iteration, max_iter + 1) if info(i))
                    assert direct._next_info_iteration(iteration, max_iter, check, mode, interval) == expected


CASES = {
    "default": {},
    "no-scaling": {"scaling": 0},
    "rho-every-10": {"adaptive_rho_interval": 10},
    "rho-every-7-check-5": {"adaptive_rho_interval": 7, "check_termination": 5},
    "check-every-5": {"check_termination": 5},
    "check-every-1": {"check_termination": 1},
    "no-check": {"check_termination": 0, "max_iter": 40},
    "one-iteration": {"max_iter": 1},
    "two-iterations": {"max_iter": 2},
    "seven-iterations": {"max_iter": 7},
    "no-rho": {"adaptive_rho": 0},
    "polish": {"polishing": 1},
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("seed", [0, 1])
def test_one_call_for_several_iterations_changes_no_result(monkeypatch, case, seed):
    args = _problem(seed)
    settings = paired_settings(**CASES[case])[1] | {"return_state": False}
    results = []
    for batch in (True, False):
        monkeypatch.setattr(qdldl_solve, "COMPILED_BATCH", batch)
        workspace = TorchOSQPWorkspace()
        first = direct.solve_torch_osqp_direct(*args, settings, workspace)
        second = direct.solve_torch_osqp_direct(
            None, args[1].flip(0), None, args[3] - 0.25, args[4] + 0.5, settings, workspace
        )
        results.append((first, second, workspace.linear_solver.solve_count))
    assert results[0][2] == results[1][2]
    for (x1, i1), (x2, i2) in zip(results[0][:2], results[1][:2]):
        assert i1["status_val"] == i2["status_val"]
        assert i1["admm_iterations"] == i2["admm_iterations"]
        assert i1["rho_updates"] == i2["rho_updates"]
        assert i1["linear_solves_this_solve"] == i2["linear_solves_this_solve"]
        assert i1["factorizations_this_solve"] == i2["factorizations_this_solve"]
        assert i1["latest_linear_diagnostics"] == i2["latest_linear_diagnostics"]
        assert _bits(x1) == _bits(x2)
        assert _bits(i1["public_y"]) == _bits(i2["public_y"])
        for key in INFO_FLOATS:
            assert _bits([i1[key]]) == _bits([i2[key]]), key


def _solver_and_vectors(seed):
    args = _problem(seed)
    settings = paired_settings()[1] | {"return_state": False}
    workspace = TorchOSQPWorkspace()
    direct.solve_torch_osqp_direct(*args, settings, workspace)
    solver = workspace.linear_solver
    n, m = args[1].numel(), args[3].numel()
    rng = np.random.default_rng(seed + 70)
    vector = lambda size: torch.tensor(rng.standard_normal(size))  # noqa: E731
    rho = torch.tensor(rng.uniform(0.05, 5.0, m))
    l = vector(m) - 1.0
    state = (vector(n), vector(m), vector(m))
    rest = (vector(n), 1e-6, rho.reciprocal(), rho, l, l + 2.0, 1.6)
    return solver, state, rest


@pytest.mark.parametrize("count", [1, 2, 9, 24])
def test_several_iterations_in_one_call_match_one_call_each(count):
    solver, (x, z, y), rest = _solver_and_vectors(count)
    start = solver.solve_count
    together = solver.admm_steps(count, x, z, y, *rest)
    assert together is not None and together is not False
    assert solver.solve_count == start + count
    for _ in range(count):
        x, z, y, _, diagnostics = solver.admm_step(x, z, y, *rest)
    assert solver.solve_count == start + 2 * count
    for mine, want in zip(together[:3], (x, z, y)):
        assert _bits(mine) == _bits(want)
    assert together[3]["solve_count"] == start + count


def test_a_failed_iteration_changes_nothing_and_is_left_to_single_calls():
    solver, (x, z, y), rest = _solver_and_vectors(5)
    bad = x.clone()
    bad[0] = float("nan")
    start = solver.solve_count
    assert solver.admm_steps(4, bad, z, y, *rest) is False
    assert solver.solve_count == start
    with pytest.raises(ValueError, match="right-hand side contains NaN or Inf"):
        solver.admm_step(bad, z, y, *rest)
    assert solver.admm_steps(0, x, z, y, *rest) is None
    assert solver.admm_steps(3, x.float(), z.float(), y.float(), *rest) is None


def test_a_time_limit_that_passes_during_the_iterations_ends_at_an_iteration(monkeypatch):
    # A clock that depends on the work done: it passes the limit once nine
    # linear solves are counted.  With several iterations in one call the
    # limit is seen only after the call; those iterations are then discarded
    # and run again one at a time, so the solve ends at the same iteration,
    # with the same values, as without the grouping.
    args = _problem(2)
    settings = paired_settings(check_termination=0, max_iter=60, adaptive_rho=0)[1]
    settings = settings | {"return_state": False, "time_limit": 100.0}
    results = []
    for batch in (True, False):
        monkeypatch.setattr(qdldl_solve, "COMPILED_BATCH", batch)
        workspace = TorchOSQPWorkspace()
        solver = workspace.linear_solver

        def clock(solver=solver):
            return 0.0 if solver.solve_count < 9 else 1000.0

        monkeypatch.setattr(direct, "_clock", clock)
        x, info = direct.solve_torch_osqp_direct(*args, settings, workspace)
        results.append((x, info, solver.solve_count))
    (x1, i1, c1), (x2, i2, c2) = results
    assert c1 == c2 == 9
    assert i1["status"] == i2["status"]
    assert i1["admm_iterations"] == i2["admm_iterations"]
    assert i1["linear_solves_this_solve"] == i2["linear_solves_this_solve"] == 9
    assert _bits(x1) == _bits(x2)
    assert _bits(i1["public_y"]) == _bits(i2["public_y"])
    for key in INFO_FLOATS:
        assert _bits([i1[key]]) == _bits([i2[key]]), key
