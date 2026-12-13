"""The compiled QDLDL loops give the bits of the interpreted loops of torchQDLDL.

Float64 only.  The interpreted loops are the reference: they are compared with
the pinned C library by the other test modules.
"""

import numpy as np
import pytest
import torch

import pygranso.private.torchQDLDLSolve as qdldl_solve
from pinned_osqp_c_session import paired_settings
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
from pygranso.private.torchQDLDL import ldl_solve, qdldl_etree, qdldl_factor

compiled = pytest.importorskip("pygranso.private.torchQDLDLCompiled")


def _bits(values):
    return np.asarray(values, dtype=np.float64).tobytes()


def _quasidefinite(n, m, density, seed):
    """Upper triangle of [[P, A'], [A, -I]] in CSC lists, P positive definite."""

    rng = np.random.default_rng(seed)
    P = np.where(rng.random((n, n)) < density, rng.standard_normal((n, n)), 0.0)
    P = np.triu(P, 1)
    P = P + P.T + np.diag(np.abs(P).sum(axis=1) + 1.0)
    A = np.where(rng.random((m, n)) < density, rng.standard_normal((m, n)), 0.0)
    K = np.block([[P, A.T], [A, -np.eye(m)]])
    Ap, Ai, Ax = [0], [], []
    for column in range(n + m):
        for row in range(column + 1):
            if K[row, column] != 0.0 or row == column:
                Ai.append(row)
                Ax.append(float(K[row, column]))
        Ap.append(len(Ai))
    return n + m, Ap, Ai, Ax


@pytest.mark.parametrize("n,m,density", [(1, 0, 1.0), (6, 3, 1.0), (40, 25, 0.15), (120, 80, 0.05)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_factor_and_solve_have_the_bits_of_the_interpreted_loops(n, m, density, seed):
    size, Ap, Ai, Ax = _quasidefinite(n, m, density, seed)
    sumLnz, Lnz, etree = qdldl_etree(size, Ap, Ai)
    assert sumLnz >= 0
    reference = qdldl_factor(size, Ap, Ai, Ax, Lnz, etree, sumLnz)
    positive, Lp, Li, Lx, D, Dinv = compiled.qdldl_factor(size, Ap, Ai, Ax, Lnz, etree, sumLnz)
    assert positive == reference[0] >= 0
    assert Lp.tolist() == reference[1] and Li.tolist() == reference[2]
    for mine, expected in zip((Lx, D, Dinv), reference[3:]):
        assert _bits(mine) == _bits(expected)

    rng = np.random.default_rng(seed + 100)
    perm = rng.permutation(size).tolist()
    samples = [rng.standard_normal(size) for _ in range(3)]
    samples += [np.zeros(size), -np.zeros(size), np.where(np.arange(size) % 2, -0.0, 0.0)]
    for b in samples:
        expected = ldl_solve(b.tolist(), *reference[1:4], reference[5], perm)
        mine = compiled.ldl_solve(b, Lp, Li, Lx, Dinv, compiled.permutation(perm))
        assert _bits(mine) == _bits(expected)


def test_zero_pivot_is_reported_like_the_interpreted_loops():
    # D[1] = 1 - 1 * 1 = 0 after eliminating the first column.
    size, Ap, Ai, Ax = 2, [0, 1, 3], [0, 0, 1], [1.0, 1.0, 1.0]
    sumLnz, Lnz, etree = qdldl_etree(size, Ap, Ai)
    reference = qdldl_factor(size, Ap, Ai, Ax, Lnz, etree, sumLnz)
    mine = compiled.qdldl_factor(size, Ap, Ai, Ax, Lnz, etree, sumLnz)
    assert mine[0] == reference[0] == -1
    # A zero first diagonal entry.
    Ax = [0.0, 1.0, 1.0]
    assert compiled.qdldl_factor(size, Ap, Ai, Ax, Lnz, etree, sumLnz)[0] == -1
    assert qdldl_factor(size, Ap, Ai, Ax, Lnz, etree, sumLnz)[0] == -1


@pytest.mark.parametrize("seed", [0, 1])
def test_solver_gives_the_same_bits_with_and_without_the_compiled_loops(monkeypatch, seed):
    rng = np.random.default_rng(seed)
    n, m = 12, 9
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    args = [torch.tensor(v, dtype=torch.float64) for v in (P, rng.standard_normal(n), A, center - 1.0, center + 1.0)]
    results = []
    for use in (True, False):
        monkeypatch.setattr(qdldl_solve, "COMPILED_LOOPS", use)
        workspace = TorchOSQPWorkspace()
        settings = paired_settings()[1] | {"return_state": False}
        x, info = solve_torch_osqp_direct(*args, settings, workspace)
        solver = workspace.linear_solver
        assert (solver._arrays is not None) == use
        results.append((x, info["public_y"], info["admm_iterations"], solver.factors))
    (x1, y1, it1, f1), (x2, y2, it2, f2) = results
    assert it1 == it2
    assert _bits(x1.numpy()) == _bits(x2.numpy()) and _bits(y1.numpy()) == _bits(y2.numpy())
    assert f1[0] == f2[0] and f1[1] == f2[1]
    for mine, expected in zip(f1[2:], f2[2:]):
        assert _bits(mine) == _bits(expected)


def test_unsigned_indices_give_the_bits_of_signed_indices():
    size, Ap, Ai, Ax = _quasidefinite(40, 25, 0.15, 7)
    sumLnz, Lnz, etree = qdldl_etree(size, Ap, Ai)
    _, Lp, Li, Lx, _, Dinv = compiled.qdldl_factor(size, Ap, Ai, Ax, Lnz, etree, sumLnz)
    rng = np.random.default_rng(7)
    perm = rng.permutation(size)
    unsigned = [compiled.index_array(v) for v in (Lp, Li, perm)]
    assert all(v.dtype == np.uintp for v in unsigned)
    samples = [rng.standard_normal(size), np.zeros(size), -np.zeros(size),
               np.where(np.arange(size) % 2, -0.0, 0.0)]
    for b in samples:
        signed = compiled.ldl_solve(b, Lp, Li, Lx, Dinv, compiled.permutation(perm))
        mine = compiled.ldl_solve(b, unsigned[0], unsigned[1], Lx, Dinv, unsigned[2])
        assert _bits(mine) == _bits(signed)


def test_the_solver_keeps_unsigned_index_arrays():
    rng = np.random.default_rng(8)
    n, m = 6, 4
    G = rng.standard_normal((n, n))
    args = [torch.tensor(v, dtype=torch.float64) for v in (
        np.triu(G @ G.T + np.eye(n)), rng.standard_normal(n), rng.standard_normal((m, n)),
        -np.ones(m), np.ones(m),
    )]
    workspace = TorchOSQPWorkspace()
    solve_torch_osqp_direct(*args, paired_settings()[1] | {"return_state": False}, workspace)
    Lp, Li, Lx, Dinv, perm = workspace.linear_solver._arrays
    assert Lp.dtype == Li.dtype == perm.dtype == np.uintp
    assert Lx.dtype == Dinv.dtype == np.float64
    # The stored factors keep the list form with ordinary integers.
    assert workspace.linear_solver.factors[0] == Lp.tolist()
    assert workspace.linear_solver.factors[1] == Li.tolist()
