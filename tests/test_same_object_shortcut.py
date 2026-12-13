"""``CSCMatrix.equal`` without reading values that are one tensor object.

After ``osqp_update_data_vec`` the C solver does not look at ``P`` and ``A``.
A Torch call that passes only ``q``, ``l``, ``u`` reaches the "did the matrix
change" comparisons with the stored objects; ``SAME_OBJECT_SHORTCUT`` answers
them without reading the values.  The answer, and therefore every result, must
be the one obtained by reading them.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import pinned_dll_path
from pinned_osqp_c_session import PinnedOSQPSession, paired_settings

import pygranso.private.torchCSC as torch_csc
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchCSC import CSCMatrix
from pygranso.private.torchOSQP import solve_torch_osqp_direct

needs_dll = pytest.mark.skipif(
    pinned_dll_path() is None, reason="the pinned OSQP C library is not available"
)
INFO_FLOATS = ("objective", "dual_objective", "duality_gap", "primal_residual", "dual_residual", "rho_estimate")
INFO_COUNTS = (
    "status_val", "admm_iterations", "factorizations_this_solve", "linear_solves_this_solve",
    "factorization_count", "factorization_reused", "rho_updates",
)


def _bits(values):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()


def _problem(seed, n=8, m=6):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    return P, rng.standard_normal(n), A, center - 1.0, center + 1.0


def _updates(seed, problem):
    """q only, bounds only (one row becomes an equality), all three, nothing new."""

    _, q, _, l, u = problem
    rng = np.random.default_rng(seed + 1000)
    equal = l.copy()
    equal[0] = u[0]
    last_q = rng.standard_normal(q.size)
    return [
        (rng.standard_normal(q.size), l, u),
        (q, equal, u),
        (last_q, l - 0.5, u + 0.25),
        (last_q, l - 0.5, u + 0.25),
    ]


def _solve(P, q, A, l, u, settings, workspace):
    def tensor(value):
        return None if value is None else torch.tensor(value, dtype=torch.float64)

    return solve_torch_osqp_direct(tensor(P), tensor(q), tensor(A), tensor(l), tensor(u), settings, workspace)


def _matrix(seed=0):
    rng = np.random.default_rng(seed)
    return CSCMatrix.from_dense(torch.tensor(rng.standard_normal((5, 4))))


@pytest.mark.parametrize("shortcut", [True, False])
def test_equal_gives_the_same_answers_with_and_without_the_shortcut(monkeypatch, shortcut):
    monkeypatch.setattr(torch_csc, "SAME_OBJECT_SHORTCUT", shortcut)
    a = _matrix()
    shared = CSCMatrix(a.pattern, a.values)
    copied = CSCMatrix(a.pattern, a.values.clone())
    changed = a.values.clone()
    changed[3] = changed[3] + 1.0
    assert a.equal(a)
    assert a.equal(shared)
    assert a.equal(copied)
    assert not a.equal(CSCMatrix(a.pattern, changed))
    # A negative zero is equal to a positive zero for torch.equal.
    zeros = CSCMatrix(a.pattern, torch.zeros_like(a.values))
    assert zeros.equal(CSCMatrix(a.pattern, -torch.zeros_like(a.values)))
    # Shared values do not make matrices of different kind or pattern equal.
    assert not a.equal(CSCMatrix(a.pattern, a.values, symmetric=True))
    other = _matrix()
    other_pattern = torch_csc.CSCPattern(4, 5, other.pattern.cols, other.pattern.rows)
    assert not a.equal(CSCMatrix(other_pattern, a.values))
    assert not a.equal(a.values)


def _large_equal_calls(monkeypatch, threshold):
    """Record the sizes of the tensors that ``torch.equal`` reads from now on."""

    sizes = []
    original = torch.equal

    def counted(first, second):
        if first.numel() >= threshold:
            sizes.append(first.numel())
        return original(first, second)

    monkeypatch.setattr(torch, "equal", counted)
    return sizes


@pytest.mark.parametrize("scaling", [0, 10])
def test_a_vector_only_call_does_not_read_the_matrix_values_to_compare_them(monkeypatch, scaling):
    problem = _problem(3)
    P, q, A, l, u = problem
    settings = paired_settings(scaling=scaling)[1] | {"return_state": False, "sparse": False}
    stored = min(int(np.count_nonzero(P)), int(np.count_nonzero(A)))
    assert stored > max(q.size, l.size)

    workspace = TorchOSQPWorkspace()
    _solve(P, q, A, l, u, settings, workspace)
    sizes = _large_equal_calls(monkeypatch, stored)
    _solve(None, -q, None, l, u, settings, workspace)
    assert sizes == []

    # Without the shortcut the same call reads them, so the check above can fail.
    monkeypatch.setattr(torch_csc, "SAME_OBJECT_SHORTCUT", False)
    _solve(None, q, None, l, u, settings, workspace)
    assert len(sizes) >= 4


@pytest.mark.parametrize("scaling", [0, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_results_are_the_bits_obtained_by_reading_the_values(monkeypatch, scaling, seed):
    problem = _problem(seed)
    P, q, A, l, u = problem
    settings = paired_settings(scaling=scaling)[1] | {"return_state": False}
    results = {}
    for shortcut in (True, False):
        monkeypatch.setattr(torch_csc, "SAME_OBJECT_SHORTCUT", shortcut)
        workspace = TorchOSQPWorkspace()
        results[shortcut] = [_solve(P, q, A, l, u, settings, workspace)]
        for q2, l2, u2 in _updates(seed, problem):
            results[shortcut].append(_solve(None, q2, None, l2, u2, settings, workspace))
        # Passing equal matrices again after vector-only calls is still an update.
        results[shortcut].append(_solve(P, q, A, l, u, settings, workspace))
        # New values in P are a matrix update, with or without the shortcut.
        results[shortcut].append(_solve(P * 1.5, q, A, l, u, settings, workspace))
        results[shortcut].append(_solve(None, -q, None, l, u, settings, workspace))
    for (x1, i1), (x2, i2) in zip(results[True], results[False], strict=True):
        assert _bits(x1) == _bits(x2)
        assert _bits(i1["public_y"]) == _bits(i2["public_y"])
        for key in INFO_FLOATS:
            assert _bits([i1[key]]) == _bits([i2[key]]), key
        for key in INFO_COUNTS:
            assert i1[key] == i2[key], key


@needs_dll
@pytest.mark.parametrize("shortcut", [True, False])
@pytest.mark.parametrize("scaling", [0, 10])
@pytest.mark.parametrize("seed", [0, 1])
def test_vector_only_calls_match_osqp_update_data_vec(monkeypatch, shortcut, scaling, seed):
    monkeypatch.setattr(torch_csc, "SAME_OBJECT_SHORTCUT", shortcut)
    problem = _problem(seed)
    P, q, A, l, u = problem
    c_settings, settings = paired_settings(scaling=scaling)
    settings = settings | {"return_state": False}
    workspace = TorchOSQPWorkspace()
    with PinnedOSQPSession(P, q, A, l, u, **c_settings) as reference:
        assert reference.setup_code == 0
        c = reference.solve()
        x, info = _solve(P, q, A, l, u, settings, workspace)
        assert _bits(x.reshape(-1)) == _bits(c["x"])
        for q2, l2, u2 in _updates(seed, problem):
            assert reference.update(q=q2, l=l2, u=u2) == 0
            c = reference.solve()
            x, info = _solve(None, q2, None, l2, u2, settings, workspace)
            assert info["status_val"] == c["status_val"]
            assert info["admm_iterations"] == c["iter"]
            assert _bits(x.reshape(-1)) == _bits(c["x"])
            assert _bits(info["public_y"]) == _bits(c["y"])
