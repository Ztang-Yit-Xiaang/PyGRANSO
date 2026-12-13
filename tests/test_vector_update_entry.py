"""Solving again with only q, l, u: ``P`` and ``A`` omitted.

``solve_torch_osqp_direct(None, q, None, l, u, settings, workspace)`` uses the
matrices the workspace holds, as ``osqp_update_data_vec`` then ``osqp_solve``
does.  It must give the bits of a call that passes the same ``P`` and ``A``
again, and the bits of the pinned C library after ``osqp_update_data_vec``.
Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import pinned_dll_path
from pinned_osqp_c_session import PinnedOSQPSession, paired_settings

from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct

needs_dll = pytest.mark.skipif(
    pinned_dll_path() is None, reason="the pinned OSQP C library is not available"
)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
INFO_FLOATS = ("objective", "dual_objective", "duality_gap", "primal_residual", "dual_residual", "rho_estimate")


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
    """Three vector updates: q only, bounds only (one row becomes an equality), all."""

    _, q, _, l, u = problem
    rng = np.random.default_rng(seed + 1000)
    equal = l.copy()
    equal[0] = u[0]
    return [
        (rng.standard_normal(q.size), l, u),
        (q, equal, u),
        (rng.standard_normal(q.size), l - 0.5, u + 0.25),
    ]


def _solve(device, P, q, A, l, u, settings, workspace):
    def tensor(value):
        return None if value is None else torch.tensor(value, dtype=torch.float64, device=device)

    return solve_torch_osqp_direct(tensor(P), tensor(q), tensor(A), tensor(l), tensor(u), settings, workspace)


def _assert_same(first, second):
    (x1, i1), (x2, i2) = first, second
    assert i1["status_val"] == i2["status_val"]
    assert i1["admm_iterations"] == i2["admm_iterations"]
    assert _bits(x1) == _bits(x2)
    assert _bits(i1["public_y"]) == _bits(i2["public_y"])
    for key in INFO_FLOATS:
        assert _bits([i1[key]]) == _bits([i2[key]]), key
    for key in ("factorizations_this_solve", "linear_solves_this_solve"):
        assert i1[key] == i2[key], key


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scaling", [0, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_omitting_the_matrices_gives_the_bits_of_passing_them_again(device, scaling, seed):
    problem = _problem(seed)
    P, q, A, l, u = problem
    settings = paired_settings(scaling=scaling)[1] | {"return_state": False}
    full, vectors = TorchOSQPWorkspace(), TorchOSQPWorkspace()
    _assert_same(
        _solve(device, P, q, A, l, u, settings, full),
        _solve(device, P, q, A, l, u, settings, vectors),
    )
    for q2, l2, u2 in _updates(seed, problem):
        _assert_same(
            _solve(device, P, q2, A, l2, u2, settings, full),
            _solve(device, None, q2, None, l2, u2, settings, vectors),
        )


@needs_dll
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scaling", [0, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_omitting_the_matrices_matches_osqp_update_data_vec(device, scaling, seed):
    problem = _problem(seed)
    P, q, A, l, u = problem
    c_settings, settings = paired_settings(scaling=scaling)
    settings = settings | {"return_state": False}
    workspace = TorchOSQPWorkspace()
    with PinnedOSQPSession(P, q, A, l, u, **c_settings) as reference:
        assert reference.setup_code == 0
        c = reference.solve()
        x, info = _solve(device, P, q, A, l, u, settings, workspace)
        assert _bits(x.reshape(-1)) == _bits(c["x"])
        for q2, l2, u2 in _updates(seed, problem):
            assert reference.update(q=q2, l=l2, u=u2) == 0
            c = reference.solve()
            x, info = _solve(device, None, q2, None, l2, u2, settings, workspace)
            assert info["status_val"] == c["status_val"]
            assert info["admm_iterations"] == c["iter"]
            assert _bits(x.reshape(-1)) == _bits(c["x"])
            assert _bits(info["public_y"]) == _bits(c["y"])


def test_the_matrices_cannot_be_omitted_before_a_solve_or_one_at_a_time():
    P, q, A, l, u = _problem(5)
    settings = paired_settings()[1] | {"return_state": False}
    with pytest.raises(ValueError, match="only after a solve"):
        _solve("cpu", None, q, None, l, u, settings, TorchOSQPWorkspace())
    workspace = TorchOSQPWorkspace()
    _solve("cpu", P, q, A, l, u, settings, workspace)
    with pytest.raises(ValueError, match="together"):
        _solve("cpu", P, q, None, l, u, settings, workspace)
    with pytest.raises(ValueError, match="together"):
        _solve("cpu", None, q, A, l, u, settings, workspace)


def test_invalid_vectors_are_rejected_and_the_workspace_still_solves():
    P, q, A, l, u = _problem(6)
    settings = paired_settings()[1] | {"return_state": False}
    full, vectors = TorchOSQPWorkspace(), TorchOSQPWorkspace()
    _solve("cpu", P, q, A, l, u, settings, full)
    _solve("cpu", P, q, A, l, u, settings, vectors)
    with pytest.raises(ValueError, match="shape"):
        _solve("cpu", None, q[:-1], None, l, u, settings, vectors)
    with pytest.raises(ValueError, match="same number of entries"):
        _solve("cpu", None, q, None, l, u[:-1], settings, vectors)
    with pytest.raises(ValueError, match="lower bound"):
        _solve("cpu", None, q, None, u + 1.0, u, settings, vectors)
    bad = q.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="q contains NaN or Inf"):
        _solve("cpu", None, bad, None, l, u, settings, vectors)
    q2 = q[::-1].copy()
    _assert_same(
        _solve("cpu", P, q2, A, l, u, settings, full),
        _solve("cpu", None, q2, None, l, u, settings, vectors),
    )
