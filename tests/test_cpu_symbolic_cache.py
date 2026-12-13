"""The AMD ordering shared between CPU solvers with the same KKT pattern."""

import pytest
from pinned_osqp_c_oracle import paired_settings, pinned_dll_path
from test_pinned_double_sparse_input import (
    _assert_same,
    _problem,
    _StoredSession,
    _torch_solve,
)

import pygranso.private.torchKKTForm as kkt_form
import pygranso.private.torchQDLDLSolve as qdldl_solve
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace

pytestmark = pytest.mark.skipif(
    not pinned_dll_path().is_file(), reason="pinned OSQP C library is unavailable"
)


def _count_orderings(monkeypatch):
    calls = []
    original = qdldl_solve.permute_KKT

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(qdldl_solve, "permute_KKT", counted)
    return calls


@pytest.mark.parametrize("polishing", [0, 1])
@pytest.mark.parametrize("seed", range(8))
def test_second_workspace_reuses_the_ordering_and_matches_native(seed, polishing, monkeypatch):
    qdldl_solve.clear_symbolic_cache()
    data, stored = _problem(seed)
    other, other_stored = _problem(seed + 100)  # another pattern in between
    c, t = paired_settings(polishing=polishing)
    with _StoredSession(data, stored, monkeypatch, **c) as session:
        reference = session.solve()
    calls = _count_orderings(monkeypatch)
    first = _torch_solve(data, stored, "csc", "cpu", t, TorchOSQPWorkspace())
    ordered_once = len(calls)
    _torch_solve(other, other_stored, "csc", "cpu", t, TorchOSQPWorkspace())
    del calls[:]
    workspace = TorchOSQPWorkspace()
    second = _torch_solve(data, stored, "csc", "cpu", t, workspace)
    assert ordered_once >= 1
    assert len(calls) == 0  # the pattern of the main KKT system was not ordered again
    for x, info in (first, second):
        _assert_same(reference, x, info)
    # The permutation of the second solver is the one AMD gives.
    solver = workspace.linear_solver
    qdldl_solve.clear_symbolic_cache()
    monkeypatch.setattr(qdldl_solve, "CPU_SYMBOLIC_CACHE", False)
    fresh = TorchOSQPWorkspace()
    third = _torch_solve(data, stored, "csc", "cpu", t, fresh)
    assert list(solver._perm) == list(fresh.linear_solver._perm)
    _assert_same(reference, *third)
    assert len(calls) >= 1


def test_the_cache_is_bounded_and_can_be_cleared(monkeypatch):
    qdldl_solve.clear_symbolic_cache()
    _, t = paired_settings()
    for seed in range(qdldl_solve.SYMBOLIC_CACHE_SIZE + 3):
        data, stored = _problem(seed)
        _torch_solve(data, stored, "csc", "cpu", t, TorchOSQPWorkspace())
    assert len(qdldl_solve._CPU_SYMBOLIC_CACHE) <= qdldl_solve.SYMBOLIC_CACHE_SIZE
    qdldl_solve.clear_symbolic_cache()
    assert qdldl_solve._CPU_SYMBOLIC_CACHE == []
