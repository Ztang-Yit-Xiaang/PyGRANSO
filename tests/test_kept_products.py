"""A x, P x and A' y are computed once per iterate and reused.

C stores them in ``work->Ax``, ``work->Px`` and ``work->Aty``
(``compute_prim_res`` and ``compute_dual_res`` of ``auxil.c``); the tolerances,
the objective and the rho estimate read the stored vectors.  Reusing them must
not change any result, and must reduce the number of products.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_session import paired_settings

from pygranso.private import torchOSQP as direct
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchCSC import CSCMatrix

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
INFO_FLOATS = ("objective", "dual_objective", "duality_gap", "primal_residual",
               "dual_residual", "rho_estimate", "rel_kkt_error")


def _bits(values):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()


def _problem(seed, device, n=11, m=9):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    P = np.triu(G @ G.T + np.eye(n))
    A = rng.standard_normal((m, n))
    center = A @ rng.standard_normal(n)
    return [torch.tensor(v, dtype=torch.float64, device=device)
            for v in (P, rng.standard_normal(n), A, center - 1.0, center + 1.0)]


CASES = {
    "default": {},
    "no-scaling": {"scaling": 0},
    "rho-every-10": {"adaptive_rho_interval": 10},
    "check-every-5": {"check_termination": 5},
    "no-check": {"check_termination": 0, "max_iter": 40},
    "few-iterations": {"max_iter": 7},
    "polish": {"polishing": 1},
    "scaled-termination": {"scaled_termination": 1},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("seed", [0, 1])
def test_reusing_the_products_changes_no_result(monkeypatch, device, case, seed):
    args = _problem(seed, device)
    settings = paired_settings(**CASES[case])[1] | {"return_state": False}
    results = []
    for keep in (True, False):
        monkeypatch.setattr(direct, "KEEP_PRODUCTS", keep)
        workspace = TorchOSQPWorkspace()
        first = direct.solve_torch_osqp_direct(*args, settings, workspace)
        # A second solve on the same workspace, with other vectors.
        second = direct.solve_torch_osqp_direct(
            args[0], args[1].flip(0), args[2], args[3] - 0.25, args[4] + 0.5, settings, workspace
        )
        results.append((first, second))
    for (x1, i1), (x2, i2) in zip(*results):
        assert i1["status_val"] == i2["status_val"]
        assert i1["admm_iterations"] == i2["admm_iterations"]
        assert i1["rho_updates"] == i2["rho_updates"]
        assert _bits(x1) == _bits(x2)
        assert _bits(i1["public_y"]) == _bits(i2["public_y"])
        for key in INFO_FLOATS:
            assert _bits([i1[key]]) == _bits([i2[key]]), key


def _count_products(monkeypatch, keep, settings, args):
    counts = {"matvec": 0, "rmatvec": 0}
    matvec, rmatvec = CSCMatrix.matvec, CSCMatrix.rmatvec

    def counted_matvec(self, *a, **k):
        counts["matvec"] += 1
        return matvec(self, *a, **k)

    def counted_rmatvec(self, *a, **k):
        counts["rmatvec"] += 1
        return rmatvec(self, *a, **k)

    monkeypatch.setattr(direct, "KEEP_PRODUCTS", keep)
    workspace = TorchOSQPWorkspace()
    direct.solve_torch_osqp_direct(*args, settings, workspace)
    monkeypatch.setattr(CSCMatrix, "matvec", counted_matvec)
    monkeypatch.setattr(CSCMatrix, "rmatvec", counted_rmatvec)
    _, info = direct.solve_torch_osqp_direct(
        None, args[1].flip(0), None, args[3], args[4], settings, workspace
    )
    monkeypatch.setattr(CSCMatrix, "matvec", matvec)
    monkeypatch.setattr(CSCMatrix, "rmatvec", rmatvec)
    return counts, info


def test_a_solve_with_two_info_updates_makes_six_products(monkeypatch):
    # The second solve ends at its first termination check without a rho
    # update: update_info runs at iteration 1 and at that check.  C then
    # computes A x, P x and A' y twice: six products.
    # A box-constrained problem that is solved at its first termination check.
    rng = np.random.default_rng(3)
    n = 30
    G = rng.standard_normal((n, n))
    args = [torch.tensor(v, dtype=torch.float64) for v in (
        np.triu(G @ G.T / n + np.eye(n)), rng.standard_normal(n), np.eye(n), -np.ones(n), np.ones(n),
    )]
    settings = paired_settings()[1] | {"return_state": False}
    kept, info = _count_products(monkeypatch, True, settings, args)
    again, info_again = _count_products(monkeypatch, False, settings, args)
    assert info["status_val"] == info_again["status_val"] == 1
    assert info["admm_iterations"] == info_again["admm_iterations"]
    assert info["admm_iterations"] == int(settings["check_termination"])
    assert kept == {"matvec": 4, "rmatvec": 2}
    assert again["matvec"] > kept["matvec"] and again["rmatvec"] > kept["rmatvec"]


def test_kept_products_follow_the_iterate():
    P = CSCMatrix.from_dense(torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64), symmetric=True)
    A = CSCMatrix.from_dense(torch.tensor([[1.0, -1.0], [0.5, 2.0], [0.0, 1.0]], dtype=torch.float64))
    kept = direct._KeptProducts(P, A)
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    y = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64)

    def fresh(x, y):
        return direct._matvec(A, x), direct._matvec(P, x), direct._rmatvec(A, y)

    first = kept.get(x, y)
    for mine, want in zip(first, fresh(x, y)):
        assert _bits(mine) == _bits(want)
    # The same tensors again: the stored vectors themselves.
    assert all(a is b for a, b in zip(kept.get(x, y), first))
    # An equal but different tensor is a new iterate.
    other = kept.get(x.clone(), y)
    assert other[0] is not first[0] and other[2] is first[2]
    # A tensor changed in place is not the iterate that was stored.
    x2 = x.clone()
    before = kept.get(x2, y)
    x2[0] = 5.0
    after = kept.get(x2, y)
    assert after[0] is not before[0]
    for mine, want in zip(after, fresh(x2, y)):
        assert _bits(mine) == _bits(want)
