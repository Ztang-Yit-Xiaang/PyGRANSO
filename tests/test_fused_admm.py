"""The ADMM iterations on CUDA as kernels (``torchADMMKernel``).

They must give the bits of the tensor operations they replace
(``build_kkt_rhs``, ``solve``, ``recover_z_tilde``, ``admm_vector_update``),
raise the same errors, leave their inputs unchanged, and, through a whole
solve, give the bits of pinned OSQP C.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import paired_settings, pinned_dll_path
from test_pinned_double_sparse_input import (
    _assert_same,
    _problem,
    _StoredSession,
    _torch_solve,
)

import pygranso.private.torchADMMKernel as admm_kernel
import pygranso.private.torchCUDAKernel as cuda_kernel
import pygranso.private.torchOSQP as torch_osqp
import pygranso.private.torchQDLDLSolve as qdldl_solve
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
    pytest.mark.skipif(
        not pinned_dll_path().is_file(), reason="pinned OSQP C library is unavailable"
    ),
]


def _bits(value):
    return np.ascontiguousarray(value.detach().cpu().numpy().astype("<f8")).tobytes()


def _factorized_solver(seed):
    data, stored = _problem(seed)
    _, t = paired_settings()
    workspace = TorchOSQPWorkspace()
    x, info = _torch_solve(data, stored, "csc", "cuda", t, workspace)
    return workspace.linear_solver, x.numel(), info["public_y"].numel()


def _iterates(n, m, seed, kind):
    rng = np.random.default_rng(seed)
    signed = np.array([0.0, -0.0])

    def vector(size):
        values = rng.standard_normal(size)
        if kind == "zeros":
            values = rng.choice(signed, size)
        elif kind == "mixed":
            values = np.where(rng.random(size) < 0.3, rng.choice(signed, size), values)
        elif kind == "large":
            values = values * 10.0 ** rng.integers(-8, 9, size)
        return values

    x, z, y, q = vector(n), vector(m), vector(m), vector(n)
    rho = np.where(rng.random(m) < 0.3, 100.0, 0.1) * (1.0 + rng.random(m))
    lower = np.where(rng.random(m) < 0.2, -1e30, -rng.random(m))
    upper = np.where(rng.random(m) < 0.2, 1e30, rng.random(m))
    if kind == "mixed":
        equal = rng.random(m) < 0.2  # equality rows, and bounds at a signed zero
        lower = np.where(equal, rng.choice(signed, m), lower)
        upper = np.where(equal, lower, upper)
    tensor = lambda v: torch.tensor(v, dtype=torch.float64, device="cuda")
    rho = tensor(rho)
    return tensor(x), tensor(z), tensor(y), tensor(q), rho.reciprocal(), rho, tensor(lower), tensor(upper)


def _reference(solver, count, x, z, y, q, sigma, rho_inv, rho, lower, upper, alpha):
    """The tensor operations of the solve loop, ``count`` times."""

    n = x.numel()
    delta = None
    for _ in range(count):
        rhs = torch_osqp.build_kkt_rhs(x, z, y, q, sigma, rho_inv)
        solution, _ = solver.solve(rhs)
        z_tilde = torch_osqp.recover_z_tilde(rhs[n:], solution[n:], rho_inv)
        x, z, y, delta = torch_osqp.admm_vector_update(
            solution[:n], x, z_tilde, z, y, rho, lower, upper, alpha,
            rho_inv_vec=rho_inv, return_delta_y=True,
        )
    return x, z, y, delta


def test_fused_kernels_are_available_on_this_machine():
    solver, n, m = _factorized_solver(0)
    vectors = _iterates(n, m, 0, "normal")
    assert solver._device_steps(1, *vectors[:4], 1e-6, *vectors[4:], 1.6) is not None


@pytest.mark.parametrize("kind", ["normal", "mixed", "zeros", "large"])
@pytest.mark.parametrize("count", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("seed", range(4))
def test_iterations_match_the_tensor_operations(seed, count, kind):
    solver, n, m = _factorized_solver(seed)
    x, z, y, q, rho_inv, rho, lower, upper = _iterates(n, m, seed + 50, kind)
    sigma, alpha = 1e-6, 1.6
    kept = [v.clone() for v in (x, z, y, q, rho_inv, rho, lower, upper)]
    expected = _reference(solver, count, x, z, y, q, sigma, rho_inv, rho, lower, upper, alpha)
    before = solver.solve_count
    batch = solver.admm_steps(count, x, z, y, q, sigma, rho_inv, rho, lower, upper, alpha)
    assert batch is not None and batch is not False
    assert solver.solve_count == before + count
    for got, want in zip(batch[:3], expected[:3]):
        assert got.is_cuda and _bits(got) == _bits(want)
    # One at a time: the same iterates, and the increment of y of each step.
    current = (x, z, y)
    for _ in range(count):
        step = solver.admm_step(*current, q, sigma, rho_inv, rho, lower, upper, alpha)
        assert step is not None
        current = step[:3]
    for got, want in zip(step[:4], expected):
        assert _bits(got) == _bits(want)
    # The inputs are not changed.
    for now, then in zip((x, z, y, q, rho_inv, rho, lower, upper), kept):
        assert _bits(now) == _bits(then)


@pytest.mark.parametrize("where", ["q", "y", "z", "x", "overflow"])
def test_non_finite_values_raise_as_the_tensor_operations_do(where, monkeypatch):
    solver, n, m = _factorized_solver(1)
    x, z, y, q, rho_inv, rho, lower, upper = _iterates(n, m, 9, "normal")
    target = {"q": q, "y": y, "z": z, "x": x}.get(where)
    if target is not None:
        target[target.numel() // 2] = float("nan") if where in ("q", "z") else float("inf")
    else:
        q.fill_(-1.7e308)  # finite right-hand side whose solution may overflow
    arguments = (x, z, y, q, 1e-6, rho_inv, rho, lower, upper, 1.6)

    def outcome(function):
        try:
            return ("ok", [_bits(v) for v in function()[:3]])
        except Exception as error:  # the type and the text are compared
            return (type(error).__name__, str(error))

    expected = outcome(lambda: _reference(solver, 1, *arguments))
    fused = outcome(lambda: solver.admm_step(*arguments))
    assert fused == expected
    if expected[0] != "ok":
        # A batch reports the failure and leaves it to the single steps.
        assert solver.admm_steps(3, *arguments) is False


@pytest.mark.parametrize("polishing", [0, 1])
@pytest.mark.parametrize("seed", range(8))
def test_whole_solve_matches_pinned_c_with_and_without_the_fused_kernels(seed, polishing, monkeypatch):
    data, stored = _problem(seed)
    c, t = paired_settings(polishing=polishing)
    with _StoredSession(data, stored, monkeypatch, **c) as session:
        reference = session.solve()
    calls = []
    original = admm_kernel.run

    def counted(count, *args):
        calls.append(count)
        return original(count, *args)

    monkeypatch.setattr(admm_kernel, "run", counted)
    for fused in (True, False):
        monkeypatch.setattr(qdldl_solve, "FUSED_ADMM", fused)
        del calls[:]
        x, info = _torch_solve(data, stored, "csc", "cuda", t, TorchOSQPWorkspace())
        _assert_same(reference, x, info)
        if fused:
            # Every iteration of the solve went through the kernels.
            assert sum(calls) == info["admm_iterations"]
        else:
            assert calls == []


def test_generated_code_has_no_fused_multiply_add():
    solver, n, m = _factorized_solver(0)
    vectors = _iterates(n, m, 0, "normal")
    assert solver._device_steps(1, *vectors[:4], 1e-6, *vectors[4:], 1.6) is not None
    text = cuda_kernel.ptx("cuda", admm_kernel.SOURCE)
    assert text is not None
    assert "fma" not in text
    # Every product, sum and difference is its own rounded instruction.
    assert text.count("mul.rn.f64") >= 8
    assert text.count("add.rn.f64") >= 6
    assert text.count("sub.rn.f64") >= 2
