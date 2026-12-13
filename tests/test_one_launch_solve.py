"""``LDLSolve`` on CUDA as one launch (``torchQDLDLKernel``).

The kernel must give the bits of the scalar loops of ``torchQDLDL`` (the
translation of the C loops), of the tensor operations it replaces, and, through
a whole solve, of pinned OSQP C.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import pinned_dll_path
from pinned_osqp_c_session import PinnedOSQPSession, paired_settings

import pygranso.private.torchQDLDLDevice as device_programs
import pygranso.private.torchQDLDLKernel as kernel_module
import pygranso.private.torchQDLDLSolve as qdldl_solve
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
from pygranso.private.torchQDLDL import ldl_solve

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
needs_dll = pytest.mark.skipif(
    pinned_dll_path() is None, reason="the pinned OSQP C library is not available"
)


def _bits(values):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()


def _lower_pattern(kind, n, seed):
    """Column pointers and row indices of a strictly lower triangular pattern."""

    rng = np.random.default_rng(seed)
    columns = []
    for i in range(n):
        below = np.arange(i + 1, n)
        if kind == "dense":
            rows = below
        elif kind == "empty":
            rows = below[:0]
        elif kind == "band":
            rows = below[:3]
        elif kind == "arrow":          # sparse columns and a dense block at the end
            rows = below if i >= n - 6 else np.unique(np.concatenate((below[:1], below[-6:])))
        else:                          # random
            rows = below[rng.random(below.size) < 0.3]
        columns.append(rows)
    Lp = [0]
    for rows in columns:
        Lp.append(Lp[-1] + len(rows))
    Li = [int(r) for rows in columns for r in rows]
    return Lp, Li


def _right_hand_sides(n, seed):
    rng = np.random.default_rng(seed)
    return [
        rng.standard_normal(n), rng.standard_normal(n) * 1e8, np.zeros(n), -np.zeros(n),
        np.where(np.arange(n) % 2, -0.0, 0.0),
    ]


def test_kernel_is_available_on_this_machine():
    # The other tests compare the kernel only when it was built.  This one fails
    # when the build silently falls back, so that the fallback is noticed.
    program = device_programs.SolveProgram(3, [0, 1, 2, 2], [1, 2], [2, 0, 1], "cuda")
    assert program.kernel is not None


@pytest.mark.parametrize("kind", ["dense", "band", "arrow", "random", "empty"])
@pytest.mark.parametrize("n", [1, 2, 7, 40, 700])
def test_kernel_matches_scalar_loops_and_tensor_operations(kind, n):
    Lp, Li = _lower_pattern(kind, n, seed=n)
    rng = np.random.default_rng(n + 17)
    Lx = rng.standard_normal(len(Li))
    Lx[::5] = 0.0
    Dinv = rng.standard_normal(n)
    perm = [int(v) for v in rng.permutation(n)]
    program = device_programs.SolveProgram(n, Lp, Li, perm, "cuda")
    if program.kernel is None:
        pytest.skip("the kernel is not available")
    Lx_device = torch.from_numpy(Lx).cuda()
    Dinv_device = torch.from_numpy(Dinv).cuda()
    bound = program.bind(Lx_device)
    for b in _right_hand_sides(n, seed=n + 3):
        expected = ldl_solve(b.tolist(), Lp, Li, Lx.tolist(), Dinv.tolist(), perm)
        b_device = torch.from_numpy(b).cuda()
        launches = []
        original = kernel_module.KernelSolve.run

        def counted(self, *args):
            launches.append(1)
            return original(self, *args)

        kernel_module.KernelSolve.run = counted
        try:
            with_kernel = program.run(bound, Dinv_device, b_device)
        finally:
            kernel_module.KernelSolve.run = original
        assert launches == [1]
        device_programs.ONE_LAUNCH_SOLVE = False
        try:
            with_tensors = program.run(bound, Dinv_device, b_device)
        finally:
            device_programs.ONE_LAUNCH_SOLVE = True
        assert _bits(with_kernel) == _bits(expected)
        assert _bits(with_tensors) == _bits(expected)


def _interleaved_components(sizes, seed):
    """A strictly lower triangular pattern made of independent parts.

    The entries of the parts are interleaved, so a part is not a range of
    indices.  Returns the pattern and the number of connected components.
    """

    rng = np.random.default_rng(seed)
    n = int(sum(sizes))
    owner = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
    kinds = ["dense", "band", "arrow", "random", "empty"]
    columns = [[] for _ in range(n)]
    components = 0
    for part, size in enumerate(sizes):
        members = np.flatnonzero(owner == part)  # ascending
        kind = kinds[part % len(kinds)]
        Lp, Li = _lower_pattern(kind, size, seed + part)
        edges = set()
        for local in range(size):
            for local_row in Li[Lp[local] : Lp[local + 1]]:
                columns[int(members[local])].append(int(members[local_row]))
                edges.add((local, local_row))
        # components of this part
        parent = list(range(size))

        def find(v):
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        for a, b in edges:
            parent[find(a)] = find(b)
        components += len({find(v) for v in range(size)})
    Lp = [0]
    for rows in columns:
        rows.sort()
        Lp.append(Lp[-1] + len(rows))
    return n, Lp, [r for rows in columns for r in rows], components


@pytest.mark.parametrize("threads", [32, 512])
@pytest.mark.parametrize("max_blocks", [1, 2, 3, 64])
@pytest.mark.parametrize("sizes", [(1, 1), (5, 9, 2), (40, 3, 17, 1, 25, 8), (300, 2, 150, 60, 7, 90, 33)])
def test_components_in_separate_blocks_match_scalar_loops(sizes, max_blocks, threads, monkeypatch):
    monkeypatch.setattr(kernel_module, "MAX_BLOCKS", max_blocks)
    monkeypatch.setattr(kernel_module, "THREADS", threads)
    n, Lp, Li, components = _interleaved_components(sizes, seed=len(sizes) + 31)
    rng = np.random.default_rng(n + 5)
    Lx = rng.standard_normal(len(Li))
    Lx[::4] = 0.0
    Lx[1::9] = -0.0
    Dinv = rng.standard_normal(n)
    perm = [int(v) for v in rng.permutation(n)]
    program = device_programs.SolveProgram(n, Lp, Li, perm, "cuda")
    if program.kernel is None:
        pytest.skip("the kernel is not available")
    # Whole components per block: never more blocks than components.
    assert 1 <= program.kernel.blocks <= min(max_blocks, components)
    if max_blocks > 1 and components > 1:
        assert program.kernel.blocks > 1
    Lx_device = torch.from_numpy(Lx).cuda()
    Dinv_device = torch.from_numpy(Dinv).cuda()
    bound = program.bind(Lx_device)
    for b in _right_hand_sides(n, seed=n + 3):
        expected = ldl_solve(b.tolist(), Lp, Li, Lx.tolist(), Dinv.tolist(), perm)
        result = program.kernel.run(Lx_device, Dinv_device, torch.from_numpy(b).cuda())
        assert result is not None
        assert _bits(result) == _bits(expected)


def test_no_term_crosses_two_blocks(monkeypatch):
    # The property the blocks rely on: both entries of every term of L are in
    # the same block, for interleaved parts and for a pattern in one piece.
    monkeypatch.setattr(kernel_module, "MAX_BLOCKS", 64)
    for sizes in [(40, 3, 17, 1, 25, 8), (120,), (1,) * 50]:
        n, Lp, Li, components = _interleaved_components(sizes, seed=7)
        pointers, rows_of = np.asarray(Lp, dtype=np.int64), np.asarray(Li, dtype=np.int64)
        block, blocks = kernel_module._blocks_of_entries(n, pointers, rows_of, 64)
        column_of = np.repeat(np.arange(n), np.diff(pointers))
        assert np.array_equal(block[column_of], block[rows_of])
        assert blocks == len(np.unique(block)) <= min(64, components)
        assert set(np.unique(block).tolist()) == set(range(blocks))



@pytest.mark.parametrize("n", [1, 2, 3, 511, 512, 513, 1024, 5000])
@pytest.mark.parametrize("kind", ["normal", "cancel", "zeros", "negative zeros", "mixed zeros", "inf"])
def test_chain_sum_matches_the_scalar_recurrence(kind, n):
    import pygranso.private.torchCSC as torch_csc
    import pygranso.private.torchOSQP as torch_osqp

    rng = np.random.default_rng(n + len(kind))
    if kind == "normal":
        values = rng.standard_normal(n)
    elif kind == "cancel":
        values = rng.standard_normal(n) * 10.0 ** rng.integers(-12, 12, n)
    elif kind == "zeros":
        values = np.zeros(n)
    elif kind == "negative zeros":
        values = -np.zeros(n)
    elif kind == "mixed zeros":
        values = rng.choice([0.0, -0.0], n)
    else:
        values = rng.standard_normal(n)
        values[n // 2] = np.inf
    device_values = torch.from_numpy(values).cuda()
    for start in (None, 0.0, -0.0, 1.5, -3.0e7):
        acc = 0.0 if start is None else start
        for v in values.tolist():
            acc = acc + v
        device_start = None if start is None else torch.tensor(start, dtype=torch.float64).cuda()
        in_kernel = torch_csc.chain_sum(device_values, device_start)
        assert in_kernel is not None and in_kernel.shape == ()
        assert _bits(in_kernel) == _bits(acc)
        # _seq_sum gives the same bits with the kernel on and off.
        for switch in (True, False):
            torch_csc.ONE_LAUNCH_CHAIN = switch
            try:
                total = torch_osqp._seq_sum(device_values, dim=0, start=device_start)
            finally:
                torch_csc.ONE_LAUNCH_CHAIN = True
            assert _bits(total) == _bits(acc)
            assert total.shape == ()


def _problem(kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "dense":
        n = 30
        G = rng.standard_normal((n, n))
        P, A = G @ G.T / n + np.eye(n), np.eye(n)
        return np.triu(P), rng.standard_normal(n), A, -np.ones(n), np.ones(n)
    n, m = 40, 25
    P = np.diag(rng.random(n) + 0.5)
    for i in range(n - 1):
        P[i, i + 1] = 0.1 * rng.standard_normal()
    P = np.triu(P + np.eye(n))
    A = rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.2)
    center = A @ rng.standard_normal(n)
    return P, rng.standard_normal(n), A, center - 1.0, center + 1.0


@needs_dll
@pytest.mark.parametrize("kind", ["dense", "sparse"])
@pytest.mark.parametrize("seed", [0, 1])
def test_whole_solve_matches_pinned_c_with_and_without_kernel(kind, seed):
    P, q, A, l, u = _problem(kind, seed)
    c_settings, settings = paired_settings()
    settings = settings | {"sparse": True, "return_state": False, "gpu_factorization": True}
    with PinnedOSQPSession(P, q, A, l, u, **c_settings) as session:
        native = session.solve()
        q2 = np.random.default_rng(seed + 50).standard_normal(q.size)
        session.update(q=q2)
        native2 = session.solve()

    def tensor(value):
        return torch.tensor(value, dtype=torch.float64, device="cuda")

    for one_launch in (True, False):
        device_programs.ONE_LAUNCH_SOLVE = one_launch
        try:
            qdldl_solve.clear_symbolic_cache()
            workspace = TorchOSQPWorkspace()
            arguments = (tensor(P).to_sparse_csc(), tensor(q), tensor(A).to_sparse_csc(), tensor(l), tensor(u))
            x, info = solve_torch_osqp_direct(*arguments, settings, workspace)
            x2, info2 = solve_torch_osqp_direct(
                arguments[0], tensor(q2), arguments[2], arguments[3], arguments[4], settings, workspace
            )
        finally:
            device_programs.ONE_LAUNCH_SOLVE = True
        if one_launch:
            assert workspace.linear_solver._program[0].kernel is not None
        assert int(info["admm_iterations"]) == int(native["iter"])
        assert _bits(x.reshape(-1)) == _bits(native["x"])
        assert _bits(info["public_y"]) == _bits(native["y"])
        assert int(info2["admm_iterations"]) == int(native2["iter"])
        assert _bits(x2.reshape(-1)) == _bits(native2["x"])
        assert _bits(info2["public_y"]) == _bits(native2["y"])


@pytest.mark.parametrize("shape", [(1, 1, 1), (6, 4, 9), (50, 30, 400), (40, 3000, 9000), (300, 5, 40)])
@pytest.mark.parametrize("with_start", [False, True])
def test_ordered_sums_in_kernel_match_scalar_sums(shape, with_start):
    import pygranso.private.torchCSC as torch_csc

    n_out, n_in, terms = shape
    rng = np.random.default_rng(sum(shape))
    out = rng.integers(0, n_out, terms)
    out[out == n_out - 1] = 0          # the last output has no term (when n_out > 1)
    inp = rng.integers(0, n_in, terms)
    plan = torch_csc._Plan(
        torch.from_numpy(out).cuda(), torch.from_numpy(inp).cuda(),
        torch.from_numpy(rng.standard_normal(terms)).cuda(), n_out, n_in,
    )
    cases = [rng.standard_normal(terms), rng.standard_normal(terms) * 1e10, np.zeros(terms), -np.zeros(terms)]
    starts = [rng.standard_normal(n_out), -np.zeros(n_out), np.zeros(n_out)] if with_start else [None]
    order = plan.out.cpu().numpy()
    for products in cases:
        for start in starts:
            # The scalar recurrence of C: acc = start or +0.0, then acc += term.
            expected = np.zeros(n_out) if start is None else start.copy()
            for position, target in enumerate(order):
                expected[target] = expected[target] + products[position]
            device_products = torch.from_numpy(products).cuda()
            device_start = None if start is None else torch.from_numpy(start).cuda()
            launches = []
            original = torch_csc._Plan._accumulate_in_kernel

            def counted(self, *args):
                launches.append(1)
                return original(self, *args)

            torch_csc._Plan._accumulate_in_kernel = counted
            try:
                with_kernel = plan.accumulate(device_products, device_start)
            finally:
                torch_csc._Plan._accumulate_in_kernel = original
            assert launches == [1]
            torch_csc.ONE_LAUNCH_ACCUMULATE = False
            try:
                with_tensors = plan.accumulate(device_products, device_start)
            finally:
                torch_csc.ONE_LAUNCH_ACCUMULATE = True
            assert _bits(with_kernel) == _bits(expected)
            assert _bits(with_tensors) == _bits(expected)
