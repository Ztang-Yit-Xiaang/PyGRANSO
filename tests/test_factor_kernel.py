"""``QDLDL_factor`` on CUDA as one launch (``torchQDLDLFactorKernel``).

It must give the bits of the scalar loops of ``torchQDLDL`` and of the tensor
steps it replaces, and, through a whole solve, of pinned OSQP C.  Float64 only.
"""

import numpy as np
import pytest
import torch
from pinned_osqp_c_oracle import paired_settings, pinned_dll_path
from test_compiled_setup import _patterns
from test_pinned_double_sparse_input import (
    _assert_same,
    _problem,
    _StoredSession,
    _torch_solve,
)

import pygranso.private.torchCUDAKernel as cuda_kernel
import pygranso.private.torchQDLDLDevice as device_programs
import pygranso.private.torchQDLDLFactorKernel as factor_kernel
import pygranso.private.torchQDLDLSolve as qdldl_solve
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchQDLDL import qdldl_etree, qdldl_factor
from pygranso.private.torchQDLDLDevice import FactorProgram

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
needs_dll = pytest.mark.skipif(
    not pinned_dll_path().is_file(), reason="pinned OSQP C library is unavailable"
)


def _bits(values):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()


def _values(n, Ap, Ai, kind, seed):
    rng = np.random.default_rng(seed)
    Ax = rng.standard_normal(len(Ai))
    if kind == "zeros":
        Ax[rng.random(len(Ai)) < 0.4] = 0.0
        Ax[rng.random(len(Ai)) < 0.2] = -0.0
    elif kind == "large":
        Ax = Ax * 10.0 ** rng.integers(-6, 7, len(Ai))
    for j in range(n):
        Ax[Ap[j + 1] - 1] = (4.0 + n) * (1 if j % 3 else -1)  # the diagonal, both signs
    if kind == "zero pivot" and n > 2:
        Ax[Ap[n // 2 + 1] - 1] = 0.0
    return Ax


def test_kernel_is_available_on_this_machine():
    n, Ap, Ai = 3, [0, 1, 3, 6], [0, 0, 1, 0, 1, 2]
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    program = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda")
    assert program.kernel is not None and program.steps is None


@pytest.mark.parametrize("threads", [32, 1024])
@pytest.mark.parametrize("kind", ["normal", "zeros", "large", "zero pivot"])
@pytest.mark.parametrize("case", list(_patterns()), ids=lambda case: case[0])
def test_kernel_matches_scalar_loops_and_tensor_steps(case, kind, threads, monkeypatch):
    _, n, Ap, Ai = case
    monkeypatch.setattr(factor_kernel, "THREADS", threads)
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    Ax = _values(n, Ap, Ai, kind, n + len(kind))
    positive, Lp, Li, Lx, D, Dinv = qdldl_factor(n, Ap, Ai, list(Ax), Lnz, etree, sumLnz)
    program = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda")
    values = torch.tensor(Ax, dtype=torch.float64, device="cuda")
    # Even an order of 1 has a step (the reciprocal of D[0]).
    assert program.kernel is not None and program.steps is None
    launches = []
    original = program.kernel.run
    program.kernel.run = lambda v: launches.append(1) or original(v)
    with_kernel = program.run(values)
    assert launches == [1]
    monkeypatch.setattr(device_programs, "ONE_LAUNCH_FACTOR", False)
    with_tensors = program.run(values)
    assert program.steps is not None      # built on first use
    assert launches == [1]
    for a, b in zip(with_kernel, with_tensors):
        assert a.is_cuda and _bits(a) == _bits(b)
    assert bool((with_kernel[1] == 0).any()) == (positive < 0)
    if positive >= 0:
        # The scalar loops stop at a zero pivot; without one all three agree.
        assert (program.Lp, program.Li) == (Lp, Li)
        assert _bits(with_kernel[0]) == _bits(Lx)
        assert _bits(with_kernel[1]) == _bits(D)
        assert _bits(with_kernel[2]) == _bits(Dinv)


def test_tables_use_32_bit_indices():
    _, n, Ap, Ai = next(c for c in _patterns() if c[0] == "band-25")
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    program = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda")
    index_tables = [t for t in program.kernel._tables if t.dtype != torch.int64]
    assert len(index_tables) == 8 and all(t.dtype == torch.int32 for t in index_tables)
    operations = int(index_tables[0].numel())
    # three indices of four bytes per subtraction
    assert sum(int(t.numel()) for t in index_tables[:3]) * 4 == operations * 12


@needs_dll
@pytest.mark.parametrize("polishing", [0, 1])
@pytest.mark.parametrize("seed", range(8))
def test_whole_solve_matches_pinned_c_with_and_without_the_factor_kernel(seed, polishing, monkeypatch):
    data, stored = _problem(seed)
    c, t = paired_settings(polishing=polishing)
    with _StoredSession(data, stored, monkeypatch, **c) as session:
        reference = session.solve()
    launches = []
    original = factor_kernel.KernelFactor.run
    monkeypatch.setattr(factor_kernel.KernelFactor, "run", lambda self, v: launches.append(1) or original(self, v))
    for on in (True, False):
        monkeypatch.setattr(device_programs, "ONE_LAUNCH_FACTOR", on)
        qdldl_solve.clear_symbolic_cache()
        del launches[:]
        workspace = TorchOSQPWorkspace()
        x, info = _torch_solve(data, stored, "csc", "cuda", t, workspace)
        _assert_same(reference, x, info)
        if on:
            assert len(launches) >= workspace.linear_solver.factorization_count >= 1
        else:
            assert launches == []
    qdldl_solve.clear_symbolic_cache()


def test_generated_code_has_no_fused_multiply_add():
    n, Ap, Ai = 3, [0, 1, 3, 6], [0, 0, 1, 0, 1, 2]
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    assert FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda").kernel is not None
    text = cuda_kernel.ptx("cuda", "typedef int IDX;" + factor_kernel.SOURCE)
    assert text is not None
    assert "fma" not in text
    assert text.count("mul.rn.f64") >= 2
    assert text.count("sub.rn.f64") >= 1
    assert text.count("div.rn.f64") + text.count("rcp.rn.f64") >= 1


def _interleaved(names, seed):
    """Several patterns as one matrix whose components are interleaved in the
    index order.  The order inside a component is kept, so the matrix stays
    upper triangular with the diagonal last in every column."""

    parts = [next(c for c in _patterns() if c[0] == name)[1:] for name in names]
    rng = np.random.default_rng(seed)
    owner = rng.permutation(np.repeat(np.arange(len(parts)), [p[0] for p in parts]))
    places = [np.flatnonzero(owner == c) for c in range(len(parts))]
    local = np.zeros(owner.size, dtype=np.int64)
    for place in places:
        local[place] = np.arange(place.size)
    Ap, Ai = [0], []
    for g in range(owner.size):
        _, part_Ap, part_Ai = parts[owner[g]]
        j = int(local[g])
        Ai.extend(int(places[owner[g]][r]) for r in part_Ai[part_Ap[j]:part_Ap[j + 1]])
        Ap.append(len(Ai))
    return int(owner.size), Ap, Ai


_GROUPS = {
    "two": ("band-3", "band-25"),
    "five": ("band-3", "arrow", "random-3", "random-11", "dense"),
    "unequal": ("band-25", "one", "one", "random-5", "one"),
    "diagonal-and-band": ("diagonal", "band-3"),
}


def _block_of_operations(kernel):
    """Block of every operation and the slots it touches, from the kernel's tables."""

    tables = [t.cpu().numpy() for t in kernel._tables]
    last, blocks = kernel.steps, kernel.blocks
    out = []
    for pointers, columns in ((tables[1], tables[2:5]), (tables[5], tables[6:9]), (tables[9], tables[10:12])):
        starts = pointers[::last]
        assert starts.size == blocks + 1
        block = np.repeat(np.arange(blocks), np.diff(starts))
        out.append((block, columns))
    return out


@pytest.mark.parametrize("threads", [32, 1024])
@pytest.mark.parametrize("max_blocks", [1, 2, 3, 64])
@pytest.mark.parametrize("kind", ["normal", "zeros", "large"])
@pytest.mark.parametrize("group", list(_GROUPS))
def test_components_in_separate_blocks_match_scalar_loops(group, kind, max_blocks, threads, monkeypatch):
    n, Ap, Ai = _interleaved(_GROUPS[group], seed=len(group))
    monkeypatch.setattr(factor_kernel, "THREADS", threads)
    monkeypatch.setattr(factor_kernel, "MAX_BLOCKS", max_blocks)
    monkeypatch.setattr(factor_kernel, "_NARROW_THREADS", 32)
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    Ax = _values(n, Ap, Ai, kind, n + len(kind))
    positive, Lp, Li, Lx, D, Dinv = qdldl_factor(n, Ap, Ai, list(Ax), Lnz, etree, sumLnz)
    assert positive >= 0
    program = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda")
    kernel = program.kernel
    assert 1 <= kernel.blocks <= max_blocks
    if max_blocks > 1 and group != "diagonal-and-band":
        assert kernel.blocks > 1
    values = torch.tensor(Ax, dtype=torch.float64, device="cuda")
    with_kernel = program.run(values)
    monkeypatch.setattr(device_programs, "ONE_LAUNCH_FACTOR", False)
    with_tensors = program.run(values)
    for a, b in zip(with_kernel, with_tensors):
        assert _bits(a) == _bits(b)
    assert (program.Lp, program.Li) == (Lp, Li)
    assert _bits(with_kernel[0]) == _bits(Lx)
    assert _bits(with_kernel[1]) == _bits(D)
    assert _bits(with_kernel[2]) == _bits(Dinv)


@pytest.mark.parametrize("group", list(_GROUPS))
def test_no_written_slot_is_touched_from_two_blocks(group):
    n, Ap, Ai = _interleaved(_GROUPS[group], seed=len(group))
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    program = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda")
    operations = _block_of_operations(program.kernel)
    block_of_slot = np.full(program.size, -1, dtype=np.int64)
    for block, columns in operations:
        block_of_slot[columns[0]] = block     # the targets
    for block, columns in operations:
        for slots in columns:
            written = block_of_slot[slots] >= 0
            assert np.array_equal(block_of_slot[slots][written], block[written])
    # Every operation is in the tables once.
    counts = [int(columns[0].size) for _, columns in operations]
    assert counts[2] == n and sum(counts) == sum(int(t.numel()) for t in (program.kernel._tables[2], program.kernel._tables[6], program.kernel._tables[10]))


def test_one_component_runs_in_one_block():
    _, n, Ap, Ai = next(c for c in _patterns() if c[0] == "arrow")
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    assert FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda").kernel.blocks == 1


@pytest.mark.parametrize("group", list(_GROUPS))
def test_groups_from_the_elimination_tree_and_from_the_operations_agree(group, monkeypatch):
    n, Ap, Ai = _interleaved(_GROUPS[group], seed=len(group))
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    calls = []
    original = factor_kernel._blocks_of_trees
    monkeypatch.setattr(factor_kernel, "_blocks_of_trees", lambda *a: calls.append(1) or original(*a))
    from_tree = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda").kernel
    assert calls == [1]
    monkeypatch.setattr(factor_kernel, "FROM_TREE", False)
    from_graph = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda").kernel
    assert calls == [1]
    # Both ways keep every written slot inside one block, and give the same factors.
    Ax = _values(n, Ap, Ai, "normal", n)
    values = torch.tensor(Ax, dtype=torch.float64, device="cuda")
    results = []
    for kernel in (from_tree, from_graph):
        block_of_slot = np.full(kernel._tables[0].numel() and 10**6, -1, dtype=np.int64)
        operations = _block_of_operations(kernel)
        for block, columns in operations:
            block_of_slot[columns[0]] = block
        for block, columns in operations:
            for slots in columns:
                written = block_of_slot[slots] >= 0
                assert np.array_equal(block_of_slot[slots][written], block[written])
    for flag in (True, False):
        monkeypatch.setattr(factor_kernel, "FROM_TREE", flag)
        results.append(FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda").run(values))
    for x, y in zip(*results):
        assert _bits(x) == _bits(y)
    assert from_tree.blocks >= 1 and from_graph.blocks >= 1


def test_the_tree_is_not_searched_when_one_block_is_asked_for(monkeypatch):
    monkeypatch.setattr(factor_kernel, "MAX_BLOCKS", 1)
    n, Ap, Ai = _interleaved(_GROUPS["five"], seed=4)
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    assert FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cuda").kernel.blocks == 1
