"""``LDLSolve`` of QDLDL as one CUDA launch, with the arithmetic of the C loops.

``torchQDLDLDevice.SolveProgram`` runs several PyTorch operations for every
step of the forward solve and every group of rows of the backward solve.  Each
operation is a separate launch, and for a factor with many steps the launches
set the time.  The kernel here does the same solve in one launch:

  * ``bp[j] = b[P[j]]``
  * ``QDLDL_Lsolve``: ``x[Li[j]] -= Lx[j] * x[i]``, ``i`` ascending.  A term is
    applied one step after the previous term of ``x[Li[j]]`` and after ``x[i]``
    is final (the steps of ``SolveProgram``).  A step holds at most one term per
    entry of ``x``, so the threads share its terms.
  * ``x[i] *= Dinv[i]``
  * ``QDLDL_Ltsolve``: ``val = x[i]; val -= Lx[j] * x[Li[j]]``, ``j`` ascending
    over column ``i``.  Column ``i`` is computed in the first stage in which
    every ``x[Li[j]]`` it reads is final.  A stage has two parts.  First the
    threads share the products ``Lx[j] * x[Li[j]]`` of all its columns, which
    do not depend on each other.  Then one thread per column subtracts the
    products of that column from ``x[i]`` in the order of ``j``.  The
    subtractions of a column depend on each other, so they stay on one thread;
    with the products done, that thread only reads consecutive values.
  * ``x[P[j]] = bp[j]``

Every entry receives its terms in the order of the C loops.  Each product and
each difference is rounded on its own (``__dmul_rn``, ``__dsub_rn``, NVRTC with
``--fmad=false``), so no multiply-add is fused.

The kernel is compiled by ``torchCUDAKernel``.  When that is not possible, or
the device is not CUDA, ``build`` returns ``None`` and ``SolveProgram`` keeps
its tensor operations, as it does for values that are not float64.
"""

from __future__ import annotations

import numpy as np
import torch

from pygranso.private import torchCUDAKernel

# Threads of one block, at most.  With several blocks a block gets fewer
# threads when the steps are narrow for that many threads
# (perf/tri_blocks.py), never fewer than _NARROW_THREADS.
THREADS = 512
_NARROW_THREADS = 256

# Entries of x that no term of L connects never read or write each other, in
# either sweep.  The connected components of L are therefore spread over up to
# MAX_BLOCKS thread blocks, and every block runs the whole solve of its
# components with barriers of its own.  No block waits for another one.  With
# one component, or MAX_BLOCKS = 1, the solve runs in one block.
MAX_BLOCKS = 64
# Upper limit for the per-block pointer tables (blocks x steps).
_POINTER_LIMIT = 1 << 24

# Index tables and loop counters are 32-bit when the order of the matrix and
# the number of entries of L allow it.  On a GPU thread a 64-bit counter makes
# each term of a chain slower (perf/chain_floor.py).  Integers only: the
# arithmetic on the values is the same in both forms.
COMPACT_INDEX = True
_INDEX_LIMIT = 2**31 - 1

SOURCE = r"""
extern "C" __global__ void qdldl_solve(
    const IDX* perm, const double* b, double* x, double* out,
    const double* dinv, const double* lx,
    long long NF, long long NB, const IDX* eptr, const IDX* entry,
    const IDX* nfg, const IDX* fptr_all, const IDX* ftarget,
    const IDX* fsource, const IDX* fentry,
    const IDX* nbg, const IDX* bptr_all, const IDX* bcolumn,
    const IDX* lp, const IDX* li,
    const IDX* btptr_all, const IDX* bterm, double* product) {
    // A block owns the entries entry[eptr[g] .. eptr[g + 1]) and all terms
    // between them.  Every thread of the block runs the same loops, so each
    // __syncthreads() is reached by all its threads.
    const long long g = blockIdx.x;
    const IDX t = threadIdx.x, T = blockDim.x;
    const IDX e0 = eptr[g], e1 = eptr[g + 1];
    const IDX nf = nfg[g], nb = nbg[g];
    const IDX* fptr = fptr_all + g * NF;
    const IDX* bptr = bptr_all + g * NB;
    const IDX* btptr = btptr_all + g * NB;
    for (IDX k = e0 + t; k < e1; k += T) { const IDX j = entry[k]; x[j] = b[perm[j]]; }
    __syncthreads();
    for (IDX s = 0; s < nf; ++s) {
        const IDX end = fptr[s + 1];
        for (IDX k = fptr[s] + t; k < end; k += T) {
            IDX r = ftarget[k];
            x[r] = __dsub_rn(x[r], __dmul_rn(lx[fentry[k]], x[fsource[k]]));
        }
        __syncthreads();
    }
    for (IDX k = e0 + t; k < e1; k += T) { const IDX i = entry[k]; x[i] = __dmul_rn(x[i], dinv[i]); }
    __syncthreads();
    for (IDX s = 0; s < nb; ++s) {
        const IDX tend = btptr[s + 1];
        for (IDX k = btptr[s] + t; k < tend; k += T) {
            IDX j = bterm[k];
            product[j] = __dmul_rn(lx[j], x[li[j]]);
        }
        __syncthreads();
        const IDX cend = bptr[s + 1];
        for (IDX k = bptr[s] + t; k < cend; k += T) {
            IDX i = bcolumn[k];
            double val = x[i];
            const IDX last = lp[i + 1];
            for (IDX j = lp[i]; j < last; ++j)
                val = __dsub_rn(val, product[j]);
            x[i] = val;
        }
        __syncthreads();
    }
    for (IDX k = e0 + t; k < e1; k += T) { const IDX j = entry[k]; out[perm[j]] = x[j]; }
}
"""


class KernelSolve:
    """The index tables of one pattern of ``L`` and the launch of the kernel."""

    def __init__(self, compiled, n, perm, tables, blocks, entries, device, threads):
        found, self._launch = compiled
        self._function = found["qdldl_solve"]
        self.n = n
        self.blocks = blocks
        self.threads = threads
        self._tables = tables
        # The permutation in the index type of the tables.
        self.perm = perm.to(device=device, dtype=tables[2].dtype).contiguous()
        self._x = torch.empty(n, dtype=torch.float64, device=device)
        # One product per entry of L, for the backward solve.
        self._product = torch.empty(entries, dtype=torch.float64, device=device)

    def run(self, Lx, Dinv, b):
        """``LDLSolve`` for one right-hand side; ``None`` when the launch failed."""

        b = b.contiguous()
        result = torch.empty_like(b)
        arguments = self.launch_arguments(Lx.contiguous(), Dinv.contiguous(), b, result)
        code = self.launch(arguments, torch.cuda.current_stream(b.device).cuda_stream)
        return None if code else result

    def launch_arguments(self, Lx, Dinv, b, result):
        """The arguments of a launch that reads ``b`` and writes ``result``.

        All four tensors must be contiguous and stay alive until the launch.
        """

        return torchCUDAKernel.arguments(
            self.perm, b, self._x, result, Dinv, Lx, *self._tables, self._product
        )

    def launch(self, arguments, stream):
        """Queue the solve on ``stream``; the CUDA error code, 0 on success."""

        return self._launch(
            self._function, self.blocks, 1, 1, min(THREADS, self.threads), 1, 1, 0,
            stream, arguments[1], None,
        )


def _blocks_of_entries(n, pointers, rows_of, limit):
    """Block of every entry of x: whole connected components of L per block."""

    one = np.zeros(n, dtype=np.int64), 1
    if limit <= 1 or n <= 1:
        return one
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        return one
    counts = np.diff(pointers)
    column_of = np.repeat(np.arange(n, dtype=np.int64), counts)
    graph = csr_matrix(
        (np.ones(rows_of.size, dtype=np.int8), (rows_of, column_of)), shape=(n, n)
    )
    components, label = connected_components(graph, directed=False)
    if components == 1:
        return one
    # Work of a component: its entries and its terms.  Components are taken in
    # the order of their labels and cut where the middle of a component's work
    # passes a share, so a large component is not put with the ones before it.
    label = label.astype(np.int64)
    work = np.bincount(label, minlength=components) + np.bincount(
        label[column_of], minlength=components
    )
    before = np.cumsum(work) - work
    blocks = min(components, limit)
    block_of_component = np.minimum(
        (2 * before + work) * blocks // (2 * int(work.sum())), blocks - 1
    )
    used, block_of_component = np.unique(block_of_component, return_inverse=True)
    return block_of_component[label].astype(np.int64), int(used.size)


def build(n, perm, steps, targets, sources, stage, pointers, rows_of, device):
    """``KernelSolve`` for a pattern, or ``None`` when the kernel is not available.

    ``steps[j]``, ``targets[j]``, ``sources[j]``: the step of term ``j`` of the
    forward solve, the entry it changes and the entry it reads.  ``stage[i]``:
    the stage of column ``i`` in the backward solve, 0 for an empty column.
    """

    device = torch.device(device)
    if device.type != "cuda" or n == 0:
        return None
    compact = COMPACT_INDEX and max(n, int(rows_of.size)) < _INDEX_LIMIT
    index = np.int32 if compact else np.int64
    source = ("typedef int IDX;" if compact else "typedef long long IDX;") + SOURCE
    compiled = torchCUDAKernel.functions(device, source, ("qdldl_solve",))
    if compiled is None:
        return None

    def on_device(values):
        return torch.from_numpy(np.ascontiguousarray(values, dtype=index)).to(device)

    def grouped(block, key, count, blocks):
        """Order of the items by (block, key) and the pointers of every group.

        ``key`` runs from 1 to ``count``.  Block ``g`` finds the items of key
        ``k`` at ``pointers[g * count + k - 1] .. pointers[g * count + k]``.
        """
        combined = block * count + (key - 1)
        order = np.argsort(combined, kind="stable")
        found = np.zeros(blocks * count + 1, dtype=np.int64)
        if count:
            np.cumsum(np.bincount(combined, minlength=blocks * count), out=found[1:])
        return order, found

    steps = np.asarray(steps, dtype=np.int64)
    stage = np.asarray(stage, dtype=np.int64)
    pointers = np.asarray(pointers, dtype=np.int64)
    rows_of = np.asarray(rows_of, dtype=np.int64)
    nf = int(steps.max()) if steps.size else 0
    nb = int(stage.max()) if stage.size else 0
    limit = min(MAX_BLOCKS, _POINTER_LIMIT // max(nf, nb, 1))
    block, blocks = _blocks_of_entries(n, pointers, rows_of, limit)
    by_block = np.argsort(block, kind="stable")
    entry_pointers = np.zeros(blocks + 1, dtype=np.int64)
    np.cumsum(np.bincount(block, minlength=blocks), out=entry_pointers[1:])
    # Forward: the terms by (block, step); a term is in the block of its entries.
    by_step, step_pointers = grouped(block[sources], steps, nf, blocks)
    steps_of_block = np.zeros(blocks, dtype=np.int64)
    np.maximum.at(steps_of_block, block[sources], steps)
    # Backward: the columns and their terms by (block, stage).
    columns = np.flatnonzero(stage)
    order, column_pointers = grouped(block[columns], stage[columns], nb, blocks)
    columns = columns[order]
    lengths = np.diff(pointers)
    by_stage, term_pointers = grouped(
        np.repeat(block, lengths), np.repeat(stage, lengths), nb, blocks
    )
    stages_of_block = np.zeros(blocks, dtype=np.int64)
    np.maximum.at(stages_of_block, block, stage)
    tables = (
        nf, nb, on_device(entry_pointers), on_device(by_block),
        on_device(steps_of_block), on_device(step_pointers), on_device(targets[by_step]),
        on_device(sources[by_step]), on_device(by_step),
        on_device(stages_of_block), on_device(column_pointers), on_device(columns),
        on_device(pointers), on_device(rows_of),
        on_device(term_pointers), on_device(by_stage),
    )
    threads = 1024
    if blocks > 1:
        # Fewer threads per block when all blocks together would have many
        # more threads than one step has terms.
        width = rows_of.size // max(nf, nb, 1)
        threads = 512
        while threads > _NARROW_THREADS and blocks * threads > 8 * width:
            threads //= 2
    return KernelSolve(
        compiled, n, perm, tables, blocks, int(rows_of.size), device, threads
    )
