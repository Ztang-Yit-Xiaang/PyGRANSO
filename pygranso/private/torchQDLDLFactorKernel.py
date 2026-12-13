"""``QDLDL_factor`` on CUDA as one launch, from the schedule of ``FactorProgram``.

``torchQDLDLDevice.FactorProgram`` gives every scalar operation of the
factorization a step: the step after the one in which its inputs became final.
The operations of a step do not depend on each other.  Its tensor form runs
four PyTorch operations per step and keeps three 64-bit indices per
operation.  Here the same schedule runs in one launch: the threads of a block
share the operations of a step and meet at a barrier before the next one.

Three kinds of operation, as in ``FactorProgram.run``:

  * ``target -= first * second``   (``yVals[Li[j]] -= Lx[j] * yVals_cidx`` and
    ``D[k] -= yVals_cidx * Lx[tmpIdx]``)
  * ``target = first * second``    (``Lx[tmpIdx] = yVals_cidx * Dinv[cidx]``)
  * ``target = 1 / source``        (``Dinv[k] = 1 / D[k]``)

Every product, difference and quotient is rounded on its own (``__dmul_rn``,
``__dsub_rn``, ``__ddiv_rn``; NVRTC runs with ``--fmad=false``).  An operation
reads only values that are final and writes a target that no other operation
of its step reads or writes, so the order inside a step does not matter.

Operations that share no written value slot, directly or through other
operations, never read or write each other's values.  Such groups (the
connected components of the factorization) are put into up to ``MAX_BLOCKS``
thread blocks, whole groups per block, and every block runs the steps of its
own operations.  Blocks share only slots that no operation writes, so there
is no barrier and no order between blocks.  With one group, or
``MAX_BLOCKS = 1``, everything runs in one block.

The groups are taken from the elimination tree: every slot belongs to a
column of the matrix (``yVals`` and ``Lx`` to the column of their entry of L,
``D`` and ``Dinv`` to their own), every operation touches slots of columns
that an entry of L connects, and such columns are in one tree.  So the trees
are groups (possibly unions of groups), found with one pass over n entries.
Without the tree the groups are searched in the graph of the operations.

The indices are 32-bit when the number of value slots allows it, which halves
the tables.
"""

from __future__ import annotations

import numpy as np
import torch

from pygranso.private import torchCUDAKernel

# Threads of a block.  With several blocks the number is halved, down to
# _NARROW_THREADS, while all blocks together would have more than eight times
# as many threads as a step has operations.
THREADS = 1024
MAX_BLOCKS = 64
# The groups come from the elimination tree when the schedule supplies it.
# False searches them in the graph of the operations; same result or a finer one.
FROM_TREE = True
_NARROW_THREADS = 128
_INDEX_LIMIT = 2**31 - 1
_POINTER_LIMIT = 2**24

SOURCE = r"""
extern "C" __global__ void qdldl_factor(
    long long steps, double* v, const long long* count,
    const long long* sptr, const IDX* st, const IDX* sa, const IDX* sb,
    const long long* mptr, const IDX* mt, const IDX* ma, const IDX* mb,
    const long long* rptr, const IDX* rt, const IDX* rs) {
    // The pointers of block b start at b * steps.  Every thread of a block
    // runs the same loops, so each __syncthreads() is reached by all of them.
    const long long t = threadIdx.x, T = blockDim.x;
    const long long base = (long long)blockIdx.x * steps;
    const long long n = count[blockIdx.x];
    for (long long s = 0; s < n; ++s) {
        const long long p = base + s;
        const long long send = sptr[p + 1], mend = mptr[p + 1], rend = rptr[p + 1];
        for (long long k = sptr[p] + t; k < send; k += T) {
            const IDX target = st[k];
            v[target] = __dsub_rn(v[target], __dmul_rn(v[sa[k]], v[sb[k]]));
        }
        for (long long k = mptr[p] + t; k < mend; k += T)
            v[mt[k]] = __dmul_rn(v[ma[k]], v[mb[k]]);
        for (long long k = rptr[p] + t; k < rend; k += T)
            v[rt[k]] = __ddiv_rn(1.0, v[rs[k]]);
        __syncthreads();
    }
}
"""


class KernelFactor:
    """The tables of one schedule and the launch of the kernel."""

    def __init__(self, compiled, steps, tables, blocks=1, threads=THREADS):
        found, self._launch = compiled
        self._function = found["qdldl_factor"]
        self.steps = steps
        self.blocks = blocks
        self.threads = threads
        self._tables = tables

    def run(self, values):
        """Apply all steps to the value slots in place; ``False`` when the
        launch failed (the slots are then unchanged)."""

        held, arguments = torchCUDAKernel.arguments(self.steps, values, *self._tables)
        stream = torch.cuda.current_stream(values.device).cuda_stream
        threads = THREADS if self.blocks == 1 else min(THREADS, self.threads)
        code = self._launch(self._function, self.blocks, 1, 1, threads, 1, 1, 0, stream, arguments, None)
        return code == 0

    @property
    def table_bytes(self):
        return sum(int(t.numel()) * t.element_size() for t in self._tables)


def _blocks_of_slots(size, groups, limit):
    """Block of every value slot that an operation writes, and the number of
    blocks: whole connected groups of operations per block.

    Two operations are connected when one reads or writes a slot that the
    other writes.  Slots that no operation writes do not connect anything.
    """

    one = None, 1
    targets = np.concatenate([group[1] for group in groups])
    if limit <= 1 or targets.size == 0:
        return one
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        return one
    written = np.zeros(size, dtype=bool)
    written[targets] = True
    rows, columns = [], []
    for group in groups:
        for operand in group[2:]:
            keep = written[operand]
            rows.append(group[1][keep])
            columns.append(operand[keep])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    graph = csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, columns)), shape=(size, size))
    components, label = connected_components(graph, directed=False)
    # Work of a component: its operations.  Components are taken in the order
    # of their labels and cut where the middle of a component's work passes a
    # share, as in torchQDLDLKernel.
    work = np.bincount(label[targets], minlength=components).astype(np.int64)
    active = int(np.count_nonzero(work))
    if active <= 1:
        return one
    before = np.cumsum(work) - work
    blocks = min(active, limit)
    block_of_component = np.minimum((2 * before + work) * blocks // (2 * int(work.sum())), blocks - 1)
    used = np.unique(block_of_component[work > 0])
    renumbered = np.zeros(blocks, dtype=np.int64)
    renumbered[used] = np.arange(used.size)
    return renumbered[block_of_component[label]], int(used.size)


def _blocks_of_trees(size, groups, limit, columns):
    """The same as ``_blocks_of_slots``, with the trees of the elimination
    forest as the groups.  ``columns`` is ``(etree, Lp, y0, l0, d0, i0)``."""

    one = None, 1
    etree, Lp, y0, l0, d0, i0 = columns
    n = len(etree)
    if limit <= 1 or n <= 1:
        return one
    # The root of every column; a parent has a larger index than its children.
    root = list(range(n))
    for k in range(n - 1, -1, -1):
        parent = etree[k]
        if parent >= 0:
            root[k] = root[parent]
    root = np.asarray(root, dtype=np.int64)
    roots, tree = np.unique(root, return_inverse=True)
    if roots.size <= 1:
        return one
    column_of_entry = np.repeat(tree, np.diff(np.asarray(Lp, dtype=np.int64)))
    entries = column_of_entry.size
    tree_of_slot = np.zeros(size, dtype=np.int64)
    tree_of_slot[y0 : y0 + entries] = column_of_entry
    tree_of_slot[l0 : l0 + entries] = column_of_entry
    tree_of_slot[d0 : d0 + n] = tree
    tree_of_slot[i0 : i0 + n] = tree
    work = np.zeros(roots.size, dtype=np.int64)
    for group in groups:
        work += np.bincount(tree_of_slot[group[1]], minlength=roots.size)
    active = int(np.count_nonzero(work))
    if active <= 1:
        return one
    before = np.cumsum(work) - work
    blocks = min(active, limit)
    block_of_tree = np.minimum((2 * before + work) * blocks // (2 * int(work.sum())), blocks - 1)
    used = np.unique(block_of_tree[work > 0])
    renumbered = np.zeros(blocks, dtype=np.int64)
    renumbered[used] = np.arange(used.size)
    return renumbered[block_of_tree][tree_of_slot], int(used.size)


def build(size, last, sub, mul, rec, device, columns=None):
    """``KernelFactor`` for a schedule, or ``None`` when the kernel is not
    available.

    ``sub`` and ``mul`` are ``(step, target, first, second)`` and ``rec`` is
    ``(step, target, source)``, with steps from 1 to ``last``.  ``columns``,
    when given, is ``(etree, Lp, y0, l0, d0, i0)`` of the schedule.
    """

    device = torch.device(device)
    if device.type != "cuda" or last < 1:
        return None
    compact = size < _INDEX_LIMIT
    index = np.int32 if compact else np.int64
    source = ("typedef int IDX;" if compact else "typedef long long IDX;") + SOURCE
    compiled = torchCUDAKernel.functions(device, source, ("qdldl_factor",))
    if compiled is None:
        return None

    groups = [tuple(np.asarray(column, dtype=np.int64) for column in group) for group in (sub, mul, rec)]
    limit = min(MAX_BLOCKS, _POINTER_LIMIT // last)
    if columns is not None and FROM_TREE:
        block, blocks = _blocks_of_trees(size, groups, limit, columns)
    else:
        block, blocks = _blocks_of_slots(size, groups, limit)
    count = np.zeros(blocks, dtype=np.int64)

    def grouped(group):
        # The operations by (block, step); an operation is in the block of its target.
        steps = group[0]
        of_block = block[group[1]] if block is not None else np.zeros(steps.size, dtype=np.int64)
        np.maximum.at(count, of_block, steps)
        key = of_block * last + (steps - 1)
        order = np.argsort(key, kind="stable")
        pointers = np.zeros(blocks * last + 1, dtype=np.int64)
        np.cumsum(np.bincount(key, minlength=blocks * last), out=pointers[1:])
        columns = [
            torch.from_numpy(np.ascontiguousarray(column[order], dtype=index)).to(device)
            for column in group[1:]
        ]
        return [torch.from_numpy(pointers).to(device)] + columns

    tables = grouped(groups[0]) + grouped(groups[1]) + grouped(groups[2])
    tables = (torch.from_numpy(count).to(device), *tables)
    threads = THREADS
    if blocks > 1:
        width = sum(group[0].size for group in groups) // last
        while threads > _NARROW_THREADS and blocks * threads > 8 * width:
            threads //= 2
    return KernelFactor(compiled, int(last), tables, blocks, threads)
