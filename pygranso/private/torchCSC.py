"""CSC storage and the ``csc_math.c`` operations used by the Torch OSQP solver.

OSQP keeps ``P`` (upper triangle) and ``A`` in compressed sparse column form.
The pattern is fixed by ``osqp_setup``; every later operation visits the stored
entries only, in storage order.  The classes here keep the same data: a pattern
(row and column index of every stored entry, column-major, rows ascending) and
one value per stored entry, explicit zeros included.
"""

from __future__ import annotations

import numpy as np
import torch

from pygranso.private import torchCUDAKernel

try:
    # The loops of csc_math.c, compiled.  Numba is optional.
    from pygranso.private import torchCSCCompiled as compiled_products
except ImportError:
    compiled_products = None

# With Numba installed, products of float64 values on the CPU use the compiled
# C loops.  False keeps the tensor form below; the results are the same bits.
COMPILED_PRODUCTS = True

# Two CSCMatrix objects that share one values tensor compare equal without
# reading the values.  After osqp_update_data_vec the C solver does not look at
# P and A at all; a call that passes only q, l, u reaches the comparisons with
# the stored objects.  False reads the values every time; the answer is the same.
SAME_OBJECT_SHORTCUT = True

def as_array(vector):
    """The values of a CPU tensor as a C-contiguous NumPy array, without a copy
    when the tensor is contiguous.  ``detach`` is called only when needed."""

    if vector.requires_grad:
        vector = vector.detach()
    return np.ascontiguousarray(vector.numpy())


# Test hook: use the per-rank loop even where the padded cumsum is available.
FORCE_LEVEL_LOOP = False

# CUDA float64 sums of ``_Plan.accumulate`` run as one launch, one thread per
# output, when the kernel is available.  False keeps the tensor operations;
# the results are the same bits.
ONE_LAUNCH_ACCUMULATE = True
_KERNEL_BLOCK = 128
# ``acc = start or +0.0; acc += term`` over the terms of one output, in the
# stored order, each sum rounded on its own.
_ORDERED_ROWS = r"""
extern "C" __global__ void ordered_rows(
    double* out, const double* terms, const long long* pointers, const double* start,
    long long n, long long has_start) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double acc = has_start ? start[i] : 0.0;
    for (long long k = pointers[i]; k < pointers[i + 1]; ++k) acc = __dadd_rn(acc, terms[k]);
    out[i] = acc;
}
"""


# One ordered sum of a long vector, ``acc = start; acc += term`` in index order
# (``OSQPVectorf_dot_prod`` and the sums of the objective).  The additions form
# one chain, so one thread does them all.  The other threads of the block copy
# the next terms into shared memory, from which the chain reads faster than
# from global memory (perf/chain_floor.py).  Each sum is rounded on its own.
ONE_LAUNCH_CHAIN = True
_CHAIN_THREADS = 512
_ORDERED_CHAIN = r"""
extern "C" __global__ void ordered_chain(
    double* out, const double* terms, const double* start, long long n, long long has_start) {
    __shared__ double tile[512];
    const int t = threadIdx.x;
    double acc = has_start ? start[0] : 0.0;
    for (long long base = 0; base < n; base += 512) {
        const long long k = base + t;
        if (k < n) tile[t] = terms[k];
        __syncthreads();
        if (t == 0) {
            const int end = n - base < 512 ? (int)(n - base) : 512;
            for (int j = 0; j < end; ++j) acc = __dadd_rn(acc, tile[j]);
        }
        __syncthreads();
    }
    if (t == 0) out[0] = acc;
}
"""


# Several ordered sums at once: block g adds terms[pointers[g] .. pointers[g + 1])
# in index order from +0.0, as ``ordered_chain`` does for one sum.  The sums do
# not depend on each other, so they run side by side.
_ORDERED_CHAINS = r"""
extern "C" __global__ void ordered_chains(
    double* out, const double* terms, const long long* pointers) {
    __shared__ double tile[512];
    const int t = threadIdx.x;
    const long long first = pointers[blockIdx.x], last = pointers[blockIdx.x + 1];
    double acc = 0.0;
    for (long long base = first; base < last; base += 512) {
        const long long k = base + t;
        if (k < last) tile[t] = terms[k];
        __syncthreads();
        if (t == 0) {
            const int end = last - base < 512 ? (int)(last - base) : 512;
            for (int j = 0; j < end; ++j) acc = __dadd_rn(acc, tile[j]);
        }
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = acc;
}
"""


def chain_sums(terms, pointers):
    """One ordered sum per segment of a float64 CUDA vector, from +0.0 each.

    ``pointers`` is an int64 CUDA tensor with one more entry than there are
    sums.  Returns a tensor with one sum per segment, or ``None`` when the
    kernel is not available or the launch failed.
    """

    compiled = torchCUDAKernel.functions(terms.device, _ORDERED_CHAINS, ("ordered_chains",))
    if compiled is None:
        return None
    found, launch = compiled
    count = int(pointers.numel()) - 1
    total = terms.new_empty(count)
    held, arguments = torchCUDAKernel.arguments(total, terms, pointers)
    stream = torch.cuda.current_stream(terms.device).cuda_stream
    code = launch(
        found["ordered_chains"], count, 1, 1, _CHAIN_THREADS, 1, 1, 0, stream, arguments, None
    )
    return None if code else total


def chain_sum(terms, start=None):
    """``start + terms[0] + terms[1] + ...`` of a float64 CUDA vector, in order.

    ``start`` is a tensor with one element, or ``None`` for the +0.0 of the C
    loops.  Returns a 0-dim tensor, or ``None`` when the kernel is not
    available or the launch failed (the caller then uses its tensor form).
    """

    compiled = torchCUDAKernel.functions(terms.device, _ORDERED_CHAIN, ("ordered_chain",))
    if compiled is None:
        return None
    found, launch = compiled
    terms = terms.contiguous()
    start = None if start is None else start.reshape(1).contiguous()
    total = terms.new_empty(1)
    held, arguments = torchCUDAKernel.arguments(
        total, terms, start, int(terms.numel()), int(start is not None)
    )
    stream = torch.cuda.current_stream(terms.device).cuda_stream
    code = launch(
        found["ordered_chain"], 1, 1, 1, _CHAIN_THREADS, 1, 1, 0, stream, arguments, None
    )
    return None if code else total.reshape(())


_NEGATIVE_ZERO_BITS = -(2**63)


def negative_zero_columns(buffer):
    """The columns of a float64 ``buffer`` whose entries are all -0.0.

    -0.0 is the smallest 64-bit integer when its bits are read as one, so a
    column consists of -0.0 only when the largest such integer is that one.
    """

    return buffer.view(torch.int64).amax(dim=0) == _NEGATIVE_ZERO_BITS


def sequential_sum(buffer, signed_zero=True):
    """``acc = row 0; acc += term`` down a float64 ``buffer``, one sum per column.

    ``torch.cumsum`` along the first dimension adds the terms one after another
    on CPU and on CUDA.  On CUDA this holds only when there is more than one
    column (a single column is summed by a parallel scan), so callers keep a
    spare column.

    ``cumsum`` starts from +0.0, that is, it computes ``+0.0 + row 0 + ...``.
    This differs from the C recurrence in one case only: when row 0 and every
    term are -0.0, C keeps -0.0 and ``cumsum`` gives +0.0.  With
    ``signed_zero`` those columns are set to -0.0.  A caller whose row 0 is
    never -0.0, or that handles the case itself, passes ``False``.
    """

    if buffer.shape[1] < 2:
        raise ValueError("sequential_sum needs at least two columns.")
    if not signed_zero:
        return torch.cumsum(buffer, dim=0)[-1]
    negative_zero = negative_zero_columns(buffer)
    return torch.cumsum(buffer, dim=0)[-1].masked_fill_(negative_zero, -0.0)


def sequential_sum_(buffer, signed_zero=True):
    """``sequential_sum`` that overwrites ``buffer`` with its partial sums."""

    if buffer.shape[1] < 2:
        raise ValueError("sequential_sum needs at least two columns.")
    if not signed_zero:
        return buffer.cumsum_(dim=0)[-1]
    negative_zero = negative_zero_columns(buffer)
    return buffer.cumsum_(dim=0)[-1].masked_fill_(negative_zero, -0.0)


class _Plan:
    """Accumulation order of one product: ``out[k] += value[k] * x[inp[k]]``.

    Entries are sorted by output index, then by input index.  That is the order
    in which ``csc_Axpy``, ``csc_Atxpy`` and ``csc_Axpy_sym_triu`` add terms to
    one output entry, so adding the terms of each output in this order gives
    the same rounded sum as C.
    """

    def __init__(self, out, inp, val, n_out, n_in):
        order = torch.argsort(out * max(int(n_in), 1) + inp, stable=True)
        self.out, self.inp, self.val = out[order], inp[order], val[order]
        self.n_out, self.n_in = int(n_out), int(n_in)
        counts = torch.bincount(self.out, minlength=self.n_out)
        starts = torch.cumsum(counts, 0) - counts
        self.rank = (
            torch.arange(self.out.numel(), device=out.device) - starts[self.out]
        )
        self.width = int(counts.max().item()) if self.out.numel() else 0
        self._ell = None
        self._groups = None
        self._levels = None
        self._pointers = None

    def accumulate(self, products, start):
        """Sequential ``acc += term`` per output, from ``+0`` or from ``start``."""

        if self.width == 0:
            if start is not None:
                return start.clone()
            return products.new_zeros(self.n_out)
        if (
            ONE_LAUNCH_ACCUMULATE
            and not FORCE_LEVEL_LOOP
            and products.is_cuda
            and products.dtype == torch.float64
            and products.dim() == 1
        ):
            total = self._accumulate_in_kernel(products, start)
            if total is not None:
                return total
        padded = (self.n_out + 1) * (self.width + 1)
        if (
            not FORCE_LEVEL_LOOP
            and products.dtype == torch.float64
            and padded <= 4 * products.numel() + 4096
        ):
            # One row of the buffer per term, one column per output.  Outputs
            # with fewer terms are padded with -0.0, whose addition leaves
            # every value unchanged, signed zeros included.
            if self._ell is None:
                self._ell = (self.rank + 1) * (self.n_out + 1) + self.out
            buffer = products.new_full((self.width + 1, self.n_out + 1), -0.0)
            buffer[0, : self.n_out] = 0.0 if start is None else start
            buffer.view(-1)[self._ell] = products
            # Row 0 is +0.0 without a start, so no sum can be -0.0 then.
            return sequential_sum(buffer, start is not None)[: self.n_out]
        if not FORCE_LEVEL_LOOP and products.dtype == torch.float64:
            # A few long rows would make that buffer mostly padding.  The
            # outputs are grouped by the bit length of their number of terms
            # and every group gets a buffer of its own, at most half padding.
            if self._groups is None:
                counts = torch.bincount(self.out, minlength=self.n_out)
                length = torch.frexp(counts.to(torch.float64))[1]
                self._groups = []
                for value in torch.unique(length[counts > 0]).tolist():
                    outputs = torch.nonzero(length == value).view(-1)
                    column = torch.empty_like(counts)
                    column[outputs] = torch.arange(
                        outputs.numel(), device=outputs.device
                    )
                    terms = torch.nonzero(length[self.out] == value).view(-1)
                    width = int(counts[outputs].max().item())
                    ell = (self.rank[terms] + 1) * (outputs.numel() + 1) + column[
                        self.out[terms]
                    ]
                    self._groups.append((outputs, terms, ell, width))
            total = products.new_zeros(self.n_out) if start is None else start.clone()
            for outputs, terms, ell, width in self._groups:
                buffer = products.new_full((width + 1, outputs.numel() + 1), -0.0)
                buffer[0, :-1] = 0.0 if start is None else start[outputs]
                buffer.view(-1)[ell] = products[terms]
                total[outputs] = sequential_sum(buffer, start is not None)[:-1]
            return total
        if self._levels is None:
            order = torch.argsort(self.rank, stable=True)
            sizes = torch.bincount(self.rank, minlength=self.width).tolist()
            self._levels = [
                (chunk, self.out[chunk]) for chunk in torch.split(order, sizes)
            ]
        total = products.new_zeros(self.n_out) if start is None else start.clone()
        for chunk, rows in self._levels:
            # Each output index occurs at most once per level.
            total[rows] = total[rows] + products[chunk]
        return total


    def _accumulate_in_kernel(self, products, start):
        """The sums of ``accumulate`` as one launch, one thread per output."""

        compiled = torchCUDAKernel.functions(products.device, _ORDERED_ROWS, ("ordered_rows",))
        if compiled is None:
            return None
        found, launch = compiled
        if self._pointers is None:
            counts = torch.bincount(self.out, minlength=self.n_out)
            self._pointers = torch.cat((counts.new_zeros(1), torch.cumsum(counts, 0)))
        products = products.contiguous()
        start = None if start is None else start.contiguous()
        total = products.new_empty(self.n_out)
        held, arguments = torchCUDAKernel.arguments(
            total, products, self._pointers, start, self.n_out, int(start is not None)
        )
        blocks = (self.n_out + _KERNEL_BLOCK - 1) // _KERNEL_BLOCK
        stream = torch.cuda.current_stream(products.device).cuda_stream
        code = launch(
            found["ordered_rows"], blocks, 1, 1, _KERNEL_BLOCK, 1, 1, 0, stream, arguments, None
        )
        return None if code else total


class CSCPattern:
    """Row and column index of every stored entry, column-major, rows ascending."""

    def __init__(self, m, n, rows, cols):
        self.m, self.n = int(m), int(n)
        self.rows, self.cols = rows, cols
        self._cache = {}

    @property
    def nnz(self):
        return int(self.rows.numel())

    def same(self, other):
        if self is other:
            return True
        return (
            self.m == other.m
            and self.n == other.n
            and self.nnz == other.nnz
            and self.rows.device == other.rows.device
            and torch.equal(self.rows, other.rows)
            and torch.equal(self.cols, other.cols)
        )

    def is_upper_triangular(self):
        return not bool(torch.any(self.rows > self.cols).item())

    def lists(self):
        """Column pointers and row indices as Python lists (``Ap``, ``Ai``)."""

        if "lists" not in self._cache:
            counts = torch.bincount(self.cols, minlength=self.n)
            pointers = [0] + torch.cumsum(counts, 0).tolist()
            self._cache["lists"] = (pointers, self.rows.tolist())
        return self._cache["lists"]

    def plan(self, kind):
        if kind not in self._cache:
            index = torch.arange(self.nnz, device=self.rows.device)
            if kind == "Ax":
                plan = _Plan(self.rows, self.cols, index, self.m, self.n)
            elif kind == "Atx":
                plan = _Plan(self.cols, self.rows, index, self.n, self.m)
            else:
                # csc_Axpy_sym_triu: entry (i, j) adds to y[i] with x[j] and,
                # off the diagonal, to y[j] with x[i].
                off = self.rows != self.cols
                plan = _Plan(
                    torch.cat((self.rows, self.cols[off])),
                    torch.cat((self.cols, self.rows[off])),
                    torch.cat((index, index[off])),
                    self.n,
                    self.n,
                )
            self._cache[kind] = plan
        return self._cache[kind]


class CSCMatrix:
    """A pattern with one value per stored entry.  Instances are not modified.

    ``symmetric`` marks ``P``: only the upper triangle is stored and products
    use the symmetric matrix, as ``OSQPMatrix`` does with ``symmetry == TRIU``.
    """

    def __init__(self, pattern, values, symmetric=False):
        self.pattern = pattern
        self.values = values
        self.symmetric = bool(symmetric)

    @classmethod
    def from_dense(cls, matrix, *, symmetric=False, mask=None):
        """Stored entries are the nonzeros (of the upper triangle for ``P``)."""

        mask = matrix.ne(0) if mask is None else mask
        if symmetric:
            mask = torch.triu(mask)
        index = mask.T.nonzero()
        cols, rows = index[:, 0], index[:, 1]
        pattern = CSCPattern(matrix.shape[0], matrix.shape[1], rows, cols)
        return cls(pattern, matrix[rows, cols], symmetric)

    @classmethod
    def from_sparse(cls, tensor):
        """Keep every stored entry of a COO, CSR or CSC tensor, zeros included."""

        if tensor.ndim != 2:
            raise ValueError("A sparse matrix input must be two-dimensional.")
        m, n = tensor.shape
        device = tensor.device
        if tensor.layout == torch.sparse_coo:
            tensor = tensor.coalesce()
            rows, cols = tensor.indices()
            values = tensor.values()
        elif tensor.layout == torch.sparse_csc:
            counts = torch.diff(tensor.ccol_indices())
            cols = torch.repeat_interleave(torch.arange(n, device=device), counts)
            rows, values = tensor.row_indices(), tensor.values()
        elif tensor.layout == torch.sparse_csr:
            counts = torch.diff(tensor.crow_indices())
            rows = torch.repeat_interleave(torch.arange(m, device=device), counts)
            cols, values = tensor.col_indices(), tensor.values()
        else:
            raise ValueError(f"Unsupported sparse layout {tensor.layout}.")
        if values.ndim != 1:
            raise ValueError("Sparse matrix values must be scalars.")
        rows, cols = rows.to(torch.int64), cols.to(torch.int64)
        key = cols * max(int(m), 1) + rows
        order = torch.argsort(key, stable=True)
        key = key[order]
        if bool(torch.any(key[1:] == key[:-1]).item()):
            raise ValueError("A sparse matrix input stores an entry more than once.")
        return cls(CSCPattern(m, n, rows[order], cols[order]), values[order])

    @property
    def shape(self):
        return (self.pattern.m, self.pattern.n)

    @property
    def device(self):
        return self.values.device

    @property
    def dtype(self):
        return self.values.dtype

    def with_values(self, values):
        return CSCMatrix(self.pattern, values, self.symmetric)

    def equal(self, other):
        return (
            isinstance(other, CSCMatrix)
            and self.symmetric == other.symmetric
            and self.device == other.device
            and self.dtype == other.dtype
            and self.pattern.same(other.pattern)
            and (
                # The same tensor object holds the same values, so they are
                # not read.  Stored matrices hold finite values only (checked
                # by _validate_qp and by QDLDLSolver.factorize), so this is
                # the answer torch.equal gives.
                (SAME_OBJECT_SHORTCUT and self.values is other.values)
                or torch.equal(self.values, other.values)
            )
        )

    def to_dense(self):
        dense = self.values.new_zeros(self.shape)
        rows, cols = self.pattern.rows, self.pattern.cols
        dense[rows, cols] = self.values
        if self.symmetric:
            dense[cols, rows] = self.values
        return dense

    def fit_dense(self, matrix):
        """Values of ``matrix`` on this pattern, or ``None`` if it has a nonzero elsewhere.

        ``osqp_update_data_mat`` replaces stored values only.  A stored entry
        that becomes zero stays stored; a nonzero outside the pattern cannot be
        expressed as an update.
        """

        if tuple(matrix.shape) != self.shape:
            return None
        values = matrix[self.pattern.rows, self.pattern.cols]
        source = torch.triu(matrix) if self.symmetric else matrix
        if int(torch.count_nonzero(source)) != int(torch.count_nonzero(values)):
            return None
        return self.with_values(values)

    # csc_Axpy / csc_Axpy_sym_triu / csc_Atxpy with alpha = +-1.

    def matvec(self, x, start=None, subtract=False):
        kind = "sym" if self.symmetric else "Ax"
        if self._uses_compiled(x, start):
            return self._compiled_product(kind, x, start, subtract)
        return self._product(self.pattern.plan(kind), x, start, subtract)

    def rmatvec(self, y, start=None, subtract=False):
        if self._uses_compiled(y, start):
            return self._compiled_product("Atx", y, start, subtract)
        return self._product(self.pattern.plan("Atx"), y, start, subtract)

    def _uses_compiled(self, vector, start):
        return (
            compiled_products is not None
            and COMPILED_PRODUCTS
            and self.values.dtype == torch.float64
            and self.values.device.type == "cpu"
            and vector.ndim == 1
            and vector.dtype == torch.float64
            and (start is None or (start.ndim == 1 and start.dtype == torch.float64))
        )

    def _compiled_product(self, kind, vector, start, subtract):
        # csc_Axpy / csc_Axpy_sym_triu / csc_Atxpy on the stored arrays
        # (Ap, Ai, Ax), by the compiled C loops.
        pattern = self.pattern
        if "arrays" not in pattern._cache:
            pointers, _ = pattern.lists()
            # Unsigned indices: the compiled loops then need no test for a
            # negative index.  The entries read and written are the same.
            pattern._cache["arrays"] = (
                np.asarray(pointers, dtype=np.uintp),
                np.ascontiguousarray(pattern.rows.numpy(), dtype=np.uintp),
            )
        Ap, Ai = pattern._cache["arrays"]
        n_out = pattern.m if kind == "Ax" else pattern.n
        result = compiled_products.product(
            kind,
            pattern.n,
            n_out,
            Ap,
            Ai,
            as_array(self.values),
            as_array(vector),
            None if start is None else start.detach().numpy(),
            bool(subtract),
        )
        return torch.from_numpy(result)

    def _product(self, plan, vector, start, subtract):
        # The product and the sum are separate operations, as in C built without
        # floating-point contraction.  torch.sparse.mm is not used: its kernels
        # either add in another order or, depending on the PyTorch build, fuse
        # the multiply and the add into one rounding.
        values = self.values[plan.val]
        products = values * vector[plan.inp]
        return plan.accumulate(-products if subtract else products, start)

    def to_sparse_csc(self):
        """The stored entries as a ``torch.sparse_csc_tensor`` (``Ap``, ``Ai``, ``Ax``)."""

        pointers, _ = self.pattern.lists()
        return torch.sparse_csc_tensor(
            torch.tensor(pointers, dtype=torch.int64, device=self.device),
            self.pattern.rows,
            self.values,
            size=self.shape,
        )

    # csc_col_norm_inf / csc_row_norm_inf: maxima of |x| from a +0 start.

    def col_norm_inf(self):
        result = self.values.new_zeros(self.pattern.n)
        return result.scatter_reduce(
            0, self.pattern.cols, torch.abs(self.values), "amax", include_self=True
        )

    def row_norm_inf(self):
        result = self.values.new_zeros(self.pattern.m)
        return result.scatter_reduce(
            0, self.pattern.rows, torch.abs(self.values), "amax", include_self=True
        )

    def scale(self, left, right):
        """``csc_lmult_diag`` then ``csc_rmult_diag``: ``(left[i] * x) * right[j]``."""

        rows, cols = self.pattern.rows, self.pattern.cols
        return self.with_values((left[rows] * self.values) * right[cols])

    def times(self, scalar):
        return self.with_values(scalar * self.values)

    def select_rows(self, indices):
        """Rows ``indices`` (ascending) in their order, stored entries kept."""

        pattern = self.pattern
        new_row = torch.full((pattern.m,), -1, dtype=torch.int64, device=self.device)
        new_row[indices] = torch.arange(indices.numel(), device=self.device)
        mapped = new_row[pattern.rows]
        keep = mapped >= 0
        reduced = CSCPattern(indices.numel(), pattern.n, mapped[keep], pattern.cols[keep])
        return CSCMatrix(reduced, self.values[keep], self.symmetric)

    def row_hashes(self):
        """One integer per row that ignores stored zeros (used to compare rows)."""

        values = self.values + 0.0
        bits = values.view(torch.int64 if values.dtype == torch.float64 else torch.int32)
        bits = bits.to(torch.int64)
        mixed = (bits ^ (bits >> 29)) * ((self.pattern.cols + 1) * -7046029254386353131)
        result = torch.zeros(self.pattern.m, dtype=torch.int64, device=self.device)
        return result.index_add_(0, self.pattern.rows, mixed)


class KKTSystem:
    """``[P + sigma I, A'; A, -diag(rho_inv)]`` described by its parts.

    ``rho_inv_vec`` is ``None`` for the polishing system, where C passes the
    scalar ``sigma`` for the lower block.
    """

    def __init__(self, P, A, sigma, rho_inv_vec):
        self.P, self.A = P, A
        self.sigma = float(sigma)
        self.rho_inv_vec = rho_inv_vec

    @property
    def shape(self):
        size = self.P.shape[0] + self.A.shape[0]
        return (size, size)

    @property
    def device(self):
        return self.P.device

    @property
    def dtype(self):
        return self.P.dtype

    def top_equal(self, other):
        """Same ``[P + sigma I, A']`` rows: only the rho block may differ."""

        return (
            isinstance(other, KKTSystem)
            and self.sigma == other.sigma
            and self.P.equal(other.P)
            and self.A.equal(other.A)
        )

    def equal(self, other):
        if not self.top_equal(other):
            return False
        if self.rho_inv_vec is None or other.rho_inv_vec is None:
            return self.rho_inv_vec is None and other.rho_inv_vec is None
        return torch.equal(self.rho_inv_vec, other.rho_inv_vec)

    def matvec(self, vector):
        n = self.P.shape[0]
        x, nu = vector[:n], vector[n:]
        lower = self.sigma * nu if self.rho_inv_vec is None else self.rho_inv_vec * nu
        return torch.cat(
            (
                self.P.matvec(x) + self.sigma * x + self.A.rmatvec(nu),
                self.A.matvec(x) - lower,
            )
        )

    def to_dense(self):
        n, m = self.P.shape[0], self.A.shape[0]
        A = self.A.to_dense()
        identity = torch.eye(n, device=self.device, dtype=self.dtype)
        lower = (
            self.sigma * torch.ones(m, device=self.device, dtype=self.dtype)
            if self.rho_inv_vec is None
            else self.rho_inv_vec
        )
        top = torch.cat((self.P.to_dense() + self.sigma * identity, A.T), dim=1)
        return torch.cat((top, torch.cat((A, -torch.diag(lower)), dim=1)), dim=0)
