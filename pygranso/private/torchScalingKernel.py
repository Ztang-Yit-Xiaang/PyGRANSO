"""One pass of ``scale_data`` (``scaling.c``) on CUDA as four launches.

A pass of the Ruiz equilibration in ``torchOSQP._scale_data`` is

    d = 1 / sqrt(limit(max(norm of column j of P, norm of column j of A)))
    e = 1 / sqrt(limit(norm of row i of A))
    P <- d P d,  A <- e A d,  q <- d q,  D <- D d,  E <- E e

followed by the cost step, which needs the column norms of the new ``P``.  As
tensor operations that is about twenty launches.  Here it is

  * ``scaling_columns``: one thread per column computes ``d``;
  * ``scaling_rows``: one thread per row computes ``e``;
  * ``scaling_apply``: one thread per stored entry scales ``P`` and ``A``;
  * ``scaling_vectors``: ``q``, ``D``, ``E`` and the column norms of the new ``P``.

Each product, square root and reciprocal is one rounded operation
(``__dmul_rn``, ``__dsqrt_rn``, ``__ddiv_rn``; NVRTC runs with
``--fmad=false``), in the order of the tensor form: ``(left * x) * right`` for
an entry, the square root first and then its reciprocal.  A norm is a maximum
of absolute values, which does not depend on the order.

``limit`` is ``_limit_scaling``: 1 below 1e-4, otherwise at most 1e4.

The cost step itself (a mean and a few scalars) stays with the tensor
operations of ``_scale_data``.  The values stay on the GPU.

Not covered: a NaN among the matrix values.  The tensor form propagates it
through ``amax``; here the maximum skips it.  The solver rejects non-finite
input before scaling.
"""

from __future__ import annotations

import torch

from pygranso.private import torchCUDAKernel

THREADS = 256

SOURCE = r"""
#define LIMIT(v) (((v) < 1e-4) ? 1.0 : (((v) < 1e4) ? (v) : 1e4))

extern "C" __global__ void scaling_columns(
    long long n, const long long* Pp, const double* Px,
    const long long* Ap, const double* Ax, double* d) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double norm = 0.0;
    for (long long p = Pp[j]; p < Pp[j + 1]; ++p) { const double v = fabs(Px[p]); if (v > norm) norm = v; }
    for (long long p = Ap[j]; p < Ap[j + 1]; ++p) { const double v = fabs(Ax[p]); if (v > norm) norm = v; }
    d[j] = __ddiv_rn(1.0, __dsqrt_rn(LIMIT(norm)));
}

extern "C" __global__ void scaling_rows(
    long long m, const long long* Arp, const long long* Aentry, const double* Ax, double* e) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double norm = 0.0;
    for (long long k = Arp[i]; k < Arp[i + 1]; ++k) { const double v = fabs(Ax[Aentry[k]]); if (v > norm) norm = v; }
    e[i] = __ddiv_rn(1.0, __dsqrt_rn(LIMIT(norm)));
}

extern "C" __global__ void scaling_apply(
    long long nnzP, const long long* Pi, const long long* Pj, const double* Px, double* Pout,
    long long nnzA, const long long* Ai, const long long* Aj, const double* Ax, double* Aout,
    const double* d, const double* e) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    // csc_lmult_diag then csc_rmult_diag: (left[i] * x) * right[j]
    if (p < nnzP) Pout[p] = __dmul_rn(__dmul_rn(d[Pi[p]], Px[p]), d[Pj[p]]);
    if (p < nnzA) Aout[p] = __dmul_rn(__dmul_rn(e[Ai[p]], Ax[p]), d[Aj[p]]);
}

extern "C" __global__ void scaling_vectors(
    long long n, long long m, const double* d, const double* e,
    double* q, double* D, double* E,
    const long long* Pp, const double* Pout, double* norms) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        q[i] = __dmul_rn(d[i], q[i]);
        D[i] = __dmul_rn(D[i], d[i]);
        double norm = 0.0;
        for (long long p = Pp[i]; p < Pp[i + 1]; ++p) { const double v = fabs(Pout[p]); if (v > norm) norm = v; }
        norms[i] = norm;
    }
    if (i < m) E[i] = __dmul_rn(E[i], e[i]);
}
"""

_NAMES = ("scaling_columns", "scaling_rows", "scaling_apply", "scaling_vectors")


def _pointers(keys, count):
    counts = torch.bincount(keys, minlength=count)
    return torch.cat((counts.new_zeros(1), torch.cumsum(counts, 0)))


def tables(P, A):
    """Index tables of the two patterns, kept with the patterns."""

    cache = A.pattern._cache
    key = ("scaling", id(P.pattern))
    if key not in cache:
        p, a = P.pattern, A.pattern
        by_row = torch.argsort(a.rows, stable=True)
        cache[key] = (
            P.pattern,  # keeps the pattern alive, so that its id stays its own
            _pointers(p.cols, p.n), _pointers(a.cols, a.n), _pointers(a.rows, a.m),
            by_row.contiguous(), p.rows.contiguous(), p.cols.contiguous(),
            a.rows.contiguous(), a.cols.contiguous(),
        )
    return cache[key][1:]


def applies(P, q, A):
    values = (P.values, A.values, q)
    return (
        all(
            torch.is_tensor(v) and v.ndim == 1 and v.dtype == torch.float64
            and v.is_cuda and v.is_contiguous() and v.device == q.device
            for v in values
        )
        and P.pattern.n == A.pattern.n == q.numel() > 0
        and A.pattern.m > 0
        and P.pattern.rows.dtype == torch.int64
        and A.pattern.rows.dtype == torch.int64
    )


class Pass:
    """The launches of one pass on private buffers ``q``, ``D``, ``E``."""

    def __init__(self, P, A, q, D, E):
        device = q.device
        compiled = torchCUDAKernel.functions(device, SOURCE, _NAMES)
        self.ready = compiled is not None
        if not self.ready:
            return
        self.found, self.launch = compiled
        self.n, self.m = P.pattern.n, A.pattern.m
        self.nnzP, self.nnzA = int(P.values.numel()), int(A.values.numel())
        self.tables = tables(P, A)
        self.q, self.D, self.E = q, D, E
        self.d = torch.empty(self.n, dtype=torch.float64, device=device)
        self.e = torch.empty(self.m, dtype=torch.float64, device=device)
        self.norms = torch.empty(self.n, dtype=torch.float64, device=device)
        self.stream = torch.cuda.current_stream(device).cuda_stream

    def _run(self, name, size, *values):
        held, arguments = torchCUDAKernel.arguments(*values)
        grid = (max(size, 1) + THREADS - 1) // THREADS
        return self.launch(self.found[name], grid, 1, 1, THREADS, 1, 1, 0, self.stream, arguments, None)

    def run(self, Px, Ax):
        """Scaled values of ``P`` and ``A`` (new tensors) and the column norms
        of the new ``P``; ``q``, ``D`` and ``E`` are updated in place.
        Returns ``None`` when a launch failed."""

        Pp, Ap, Arp, by_row, Pi, Pj, Ai, Aj = self.tables
        Pout, Aout = torch.empty_like(Px), torch.empty_like(Ax)
        failed = (
            self._run("scaling_columns", self.n, self.n, Pp, Px, Ap, Ax, self.d)
            or self._run("scaling_rows", self.m, self.m, Arp, by_row, Ax, self.e)
            or self._run(
                "scaling_apply", max(self.nnzP, self.nnzA),
                self.nnzP, Pi, Pj, Px, Pout, self.nnzA, Ai, Aj, Ax, Aout, self.d, self.e,
            )
            or self._run(
                "scaling_vectors", max(self.n, self.m),
                self.n, self.m, self.d, self.e, self.q, self.D, self.E, Pp, Pout, self.norms,
            )
        )
        if failed:
            return None
        return Pout, Aout, self.norms
