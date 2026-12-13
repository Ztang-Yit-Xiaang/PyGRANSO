"""The norms and sums of a termination check on CUDA, as a few launches.

``update_info`` and ``check_termination`` of ``osqp_solve`` need seven infinity
norms (``compute_prim_res``, ``compute_dual_res``, ``compute_prim_tol``,
``compute_dual_tol``) and four ordered sums (``compute_obj_val_dual_gap``).  In
``torchOSQP`` each is a handful of PyTorch operations.  Here

  * ``info_values`` computes, entry by entry, the seven quantities whose
    largest absolute value is wanted, and one ``torch.amax`` takes the seven
    maxima;
  * ``objective_values`` computes, entry by entry, the terms of the four sums,
    and ``torchCSC.chain_sum`` adds each in index order.

The statements are those of ``torchVectorCompiled.info_norms`` and
``objective_terms``.  Every product, sum and difference is rounded on its own
(``__dmul_rn``, ``__dadd_rn``, ``__dsub_rn``; NVRTC runs with ``--fmad=false``).

``OSQPVectorf_norm_inf`` starts at +0 and replaces the norm only on a strict
``>``, so a NaN entry never becomes the norm and a zero vector gives +0.  The
kernel therefore stores +0 for a NaN and the absolute value otherwise, and the
maximum of those is that norm: a maximum does not depend on the order.

The values stay on the GPU; nothing is read here.
"""

from __future__ import annotations

import torch

from pygranso.private import torchCSC, torchCUDAKernel

THREADS = 256

SOURCE = r"""
#define NORM_ENTRY(v) (((v) != (v)) ? 0.0 : fabs(v))

extern "C" __global__ void info_values(
    long long n, long long m, long long width, long long scaled,
    const double* Ax, const double* z, const double* Einv,
    const double* q, const double* Px, const double* ATy, const double* Dinv,
    double* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    double residual = 0.0, ax = 0.0, zi = 0.0;
    if (i < m) {
        residual = __dsub_rn(Ax[i], z[i]);
        ax = Ax[i];
        zi = z[i];
        if (scaled) {
            residual = __dmul_rn(Einv[i], residual);
            ax = __dmul_rn(Einv[i], ax);
            zi = __dmul_rn(Einv[i], zi);
        }
    }
    out[0 * width + i] = NORM_ENTRY(residual);
    out[2 * width + i] = NORM_ENTRY(ax);
    out[3 * width + i] = NORM_ENTRY(zi);
    double dual = 0.0, px = 0.0, aty = 0.0, qi = 0.0;
    if (i < n) {
        // dr = q; dr += Px; dr += ATy
        dual = __dadd_rn(__dadd_rn(q[i], Px[i]), ATy[i]);
        px = Px[i];
        aty = ATy[i];
        qi = q[i];
        if (scaled) {
            dual = __dmul_rn(Dinv[i], dual);
            px = __dmul_rn(Dinv[i], px);
            aty = __dmul_rn(Dinv[i], aty);
            qi = __dmul_rn(Dinv[i], qi);
        }
    }
    out[1 * width + i] = NORM_ENTRY(dual);
    out[4 * width + i] = NORM_ENTRY(px);
    out[5 * width + i] = NORM_ENTRY(aty);
    out[6 * width + i] = NORM_ENTRY(qi);
}

extern "C" __global__ void objective_values(
    long long n, long long m, double infval, double deadzone,
    const double* Px, const double* q, const double* x,
    const double* y, const double* l, const double* u,
    double* quad, double* lin, double* upper, double* lower) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        quad[i] = __dmul_rn(Px[i], x[i]);
        lin[i] = __dmul_rn(q[i], x[i]);
    }
    if (i < m) {
        // OSQPVectorf_project_polar_reccone
        double value = y[i];
        if (u[i] > infval) {
            if (l[i] < -infval) value = 0.0;
            else if (!(value < 0.0)) value = 0.0;     // c_min(y, 0.0)
        } else if (l[i] < -infval) {
            if (!(value > 0.0)) value = 0.0;          // c_max(y, 0.0)
        }
        // OSQPVectorf_round_to_zero
        const double absval = (value < 0) ? -value : value;
        if (absval < deadzone) value = 0.0;
        // OSQPVectorf_dot_prod_signed: a[i] * c_max(b[i], 0.) and a[i] * c_min(b[i], 0.)
        const double positive = (value > 0.0) ? value : 0.0;
        const double negative = (value < 0.0) ? value : 0.0;
        upper[i] = __dmul_rn(u[i], positive);
        lower[i] = __dmul_rn(l[i], negative);
    }
}
"""

_NAMES = ("info_values", "objective_values")


def _vectors(vectors, device):
    return all(
        torch.is_tensor(v) and v.ndim == 1 and v.dtype == torch.float64
        and v.device == device and v.is_contiguous()
        for v in vectors
    )


def info_norms(Ax, Px, ATy, q, z, Dinv, Einv):
    """The seven norms as one CUDA tensor, or ``None`` when this does not apply.

    Order: ``Ax - z``, ``q + Px + ATy``, ``Ax``, ``z``, ``Px``, ``ATy``, ``q``;
    with ``Dinv`` and ``Einv`` each entry is multiplied by its scaling first.
    """

    scaled = Dinv is not None
    device = q.device if torch.is_tensor(q) else None
    if device is None or device.type != "cuda":
        return None
    group_n = (Px, ATy, q) + ((Dinv,) if scaled else ())
    group_m = (Ax, z) + ((Einv,) if scaled else ())
    if not _vectors(group_n + group_m, device):
        return None
    n, m = int(q.numel()), int(z.numel())
    if any(v.numel() != n for v in group_n) or any(v.numel() != m for v in group_m):
        return None
    width = max(n, m)
    if width == 0:
        return None
    compiled = torchCUDAKernel.functions(device, SOURCE, _NAMES)
    if compiled is None:
        return None
    found, launch = compiled
    out = torch.empty(7 * width, dtype=torch.float64, device=device)
    held, arguments = torchCUDAKernel.arguments(
        n, m, width, int(scaled), Ax, z, Einv, q, Px, ATy, Dinv, out
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (width + THREADS - 1) // THREADS
    if launch(found["info_values"], grid, 1, 1, THREADS, 1, 1, 0, stream, arguments, None):
        return None
    return torch.amax(out.view(7, width), dim=1)


def objective_terms(Px, q, x, y, l, u, infval, deadzone):
    """``x.Px``, ``q.x`` and the two parts of the support term as 0-dim CUDA
    tensors, or ``None`` when this does not apply."""

    device = q.device if torch.is_tensor(q) else None
    if device is None or device.type != "cuda":
        return None
    if not _vectors((Px, q, x, y, l, u), device):
        return None
    n, m = int(q.numel()), int(y.numel())
    if n == 0 or m == 0 or Px.numel() != n or x.numel() != n or l.numel() != m or u.numel() != m:
        return None
    compiled = torchCUDAKernel.functions(device, SOURCE, _NAMES)
    if compiled is None:
        return None
    found, launch = compiled
    terms = torch.empty(2 * n + 2 * m, dtype=torch.float64, device=device)
    quad, lin, upper, lower = terms[:n], terms[n : 2 * n], terms[2 * n : 2 * n + m], terms[2 * n + m :]
    held, arguments = torchCUDAKernel.arguments(
        n, m, float(infval), float(deadzone), Px, q, x, y, l, u, quad, lin, upper, lower
    )
    stream = torch.cuda.current_stream(device).cuda_stream
    grid = (max(n, m) + THREADS - 1) // THREADS
    if launch(found["objective_values"], grid, 1, 1, THREADS, 1, 1, 0, stream, arguments, None):
        return None
    # The four sums are independent of each other and run side by side.
    pointers = torch.tensor(
        [0, n, 2 * n, 2 * n + m, 2 * n + 2 * m], dtype=torch.int64, device=device
    )
    sums = torchCSC.chain_sums(terms, pointers)
    if sums is None:
        return None
    return sums[0], sums[1], sums[2], sums[3]
