"""ADMM iterations on CUDA as three launches each, with one read at the end.

One iteration of ``osqp_solve`` between two info updates is ``compute_rhs``,
the KKT solve, ``update_x``, ``update_z`` and ``update_y`` (``auxil.c``).  In
``torchOSQP`` these are ``build_kkt_rhs``, ``solve``, ``recover_z_tilde`` and
``admm_vector_update``, about twenty PyTorch operations and two reads of a
finite check per iteration.  Here an iteration is

  * ``admm_rhs``: the right-hand side,
  * the triangular-solve kernel of ``torchQDLDLKernel``,
  * ``admm_update``: ``z_tilde``, the relaxation, the projection and the
    update of ``y``,

with the statements of ``torchQDLDLCompiled._admm_step`` entry by entry.  Every
product, sum and difference is rounded on its own (``__dmul_rn``, ``__dadd_rn``,
``__dsub_rn``; NVRTC runs with ``--fmad=false``).  The comparisons of the
projection are the C ternaries ``(a > b) ? a : b`` and ``(a < b) ? a : b``.

The two finite checks of ``solve`` (right-hand side, then solution) are made by
the kernels and kept in two flags on the device.  The launches of all
iterations of a call are queued on the stream, and the flags are read once
after the last one.  When a flag is set the caller discards the result and runs
the iterations one at a time, which raises the error at its iteration.

The values stay on the GPU; the two flags are the only thing read.
"""

from __future__ import annotations

import torch

from pygranso.private import torchCUDAKernel

# Threads of a block; one thread per entry.
THREADS = 256

SOURCE = r"""
#define NOT_FINITE(v) (!(fabs(v) <= 1.7976931348623157e308))

extern "C" __global__ void admm_rhs(
    long long n, long long m, double sigma,
    const double* x, const double* q, const double* rho_inv, const double* y,
    const double* z, double* rhs, int* status) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // sigma * x_prev - q
        const double v = __dsub_rn(__dmul_rn(sigma, x[i]), q[i]);
        rhs[i] = v;
        if (NOT_FINITE(v)) status[0] = 1;
    }
    if (i < m) {
        // -(rho_inv * y) + z_prev
        const double rho_inv_y = __dmul_rn(rho_inv[i], y[i]);
        const double v = __dadd_rn(-rho_inv_y, z[i]);
        rhs[n + i] = v;
        if (NOT_FINITE(v)) status[0] = 1;
    }
}

extern "C" __global__ void admm_update(
    long long n, long long m, double alpha, double one_minus_alpha,
    const double* solution, const double* rhs, const double* x, const double* z,
    const double* y, const double* rho_inv, const double* rho, const double* l,
    const double* u, double* x_next, double* z_next, double* y_next,
    double* delta_y, int* status) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const double x_tilde = solution[i];
        if (NOT_FINITE(x_tilde)) status[1] = 1;
        // update_x: alpha * x_tilde + (1 - alpha) * x_prev
        x_next[i] = __dadd_rn(__dmul_rn(alpha, x_tilde), __dmul_rn(one_minus_alpha, x[i]));
    }
    if (i < m) {
        const double nu = solution[n + i];
        if (NOT_FINITE(nu)) status[1] = 1;
        // z_tilde = rhs + rho_inv * nu
        const double z_tilde = __dadd_rn(rhs[n + i], __dmul_rn(rho_inv[i], nu));
        const double z_relaxed =
            __dadd_rn(__dmul_rn(alpha, z_tilde), __dmul_rn(one_minus_alpha, z[i]));
        // update_z: rho_inv * y + (alpha * z_tilde + (1 - alpha) * z_prev)
        const double value = __dadd_rn(__dmul_rn(rho_inv[i], y[i]), z_relaxed);
        // OSQPVectorf_ew_bound_vec: c_min(c_max(value, l), u)
        const double bounded = (value > l[i]) ? value : l[i];
        const double projected = (bounded < u[i]) ? bounded : u[i];
        z_next[i] = projected;
        // update_y: delta_y = rho * (z_relaxed - z); y += delta_y
        const double delta = __dmul_rn(rho[i], __dsub_rn(z_relaxed, projected));
        delta_y[i] = delta;
        y_next[i] = __dadd_rn(y[i], delta);
    }
}
"""

_NAMES = ("admm_rhs", "admm_update")


def run(count, solve_kernel, Lx, Dinv, x, z, y, q, sigma, rho_inv, rho, l, u, alpha):
    """``count`` consecutive iterations.

    Returns ``(code, x, z, y, delta_y)`` with new tensors, where ``code`` is 0,
    1 when a right-hand side was not finite, or 2 when a solution was not
    finite, and ``delta_y`` belongs to the last iteration.  Returns ``None``
    when the kernels are not available or a launch failed; the inputs are never
    changed.
    """

    compiled = torchCUDAKernel.functions(x.device, SOURCE, _NAMES)
    if compiled is None:
        return None
    found, launch = compiled
    n, m = int(x.numel()), int(z.numel())
    new = lambda size: torch.empty(size, dtype=torch.float64, device=x.device)
    rhs, solution, delta_y = new(n + m), new(n + m), new(m)
    status = torch.zeros(2, dtype=torch.int32, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    grid = (max(n, m) + THREADS - 1) // THREADS
    sigma, alpha = float(sigma), float(alpha)
    one_minus_alpha = 1.0 - alpha
    solve_arguments = solve_kernel.launch_arguments(Lx, Dinv, rhs, solution)

    def arguments_for(current, target):
        return (
            torchCUDAKernel.arguments(
                n, m, sigma, current[0], q, rho_inv, current[2], current[1], rhs, status
            ),
            torchCUDAKernel.arguments(
                n, m, alpha, one_minus_alpha, solution, rhs, current[0], current[1],
                current[2], rho_inv, rho, l, u, target[0], target[1], target[2],
                delta_y, status,
            ),
        )

    # Iteration 0 reads the given iterates.  After that the iterates alternate
    # between two sets of buffers, so only three sets of arguments exist.
    buffers = [(new(n), new(m), new(m)) for _ in range(min(count, 2))]
    prepared = [arguments_for((x, z, y), buffers[0])]
    if count > 1:
        prepared.append(arguments_for(buffers[0], buffers[1]))
    if count > 2:
        prepared.append(arguments_for(buffers[1], buffers[0]))
    for iteration in range(count):
        index = iteration if iteration < 2 else 2 - iteration % 2
        before, after = prepared[index]
        if launch(found["admm_rhs"], grid, 1, 1, THREADS, 1, 1, 0, stream, before[1], None):
            torch.cuda.synchronize(x.device)
            return None
        if solve_kernel.launch(solve_arguments, stream):
            torch.cuda.synchronize(x.device)
            return None
        if launch(found["admm_update"], grid, 1, 1, THREADS, 1, 1, 0, stream, after[1], None):
            torch.cuda.synchronize(x.device)
            return None
    # The one read of the call: two flags.
    rhs_bad, solution_bad = status.tolist()
    code = 1 if rhs_bad else 2 if solution_bad else 0
    x_next, z_next, y_next = buffers[(count - 1) % 2]
    return code, x_next, z_next, y_next, delta_y
