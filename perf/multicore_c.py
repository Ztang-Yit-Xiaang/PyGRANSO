"""A multicore C baseline for a problem of independent blocks.

Usage: python -B perf/multicore_c.py blocks:<k> [threads, comma separated]

OSQP C solves one QP on one thread.  A problem of independent blocks can be
cut into parts that share no variable and no constraint, and every part can be
given to its own thread.  This script does that with the pinned C library:

  * "one QP": the whole problem as one QP on one thread (what the other
    benchmarks call C);
  * "T parts": the blocks cut into T contiguous parts, one C solver per part,
    T threads.  The C calls release the interpreter lock, so they run at once.
    Setup of all parts is timed, then all solves are started together.

Cutting changes the computation: every part has its own cost scaling, its own
rho updates and its own stopping test, so iteration counts differ and the
result is not the bits of "one QP".  Both satisfy the same tolerances.  The
script reports the largest difference between the two solutions and the
objective of each.

Torch on CUDA solves the whole problem as one QP (bits of "one QP").  It is
timed in alternation with the C variants when a GPU is present.
"""
import sys, threading, time
import numpy as np
import scipy.sparse as sp
import common

name = sys.argv[1]
thread_counts = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8").split(",")]
SIZE = 10
P, q, A, l, u = common.load(name)
blocks = P.shape[0] // SIZE
c_settings, t_settings = common.paired_settings()
P_full = (P + sp.triu(P, 1).T).tocsc()  # symmetric, for the objective and the slicing


def part(first, last):
    rows = slice(first * SIZE, last * SIZE)
    Pp = sp.triu(P_full[rows, rows], format="csc")
    Ap = A[rows, rows].tocsc()
    return Pp, q[rows], Ap, l[rows], u[rows]


# The parts must be independent: no entry outside the diagonal parts.
def check_independent(T):
    bounds = np.linspace(0, blocks, T + 1).astype(int)
    kept_P = sum(P_full[b0 * SIZE:b1 * SIZE, b0 * SIZE:b1 * SIZE].nnz for b0, b1 in zip(bounds, bounds[1:]))
    kept_A = sum(A[b0 * SIZE:b1 * SIZE, b0 * SIZE:b1 * SIZE].nnz for b0, b1 in zip(bounds, bounds[1:]))
    assert kept_P == P_full.nnz and kept_A == A.nnz, "the parts are not independent"
    return bounds


def objective(x):
    return float(0.5 * x @ (P_full @ x) + q @ x)


def violation(x):
    Ax = A @ x
    return float(max(np.max(l - Ax), np.max(Ax - u), 0.0))


def solve_parts(T):
    bounds = check_independent(T)
    data = [part(b0, b1) for b0, b1 in zip(bounds, bounds[1:])]
    sessions = [None] * T
    results = [None] * T

    def setup(i):
        sessions[i] = common.SparseSession(*data[i], **c_settings)

    def solve(i):
        start.wait()
        results[i] = sessions[i].solve()

    t = time.perf_counter()
    workers = [threading.Thread(target=setup, args=(i,)) for i in range(T)]
    [w.start() for w in workers]; [w.join() for w in workers]
    setup_time = time.perf_counter() - t
    assert all(s.setup_code == 0 for s in sessions)
    start = threading.Event()
    workers = [threading.Thread(target=solve, args=(i,)) for i in range(T)]
    [w.start() for w in workers]
    t = time.perf_counter(); start.set(); [w.join() for w in workers]
    solve_time = time.perf_counter() - t
    [s.close() for s in sessions]
    x = np.concatenate([r["x"] for r in results])
    iterations = [r["iter"] for r in results]
    assert all(r["status_val"] == 1 for r in results), [r["status"] for r in results]
    return setup_time, solve_time, x, iterations


torch_solve = None
try:
    import torch
    if torch.cuda.is_available():
        from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
        from pygranso.private.torchOSQP import solve_torch_osqp_direct
        args = common.torch_args((P, q, A, l, u), "cuda")
        settings = t_settings | {"sparse": True}

        def torch_solve():
            torch.cuda.synchronize(); t = time.perf_counter()
            x = solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())[0]
            torch.cuda.synchronize()
            return time.perf_counter() - t, x.flatten().cpu().numpy()

        torch_solve()  # pattern setup and compilation, not timed
except ImportError:
    pass

import os
print(f"{name}: {blocks} blocks of {SIZE}, n = m = {P.shape[0]}; {os.cpu_count()} logical processors"
      + (f", usable {len(os.sched_getaffinity(0))}" if hasattr(os, "sched_getaffinity") else ""))
ROUNDS = 5
rows = {T: [] for T in thread_counts}
torch_times, reference = [], None
for _ in range(ROUNDS):
    for T in thread_counts:
        rows[T].append(solve_parts(T))
    if torch_solve is not None:
        t, x = torch_solve()
        torch_times.append(t); reference_torch = x
one = rows[thread_counts[0]][0][2] if thread_counts[0] == 1 else solve_parts(1)[2]
print("C variant   | setup (median, ms) | solve (median, ms) | solve min..max | iterations per part | max |x - x(one QP)| | objective | constraint violation")
for T in thread_counts:
    setup = np.median([r[0] for r in rows[T]]) * 1e3
    solves = np.array([r[1] for r in rows[T]]) * 1e3
    x, iterations = rows[T][0][2], rows[T][0][3]
    label = "one QP" if T == 1 else f"{T} parts"
    print(f"{label:11s} | {setup:18.1f} | {np.median(solves):18.1f} | {solves.min():6.1f}..{solves.max():6.1f} | "
          f"{min(iterations)}..{max(iterations)} | {np.max(np.abs(x - one)):.3e} | {objective(x):.9e} | {violation(x):.2e}")
if torch_times:
    times = np.array(torch_times) * 1e3
    print(f"Torch CUDA, one QP, pattern cached: median {np.median(times):.1f} ms, {times.min():.1f}..{times.max():.1f} | "
          f"bits equal C one QP: {common.bits(reference_torch) == common.bits(one)} | objective {objective(reference_torch):.9e}")
