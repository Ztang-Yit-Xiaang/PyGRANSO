"""Time and table size of the numerical factorization on CUDA, kernel against tensor steps.

Usage: python -B perf/factor_bench.py <case>
"""
import sys, time
import numpy as np, torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
import pygranso.private.torchQDLDLSolve as qs
import pygranso.private.torchQDLDLDevice as qd
import pygranso.private.torchQDLDLFactorKernel as fk

name = sys.argv[1]
case = common.load(name)
c_settings, settings = common.paired_settings()
settings = settings | {"sparse": True}
args = common.torch_args(case, "cuda")


def peak_of_new_pattern(on):
    qd.ONE_LAUNCH_FACTOR = on
    qs.clear_symbolic_cache()
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    workspace = TorchOSQPWorkspace()
    x, info = solve_torch_osqp_direct(*args, settings, workspace)[:2]
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20, workspace, x, info


session = common.SparseSession(*case, **c_settings); native = session.solve(); session.close()
import gc
# Each peak is measured with nothing of the other solve alive.
peak_off, workspace, x_off, info_off = peak_of_new_pattern(False)
x_off = x_off.clone(); info_off = {k: info_off[k] for k in ("status_val", "admm_iterations", "public_y")}
del workspace
qs.clear_symbolic_cache(); gc.collect()
peak_on, workspace, x_on, info_on = peak_of_new_pattern(True)
equal = all(common.same_as_c(native, x_on, info_on).values()) and all(common.same_as_c(native, x_off, info_off).values())
solver = workspace.linear_solver
program = solver._device_symbolic["factor"]
Kx = solver._kkt[2]


def timed(on, threads=1024):
    qd.ONE_LAUNCH_FACTOR, fk.THREADS = on, threads
    program.run(Kx); best = 1e9
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(10):
            out = program.run(Kx)
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / 10)
    return best * 1e3, out


kernel_ms, with_kernel = timed(True)
sweep = {threads: timed(True, threads)[0] for threads in (128, 256, 512, 1024)}
tensor_ms, with_tensors = timed(False)
qd.ONE_LAUNCH_FACTOR, fk.THREADS = True, 1024
same = all(common.bits(a) == common.bits(b) for a, b in zip(with_kernel, with_tensors))
tensor_bytes = sum(
    t.numel() * t.element_size()
    for step in program.steps for part in step if part is not None
    for t in (part if isinstance(part, tuple) else (part,))
)
operations = int(program.kernel._tables[2].numel())
print(f"{name}: KKT order {program.n}, entries of L {program.sumLnz}, subtractions {operations}, steps {program.kernel.steps}, blocks {program.kernel.blocks} x {program.kernel.threads} threads, {torch.cuda.get_device_name(0)}")
print(f"  one factorization: tensor steps {tensor_ms:8.2f} ms | kernel {kernel_ms:7.2f} ms | {tensor_ms / kernel_ms:5.1f}x | same bits: {same}")
print("  kernel by block size: " + ", ".join(f"{t} threads {ms:.2f} ms" for t, ms in sweep.items()))
print(f"  index tables: tensor steps {tensor_bytes / 2**20:8.1f} MiB | kernel {program.kernel.table_bytes / 2**20:8.1f} MiB")
print(f"  GPU peak of a new-pattern solve: tensor steps {peak_off:8.1f} MiB | kernel {peak_on:8.1f} MiB | both solves bits equal C: {equal}")
