"""Forward and backward part of the triangular-solve kernel, for several block sizes.

Usage: python -B perf/tri_parts.py <case>
Timing only: the parts are run by setting the number of forward steps or of
backward stages to zero, so their results are not solutions.
"""
import sys, time
import numpy as np, torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
import pygranso.private.torchQDLDLKernel as qk

name = sys.argv[1]
case = common.load(name)
_, settings = common.paired_settings(max_iter=1, eps_abs=1e-30, eps_rel=0.0)
workspace = TorchOSQPWorkspace()
solve_torch_osqp_direct(*common.torch_args(case, "cuda"), settings | {"sparse": True}, workspace)
solver = workspace.linear_solver
program, bound = solver._program
kernel, Lx, Dinv = program.kernel, bound[3], solver._factors[4]
size = case[0].shape[0] + case[2].shape[0]
b = torch.tensor(np.random.default_rng(1).standard_normal(size), device="cuda")
full = kernel._tables


def timed(tables, threads):
    kernel._tables, qk.THREADS = tables, threads
    best = 1e9
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(40):
            kernel.run(Lx, Dinv, b)
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / 40)
    kernel._tables, qk.THREADS = full, 512
    return best * 1e3


# Layout of the tables: 0 nf, 1 nb, 4 steps of each block, 9 stages of each block.
nf, nb = full[0], full[1]
terms = int(kernel._product.numel())
no_steps, no_stages = torch.zeros_like(full[4]), torch.zeros_like(full[9])
print(f"{name}: KKT order {size}, entries of L {terms}, forward steps {nf}, backward stages {nb}, {torch.cuda.get_device_name(0)}")
print("threads |  whole  | forward only | backward only | neither (permute, scale, launch)")
for threads in (32, 64, 128, 256, 512, 1024):
    whole = timed(full, threads)
    forward = timed(full[:9] + (no_stages,) + full[10:], threads)
    backward = timed(full[:4] + (no_steps,) + full[5:], threads)
    neither = timed(full[:4] + (no_steps,) + full[5:9] + (no_stages,) + full[10:], threads)
    print(f"{threads:7d} | {whole:7.3f} | {forward - neither:12.3f} | {backward - neither:13.3f} | {neither:7.3f}   ms")
