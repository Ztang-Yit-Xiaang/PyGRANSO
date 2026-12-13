"""Triangular-solve time against the number of thread blocks and the block size.

Usage: python -B perf/tri_blocks.py <case>
The program is rebuilt for every MAX_BLOCKS (symbolic cache cleared).  All
results are compared bit for bit with the tensor route.
"""
import sys, time
import numpy as np, torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
import pygranso.private.torchQDLDLSolve as qs
import pygranso.private.torchQDLDLDevice as qd
import pygranso.private.torchQDLDLKernel as qk

name = sys.argv[1]
case = common.load(name)
_, settings = common.paired_settings(max_iter=1, eps_abs=1e-30, eps_rel=0.0)
settings = settings | {"sparse": True}
args = common.torch_args(case, "cuda")
size = case[0].shape[0] + case[2].shape[0]
rng = np.random.default_rng(1)
rhs = [torch.tensor(rng.standard_normal(size), device="cuda"), torch.tensor(rng.choice([0.0, -0.0], size), device="cuda")]
reference, rows = None, []
for max_blocks in (1, 2, 4, 8, 14, 28, 64, 128, 256):
    qk.MAX_BLOCKS = max_blocks
    qs.clear_symbolic_cache()
    workspace = TorchOSQPWorkspace()
    solve_torch_osqp_direct(*args, settings, workspace)
    solver = workspace.linear_solver
    program, bound = solver._program
    Dinv = solver._factors[4]
    if reference is None:
        qd.ONE_LAUNCH_SOLVE = False
        reference = [common.bits(program.run(bound, Dinv, b)) for b in rhs]
        qd.ONE_LAUNCH_SOLVE = True
    blocks = program.kernel.blocks
    line = []
    for threads in (64, 128, 256, 512, 1024):
        qk.THREADS = threads
        ok = all(common.bits(program.run(bound, Dinv, b)) == r for b, r in zip(rhs, reference))
        best = 1e9
        for _ in range(5):
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(40):
                program.run(bound, Dinv, rhs[0])
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t) / 40)
        line.append(f"{best * 1e3:7.3f}{'' if ok else ' BITS DIFFER'}")
    rows.append((max_blocks, blocks, line))
    if blocks < max_blocks:
        break
print(f"{name}: KKT order {size}, {torch.cuda.get_device_name(0)}; ms per triangular solve, best of 5 x 40")
print("MAX_BLOCKS | blocks used | threads 64 |     128 |     256 |     512 |    1024")
for max_blocks, blocks, line in rows:
    print(f"{max_blocks:10d} | {blocks:11d} | " + " | ".join(line))
