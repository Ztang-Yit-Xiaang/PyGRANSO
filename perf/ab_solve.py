"""A/B of a module switch on whole solves with a new workspace each time.

Usage: python -B perf/ab_solve.py <case> <device> <module.SWITCH=a|b> [rounds]

The values of the switch are alternated inside one process.  Every solve uses a
new workspace; caches keyed by the pattern are warm after the first round, which
is discarded.  Each solve is compared with pinned C bit for bit.
"""
import importlib, sys, time
import numpy as np, torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct

name, device = sys.argv[1], sys.argv[2]
module_name, _, rest = sys.argv[3].partition(".")
switch, _, values = rest.partition("=")
module = importlib.import_module("pygranso.private." + module_name)
values = [eval(v) for v in values.split("|")]
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 9
case = common.load(name)
c_settings, settings = common.paired_settings()
settings = settings | {"sparse": True}
args = common.torch_args(case, device)
sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
session = common.SparseSession(*case, **c_settings)
t = time.perf_counter(); native = session.solve(); c_solve = time.perf_counter() - t
session.close()
times = {repr(v): [] for v in values}
equal = {repr(v): True for v in values}
import os
import pygranso.private.torchQDLDLSolve as _qs


def one(v, keep):
    sync(); t = time.perf_counter()
    x, info = solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())[:2]
    sync(); elapsed = time.perf_counter() - t
    equal[repr(v)] &= all(common.same_as_c(native, x, info).values())
    if keep:
        times[repr(v)].append(elapsed)


if os.environ.get("REBUILD") == "1":
    # The switch is read when the pattern program is built, and that program is
    # cached.  So: for each value clear the cache, one warm-up solve, then the
    # timed solves; the values take turns three times.
    for _ in range(3):
        for v in values:
            setattr(module, switch, v)
            _qs.clear_symbolic_cache()
            one(v, False)
            for _ in range(max(rounds // 3, 1)):
                one(v, True)
else:
    for r in range(rounds + 1):
        for v in values:
            setattr(module, switch, v)
            one(v, r > 0)
print(f"{name} on {device}: n {case[0].shape[0]} m {case[2].shape[0]}, {native['iter']} iterations, C solve {c_solve * 1e3:.2f} ms")
for label, samples in times.items():
    print(f"  {switch}={label:6s}: min {min(samples) * 1e3:9.2f} ms, median {np.median(samples) * 1e3:9.2f} ms, max {max(samples) * 1e3:9.2f} ms | bits equal C in every solve: {equal[label]}")
