"""Time of a solve whose pattern is not in the cache, for the values of a switch.

Usage: python -B perf/first_solve.py <case> <device> <module.SWITCH=a|b>

One warm-up solve first (compilation of the kernels and of Numba).  Then, three
times in turn for every value: clear the pattern caches and time one solve.
Each solve is compared with pinned C.
"""
import importlib, sys, time
import numpy as np, torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
import pygranso.private.torchQDLDLSolve as qs

name, device = sys.argv[1], sys.argv[2]
module_name, _, rest = sys.argv[3].partition(".")
switch, _, values = rest.partition("=")
module = importlib.import_module("pygranso.private." + module_name)
values = [eval(v) for v in values.split("|")]
case = common.load(name)
c_settings, settings = common.paired_settings()
settings = settings | {"sparse": True}
args = common.torch_args(case, device)
sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
session = common.SparseSession(*case, **c_settings)
t = time.perf_counter(); native = session.solve(); c_solve = time.perf_counter() - t
session.close()
t = time.perf_counter(); session = common.SparseSession(*case, **c_settings); c_setup = time.perf_counter() - t
session.close()
solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())
times = {repr(v): [] for v in values}
equal = True
for _ in range(3):
    for v in values:
        setattr(module, switch, v)
        qs.clear_symbolic_cache()
        sync(); t = time.perf_counter()
        x, info = solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())[:2]
        sync(); times[repr(v)].append(time.perf_counter() - t)
        equal &= all(common.same_as_c(native, x, info).values())
sync(); t = time.perf_counter()
solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())
sync(); warm = time.perf_counter() - t
print(f"{name} on {device}: C setup {c_setup * 1e3:.1f} ms + solve {c_solve * 1e3:.1f} ms | Torch with the pattern cached {warm * 1e3:.1f} ms | bits equal C in every solve: {equal}")
for label, samples in times.items():
    print(f"  new pattern, {switch}={label:6s}: " + ", ".join(f"{s:6.2f} s" for s in samples))
