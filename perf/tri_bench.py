"""Time of one triangular solve of a case's real factor, for settings of the kernel.

Usage: python -B perf/tri_bench.py <case> <module.SWITCH=a|b>[,...]   e.g. torchQDLDLKernel.COMPACT_INDEX=False|True

For every value of the switch the symbolic cache is cleared and the problem is
set up again, so each program is built with that value.  The solves are timed in
alternation (several rounds), on the same right-hand sides, with the device
synchronized.  The solutions of all settings and of the tensor route are
compared bit for bit.
"""
import importlib, sys, time
import numpy as np, torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
import pygranso.private.torchQDLDLSolve as qs
import pygranso.private.torchQDLDLDevice as qd

name = sys.argv[1]
module_name, _, rest = sys.argv[2].partition(".")
switch, _, values = rest.partition("=")
module = importlib.import_module("pygranso.private." + module_name)
values = [eval(v) for v in values.split("|")]
case = common.load(name)
_, settings = common.paired_settings(max_iter=1, eps_abs=1e-30, eps_rel=0.0)
settings = settings | {"sparse": True}
args = common.torch_args(case, "cuda")


def program_for(value):
    setattr(module, switch, value)
    qs.clear_symbolic_cache()
    workspace = TorchOSQPWorkspace()
    solve_torch_osqp_direct(*args, settings, workspace)
    solver = workspace.linear_solver
    program, bound = solver._program
    return {"program": program, "bound": bound, "Dinv": solver._factors[4]}


size = case[0].shape[0] + case[2].shape[0]
rng = np.random.default_rng(1)
rhs = [torch.tensor(rng.standard_normal(size), device="cuda") for _ in range(3)]
rhs.append(torch.tensor(rng.choice([0.0, -0.0], size), device="cuda"))
programs = {repr(v): program_for(v) for v in values}
setattr(module, switch, values[-1])


def solve(entry, b):
    return entry["program"].run(entry["bound"], entry["Dinv"], b)


reference = None
for label, entry in programs.items():
    out = [common.bits(solve(entry, b)) for b in rhs]
    if reference is None:
        qd.ONE_LAUNCH_SOLVE = False
        reference = [common.bits(solve(entry, b)) for b in rhs]
        qd.ONE_LAUNCH_SOLVE = True
    print(f"{switch}={label}: bits equal the tensor route on {sum(a == b for a, b in zip(out, reference))} of {len(rhs)} right-hand sides")
times = {label: [] for label in programs}
for _ in range(7):
    for label, entry in programs.items():
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(50):
            solve(entry, rhs[0])
        torch.cuda.synchronize()
        times[label].append((time.perf_counter() - t) / 50)
print(f"{name}: KKT order {size}, {torch.cuda.get_device_name(0)}")
for label, samples in times.items():
    print(f"  {switch}={label:6s}: min {min(samples) * 1e3:7.3f} ms, median {np.median(samples) * 1e3:7.3f} ms, max {max(samples) * 1e3:7.3f} ms per triangular solve")
