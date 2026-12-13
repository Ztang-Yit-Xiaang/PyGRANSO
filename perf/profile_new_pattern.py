"""cProfile of one solve whose pattern is not cached, after a warm-up solve.

Usage: python -B perf/profile_new_pattern.py <case> <device>
"""
import cProfile, io, pstats, sys
import torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct
import pygranso.private.torchQDLDLSolve as qs

name, device = sys.argv[1], sys.argv[2]
case = common.load(name)
_, settings = common.paired_settings()
settings = settings | {"sparse": True}
args = common.torch_args(case, device)
solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())
qs.clear_symbolic_cache()
profile = cProfile.Profile(); profile.enable()
solve_torch_osqp_direct(*args, settings, TorchOSQPWorkspace())
if device == "cuda":
    torch.cuda.synchronize()
profile.disable()
for key, count in (("cumulative", 40), ("tottime", 22)):
    out = io.StringIO()
    pstats.Stats(profile, stream=out).sort_stats(key).print_stats(count)
    lines = [l.replace(str(common.ROOT), "").replace("\pygranso\private\\", "") for l in out.getvalue().splitlines() if l.strip()]
    print(f"--- by {key}"); print("\n".join(l[:140] for l in lines[2:]))
