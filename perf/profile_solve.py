"""Where the time of one Torch OSQP solve goes, by function, with launch counts.

Usage: python -B perf/profile_solve.py <case> <device> [fixed iterations, 0 = normal stop]

Three measurements of the same problem:
  1. Wall time of the first solve (new pattern) and of two more solves with new
     workspaces (pattern setup comes from the shared cache), unprofiled, with
     the device synchronized before the clock is read.  C is timed in between.
  2. cProfile of a first solve and of a repeated solve in a fresh process state
     is not possible in one process, so the profile is taken on the repeated
     solve and, with COLD=1, on the first solve.  On CUDA the profile runs with
     CUDA_LAUNCH_BLOCKING=1 (set by this script before torch is imported when
     PROFILE=1), so every launch is charged to the Python call that made it.
  3. With KINETO=1: the PyTorch profiler on the repeated solve, for the number
     of CUDA kernel launches and their device time.
"""
import cProfile, io, os, pstats, sys, time

if os.environ.get("PROFILE") == "1" and len(sys.argv) > 2 and sys.argv[2] == "cuda":
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
import common
from pygranso.private.osqpWorkspace import TorchOSQPWorkspace
from pygranso.private.torchOSQP import solve_torch_osqp_direct

name, device = sys.argv[1], sys.argv[2]
fixed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
case = common.load(name)
overrides = dict(eps_abs=1e-30, eps_rel=0.0, eps_prim_inf=1e-30, eps_dual_inf=1e-30, max_iter=fixed) if fixed else {}
c_settings, t_settings = common.paired_settings(**overrides)
t_settings = t_settings | {"sparse": True}
sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)


def c_solve():
    t = time.perf_counter(); session = common.SparseSession(*case, **c_settings); a = time.perf_counter() - t
    assert session.setup_code == 0, session.setup_code
    t = time.perf_counter(); native = session.solve(); b = time.perf_counter() - t
    session.close()
    return a, b, native


def t_solve(args):
    sync(); t = time.perf_counter()
    x, info = solve_torch_osqp_direct(*args, t_settings, TorchOSQPWorkspace())[:2]
    sync()
    return time.perf_counter() - t, x, info


args = common.torch_args(case, device)
P, q, A, l, u = case
print(f"== {name} on {device}: n {P.shape[0]} m {A.shape[0]} nnz(P)+nnz(A) {P.nnz + A.nnz}, fixed iterations {fixed or 'no'}, "
      f"torch {torch.__version__}, blocking {os.environ.get('CUDA_LAUNCH_BLOCKING', '0')}", flush=True)

if os.environ.get("COLD") == "1":
    profile = cProfile.Profile(); profile.enable()
    first, x, info = t_solve(args)
    profile.disable()
else:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    first, x, info = t_solve(args)
    profile = None
c_setup, c_time, native = c_solve()
same = common.same_as_c(native, x, info)
print(f"C: setup {c_setup * 1e3:.2f} ms, solve {c_time * 1e3:.2f} ms, iterations {native['iter']}, status {native['status']}")
print(f"Torch first solve {first:.3f} s, iterations {info['admm_iterations']}, rho updates {info['rho_updates']}, bits equal C: {same}")
if device == "cuda":
    print(f"GPU peak memory {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")

if profile is None:
    repeats = []
    for _ in range(int(os.environ.get("PAIRS", "3"))):
        a, b, _ = c_solve()
        t, x2, _ = t_solve(args)
        repeats.append((a, b, t, common.bits(x2.flatten()) == common.bits(native["x"])))
    for a, b, t, ok in repeats:
        print(f"  pair: C setup {a * 1e3:8.2f} ms + solve {b * 1e3:8.2f} ms | Torch repeated solve {t * 1e3:9.2f} ms | Torch / C solve {t / b:7.1f} | Torch / C total {t / (a + b):7.1f} | bits {ok}")
    if os.environ.get("PROFILE") == "1":
        profile = cProfile.Profile(); profile.enable()
        t, _, _ = t_solve(args)
        profile.disable()
        print(f"profiled repeated solve: {t:.3f} s")

if profile is not None:
    for key, count in (("cumulative", 45), ("tottime", 30)):
        out = io.StringIO()
        pstats.Stats(profile, stream=out).sort_stats(key).print_stats(count)
        lines = [line.replace(str(common.ROOT), "").replace("\\pygranso\\private\\", "") for line in out.getvalue().splitlines() if line.strip()]
        print(f"--- by {key}")
        print("\n".join(line[:150] for line in lines[2:]))

if os.environ.get("KINETO") == "1" and device == "cuda":
    from torch.profiler import profile as kineto, ProfilerActivity
    with kineto(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t, _, _ = t_solve(args)
    events = prof.events()
    kernels = [e for e in events if str(e.device_type).endswith("CUDA")]
    by = {}
    for e in kernels:
        entry = by.setdefault(e.name[:70], [0, 0.0]); entry[0] += 1; entry[1] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
    total = sum(v[1] for v in by.values())
    print(f"--- PyTorch profiler, repeated solve {t:.3f} s: {len(kernels)} device events, device time {total / 1e3:.1f} ms")
    for key, (count, micro) in sorted(by.items(), key=lambda kv: -kv[1][1])[:25]:
        print(f"  {count:7d} x {micro / 1e3:9.2f} ms  {key}")
