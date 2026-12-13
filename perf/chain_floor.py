"""Cost of one term of a serial subtraction chain on one GPU thread, and on one CPU core.

The backward solve of a deep factor is one chain: val = val - product[j], j ascending,
each difference rounded on its own.  No schedule can split it, so its cost is
(chain length) x (time per term on one thread).  This measures that time per term for
four forms, with nothing else in the kernel:

  chain      val = dsub(val, p[j])                          products read in order
  gather     val = dsub(val, dmul(lx[j], x[li[j]]))         product computed in the chain
  empty      launch of a kernel that does nothing            the fixed cost of one launch
  barriers   512 threads meeting at __syncthreads() N times  the cost of one barrier

Usage: python -B perf/chain_floor.py [terms]
"""
import sys, time
import numpy as np
import torch
import common  # noqa: F401  (sets the paths)
from pygranso.private import torchCUDAKernel

SOURCE = r"""
extern "C" __global__ void chain(long long n, const double* p, double* out) {
    if (threadIdx.x) return;
    double val = out[0];
    for (long long j = 0; j < n; ++j) val = __dsub_rn(val, p[j]);
    out[0] = val;
}
extern "C" __global__ void gather(long long n, const double* lx, const double* x, const long long* li, double* out) {
    if (threadIdx.x) return;
    double val = out[0];
    for (long long j = 0; j < n; ++j) val = __dsub_rn(val, __dmul_rn(lx[j], x[li[j]]));
    out[0] = val;
}
extern "C" __global__ void gather32(long long n, const double* lx, const double* x, const int* li, double* out) {
    if (threadIdx.x) return;
    double val = out[0];
    for (long long j = 0; j < n; ++j) val = __dsub_rn(val, __dmul_rn(lx[j], x[li[j]]));
    out[0] = val;
}
extern "C" __global__ void empty(long long n, double* out) { }
extern "C" __global__ void barriers(long long n, double* out) {
    for (long long s = 0; s < n; ++s) __syncthreads();
}
"""

n = int(sys.argv[1]) if len(sys.argv) > 1 else 71288
device = torch.device("cuda")
found, launch = torchCUDAKernel.functions(device, SOURCE, ("chain", "gather", "gather32", "empty", "barriers"))
rng = np.random.default_rng(0)
p = torch.tensor(rng.standard_normal(n), device=device)
lx = torch.tensor(rng.standard_normal(n), device=device)
x = torch.tensor(rng.standard_normal(4096), device=device)
li = torch.tensor(rng.integers(0, 4096, n), device=device)
li32 = li.to(torch.int32)
out = torch.zeros(1, dtype=torch.float64, device=device)
stream = torch.cuda.current_stream(device).cuda_stream


def run(name, threads, *values, repeats=30):
    held, arguments = torchCUDAKernel.arguments(*values)
    samples = []
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(repeats):
            code = launch(found[name], 1, 1, 1, threads, 1, 1, 0, stream, arguments, None)
            assert code == 0
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t) / repeats)
    return min(samples), float(np.median(samples))


print(f"{torch.cuda.get_device_name(0)}, terms {n}")
base, _ = run("empty", 1, n, out)
print(f"empty launch, 1 thread            : {base * 1e6:8.1f} us per launch")
for name, threads, values in (("chain", 1, (n, p, out)), ("chain", 512, (n, p, out)),
                              ("gather", 1, (n, lx, x, li, out)), ("gather32", 1, (n, lx, x, li32, out))):
    best, median = run(name, threads, *values)
    print(f"{name:9s} block of {threads:3d} threads   : {best * 1e3:7.3f} ms (median {median * 1e3:7.3f}) = {(best - base) / n * 1e9:6.2f} ns per term")
for threads in (32, 128, 512, 1024):
    best, median = run("barriers", threads, n, out)
    print(f"barriers  block of {threads:4d} threads  : {best * 1e3:7.3f} ms = {(best - base) / n * 1e9:6.2f} ns per barrier")

# expected value check of the chain against the same loop on the CPU
out.zero_()
held, arguments = torchCUDAKernel.arguments(n, p, out)
launch(found["chain"], 1, 1, 1, 1, 1, 1, 0, stream, arguments, None); torch.cuda.synchronize()
val = 0.0
for v in p.cpu().tolist():
    val -= v
print("chain bits equal the Python loop:", np.float64(val).tobytes() == out.cpu().numpy().tobytes())

try:
    from numba import njit

    @njit
    def cpu_chain(lx, x, li):
        val = 0.0
        for j in range(lx.size):
            val -= lx[j] * x[li[j]]
        return val

    a, b, c = lx.cpu().numpy(), x.cpu().numpy(), li.cpu().numpy()
    cpu_chain(a, b, c)
    samples = []
    for _ in range(7):
        t = time.perf_counter()
        for _ in range(200):
            cpu_chain(a, b, c)
        samples.append((time.perf_counter() - t) / 200)
    print(f"CPU (Numba, one core) gather chain : {min(samples) * 1e3:7.3f} ms = {min(samples) / n * 1e9:6.2f} ns per term")
except ImportError:
    print("Numba not available: CPU chain not measured")
