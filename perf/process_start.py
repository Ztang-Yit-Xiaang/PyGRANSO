"""Cost of the compiled setup functions at the start of a process.

Run it twice: the first run compiles and fills Numba's on-disk cache, the
second one shows what a later process pays.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
t = time.perf_counter(); import numba; print(f"import numba {time.perf_counter() - t:.2f} s")
t = time.perf_counter()
from pygranso.private import torchAMDCompiled as c
r = c.amd_order(3, [0, 1, 2, 3], [0, 1, 2])
print(f"AMD: import and first ordering {time.perf_counter() - t:.2f} s", r)
t = time.perf_counter()
from pygranso.private import torchSymbolicCompiled as s
s.factor_schedule(2, [0, 1, 3], [0, 0, 1], [1, 0], [1, -1], 1, 16, 3, 4, 5, 6, 8)
s.solve_schedule(2, [0, 1, 1], [1]); s.symperm(2, [0, 1, 3], [0, 0, 1], None)
print(f"schedules and symperm: first calls {time.perf_counter() - t:.2f} s")
