"""Dependency structure of the QDLDL solves of a QP, from the pattern alone (integers).

Usage: python -B perf/dependency.py <case>[,<case>...] [json output]

A case is a generated problem (``blocks:200``, ``banded:1000``, ``portfolio:20``,
``lasso:50``, ``svm:50``, ``control:10``) or the name of a Maros-Meszaros or
QPLIB instance in ``qp-benchmark/data``.

The KKT pattern, the AMD permutation and the elimination tree come from the
solver's own functions, so the factor is the one the solver uses.  The pattern
of L is then built row by row the way ``QDLDL_factor`` visits it.

Cost model: one term (one product and one subtraction) takes one time unit.

Forward solve (``QDLDL_Lsolve``): ``x[Li[j]] -= Lx[j] * x[i]``, i ascending.
  Entry r receives its terms in ascending i.  A term can run when the previous
  term of r is done and x[i] is final.
Backward solve (``QDLDL_Ltsolve``): ``val -= Lx[j] * x[Li[j]]``, j ascending in
  column i.  Term k of column i can run when term k-1 is done and x[Li[j]] is
  final.  The products do not wait for each other; only the subtractions do, so
  this is also the span when all products are computed ahead.

"span" is the longest chain under that model with unlimited processors.  It is
set by the order of the C loops and cannot be shortened without changing the
order in which an entry receives its terms.

"stage schedule" is what the kernel does for the backward solve: a column runs
in the first stage in which all its inputs are final, and one thread subtracts
all its terms.  Its serial cost is the sum over stages of the longest column.
"""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT.parent / "qp-benchmark"
sys.path[:0] = [str(ROOT), str(HERE), str(BENCH / "scripts")]
import cases_generated
from pygranso.private.torchKKTForm import form_KKT, permute_KKT
from pygranso.private.torchQDLDL import qdldl_etree

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)


def load(name):
    if ":" in name:
        P, q, A, l, u = cases_generated.make(name)
        return sp.triu(P, format="csc"), q, sp.csc_matrix(A), l, u
    from input_data import load_case
    for table in ("maros-all.csv", "cases.csv"):
        with (BENCH / "data" / table).open(newline="") as source:
            for row in csv.DictReader(source):
                if row["instance"] == name:
                    _, (P, q, A, l, u), _ = load_case(BENCH / "data", row)
                    return sp.triu(P, format="csc"), q, A.tocsc(), l, u
    raise KeyError(name)


def pattern(M):
    M = M.tocsc(); M.sort_indices()
    return {"m": M.shape[0], "n": M.shape[1], "p": M.indptr.tolist(), "i": M.indices.tolist(), "x": [0.0] * M.nnz, "nzmax": M.nnz}


def factor_pattern(name, P, A):
    """Permuted KKT (upper triangle, CSC) and the pattern of L, cached per case."""
    path = CACHE / (name.replace(":", "_") + ".npz")
    if path.exists():
        d = np.load(path)
        return d["Kp"], d["Ki"], d["Lp"], d["Li"], d["etree"], float(d["seconds"])
    t = time.perf_counter()
    KKT, *_ = form_KKT(pattern(P), pattern(A), 0, 0.0, None, 0.0, return_maps=True)
    status, perm, permuted = permute_KKT(KKT)
    size = P.shape[0] + A.shape[0]
    Kp = np.asarray(permuted["p"], dtype=np.int64); Ki = np.asarray(permuted["i"], dtype=np.int64)
    sum_lnz, Lnz, etree = qdldl_etree(size, Kp.tolist(), Ki.tolist())
    seconds = time.perf_counter() - t
    etree = np.asarray(etree, dtype=np.int64); Lnz = np.asarray(Lnz, dtype=np.int64)
    Lp = np.concatenate(([0], np.cumsum(Lnz)))
    Li = np.zeros(int(sum_lnz), dtype=np.int64)
    fill = Lp[:-1].copy()
    mark = np.full(size, -1, dtype=np.int64)
    et = etree.tolist(); Kpl = Kp.tolist(); Kil = Ki.tolist(); markl = mark.tolist(); filll = fill.tolist(); Lil = Li.tolist()
    for k in range(size):               # row k of L: the union of the tree paths from the entries above the diagonal
        markl[k] = k
        for p in range(Kpl[k], Kpl[k + 1]):
            i = Kil[p]
            while i < k and markl[i] != k:
                markl[i] = k
                Lil[filll[i]] = k; filll[i] += 1
                i = et[i]
    Li = np.asarray(Lil, dtype=np.int64)
    np.savez(path, Kp=Kp, Ki=Ki, Lp=Lp, Li=Li, etree=etree, seconds=seconds)
    return Kp, Ki, Lp, Li, etree, seconds


def distribution(sizes):
    sizes = np.asarray(sizes)
    if sizes.size == 0:
        return {"count": 0}
    q = np.percentile(sizes, [50, 90, 99])
    return {"count": int(sizes.size), "mean": float(sizes.mean()), "median": float(q[0]), "p90": float(q[1]), "p99": float(q[2]),
            "max": int(sizes.max()), "of_size_1": int((sizes == 1).sum())}


def analyse(name):
    P, q, A, l, u = load(name)
    n, m = P.shape[0], A.shape[0]
    size = n + m
    Kp, Ki, Lp, Li, etree, seconds = factor_pattern(name, P, A)
    counts = np.diff(Lp)
    W = int(Li.size)
    column_of = np.repeat(np.arange(size), counts)

    # forward: term-level times
    last = np.zeros(size, dtype=np.int64)          # time of the last term applied to each entry
    f_time = np.zeros(W, dtype=np.int64)
    for i in np.flatnonzero(counts):
        a, b = Lp[i], Lp[i + 1]
        rows = Li[a:b]
        t = np.maximum(last[rows], last[i]) + 1
        last[rows] = t; f_time[a:b] = t
    forward_span = int(f_time.max()) if W else 0
    forward_widths = np.bincount(f_time)[1:] if W else np.zeros(0, dtype=np.int64)
    # forward: the row form (each entry subtracts all its terms on one thread once its inputs are final)
    terms_into = np.bincount(Li, minlength=size)
    order = np.argsort(Li, kind="stable")
    row_ptr = np.concatenate(([0], np.cumsum(terms_into)))
    f_stage = np.zeros(size, dtype=np.int64)
    for r in np.flatnonzero(terms_into):
        f_stage[r] = f_stage[column_of[order[row_ptr[r]:row_ptr[r + 1]]]].max() + 1
    f_stages = int(f_stage.max())
    f_stage_serial = int(sum(terms_into[f_stage == s].max() for s in range(1, f_stages + 1)))

    # backward: term-level times and the stage schedule
    done = np.zeros(size, dtype=np.int64)
    b_stage = np.zeros(size, dtype=np.int64)
    b_time = np.zeros(W, dtype=np.int64)
    for i in np.flatnonzero(counts)[::-1]:
        a, b = Lp[i], Lp[i + 1]
        rows = Li[a:b]
        k = np.arange(b - a)
        t = k + 1 + np.maximum.accumulate(done[rows] - k)
        b_time[a:b] = t; done[i] = t[-1]
        b_stage[i] = b_stage[rows].max() + 1
    backward_span = int(b_time.max()) if W else 0
    backward_widths = np.bincount(b_time)[1:] if W else np.zeros(0, dtype=np.int64)
    b_stages = int(b_stage.max())
    stage_columns = np.bincount(b_stage[counts > 0])[1:] if W else np.zeros(0, dtype=np.int64)
    stage_terms = np.bincount(b_stage, weights=counts)[1:].astype(np.int64) if W else np.zeros(0, dtype=np.int64)
    b_stage_serial = int(sum(counts[b_stage == s].max() for s in range(1, b_stages + 1)))

    # elimination tree height and components
    depth = np.zeros(size, dtype=np.int64)
    for i in range(size):
        parent = etree[i]
        if parent >= 0:
            depth[parent] = max(depth[parent], depth[i] + 1)
    K = sp.csc_matrix((np.ones(Ki.size), Ki, Kp), shape=(size, size))
    components, labels = connected_components(K + K.T, directed=False)
    component_sizes = np.bincount(labels)

    factor_updates = int((counts * (counts - 1) // 2).sum()) + W
    return {
        "case": name, "n": n, "m": m, "kkt_order": size, "kkt_nnz_upper": int(Ki.size), "L_nnz": W,
        "factor_updates": factor_updates, "factor_index_bytes_3x_int64": factor_updates * 24,
        "etree_height": int(depth.max()), "components": int(components), "largest_component": int(component_sizes.max()),
        "python_pattern_setup_seconds": seconds,
        "forward": {"work": W, "span": forward_span, "average_parallelism": W / max(forward_span, 1),
                    "step_widths": distribution(forward_widths), "row_stages": f_stages, "row_stage_serial_cost": f_stage_serial},
        "backward": {"work": W, "span": backward_span, "average_parallelism": W / max(backward_span, 1),
                     "step_widths": distribution(backward_widths),
                     "stages": b_stages, "stage_serial_cost": b_stage_serial,
                     "columns_per_stage": distribution(stage_columns), "terms_per_stage": distribution(stage_terms)},
    }


if __name__ == "__main__":
    results = []
    for name in sys.argv[1].split(","):
        t = time.perf_counter()
        try:
            r = analyse(name)
        except Exception as error:      # a case that cannot be loaded is reported, not hidden
            print(f"{name}: FAILED {type(error).__name__}: {error}", flush=True)
            continue
        results.append(r)
        f, b = r["forward"], r["backward"]
        print(f"{name:14s} KKT {r['kkt_order']:7d} nnz {r['kkt_nnz_upper']:8d} | L {r['L_nnz']:9d} | etree {r['etree_height']:6d} | comp {r['components']:5d} | "
              f"fwd span {f['span']:7d} (W/S {f['average_parallelism']:8.1f}, row stages {f['row_stages']:6d}, serial {f['row_stage_serial_cost']:8d}) | "
              f"bwd span {b['span']:7d} (W/S {b['average_parallelism']:8.1f}, stages {b['stages']:6d}, serial {b['stage_serial_cost']:8d}) | "
              f"factor updates {r['factor_updates']:12d} = {r['factor_index_bytes_3x_int64'] / 2**30:7.2f} GiB | {time.perf_counter() - t:6.1f}s", flush=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(results, indent=1))
