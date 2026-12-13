"""Shared helpers of the performance scripts: cases, the pinned C session, tensors."""
import csv, ctypes as ct, os, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# The folder with data/ and scripts/ of the benchmark; QP_BENCH overrides it (MSI).
BENCH = Path(os.environ.get("QP_BENCH", ROOT.parent / "qp-benchmark"))
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(HERE), str(BENCH / "scripts")]
os.environ.setdefault(
    "PYGRANSO_OSQP_DLL",
    str(ROOT.parent / "PyGRANSO" / "tmp" / "phase54-osqp-c-build-release-20260904" / "out" / "osqp.dll"),
)
import cases_generated  # noqa: E402
import pinned_osqp_c_session as session_module  # noqa: E402
import pinned_osqp_c_oracle as oracle  # noqa: E402
from pinned_osqp_c_session import PinnedOSQPSession, paired_settings  # noqa: E402,F401


def load(name):
    """(P upper triangle, q, A, l, u) as scipy CSC and arrays."""
    if ":" in name:
        P, q, A, l, u = cases_generated.make(name)
        return sp.triu(P, format="csc"), np.asarray(q, float), sp.csc_matrix(A), np.asarray(l, float), np.asarray(u, float)
    from input_data import load_case
    for table in ("maros-all.csv", "cases.csv"):
        with (BENCH / "data" / table).open(newline="") as source:
            for row in csv.DictReader(source):
                if row["instance"] == name:
                    _, (P, q, A, l, u), _ = load_case(BENCH / "data", row)
                    return sp.triu(P, format="csc"), q, A.tocsc(), l, u
    raise KeyError(name)


class SparseSession(PinnedOSQPSession):
    """PinnedOSQPSession with scipy CSC input instead of dense arrays."""

    def __init__(self, P, q, A, l, u, **settings_overrides):
        m = session_module
        self.library = m._bind(m.load_pinned_library())
        self.n, self.m = int(q.size), int(l.size)
        self._q, self._l, self._u = (m._as_float(v).reshape(-1).copy() for v in (q, l, u))

        def csc(M):
            M = M.tocsc(); M.sort_indices()
            return m._as_float(M.data), oracle._as_index(M.indices), oracle._as_index(M.indptr)

        self._P, self._A = csc(P), csc(A)
        library = self.library
        new = lambda rows, cols, parts: library.OSQPCscMatrix_new(
            rows, cols, parts[0].size, m._pointer(parts[0], m.OSQPFloat),
            m._pointer(parts[1], m.OSQPInt), m._pointer(parts[2], m.OSQPInt))
        self._P_csc = new(self.n, self.n, self._P)
        self._A_csc = new(self.m, self.n, self._A)
        self._settings = library.OSQPSettings_new()
        self._settings.contents.verbose = 0
        for name, value in settings_overrides.items():
            setattr(self._settings.contents, name, value)
        self._solver = ct.POINTER(m.OSQPSolver)()
        self.setup_code = int(library.osqp_setup(
            ct.byref(self._solver), self._P_csc, m._pointer(self._q, m.OSQPFloat), self._A_csc,
            m._pointer(self._l, m.OSQPFloat), m._pointer(self._u, m.OSQPFloat), self.m, self.n, self._settings))


def tensor_csc(M, device):
    M = M.tocsc(); M.sort_indices()
    return torch.sparse_csc_tensor(
        torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)),
        torch.from_numpy(M.data.astype(np.float64)), size=M.shape, dtype=torch.float64).to(device)


def torch_args(case, device):
    P, q, A, l, u = case
    vec = lambda v: torch.tensor(v, dtype=torch.float64, device=device)
    return [tensor_csc(P, device), vec(q), tensor_csc(A, device), vec(l), vec(u)]


def bits(v):
    if torch.is_tensor(v):
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype="<f8").tobytes()


def same_as_c(native, x, info):
    return {
        "status": info["status_val"] == native["status_val"], "iter": info["admm_iterations"] == native["iter"],
        "x": bits(x.flatten()) == bits(native["x"]), "y": bits(info["public_y"]) == bits(native["y"]),
    }
