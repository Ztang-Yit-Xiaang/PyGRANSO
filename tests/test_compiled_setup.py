"""The schedule of ``FactorProgram`` by the compiled loop (``torchSymbolicCompiled``).

It must give the tables of the Python loop, entry for entry and in the same
order, so that the tensor program is the same program.  Integers only.
"""

import numpy as np
import pytest
import torch
from test_double_device_programs import _matrix

import pygranso.private.torchQDLDLDevice as device_programs
from pygranso.private.torchQDLDL import qdldl_etree, qdldl_factor
from pygranso.private.torchQDLDLDevice import FactorProgram

pytestmark = pytest.mark.skipif(
    device_programs.compiled_setup is None, reason="Numba is not available"
)


def _same(a, b, path="program"):
    if torch.is_tensor(a) or torch.is_tensor(b):
        assert torch.is_tensor(a) and torch.is_tensor(b), path
        assert a.dtype == b.dtype and a.shape == b.shape, path
        assert torch.equal(a, b), path
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for index, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{index}]")
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), path
    else:
        assert a == b, path


def _band(n, width, dense_tail):
    """Upper-triangular CSC pattern with long columns of L (above the short limit)."""

    Ap, Ai = [0], []
    for j in range(n):
        rows = set(range(max(0, j - width), j + 1))
        if j >= n - dense_tail:
            rows |= set(range(j + 1))
        Ai.extend(sorted(rows))
        Ap.append(len(Ai))
    return n, Ap, Ai


def _patterns():
    for seed in range(40):
        n, Ap, Ai, *_ = _matrix(seed)
        yield f"random-{seed}", n, Ap, Ai
    for name, shape in {
        "band-3": (60, 3, 0), "band-25": (120, 25, 0), "arrow": (90, 2, 30),
        "dense": (45, 45, 0), "one": (1, 0, 0), "diagonal": (30, 0, 0),
    }.items():
        yield name, *_band(*shape)


@pytest.mark.parametrize("case", list(_patterns()), ids=lambda case: case[0])
def test_compiled_schedule_gives_the_tables_of_the_python_loop(case, monkeypatch):
    _, n, Ap, Ai = case
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    monkeypatch.setattr(device_programs, "COMPILED_SETUP", False)
    by_python = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cpu")
    monkeypatch.setattr(device_programs, "COMPILED_SETUP", True)
    calls = []
    original = device_programs.compiled_setup.factor_schedule

    def counted(*args):
        result = original(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(device_programs.compiled_setup, "factor_schedule", counted)
    compiled = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cpu")
    assert calls == [True]  # the compiled loop ran and its counts were accepted
    assert vars(by_python).keys() == vars(compiled).keys()
    for name in vars(by_python):
        _same(getattr(compiled, name), getattr(by_python, name), name)
    # And the program built from them factorizes as the scalar loops do.
    rng = np.random.default_rng(n)
    Ax = rng.standard_normal(len(Ai))
    for j in range(n):
        Ax[Ap[j + 1] - 1] = 5.0 + n  # the diagonal entry is the last of its column
    positive, Lp, Li, Lx, D, Dinv = qdldl_factor(n, Ap, Ai, list(Ax), Lnz, etree, sumLnz)
    t_Lx, t_D, t_Dinv = compiled.run(torch.tensor(Ax, dtype=torch.float64))
    assert (compiled.Lp, compiled.Li) == (Lp, Li)
    assert t_Lx.numpy().tobytes() == np.asarray(Lx, dtype="<f8").tobytes()
    assert t_D.numpy().tobytes() == np.asarray(D, dtype="<f8").tobytes()
    assert t_Dinv.numpy().tobytes() == np.asarray(Dinv, dtype="<f8").tobytes()


import pygranso.private.torchKKTForm as kkt_form
from pygranso.private.torchQDLDLDevice import SolveProgram


def _solve_tables(program):
    tables = {name: value for name, value in vars(program).items() if name != "kernel"}
    for name in ("forward", "backward"):
        value = tables[name]
        if not isinstance(value, list):
            tables[name] = {k: v for k, v in vars(value).items()}
    return tables


def _same_tables(a, b, path):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            _same_tables(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for index, (x, y) in enumerate(zip(a, b)):
            _same_tables(x, y, f"{path}[{index}]")
    elif torch.is_tensor(a) or isinstance(a, np.ndarray):
        _same(a, b, path)
    elif isinstance(a, (int, float, bool, str, type(None), torch.device)):
        assert a == b, path
    else:  # an object with tables of its own
        _same_tables(vars(a), vars(b), path)


@pytest.mark.parametrize("forward_by_rows", [None, True, False])
@pytest.mark.parametrize("case", list(_patterns()), ids=lambda case: case[0])
def test_compiled_solve_schedule_gives_the_tables_of_the_python_loop(case, forward_by_rows, monkeypatch):
    _, n, Ap, Ai = case
    sumLnz, Lnz, etree = qdldl_etree(n, Ap, Ai)
    monkeypatch.setattr(device_programs, "FORWARD_BY_ROWS", forward_by_rows)
    monkeypatch.setattr(device_programs, "COMPILED_SETUP", False)
    factor = FactorProgram(n, Ap, Ai, Lnz, etree, sumLnz, "cpu")
    perm = list(np.random.default_rng(n).permutation(n))
    by_python = SolveProgram(n, factor.Lp, factor.Li, perm, "cpu")
    monkeypatch.setattr(device_programs, "COMPILED_SETUP", True)
    compiled = SolveProgram(n, factor.Lp, factor.Li, perm, "cpu")
    _same_tables(_solve_tables(compiled), _solve_tables(by_python), "solve")


@pytest.mark.parametrize("with_map", [False, True])
@pytest.mark.parametrize("with_perm", [False, True])
@pytest.mark.parametrize("case", list(_patterns()), ids=lambda case: case[0])
def test_compiled_symperm_matches_the_python_loops(case, with_perm, with_map, monkeypatch):
    _, n, Ap, Ai = case
    rng = np.random.default_rng(n + 3)
    Ax = [float(v) for v in rng.standard_normal(len(Ai))]
    if len(Ax) > 2:
        Ax[1] = -0.0
    pinv = [int(v) for v in rng.permutation(n)] if with_perm else None
    results = []
    for switch in (False, True):
        monkeypatch.setattr(kkt_form, "COMPILED_SYMPERM", switch)
        entry_map = [-7] * len(Ai) if with_map else None
        for values in (1, 0):
            matrix = {"m": n, "n": n, "p": list(Ap), "i": list(Ai), "x": list(Ax), "nzmax": len(Ai)}
            C = kkt_form.csc_symperm(matrix, pinv, entry_map, values)
            bits = None if C["x"] is None else np.asarray(C["x"], dtype="<f8").tobytes()
            results.append((C["m"], C["n"], C["nzmax"], C["p"], C["i"], bits, None if entry_map is None else list(entry_map)))
    half = len(results) // 2
    assert results[:half] == results[half:]
    assert all(type(v) is int for v in results[half][3] + results[half][4])
