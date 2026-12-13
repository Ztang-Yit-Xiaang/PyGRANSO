"""The AMD ordering compiled by Numba (``torchAMDCompiled``).

It compiles the source of ``torchAMD`` itself and must return the status and
the permutation of the Python functions on every pattern.  Integers only.
"""

import numpy as np
import pytest

import pygranso.private.torchAMD as amd

pytestmark = pytest.mark.skipif(amd._compiled_module() is None, reason="Numba is not available")


def _upper(n, density, seed, dense_rows=0, empty=0, lower_too=False):
    """Column pointers and sorted row indices of a random pattern."""

    rng = np.random.default_rng(seed)
    stored = rng.random((n, n)) < density
    for row in rng.integers(0, n, dense_rows):
        stored[row, :] = True
        stored[:, row] = True
    for index in rng.integers(0, n, empty):
        stored[index, :] = False
        stored[:, index] = False
    if not lower_too:
        stored = np.triu(stored)
    Ap, Ai = [0], []
    for j in range(n):
        Ai.extend(int(i) for i in np.flatnonzero(stored[:, j]))
        Ap.append(len(Ai))
    return n, Ap, Ai


def _cases():
    seed = 0
    for n in (1, 2, 3, 7, 30, 120, 400):
        for density in (0.0, 0.01, 0.05, 0.3, 1.0):
            for lower_too in (False, True):
                seed += 1
                yield f"n{n}-d{density}-{'full' if lower_too else 'upper'}", _upper(n, density, seed, lower_too=lower_too)
    for n, rows in ((60, 1), (300, 3), (900, 2)):  # rows dense enough to be removed first
        seed += 1
        yield f"dense-rows-{n}", _upper(n, 0.01, seed, dense_rows=rows)
    for n in (50, 500):
        seed += 1
        yield f"empty-rows-{n}", _upper(n, 0.03, seed, empty=n // 5)
    # an arrow and a band: long elimination chains and garbage collection
    for n in (200, 1500):
        Ap, Ai = [0], []
        for j in range(n):
            rows = sorted(set(range(max(0, j - 4), j + 1)) | ({0, 1} if j > 1 else set()))
            Ai.extend(rows)
            Ap.append(len(Ai))
        yield f"band-arrow-{n}", (n, Ap, Ai)


@pytest.mark.parametrize("case", list(_cases()), ids=lambda case: case[0])
def test_compiled_ordering_is_the_ordering_of_the_python_functions(case, monkeypatch):
    _, (n, Ap, Ai) = case
    monkeypatch.setattr(amd, "COMPILED_AMD", False)
    stats = {}
    expected = amd.amd_order(n, Ap, Ai)
    amd.amd_order(n, Ap, Ai, stats)  # the diagnostic call always uses the Python functions
    monkeypatch.setattr(amd, "COMPILED_AMD", True)
    monkeypatch.setattr(amd, "COMPILED_AMD_MIN_ORDER", 0)
    direct = amd._compiled_module().amd_order(n, Ap, Ai)
    assert direct is not None  # sorted input without duplicates is handled by the compiled code
    assert direct == expected
    assert amd.amd_order(n, Ap, Ai) == expected
    status, perm = expected
    assert status == amd.AMD_OK and sorted(perm) == list(range(n))
    assert all(type(v) is int for v in direct[1])


def test_garbage_collection_and_dense_rows_occur_in_the_cases():
    # The comparison above is only a test of those branches if they are taken.
    seen = {"ncmpa": 0, "ndense": 0}
    for _, (n, Ap, Ai) in _cases():
        stats = {}
        amd.amd_order(n, Ap, Ai, stats)
        for key in seen:
            seen[key] += int(stats.get(key, 0) > 0)
    assert seen["ndense"] > 0
    assert seen["ncmpa"] > 0


def test_invalid_and_jumbled_input(monkeypatch):
    compiled = amd._compiled_module()
    jumbled = (3, [0, 2, 3, 5], [1, 0, 1, 2, 0])          # unsorted column
    duplicate = (3, [0, 2, 3, 5], [0, 0, 1, 0, 2])        # repeated entry
    invalid = (3, [0, 2, 1, 3], [0, 1, 2])                # decreasing pointers
    out_of_range = (3, [0, 1, 2, 3], [0, 1, 7])
    for n, Ap, Ai in (jumbled, duplicate):
        assert compiled.amd_order(n, Ap, Ai) is None       # left to the Python functions
    for n, Ap, Ai in (jumbled, duplicate, invalid, out_of_range):
        monkeypatch.setattr(amd, "COMPILED_AMD", False)
        expected = amd.amd_order(n, Ap, Ai)
        monkeypatch.setattr(amd, "COMPILED_AMD", True)
        monkeypatch.setattr(amd, "COMPILED_AMD_MIN_ORDER", 0)
        assert amd.amd_order(n, Ap, Ai) == expected
    assert amd.amd_order(*invalid)[0] == amd.AMD_INVALID
    assert amd.amd_order(*out_of_range)[0] == amd.AMD_INVALID


def test_small_orders_do_not_load_the_compiled_functions(monkeypatch):
    calls = []
    monkeypatch.setattr(amd, "_compiled_module", lambda: calls.append(1))
    n, Ap, Ai = _upper(30, 0.2, 5)
    assert n < amd.COMPILED_AMD_MIN_ORDER
    status, perm = amd.amd_order(n, Ap, Ai)
    assert status == amd.AMD_OK and calls == []
