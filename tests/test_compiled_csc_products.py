"""The compiled csc_math.c loops give the bits of the tensor form in torchCSC.

Float64 on the CPU only.  The tensor form is the reference: the other test
modules compare it with the pinned C library.
"""

import numpy as np
import pytest
import torch

import pygranso.private.torchCSC as torch_csc
from pygranso.private.torchCSC import CSCMatrix

pytest.importorskip("pygranso.private.torchCSCCompiled")


def _bits(tensor):
    return tensor.detach().numpy().tobytes()


def _matrix(m, n, density, seed, symmetric):
    rng = np.random.default_rng(seed)
    dense = np.where(rng.random((m, n)) < density, rng.standard_normal((m, n)), 0.0)
    # Stored entries that are +0.0 and -0.0, and large values that cancel, so
    # that the order of the additions and the sign of zero both matter.
    mask = dense != 0.0
    extra = rng.random((m, n)) < 0.05
    dense[extra] = rng.choice([0.0, -0.0, 1e16, -1e16, 1.0], size=int(extra.sum()))
    mask |= extra
    if symmetric:
        dense, mask = np.triu(dense), np.triu(mask)
    return CSCMatrix.from_dense(
        torch.tensor(dense, dtype=torch.float64), symmetric=symmetric, mask=torch.tensor(mask)
    )


def _vectors(size, seed):
    rng = np.random.default_rng(seed)
    yield torch.tensor(rng.standard_normal(size))
    yield torch.zeros(size, dtype=torch.float64)
    yield -torch.zeros(size, dtype=torch.float64)
    yield torch.tensor(np.where(np.arange(size) % 2, -0.0, 0.0))
    yield torch.tensor(rng.choice([1e16, -1e16, 1.0, -1.0, 0.0, -0.0], size=size))


@pytest.mark.parametrize("m,n,density", [(1, 1, 1.0), (7, 5, 1.0), (30, 40, 0.2), (60, 60, 0.05), (9, 4, 0.0)])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
def test_products_have_the_bits_of_the_tensor_form(monkeypatch, m, n, density, symmetric, seed):
    if symmetric:
        m = n
    matrix = _matrix(m, n, density, seed, symmetric)
    cases = [("matvec", n, m)] if symmetric else [("matvec", n, m), ("rmatvec", m, n)]
    for name, size_in, size_out in cases:
        for vector in _vectors(size_in, seed + 10):
            for start in (None, *_vectors(size_out, seed + 20)):
                for subtract in (False, True):
                    results = []
                    for use in (True, False):
                        monkeypatch.setattr(torch_csc, "COMPILED_PRODUCTS", use)
                        assert matrix._uses_compiled(vector, start) == use
                        kept = None if start is None else start.clone()
                        results.append(getattr(matrix, name)(vector, start=start, subtract=subtract))
                        # The start vector is an input and is not modified.
                        assert start is None or _bits(start) == _bits(kept)
                    assert results[0].dtype == results[1].dtype
                    assert results[0].shape == results[1].shape
                    assert _bits(results[0]) == _bits(results[1])


def test_float32_keeps_the_tensor_form():
    matrix = CSCMatrix.from_dense(torch.eye(3, dtype=torch.float32))
    vector = torch.ones(3, dtype=torch.float32)
    assert not matrix._uses_compiled(vector, None)
    assert matrix.matvec(vector).dtype == torch.float32
