"""``csc_Axpy``, ``csc_Atxpy`` and ``csc_Axpy_sym_triu`` compiled with Numba.

Source: ``algebra/_common/csc_math.c`` of OSQP at commit 1572ae0.  The loops
below are the C loops for ``alpha == 1`` and ``alpha == -1``, statement for
statement.  ``y`` arrives already holding the ``beta * y`` part: a copy of the
start vector (``beta == 1``) or zeros (``beta == 0``, ``vec_set_scalar(y, 0.0)``).

Numba is used without ``fastmath``, so every ``y += a * x`` is one binary64
multiplication followed by one binary64 addition, in the order written.
``tests/test_compiled_csc_products.py`` compares the results with the tensor
form in ``torchCSC`` bit for bit.

Only float64 values on the CPU use these functions.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _axpy(An, Ap, Ai, Ax, x, y, subtract):
    if subtract:
        # y -= A*x
        for j in range(An):
            for i in range(Ap[j], Ap[j + 1]):
                y[Ai[i]] -= Ax[i] * x[j]
    else:
        # y += A*x
        for j in range(An):
            for i in range(Ap[j], Ap[j + 1]):
                y[Ai[i]] += Ax[i] * x[j]


@njit(cache=True)
def _atxpy(An, Ap, Ai, Ax, x, y, subtract):
    if subtract:
        for j in range(An):
            for k in range(Ap[j], Ap[j + 1]):
                y[j] -= Ax[k] * x[Ai[k]]
    else:
        for j in range(An):
            for k in range(Ap[j], Ap[j + 1]):
                y[j] += Ax[k] * x[Ai[k]]


@njit(cache=True)
def _axpy_sym_triu(An, Ap, Ai, Ax, x, y, subtract):
    if subtract:
        # y -= A*x
        for j in range(An):
            for i in range(Ap[j], Ap[j + 1]):
                y[Ai[i]] -= Ax[i] * x[j]
                if Ai[i] != j:
                    y[j] -= Ax[i] * x[Ai[i]]
    else:
        # y += A*x
        for j in range(An):
            for i in range(Ap[j], Ap[j + 1]):
                y[Ai[i]] += Ax[i] * x[j]
                if Ai[i] != j:
                    y[j] += Ax[i] * x[Ai[i]]


_KERNELS = {"Ax": _axpy, "Atx": _atxpy, "sym": _axpy_sym_triu}


def product(kind, n_columns, n_out, Ap, Ai, Ax, x, start, subtract):
    """``y = start (or 0) +- A x`` for ``kind`` in ``Ax``, ``Atx``, ``sym``."""

    if start is None:
        y = np.zeros(n_out, dtype=np.float64)
    else:
        y = np.array(start, dtype=np.float64, copy=True)
    if Ap[n_columns] != 0:
        _KERNELS[kind](n_columns, Ap, Ai, Ax, x, y, subtract)
    return y
