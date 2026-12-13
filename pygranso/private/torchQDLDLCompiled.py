"""The loops of ``torchQDLDL.py`` compiled to machine code with Numba.

``torchQDLDL.py`` is the line-by-line translation of ``QDLDL_factor``,
``QDLDL_Lsolve``, ``QDLDL_Ltsolve`` (``qdldl.c``) and ``LDLSolve``
(``qdldl_interface.c``).  The functions below have the same statements in the
same order.  Two things differ, and neither changes a floating-point result:

* the values are in NumPy float64 arrays instead of Python lists, which the
  compiler requires;
* the loops are compiled instead of interpreted.

Numba is used without ``fastmath``, so the compiler may not reorder, merge or
drop floating-point operations: every ``a -= b * c`` is one binary64
multiplication followed by one binary64 subtraction, as in C built without
floating-point contraction.  ``tests/test_compiled_qdldl_loops.py`` compares
every output with the interpreted loops bit for bit.

Only float64 is compiled.  Float32 inputs keep the interpreted loops.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _factor(n, Ap, Ai, Ax, Lnz, etree, sumLnz):
    Lp = np.zeros(n + 1, np.int64)
    Li = np.zeros(sumLnz, np.int64)
    Lx = np.zeros(sumLnz, np.float64)
    D = np.zeros(n, np.float64)
    Dinv = np.zeros(n, np.float64)
    yMarkers = np.zeros(n, np.int64)  # QDLDL_UNUSED
    yIdx = np.zeros(n, np.int64)
    elimBuffer = np.zeros(n, np.int64)
    LNextSpaceInCol = np.zeros(n, np.int64)
    yVals = np.zeros(n, np.float64)
    positiveValuesInD = 0

    for i in range(n):
        Lp[i + 1] = Lp[i] + Lnz[i]
        LNextSpaceInCol[i] = Lp[i]

    # First element of the diagonal D.
    D[0] = Ax[0]
    if D[0] == 0.0:
        return -1, Lp, Li, Lx, D, Dinv
    if D[0] > 0.0:
        positiveValuesInD += 1
    Dinv[0] = 1.0 / D[0]

    for k in range(1, n):
        nnzY = 0
        tmpIdx = Ap[k + 1]
        for i in range(Ap[k], tmpIdx):
            bidx = Ai[i]
            if bidx == k:
                D[k] = Ax[i]
                continue
            yVals[bidx] = Ax[i]
            nextIdx = bidx
            if yMarkers[nextIdx] == 0:  # QDLDL_UNUSED
                yMarkers[nextIdx] = 1  # QDLDL_USED
                elimBuffer[0] = nextIdx
                nnzE = 1
                nextIdx = etree[bidx]
                while nextIdx != -1 and nextIdx < k:  # QDLDL_UNKNOWN
                    if yMarkers[nextIdx] == 1:
                        break
                    yMarkers[nextIdx] = 1
                    elimBuffer[nnzE] = nextIdx
                    nnzE += 1
                    nextIdx = etree[nextIdx]
                # Put the buffered elimination list into the ordering in reverse
                while nnzE:
                    nnzE -= 1
                    yIdx[nnzY] = elimBuffer[nnzE]
                    nnzY += 1

        for i in range(nnzY - 1, -1, -1):
            cidx = yIdx[i]
            tmpIdx = LNextSpaceInCol[cidx]
            yVals_cidx = yVals[cidx]
            for j in range(Lp[cidx], tmpIdx):
                yVals[Li[j]] -= Lx[j] * yVals_cidx
            Li[tmpIdx] = k
            Lx[tmpIdx] = yVals_cidx * Dinv[cidx]
            D[k] -= yVals_cidx * Lx[tmpIdx]
            LNextSpaceInCol[cidx] += 1
            yVals[cidx] = 0.0
            yMarkers[cidx] = 0

        if D[k] == 0.0:
            return -1, Lp, Li, Lx, D, Dinv
        if D[k] > 0.0:
            positiveValuesInD += 1
        Dinv[k] = 1.0 / D[k]

    return positiveValuesInD, Lp, Li, Lx, D, Dinv


@njit(cache=True)
def _ldl_solve(b, Lp, Li, Lx, Dinv, perm):
    n = perm.size
    # bp[j] = b[P[j]]
    bp = np.empty(n, np.float64)
    for j in range(n):
        bp[j] = b[perm[j]]
    # QDLDL_Lsolve
    for i in range(n):
        val = bp[i]
        for j in range(Lp[i], Lp[i + 1]):
            bp[Li[j]] -= Lx[j] * val
    for i in range(n):
        bp[i] *= Dinv[i]
    # QDLDL_Ltsolve
    for i in range(n - 1, -1, -1):
        val = bp[i]
        for j in range(Lp[i], Lp[i + 1]):
            val -= Lx[j] * bp[Li[j]]
        bp[i] = val
    # x[P[j]] = bp[j]
    x = np.empty(n, np.float64)
    for j in range(n):
        x[perm[j]] = bp[j]
    return x


@njit(cache=True)
def _admm_step(x, z, y, q, sigma, rho_inv, rho, l, u, alpha, one_minus_alpha,
               Lp, Li, Lx, Dinv, perm):
    """One ADMM iteration: the statements of ``build_kkt_rhs``, ``LDLSolve``,
    ``recover_z_tilde`` and ``admm_vector_update`` in ``torchOSQP.py``, entry
    by entry.  In C these are ``compute_rhs``, the linear solve, ``update_x``,
    ``update_z`` and ``update_y`` of ``auxil.c``.

    Returns a code first: 1 when the right-hand side is not finite, 2 when the
    solution is not finite, 0 otherwise.
    """

    n = x.size
    m = z.size
    # compute_rhs: sigma * x_prev - q, and -(rho_inv * y) + z_prev
    rhs = np.empty(n + m, np.float64)
    for i in range(n):
        rhs[i] = sigma * x[i] - q[i]
    for j in range(m):
        rho_inv_y = rho_inv[j] * y[j]
        rhs[n + j] = -rho_inv_y + z[j]
    for k in range(n + m):
        if not np.isfinite(rhs[k]):
            return 1, x, z, y, y
    solution = _ldl_solve(rhs, Lp, Li, Lx, Dinv, perm)
    for k in range(n + m):
        if not np.isfinite(solution[k]):
            return 2, x, z, y, y

    # update_x: alpha * x_tilde + (1 - alpha) * x_prev
    x_next = np.empty(n, np.float64)
    for i in range(n):
        x_next[i] = alpha * solution[i] + one_minus_alpha * x[i]

    z_next = np.empty(m, np.float64)
    y_next = np.empty(m, np.float64)
    delta_y = np.empty(m, np.float64)
    for j in range(m):
        # z_tilde = rhs + rho_inv * nu
        z_tilde = rhs[n + j] + rho_inv[j] * solution[n + j]
        z_relaxed = alpha * z_tilde + one_minus_alpha * z[j]
        # update_z: rho_inv * y + (alpha * z_tilde + (1 - alpha) * z_prev)
        value = rho_inv[j] * y[j] + z_relaxed
        # OSQPVectorf_ew_bound_vec: c_min(c_max(value, l), u), where
        # c_max(a, b) is (a > b) ? a : b and c_min(a, b) is (a < b) ? a : b.
        if value > l[j]:
            bounded = value
        else:
            bounded = l[j]
        if bounded < u[j]:
            projected = bounded
        else:
            projected = u[j]
        z_next[j] = projected
        # update_y: delta_y = rho * (z_relaxed - z); y += delta_y
        delta = rho[j] * (z_relaxed - projected)
        delta_y[j] = delta
        y_next[j] = y[j] + delta
    return 0, x_next, z_next, y_next, delta_y


@njit(cache=True)
def _admm_steps(count, x, z, y, q, sigma, rho_inv, rho, l, u, alpha, one_minus_alpha,
                Lp, Li, Lx, Dinv, perm):
    """``count`` ADMM iterations, each exactly ``_admm_step``.  Stops at the
    first iteration whose code is not 0 and returns that code."""

    for _ in range(count):
        code, x, z, y, _delta_y = _admm_step(
            x, z, y, q, sigma, rho_inv, rho, l, u, alpha, one_minus_alpha,
            Lp, Li, Lx, Dinv, perm,
        )
        if code != 0:
            return code, x, z, y
    return 0, x, z, y


def admm_steps(count, x, z, y, q, sigma, rho_inv, rho, l, u, alpha, Lp, Li, Lx, Dinv, perm):
    """``count`` consecutive ADMM iterations on float64 arrays."""

    return _admm_steps(
        int(count), x, z, y, q, float(sigma), rho_inv, rho, l, u,
        float(alpha), 1.0 - float(alpha), Lp, Li, Lx, Dinv, perm,
    )


def admm_step(x, z, y, q, sigma, rho_inv, rho, l, u, alpha, Lp, Li, Lx, Dinv, perm):
    """One ADMM iteration on float64 arrays.  ``1.0 - alpha`` is formed here,
    once, as ``admm_vector_update`` does."""

    return _admm_step(
        x, z, y, q, float(sigma), rho_inv, rho, l, u,
        float(alpha), 1.0 - float(alpha), Lp, Li, Lx, Dinv, perm,
    )


def _ints(values):
    return np.ascontiguousarray(values, dtype=np.int64)


def _reals(values):
    return np.ascontiguousarray(values, dtype=np.float64)


def qdldl_factor(n, Ap, Ai, Ax, Lnz, etree, sumLnz):
    """``torchQDLDL.qdldl_factor`` for float64; the factors are NumPy arrays."""

    positive, Lp, Li, Lx, D, Dinv = _factor(
        n, _ints(Ap), _ints(Ai), _reals(Ax), _ints(Lnz), _ints(etree), sumLnz
    )
    return int(positive), Lp, Li, Lx, D, Dinv


def ldl_solve(b, Lp, Li, Lx, Dinv, perm):
    """``torchQDLDL.ldl_solve`` for float64 arrays; returns a new array."""

    return _ldl_solve(_reals(b), Lp, Li, Lx, Dinv, perm)


def permutation(perm):
    return _ints(perm)


def index_array(values):
    """Indices (``Lp``, ``Li``, the permutation) as unsigned integers.

    The loops are the same.  With unsigned indices the compiled code does not
    need the test for a negative index that Python indexing implies, which
    makes the solve about a quarter to a third faster.  The values read and
    written are the same entries, so no result changes.
    """

    return np.ascontiguousarray(values, dtype=np.uintp)
