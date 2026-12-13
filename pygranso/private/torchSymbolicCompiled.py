"""The schedule of ``FactorProgram`` by a compiled loop.  Integers only.

``torchQDLDLDevice.FactorProgram.__init__`` walks the pattern the way
``QDLDL_factor`` does and records, for every operation, the step after which
its inputs are final.  That walk is a Python loop over every scalar operation
of the factorization.  ``factor_schedule`` is the same walk with the same
statements on arrays, compiled by Numba.  It produces the same tables in the
same order, so the tensor program built from them is the same.

No floating-point value is read or written here.  Numba is optional: without
it the module cannot be imported and ``FactorProgram`` keeps its Python loop.
"""

from __future__ import annotations

import numpy as np
from numba import njit

_UNKNOWN, _USED, _UNUSED = -1, 1, 0


@njit(cache=True)
def _schedule(n, Ap, Ai, Lnz, etree, sumLnz, short, zero_slot, y0, l0, d0, i0, long_terms, all_terms):
    size = i0 + n
    ready = np.zeros(size, np.int64)
    start_target = np.empty(n + sumLnz, np.int64)
    start_source = np.empty(n + sumLnz, np.int64)
    n_start = 0
    # Subtractions: those of the long columns first, then the others, as the
    # Python loop concatenates them.
    sub_step = np.empty(all_terms, np.int64)
    sub_target = np.empty(all_terms, np.int64)
    sub_first = np.empty(all_terms, np.int64)
    sub_second = np.empty(all_terms, np.int64)
    n_long = 0
    n_other = long_terms
    mul_step = np.empty(sumLnz, np.int64)
    mul_target = np.empty(sumLnz, np.int64)
    mul_first = np.empty(sumLnz, np.int64)
    mul_second = np.empty(sumLnz, np.int64)
    n_mul = 0
    rec_step = np.empty(n, np.int64)
    rec_target = np.empty(n, np.int64)
    rec_source = np.empty(n, np.int64)

    Lp = np.zeros(n + 1, np.int64)
    Li = np.zeros(sumLnz, np.int64)
    yMarkers = np.zeros(n, np.int64)  # QDLDL_UNUSED
    yIdx = np.zeros(n, np.int64)
    elimBuffer = np.zeros(n, np.int64)
    LNextSpaceInCol = np.zeros(n, np.int64)
    ySource = np.full(n, zero_slot, np.int64)
    for i in range(n):
        Lp[i + 1] = Lp[i] + Lnz[i]
        LNextSpaceInCol[i] = Lp[i]

    # D[0] = Ax[0]
    start_target[n_start] = d0
    start_source[n_start] = 0
    n_start += 1
    step = ready[d0] + 1
    ready[i0] = step
    rec_step[0] = step
    rec_target[0] = i0
    rec_source[0] = d0

    for k in range(1, n):
        nnzY = 0
        d_source = zero_slot
        for i in range(Ap[k], Ap[k + 1]):
            bidx = Ai[i]
            if bidx == k:
                d_source = i
                continue
            ySource[bidx] = i
            nextIdx = bidx
            if yMarkers[nextIdx] == _UNUSED:
                yMarkers[nextIdx] = _USED
                elimBuffer[0] = nextIdx
                nnzE = 1
                nextIdx = etree[bidx]
                while nextIdx != _UNKNOWN and nextIdx < k:
                    if yMarkers[nextIdx] == _USED:
                        break
                    yMarkers[nextIdx] = _USED
                    elimBuffer[nnzE] = nextIdx
                    nnzE += 1
                    nextIdx = etree[nextIdx]
                while nnzE:
                    nnzE -= 1
                    yIdx[nnzY] = elimBuffer[nnzE]
                    nnzY += 1

        d_slot = d0 + k
        start_target[n_start] = d_slot
        start_source[n_start] = d_source
        n_start += 1
        d_ready = 0
        for i in range(nnzY - 1, -1, -1):
            cidx = yIdx[i]
            tmpIdx = LNextSpaceInCol[cidx]
            y_slot = y0 + tmpIdx
            start_target[n_start] = y_slot
            start_source[n_start] = ySource[cidx]
            n_start += 1
            y_ready = ready[y_slot]
            first = Lp[cidx]
            is_long = tmpIdx - first > short
            # yVals[Li[j]] -= Lx[j] * yVals_cidx.  The targets of one column
            # are distinct, so one term at a time gives the steps of the
            # array form too.
            for j in range(first, tmpIdx):
                row = Li[j]
                target = y0 + LNextSpaceInCol[row]
                step = max(ready[l0 + j], y_ready, ready[target]) + 1
                ready[target] = step
                if is_long:
                    position = n_long
                    n_long += 1
                else:
                    position = n_other
                    n_other += 1
                sub_step[position] = step
                sub_target[position] = target
                sub_first[position] = l0 + j
                sub_second[position] = y_slot
            Li[tmpIdx] = k
            # Lx[tmpIdx] = yVals_cidx * Dinv[cidx]
            l_slot = l0 + tmpIdx
            step = max(y_ready, ready[i0 + cidx]) + 1
            ready[l_slot] = step
            mul_step[n_mul] = step
            mul_target[n_mul] = l_slot
            mul_first[n_mul] = y_slot
            mul_second[n_mul] = i0 + cidx
            n_mul += 1
            # D[k] -= yVals_cidx * Lx[tmpIdx]
            d_ready = max(step, d_ready) + 1
            sub_step[n_other] = d_ready
            sub_target[n_other] = d_slot
            sub_first[n_other] = y_slot
            sub_second[n_other] = l_slot
            n_other += 1
            LNextSpaceInCol[cidx] += 1
            ySource[cidx] = zero_slot
            yMarkers[cidx] = _UNUSED
        ready[d_slot] = d_ready
        step = ready[d0 + k] + 1
        ready[i0 + k] = step
        rec_step[k] = step
        rec_target[k] = i0 + k
        rec_source[k] = d0 + k

    last = 0
    for value in ready:
        if value > last:
            last = value
    return (
        Lp, Li, start_target[:n_start], start_source[:n_start],
        sub_step, sub_target, sub_first, sub_second, n_long, n_other,
        mul_step[:n_mul], mul_target[:n_mul], mul_first[:n_mul], mul_second[:n_mul],
        rec_step, rec_target, rec_source, last,
    )


def factor_schedule(n, Ap, Ai, Lnz, etree, sumLnz, short, zero_slot, y0, l0, d0, i0):
    """The tables of ``FactorProgram`` for one pattern, or ``None`` when the
    counts do not come out as computed from ``Lnz`` (the caller then runs its
    Python loop)."""

    if n < 1:
        return None
    as_index = lambda values: np.ascontiguousarray(values, dtype=np.int64)
    lengths = as_index(Lnz)
    # A column of final length c is visited at fill positions 0 .. c - 1 and
    # has that many terms each time; positions above ``short`` are "long".
    all_pairs = lengths * (lengths - 1) // 2
    longest = np.maximum(lengths - 1, short)
    long_terms = int((longest * (longest + 1) // 2 - short * (short + 1) // 2).sum())
    all_terms = int(all_pairs.sum()) + int(sumLnz)
    result = _schedule(
        int(n), as_index(Ap), as_index(Ai), lengths, as_index(etree), int(sumLnz),
        int(short), int(zero_slot), int(y0), int(l0), int(d0), int(i0), long_terms, all_terms,
    )
    n_long, n_other = result[8], result[9]
    if n_long != long_terms or n_other != all_terms:
        return None
    sub = result[4:8]
    return {
        "Lp": result[0].tolist(), "Li": result[1].tolist(),
        "start_target": result[2], "start_source": result[3],
        "sub": sub, "mul": result[10:14], "rec": result[14:17], "last": int(result[17]),
    }


@njit(cache=True)
def _solve_schedule(n, Lp, Li):
    nnz = Lp[n]
    ready = np.zeros(n, np.int64)
    level = np.zeros(n, np.int64)
    steps = np.zeros(nnz, np.int64)
    # QDLDL_Lsolve: the rows of one column are distinct, so one term at a time
    # gives the steps of the column at once.
    for i in range(n):
        ready_i = ready[i]
        level_i = level[i] + 1
        for j in range(Lp[i], Lp[i + 1]):
            row = Li[j]
            step = max(ready[row], ready_i) + 1
            ready[row] = step
            steps[j] = step
            if level_i > level[row]:
                level[row] = level_i
    # QDLDL_Ltsolve: a column is one stage after the last of the entries it reads.
    stage = np.zeros(n, np.int64)
    for i in range(n - 1, -1, -1):
        if Lp[i + 1] > Lp[i]:
            latest = 0
            for j in range(Lp[i], Lp[i + 1]):
                if stage[Li[j]] > latest:
                    latest = stage[Li[j]]
            stage[i] = latest + 1
    return ready, level, steps, stage


def solve_schedule(n, Lp, Li):
    """``ready``, ``level``, ``steps`` and ``stage`` of ``SolveProgram``."""

    as_index = lambda values: np.ascontiguousarray(values, dtype=np.int64)
    return _solve_schedule(int(n), as_index(Lp), as_index(Li))


@njit(cache=True)
def _symperm(n, Ap, Ai, pinv, has_pinv):
    nzmax = Ap[n]
    Cp = np.zeros(n + 1, np.int64)
    Ci = np.zeros(nzmax, np.int64)
    AtoC = np.full(nzmax, -1, np.int64)
    w = np.zeros(n, np.int64)
    for j in range(n):          # count entries in each column of C
        j2 = pinv[j] if has_pinv else j
        for p in range(Ap[j], Ap[j + 1]):
            i = Ai[p]
            if i > j:
                continue        # skip lower triangular part of A
            i2 = pinv[i] if has_pinv else i
            w[i2 if i2 > j2 else j2] += 1
    # csc_cumsum: column pointers of C, and w becomes the next free place
    nz = 0
    for i in range(n):
        Cp[i] = nz
        nz += w[i]
        w[i] = Cp[i]
    Cp[n] = nz
    for j in range(n):
        j2 = pinv[j] if has_pinv else j
        for p in range(Ap[j], Ap[j + 1]):
            i = Ai[p]
            if i > j:
                continue
            i2 = pinv[i] if has_pinv else i
            col = i2 if i2 > j2 else j2
            q = w[col]
            w[col] += 1
            Ci[q] = i2 if i2 < j2 else j2
            AtoC[p] = q
    return Cp, Ci, AtoC


def symperm(n, Ap, Ai, pinv):
    """Pattern of ``csc_symperm``: ``Cp``, ``Ci`` and, for every entry of A,
    its place in C (-1 for an entry below the diagonal, which is skipped)."""

    as_index = lambda values: np.ascontiguousarray(values, dtype=np.int64)
    if pinv is None:
        return _symperm(int(n), as_index(Ap), as_index(Ai), np.zeros(0, np.int64), False)
    return _symperm(int(n), as_index(Ap), as_index(Ai), as_index(pinv), True)
