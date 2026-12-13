"""``OSQPVectorf_dot_prod`` and ``OSQPVectorf_norm_inf`` compiled with Numba.

Source: ``algebra/builtin/vector.c`` of OSQP at commit 1572ae0.  The loops
below are the C loops, statement for statement.  Numba is used without
``fastmath``: ``dotprod += a[i] * b[i]`` is one binary64 multiplication
followed by one binary64 addition, in index order.

``tests/test_compiled_vector_ops.py`` compares the results with the tensor
forms in ``torchOSQP`` bit for bit.  Only float64 vectors on the CPU use these
functions.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def dot_prod(a, b):
    dotprod = 0.0
    for i in range(a.size):
        dotprod += a[i] * b[i]
    return dotprod


@njit(cache=True)
def norm_inf(v):
    normval = 0.0
    for i in range(v.size):
        # c_absval(x) is (x < 0) ? -x : x
        if v[i] < 0:
            absval = -v[i]
        else:
            absval = v[i]
        if absval > normval:
            normval = absval
    return normval


@njit(cache=True)
def info_norms(Ax, Px, ATy, q, z, scaled, Dinv, Einv):
    """The seven infinity norms of ``compute_prim_res``, ``compute_dual_res``,
    ``compute_prim_tol`` and ``compute_dual_tol`` (``auxil.c``).

    Returns the norms of ``Ax - z``, ``q + Px + ATy``, ``Ax``, ``z``, ``Px``,
    ``ATy`` and ``q``, each as ``OSQPVectorf_norm_inf`` or, with ``scaled``, as
    ``OSQPVectorf_scaled_norm_inf`` with ``Einv`` (first, third, fourth) or
    ``Dinv`` (the others): ``c_absval(S[i] * v[i])`` and a strict ``>`` from
    +0.  ``Dinv`` and ``Einv`` are not read without ``scaled``.
    """

    primal = 0.0
    norm_ax = 0.0
    norm_z = 0.0
    for i in range(z.size):
        residual = Ax[i] - z[i]
        ax = Ax[i]
        zi = z[i]
        if scaled:
            residual = Einv[i] * residual
            ax = Einv[i] * ax
            zi = Einv[i] * zi
        if residual < 0:
            residual = -residual
        if residual > primal:
            primal = residual
        if ax < 0:
            ax = -ax
        if ax > norm_ax:
            norm_ax = ax
        if zi < 0:
            zi = -zi
        if zi > norm_z:
            norm_z = zi
    dual = 0.0
    norm_px = 0.0
    norm_aty = 0.0
    norm_q = 0.0
    for i in range(q.size):
        # dr = q; dr += Px; dr += ATy
        residual = (q[i] + Px[i]) + ATy[i]
        px = Px[i]
        aty = ATy[i]
        qi = q[i]
        if scaled:
            residual = Dinv[i] * residual
            px = Dinv[i] * px
            aty = Dinv[i] * aty
            qi = Dinv[i] * qi
        if residual < 0:
            residual = -residual
        if residual > dual:
            dual = residual
        if px < 0:
            px = -px
        if px > norm_px:
            norm_px = px
        if aty < 0:
            aty = -aty
        if aty > norm_aty:
            norm_aty = aty
        if qi < 0:
            qi = -qi
        if qi > norm_q:
            norm_q = qi
    return primal, dual, norm_ax, norm_z, norm_px, norm_aty, norm_q


@njit(cache=True)
def objective_terms(Px, q, x, y, l, u, infval, deadzone):
    """The sums of ``compute_obj_val_dual_gap``: x.Px, q.x and the two parts
    of SC(y).

    ``OSQPVectorf_dot_prod`` twice; then, entry by entry,
    ``OSQPVectorf_project_polar_reccone`` with ``infval``,
    ``OSQPVectorf_round_to_zero`` with ``deadzone`` and the two
    ``OSQPVectorf_dot_prod_signed`` sums (with ``u`` and the positive part,
    with ``l`` and the negative part).  The caller adds the two.
    """

    quad_term = dot_prod(Px, x)
    lin_term = dot_prod(q, x)
    positive_part = np.empty(y.size)
    negative_part = np.empty(y.size)
    for i in range(y.size):
        value = y[i]
        if u[i] > infval:
            if l[i] < -infval:
                value = 0.0
            elif not (value < 0.0):
                # c_min(y, 0.0) is (y < 0.0) ? y : 0.0
                value = 0.0
        elif l[i] < -infval:
            if not (value > 0.0):
                # c_max(y, 0.0) is (y > 0.0) ? y : 0.0
                value = 0.0
        if value < 0:
            absval = -value
        else:
            absval = value
        if absval < deadzone:
            value = 0.0
        if value > 0.0:
            positive = value
        else:
            positive = 0.0
        if value < 0.0:
            negative = value
        else:
            negative = 0.0
        positive_part[i] = positive
        negative_part[i] = negative
    # dotprod += a[i] * c_max(b[i], 0.) and dotprod += a[i] * c_min(b[i], 0.)
    upper = dot_prod(u, positive_part)
    lower = dot_prod(l, negative_part)
    return quad_term, lin_term, upper, lower
