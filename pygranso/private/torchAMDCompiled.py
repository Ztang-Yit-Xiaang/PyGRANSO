"""The AMD ordering of ``torchAMD`` compiled by Numba.  Integers only.

The functions compiled here are the source text of ``torchAMD`` itself
(``amd_valid``, ``amd_aat``, ``amd_1``, ``amd_2``, ``amd_postorder``,
``amd_post_tree`` and their two helpers), taken with ``inspect.getsource``, so
that there is one statement of the algorithm.  The text is changed in four
places, each checked to occur exactly as expected:

  * the work arrays of ``amd_1`` are NumPy arrays instead of lists;
  * ``amd_1`` and ``amd_2`` lose the diagnostic ``stats`` argument, and
    ``amd_2`` takes ``alpha`` and ``aggressive`` without defaults;
  * ``& _UINT_MASK`` is removed.  It reduces a Python integer to 64 unsigned
    bits.  The values it is applied to are sums of indices and a stored hash,
    which are not negative and stay below 2**63 for the orders accepted here
    (``n`` below 2**31), so the mask changes nothing.

The permutation must be the one of the Python functions; the tests compare
them.  Numba is optional: without it this module cannot be imported and
``torchAMD.amd_order`` runs its Python functions.

Compiling these functions takes several seconds.  Numba keeps compiled code on
disk only for functions that come from a file, so the changed text is written
to a module in the user's cache folder (``PYGRANSO_COMPILED_DIR``, or
``~/.cache/pygranso``), named by a hash of its content, and imported from
there.  A later process then loads the compiled code instead of compiling.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import sys
from pathlib import Path

import numba
import numpy as np

from pygranso.private import torchAMD as source

_ORDER_LIMIT = 2**31 - 1
_NAMES = ("_flip", "_clear_flag", "amd_valid", "amd_aat", "amd_post_tree",
          "amd_postorder", "amd_2", "amd_1")  # callees before callers
_CONSTANTS = ("EMPTY", "AMD_OK", "AMD_INVALID", "AMD_OK_BUT_JUMBLED", "AMD_INT_MAX",
              "AMD_DEFAULT_DENSE", "AMD_DEFAULT_AGGRESSIVE")
_NEWLINE = chr(10)


def _replace(text, old, new, count):
    if text.count(old) != count:
        raise ImportError(f"torchAMD changed: expected {count} of {old!r}")
    return text.replace(old, new)


def generated_source():
    """The text that is compiled: the constants and the eight functions."""

    text = {name: inspect.getsource(getattr(source, name)) for name in _NAMES}
    lines = _NEWLINE.join

    amd_2 = text["amd_2"]
    amd_2 = _replace(
        amd_2,
        lines(("          alpha=AMD_DEFAULT_DENSE, aggressive=AMD_DEFAULT_AGGRESSIVE,",
               "          stats=None):", "")),
        lines(("          alpha, aggressive):", "")), 1,
    )
    amd_2 = _replace(amd_2, " & _UINT_MASK", "", 4)
    amd_2 = _replace(
        amd_2,
        lines(("    if stats is not None:",
               "        # integer counterparts of Info [AMD_NDENSE] and Info [AMD_NCMPA]",
               '        stats["ndense"] = ndense',
               '        stats["ncmpa"] = ncmpa', "")),
        "", 1,
    )
    text["amd_2"] = amd_2

    amd_1 = text["amd_1"]
    amd_1 = _replace(amd_1, "def amd_1(n, Ap, Ai, P, Pinv, Len, slen, stats=None):",
                     "def amd_1(n, Ap, Ai, P, Pinv, Len, slen):", 1)
    amd_1 = _replace(amd_1, " = [0] * n" + _NEWLINE, " = np.zeros(n, np.int64)" + _NEWLINE, 6)
    amd_1 = _replace(amd_1, "    Iw = [0] * iwlen" + _NEWLINE, "    Iw = np.zeros(iwlen, np.int64)" + _NEWLINE, 1)
    amd_1 = _replace(
        amd_1,
        "          Nv, Pinv, P, Head, Elen, Degree, W, stats=stats)",
        "          Nv, Pinv, P, Head, Elen, Degree, W, AMD_DEFAULT_DENSE, AMD_DEFAULT_AGGRESSIVE)", 1,
    )
    text["amd_1"] = amd_1

    header = [
        '"""Generated from pygranso/private/torchAMD.py by torchAMDCompiled.  Do not edit."""',
        "import math", "", "import numpy as np", "from numba import njit", "",
    ]
    header += [f"{name} = {getattr(source, name)!r}" for name in _CONSTANTS]
    parts = [lines(header)]
    for name in _NAMES:
        parts.append(lines(("", "", "@njit(cache=True)", text[name].rstrip(_NEWLINE))))
    return "".join(parts) + _NEWLINE


def _build():
    generated = generated_source()
    digest = hashlib.sha256((generated + numba.__version__).encode()).hexdigest()[:16]
    module_name = f"_pygranso_amd_{digest}"
    try:
        folder = Path(os.environ.get("PYGRANSO_COMPILED_DIR") or Path.home() / ".cache" / "pygranso")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{module_name}.py"
        # Only a file with exactly this text is imported.
        if not path.is_file() or path.read_bytes() != generated.encode("utf-8"):
            path.write_bytes(generated.encode("utf-8"))
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return {name: getattr(module, name) for name in _NAMES}
    except OSError:
        # No folder to write to: compile in memory, in every process.
        namespace = {}
        in_memory = generated.replace("@njit(cache=True)", "@njit")
        exec(compile(in_memory, "<torchAMD, compiled>", "exec"), namespace)
        return namespace


_COMPILED = _build()


def amd_order(n, Ap, Ai):
    """``torchAMD.amd_order`` without ``stats``: ``(status, perm)``.

    Returns ``None`` for the cases left to the Python functions: an order of
    2**31 - 1 or more, and a matrix with unsorted or duplicate entries.
    """

    if n >= _ORDER_LIMIT:
        return None
    Ap = np.ascontiguousarray(Ap, dtype=np.int64)
    Ai = np.ascontiguousarray(Ai, dtype=np.int64)
    nz = int(Ap[n])
    if nz < 0:
        return source.AMD_INVALID, None
    if n >= source._SIZE_T_MAX // source._SIZEOF_INT or nz >= source._SIZE_T_MAX // source._SIZEOF_INT:
        return source.AMD_OUT_OF_MEMORY, None
    status = int(_COMPILED["amd_valid"](n, n, Ap, Ai))
    if status == source.AMD_INVALID:
        return source.AMD_INVALID, None
    if status == source.AMD_OK_BUT_JUMBLED:
        return None
    Len = np.zeros(n, np.int64)
    Pinv = np.zeros(n, np.int64)
    P = np.zeros(n, np.int64)
    nzaat = int(_COMPILED["amd_aat"](n, Ap, Ai, Len, P))
    # the size check of amd_order, with its statements
    size_max = source._SIZE_T_MAX
    slen = nzaat
    ok = ((slen + nzaat // 5) & size_max) >= slen
    slen = (slen + nzaat // 5) & size_max
    i = 0
    while ok and i < 7:
        ok = ((slen + n) & size_max) > slen
        slen = (slen + n) & size_max
        i += 1
    ok = ok and (slen < size_max // source._SIZEOF_INT)
    ok = ok and (slen < source.AMD_INT_MAX)
    if not ok:
        return source.AMD_OUT_OF_MEMORY, None
    _COMPILED["amd_1"](n, Ap, Ai, P, Pinv, Len, slen)
    return status, P.tolist()
