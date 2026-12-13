"""CUDA kernels compiled at run time for the float64 GPU path.

A kernel is used where a sequence of PyTorch operations would be many small
launches.  Each kernel repeats the operations of the C loop it stands for, with
every product, sum and difference rounded on its own (``__dmul_rn``,
``__dadd_rn``, ``__dsub_rn``; NVRTC runs with ``--fmad=false``), so that no
multiply-add is fused and the results are the bits of the C loops.

The source is compiled with the NVRTC library that ships with PyTorch and the
kernels are launched through the CUDA driver.  ``functions`` returns ``None``
when either library is not found or the compilation fails; callers then keep
their tensor operations.
"""

from __future__ import annotations

import ctypes as ct
import sys
from pathlib import Path

import torch

# (device index, source) -> ({name: function}, launch), or None when not available.
_COMPILED = {}
# (device index, source) -> the PTX text NVRTC produced, kept for inspection.
_PTX = {}


def ptx(device, source):
    """The PTX of a compiled source, or ``None`` when it was not compiled."""

    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _PTX.get((index, source))


def _libraries():
    """The NVRTC library of this PyTorch and the CUDA driver."""

    torch_lib = Path(torch.__file__).parent / "lib"
    if sys.platform == "win32":
        candidates = sorted(torch_lib.glob("nvrtc64_*.dll"))
        candidates = [p for p in candidates if ".alt." not in p.name]
        load, driver = ct.WinDLL, "nvcuda.dll"
    else:
        packages = Path(torch.__file__).parent.parent / "nvidia"
        candidates = sorted(torch_lib.glob("libnvrtc.so*")) + sorted(packages.glob("**/libnvrtc.so*"))
        # The NVRTC of the CUDA version PyTorch was built with comes first.
        major = (torch.version.cuda or "").split(".")[0]
        candidates.sort(key=lambda path: not path.name.endswith(f".so.{major}"))
        load, driver = ct.CDLL, "libcuda.so.1"
    if not candidates:
        raise OSError("NVRTC library not found")
    if sys.platform != "win32":
        # NVRTC opens its builtins library by name at the first compilation.
        # The directory of a pip package is not on the loader path, so the
        # library next to it is loaded first.
        for builtins in sorted(candidates[0].parent.glob("libnvrtc-builtins.so*")):
            ct.CDLL(str(builtins), mode=ct.RTLD_GLOBAL)
    return load(str(candidates[0])), load(driver)


def _checked(library, name, types):
    function = getattr(library, name)
    function.argtypes = types
    function.restype = ct.c_int

    def call(*args):
        code = function(*args)
        if code:
            raise RuntimeError(f"{name} returned {code}")

    return call


def _compile(device, source, names):
    p, s = ct.c_void_p, ct.c_char_p
    with torch.cuda.device(device):
        # Makes the context of the device current on this thread.
        torch.empty(1, device=device)
        nvrtc, driver = _libraries()
        program = p()
        _checked(nvrtc, "nvrtcCreateProgram", [ct.POINTER(p), s, s, ct.c_int, p, p])(
            ct.byref(program), source.encode(), b"pygranso_kernels.cu", 0, None, None
        )
        major, minor = torch.cuda.get_device_capability(device)
        options = (s * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
        try:
            _checked(nvrtc, "nvrtcCompileProgram", [p, ct.c_int, ct.POINTER(s)])(program, 2, options)
            size = ct.c_size_t()
            _checked(nvrtc, "nvrtcGetPTXSize", [p, ct.POINTER(ct.c_size_t)])(program, ct.byref(size))
            ptx = ct.create_string_buffer(size.value)
            _checked(nvrtc, "nvrtcGetPTX", [p, p])(program, ptx)
        finally:
            _checked(nvrtc, "nvrtcDestroyProgram", [ct.POINTER(p)])(ct.byref(program))
        _PTX[(device.index, source)] = ptx.value.decode(errors="replace")
        module = p()
        _checked(driver, "cuModuleLoadData", [ct.POINTER(p), p])(ct.byref(module), ptx)
        get_function = _checked(driver, "cuModuleGetFunction", [ct.POINTER(p), p, s])
        found = {}
        for name in names:
            found[name] = p()
            get_function(ct.byref(found[name]), module, name.encode())
        launch = driver.cuLaunchKernel
        launch.argtypes = [p, *([ct.c_uint] * 7), p, ct.POINTER(p), p]
        launch.restype = ct.c_int
        return found, launch


def functions(device, source, names):
    """``({name: function}, launch)`` for a CUDA device, or ``None``."""

    device = torch.device(device)
    if device.type != "cuda":
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, source)
    if key not in _COMPILED:
        try:
            _COMPILED[key] = _compile(torch.device("cuda", index), source, names)
        except (OSError, RuntimeError, AttributeError):
            _COMPILED[key] = None
    return _COMPILED[key]


def arguments(*values):
    """Kernel arguments from integers, floats (passed as ``double``) and
    tensors (``None`` is a null pointer).

    Returns the objects that must stay alive until the launch, and the array
    of their addresses.
    """

    held = tuple(
        ct.c_longlong(v) if isinstance(v, int)
        else ct.c_double(v) if isinstance(v, float)
        else ct.c_void_p(0 if v is None else v.data_ptr())
        for v in values
    )
    return held, (ct.c_void_p * len(held))(*(ct.addressof(v) for v in held))
