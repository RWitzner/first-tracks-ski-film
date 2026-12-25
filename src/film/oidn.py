"""Minimal ctypes binding to the Open Image Denoise library that ships with Blender (works in or outside Blender)."""
import ctypes as ct
import glob
import os
import sys
import numpy as np

_lib = None
_dev = None


def library():
    """The denoiser that comes with Blender. Outside Blender, point BLENDER at its program file."""
    exe = os.environ.get("BLENDER", "")
    try:
        import bpy
        exe = bpy.app.binary_path or exe
    except ImportError:
        pass
    d = os.path.dirname(os.path.realpath(exe))
    for q in ("blender.shared/OpenImageDenoise.dll", "lib/libOpenImageDenoise.so.2", "../Resources/lib/libOpenImageDenoise*.dylib"):
        f = sorted(glob.glob(os.path.join(d, q)))
        if f:
            return f[0]
    raise FileNotFoundError("Open Image Denoise was not found beside Blender (%s)" % (exe or "set BLENDER"))


def _load():
    global _lib, _dev
    if _lib:
        return
    p = library()
    if os.name == "nt":
        os.add_dll_directory(os.path.dirname(p))
    _lib = ct.CDLL(p)
    L = _lib
    L.oidnNewDevice.restype = ct.c_void_p; L.oidnNewDevice.argtypes = [ct.c_int]
    for n in ("oidnCommitDevice", "oidnCommitFilter", "oidnExecuteFilter", "oidnReleaseFilter", "oidnReleaseBuffer"):
        getattr(L, n).argtypes = [ct.c_void_p]; getattr(L, n).restype = None
    L.oidnNewFilter.restype = ct.c_void_p; L.oidnNewFilter.argtypes = [ct.c_void_p, ct.c_char_p]
    L.oidnNewBuffer.restype = ct.c_void_p; L.oidnNewBuffer.argtypes = [ct.c_void_p, ct.c_size_t]
    L.oidnWriteBuffer.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_void_p]; L.oidnWriteBuffer.restype = None
    L.oidnReadBuffer.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_void_p]; L.oidnReadBuffer.restype = None
    L.oidnSetFilterImage.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p, ct.c_int] + [ct.c_size_t] * 5; L.oidnSetFilterImage.restype = None
    L.oidnSetFilterBool.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_bool]; L.oidnSetFilterBool.restype = None
    L.oidnSetFilterInt.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int]; L.oidnSetFilterInt.restype = None
    L.oidnGetDeviceError.argtypes = [ct.c_void_p, ct.POINTER(ct.c_char_p)]; L.oidnGetDeviceError.restype = ct.c_int
    for kind in (3, 0):         # CUDA first, then whatever works
        _dev = L.oidnNewDevice(kind)
        if _dev:
            L.oidnCommitDevice(_dev)
            if _err() is None:
                break


def _err():
    m = ct.c_char_p()
    e = _lib.oidnGetDeviceError(_dev, ct.byref(m))
    return None if e == 0 else (e, m.value)


def denoise(colors, albedo=None, normal=None, prefilter=True, quality=6):
    """Denoise a list of HDR (h, w, 3) images that share the same auxiliary images. Returns a list."""
    _load()
    L = _lib
    h, w, _ = colors[0].shape
    nb = h * w * 12

    def buf(a):
        b = L.oidnNewBuffer(_dev, nb)
        if a is not None:
            a = np.ascontiguousarray(a, np.float32)
            L.oidnWriteBuffer(b, 0, nb, a.ctypes.data)
        return b

    def run(col, out, name=b"color", aux=(), hdr=False, clean=False):
        f = L.oidnNewFilter(_dev, b"RT")
        L.oidnSetFilterImage(f, name, col, 3, w, h, 0, 0, 0)
        for n, b in aux:
            L.oidnSetFilterImage(f, n, b, 3, w, h, 0, 0, 0)
        L.oidnSetFilterImage(f, b"output", out, 3, w, h, 0, 0, 0)
        if hdr:
            L.oidnSetFilterBool(f, b"hdr", True)
        if clean:
            L.oidnSetFilterBool(f, b"cleanAux", True)
        L.oidnSetFilterInt(f, b"quality", quality)
        L.oidnCommitFilter(f); L.oidnExecuteFilter(f)
        e = _err()
        L.oidnReleaseFilter(f)
        if e:
            raise RuntimeError(e)
    bufs, aux = [], []
    for n, a in ((b"albedo", albedo), (b"normal", normal)):
        if a is not None:
            b = buf(a); bufs.append(b)
            if prefilter:
                run(b, b, name=n)
            aux.append((n, b))
    res = []
    for c in colors:
        b = buf(c); o = buf(None)
        run(b, o, aux=aux, hdr=True, clean=prefilter and bool(aux))
        r = np.empty((h, w, 3), np.float32); L.oidnReadBuffer(o, 0, nb, r.ctypes.data)
        res.append(r); L.oidnReleaseBuffer(b); L.oidnReleaseBuffer(o)
    for b in bufs:
        L.oidnReleaseBuffer(b)
    return res


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    a = np.ones((1080, 1920, 3), np.float32) * 0.5
    n = a + rng.normal(0, 0.2, a.shape).astype(np.float32)
    denoise([n]); t = time.time(); r = denoise([n, n], a, a)[0]; print("std in", n.std(), "out", r.std(), "time", time.time() - t)
