"""Read a multilayer EXR from the scene, denoise the sun and sky layers, return plain arrays."""
import numpy as np


def read(path):
    import OpenImageIO as oiio
    b = oiio.ImageBuf(path); d = {}
    for i in range(b.nsubimages):
        s = oiio.ImageBuf(path, i, 0); names = s.spec().channelnames
        d[names[0].rsplit(".", 1)[0].split(".", 1)[-1]] = s.get_pixels(oiio.FLOAT)
    return dict(sun=d["Combined_sun"], sky=d["Combined_sky"], depth=d["Depth"][..., 0], dist=d["Mist"][..., 0] * 1.0e5, albedo=d["Denoising Albedo"],
                normal=d["Denoising Normal"], snow=d["snow"][..., 0])


def load(path, denoise=True):
    d = read(path)
    if denoise:
        from film import oidn
        d["sun"], d["sky"] = oidn.denoise([d["sun"], d["sky"]], d["albedo"], d["normal"])
    return d


def save(path, d):
    """Compact layers: half floats for light, floats for distances. Written next to the target and renamed, so a file is always whole."""
    import os
    import OpenImageIO as oiio
    h, w = d["depth"].shape; tmp = path + ".part.exr"
    specs, bufs = [], []
    for name, key, typ, cmp_ in (("sun", "sun", oiio.HALF, "dwaa:25"), ("sky", "sky", oiio.HALF, "dwaa:25"), ("depth", "depth", oiio.FLOAT, "zips"), ("dist", "dist", oiio.FLOAT, "zips"), ("snow", "snow", oiio.HALF, "zips")):
        a = np.asarray(d[key], np.float32); a = a[..., None] if a.ndim == 2 else a
        sp = oiio.ImageSpec(w, h, a.shape[2], typ); sp.channelnames = tuple("RGB" if a.shape[2] == 3 else "Y"); sp.attribute("compression", cmp_); sp.attribute("name", name); sp.attribute("oiio:subimagename", name)
        specs.append(sp); bufs.append(np.ascontiguousarray(a))
    o = oiio.ImageOutput.create(tmp); o.open(tmp, tuple(specs))
    for i, a in enumerate(bufs):
        if i:
            o.open(tmp, specs[i], "AppendSubimage")
        o.write_image(a)
    o.close(); os.replace(tmp, path)


def load_saved(path):
    import OpenImageIO as oiio
    b = oiio.ImageBuf(path); d = {}
    for i, k in zip(range(b.nsubimages), ("sun", "sky", "depth", "dist", "snow")):
        a = oiio.ImageBuf(path, i, 0).get_pixels(oiio.FLOAT); d[k] = a if a.shape[2] == 3 else a[..., 0]
    return d
