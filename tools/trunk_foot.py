"""The snow plastered on a trunk ended in a straight line where the trunk leaves the snow. foot() lets it fray out over the lowest half
metre. Call it after Film(...) has built the scene; it only changes which material the lowest crust faces have."""
import math
import bpy
import numpy as np
from shared import noise as NS


def foot():
    """White crust on the lowest half metre of a trunk: a ragged lower edge that differs from tree to tree and from side to side."""
    from mathutils.kdtree import KDTree
    n = k = 0
    for me in bpy.data.meshes:
        if not me.name.endswith("_L0") or not len(me.materials): continue
        names = [m.name.split(".")[0] if m else "" for m in me.materials]
        if "Bark" not in names or "TreeSnow" not in names: continue
        B, S = names.index("Bark"), names.index("TreeSnow"); nf = len(me.polygons)
        co = np.empty(3 * len(me.vertices), np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        mat = np.empty(nf, np.int32); me.polygons.foreach_get("material_index", mat)
        vi = np.empty(3 * nf, np.int32); me.loops.foreach_get("vertex_index", vi); vi = vi.reshape(-1, 3); c = co[vi].mean(1)
        low = (c[:, 2] > -0.12) & (c[:, 2] < 0.75); near = np.hypot(c[:, 0], c[:, 1]) < 1.2
        bark = np.nonzero(low & near & (mat == B))[0]; snow = np.nonzero(low & near & (mat == S))[0]
        if not len(bark) or not len(snow): continue
        q = bark[c[bark, 2] < 0.0]; mid = np.median(c[q, :2], 0); r = 1.12 * np.percentile(np.hypot(*(c[q, :2] - mid).T), 90) + 0.02      # below the snow there is only trunk
        kd = KDTree(len(bark)); [kd.insert(c[i], int(i)) for i in bark]; kd.balance()
        sd = 7 + sum(map(ord, me.name)); hit = []
        for i in snow:
            if math.hypot(c[i, 0] - mid[0], c[i, 1] - mid[1]) > r + 0.03 * c[i, 2] or kd.find(c[i])[2] > 0.07: continue          # a pad on a branch
            x, y, z = map(float, c[i])
            h = 0.26 + 0.42 * NS.n3(x / 0.16, y / 0.16, 0.3 * z / 0.16, sd) + 0.20 * NS.n3(x / 0.05, y / 0.05, z / 0.09, sd + 1) + 0.10 * NS.n3(x / 0.017, y / 0.017, z / 0.022, sd + 2)
            if z < h: hit.append(i)
        if not hit: continue
        hit = np.array(hit); mat[hit] = B; me.polygons.foreach_set("material_index", mat)
        at = me.color_attributes["Col"]; col = np.empty(4 * len(at.data), np.float32); at.data.foreach_get("color", col); col = col.reshape(-1, 4)
        v = np.unique(vi[hit]); col[v] = (0.10, 0.45, 0.15, 1.0); at.data.foreach_set("color", col.ravel()); me.update(); n += 1; k += len(hit)
    print("[fix] foot of the trunks: %d trees, %d faces" % (n, k), flush=True)
