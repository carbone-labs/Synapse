"""AXON-Studio.html içindeki gömülü CAD'i MuJoCo'nun okuyacağı STL + layout.json'a çevirir (bir kez çalıştırılır).

  python -m vex3d.import_axon <AXON-Team klasörü>/outputs/AXON-Studio.html

Yalnızca veri okur; HTML içindeki hiçbir kod çalıştırılmaz. Birimler mm -> m, robot çerçevesi: x sağ, y ileri, z yukarı.
"""
import base64
import json
import os
import struct
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
HEAD_PARTS = range(1159, 1289)          # AXON mech.js: kıskaçla birlikte dönen kafa parçaları
MOVING = {"rear": "mid", "upper": "mid", "mid": "mid", "short": "mid", "tip": "carriage", "head": "carriage"}


def obj_after(s, key, start=0):
    i = s.index(key, start) + len(key)
    return json.JSONDecoder().raw_decode(s, i)[0]


def arr(b64, kind):
    return np.frombuffer(base64.b64decode(b64), kind).reshape(-1, 3)


def decimate(tris, cell):
    """Köşe kümeleme: cell (m) ızgarasına yapıştır, çöken üçgenleri at."""
    q = np.round(tris / cell).astype(np.int64)
    ok = ((q[:, 0] != q[:, 1]).any(1) & (q[:, 1] != q[:, 2]).any(1) & (q[:, 0] != q[:, 2]).any(1))
    q = q[ok]
    key = np.sort(q[..., 0] * 1_000_003 ** 2 + q[..., 1] * 1_000_003 + q[..., 2], axis=1)
    _, first = np.unique(key, axis=0, return_index=True)
    return q[np.sort(first)] * cell


def save_stl(name, tris, cell):
    for _ in range(12):                 # MuJoCo sınırının çok altında kal
        t = decimate(tris, cell)
        if len(t) <= 40_000:
            break
        cell *= 1.25
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, t
    with open(os.path.join(OUT, name + ".stl"), "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(t)) + rec.tobytes())
    print(f"{name:18s} {len(tris):>8} -> {len(t):>6} üçgen  min {t.min((0, 1)).round(3)}  max {t.max((0, 1)).round(3)}")


def main(path):
    s = open(path, encoding="utf-8", errors="replace").read()
    c0 = s.index("const config=")
    cfg = obj_after(s, "const config=")
    tree = obj_after(s, ",tree=", c0)
    geom = obj_after(s, "geometry=", s.index(",tree=", c0))
    joint_of = {i: j for j, jt in enumerate(cfg["joints"]) for i in jt["ids"]}
    center, groups = np.array(cfg["center"]), {}
    for i, n in enumerate(tree):
        if not n["part"] or i in cfg["skip"]:
            continue
        v, f = geom[n["part"]]
        v, f = arr(v, "<f4").astype(float), arr(f, "<u4")
        m = np.array(n["matrix"], float)
        rows = np.array([m[0], -m[2], m[1]])
        w = (v @ rows[:, :3].T + rows[:, 3] - center) * 1e-3
        j = joint_of.get(i, -1)
        t = cfg["joints"][j]["type"] if j >= 0 else ""
        if i in HEAD_PARTS and j == 17 or j == 34:
            g = "head"
        elif j in (4, 5):
            g = f"claw{j}"
        elif j in (32, 33):
            g = "rollers"
        elif 0 <= j <= 3:
            g = f"wheel{j}"
        else:
            g = MOVING.get(t, "bars" if t == "base" else "chassis")
        groups.setdefault(g, []).append(w[f])
    os.makedirs(os.path.join(OUT, "lo"), exist_ok=True)
    for g, l in groups.items():
        tris = np.concatenate(l)
        save_stl(g, tris, 0.002)
        # Group 4 is used only for the transparent robots in video.py.
        save_stl(os.path.join("lo", g), tris, 0.008)

    off = obj_after(s, "const official=")
    rows = [r for r in off["rows"]]
    pieces = {}
    for k, color, mat, pid in rows:
        M = np.array(mat).reshape(3, 4)
        shape = off["shapes"][str(k)]
        v, f = (shape[1] or shape[0])
        t = ((arr(v, "<f4") @ M[:, :3].T + M[:, 3]) * 1e-3)[arr(f, "<u4")]
        if pid < 0:
            name = "field_tile" if k in (32,) else "field_clear" if k in (21, 22) else "field"
            groups2.setdefault(f"{name}_{color:06x}", []).append(t)
        else:
            pieces.setdefault(str(pid), []).append((k, t))
    for g, l in groups2.items():
        save_stl(g, np.concatenate(l), 0.003)
    kind = {59: "B", 60: "R", 65: "Y", 62: "clear", 63: "dark"}
    items, done = [], set()
    for pid, (p, is_pin) in off["items"].items():
        if max(abs(p[0]), abs(p[1])) > 1784:
            continue
        p = np.array(p) * 1e-3
        halves = []
        for k, t in pieces[pid]:
            c = (t.min((0, 1)) + t.max((0, 1))) / 2 - p
            halves.append((kind[k], c))
        ax = halves[0][1] - halves[1][1]
        ax /= np.linalg.norm(ax)
        items.append(dict(id=pid, kind="pin" if is_pin else "cup", pos=p.round(4).tolist(),
                          halves=[h[0] for h in halves], axis=ax.round(3).tolist()))   # axis: 2. yarımdan 1.'ye
        up = abs(ax[2]) > 0.9
        for k, t in pieces[pid]:
            if up and kind[k] not in done:      # tek yarımın yerel mesh'i: +z yönünde
                done.add(kind[k])
                tl = t - p
                if (tl.min((0, 1)) + tl.max((0, 1)))[2] < 0:
                    tl = tl * [1, -1, -1]
                save_stl("half_" + kind[k], tl, 0.002)
    masses = obj_after(s, "const massMap=")
    lay = dict(items=items, goals=(np.array(off["goals"]) * 1e-3).round(4).tolist(),
               mass_map=masses, pivots=[j["pivot"] for j in cfg["joints"]], span=cfg["span"], center=cfg["center"])
    json.dump(lay, open(os.path.join(OUT, "layout.json"), "w"), indent=1)
    print(len(items), "parça,", len(lay["goals"]), "goal")


groups2 = {}
if __name__ == "__main__":
    main(sys.argv[1])
