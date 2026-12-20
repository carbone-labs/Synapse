"""PyBullet kurulu değilken kullanılan küçük düzlemsel (x, y, yaw) fizik.

env.py'nin kullandığı PyBullet çağrılarının alt kümesini taklit eder; böylece oyun mantığı aynen env.py'den gelir.
Yaklaşıktır: devrilme/3D temas yok, pin sürtünmesi basit. Bununla eğitilen politika PyBullet'te
(ve gerçek robotta) doğrulanmadan güvenilir sayılmamalı.
"""
import math
import sys
import types

import numpy as np

DIRECT, GEOM_BOX, GEOM_CYLINDER, GEOM_MESH, WORLD_FRAME, ER_TINY_RENDERER = 2, 3, 4, 5, 1, 0
G = 9.81


def getQuaternionFromEuler(e):
    (sr, cr), (sp, cp), (sy, cy) = [(math.sin(a / 2), math.cos(a / 2)) for a in e]
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def getMatrixFromQuaternion(q):
    x, y, z, w = q
    return (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))


def getEulerFromQuaternion(q):
    m = getMatrixFromQuaternion(q)
    return (math.atan2(m[7], m[8]), math.asin(max(-1.0, min(1.0, -m[6]))), math.atan2(m[3], m[0]))


def _yaw_mul(dyaw, q):
    """Dünya z ekseni etrafında dyaw döndür."""
    s, c = math.sin(dyaw / 2), math.cos(dyaw / 2)
    x, y, z, w = q
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


class _Body:
    def __init__(self, mass, shape, pos, orn):
        self.mass, self.shape = mass, shape
        self.pos, self.orn = np.array(pos, float), tuple(orn)
        self.height = 2 * shape[1][2] if shape and shape[0] == GEOM_BOX else (shape[1][1] if shape else 0.0)
        self.vel, self.w = np.zeros(2), 0.0
        self.force, self.torque = np.zeros(2), 0.0
        self.mu = 0.5
        self.iz = 0.0
        self.reach = shape[1][1] / 2 + 0.01 if shape and shape[0] == GEOM_CYLINDER else 0.0  # pin yarı boyu
        if shape and shape[0] == GEOM_BOX:
            self.iz = mass / 3.0 * (shape[1][0] ** 2 + shape[1][1] ** 2)

    @property
    def orn(self):
        return self._orn

    @orn.setter
    def orn(self, q):
        self._orn = q
        self.yaw = getEulerFromQuaternion(q)[2]


def _push_out_of_box(pt, r, box):
    """Merkezi pt, yarıçapı r olan daireyi kutudan çıkaran (normal, derinlik); temas yoksa None."""
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    d = pt - box.pos[:2]
    q = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    h = np.array(box.shape[1][:2])
    near = np.clip(q, -h, h)
    diff = q - near
    dist = float(np.hypot(*diff))
    if dist > 1e-9:
        if dist >= r:
            return None
        n, depth = diff / dist, r - dist
    else:
        k = int(np.argmin(h - np.abs(q)))
        n = np.zeros(2)
        n[k] = 1.0 if q[k] >= 0 else -1.0
        depth = float(h[k] - abs(q[k])) + r
    return np.array([c * n[0] - s * n[1], s * n[0] + c * n[1]]), depth


def _box_corners(b):
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    hx, hy = b.shape[1][:2]
    return np.array([[c * x - s * y, s * x + c * y] for x, y in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]) + b.pos[:2]


def _box_box(a, b):
    """Ayırıcı eksen testi: a'yı b'den çıkaran (normal, derinlik) ya da None."""
    ca, cb = _box_corners(a), _box_corners(b)
    best = None
    for yaw in (a.yaw, a.yaw + math.pi / 2, b.yaw, b.yaw + math.pi / 2):
        n = np.array([math.cos(yaw), math.sin(yaw)])
        pa, pb = ca @ n, cb @ n
        for depth, sign in ((pb.max() - pa.min(), 1.0), (pa.max() - pb.min(), -1.0)):
            if depth <= 0:
                return None
            if best is None or depth < best[1]:
                best = (n * sign, float(depth))
    return best


class PlanarClient:
    def __init__(self, connection_mode=None):
        self.bodies, self.dt, self.contacts = [], 1 / 120, set()
        self.kinematic = set()  # kütlesiz ama dışarıdan taşınan cisimler (partner robot)

    # ---- kurulum
    def createCollisionShape(self, kind, halfExtents=None, radius=0.0, height=0.0, **_):
        return (kind, tuple(halfExtents) if halfExtents else (radius, height))

    def createMultiBody(self, mass=0, shape=-1, visual=-1, basePosition=(0, 0, 0), baseOrientation=(0, 0, 0, 1), **_):
        self.bodies.append(_Body(mass, None if shape == -1 else shape, basePosition, baseOrientation))
        return len(self.bodies) - 1

    def changeDynamics(self, body, link, lateralFriction=None, **_):
        if lateralFriction is not None:
            self.bodies[body].mu = lateralFriction

    def setTimeStep(self, dt):
        self.dt = dt

    def _noop(self, *a, **k):
        return 0

    createVisualShape = changeVisualShape = setGravity = setPhysicsEngineParameter = _noop
    setAdditionalSearchPath = disconnect = _noop

    # ---- durum
    def getDynamicsInfo(self, body, link):
        b = self.bodies[body]
        return (b.mass, b.mu, (b.iz, b.iz, b.iz))

    def getBasePositionAndOrientation(self, body):
        return tuple(self.bodies[body].pos), self.bodies[body].orn

    def resetBasePositionAndOrientation(self, body, pos, orn):
        self.bodies[body].pos, self.bodies[body].orn = np.array(pos, float), tuple(orn)
        if self.bodies[body].mass == 0:
            self.kinematic.add(body)

    def getBaseVelocity(self, body):
        b = self.bodies[body]
        return (b.vel[0], b.vel[1], 0.0), (0.0, 0.0, b.w)

    def resetBaseVelocity(self, body, lin, ang):
        self.bodies[body].vel, self.bodies[body].w = np.array(lin[:2], float), float(ang[2])

    def applyExternalForce(self, body, link, f, pos, frame):
        self.bodies[body].force += np.array(f[:2])

    def applyExternalTorque(self, body, link, t, frame):
        self.bodies[body].torque += t[2]

    def getContactPoints(self, a, b):
        return [1] if (min(a, b), max(a, b)) in self.contacts else []

    def rayTestBatch(self, starts, ends):
        """Işın yüksekliğini kesen kutu ve silindirlere çarpma; başlangıcı içeren cisim (robotun kendisi) sayılmaz."""
        S, E = np.array(starts, float), np.array(ends, float)
        frac, hit = np.ones(len(S)), np.full(len(S), -1)
        for i, b in enumerate(self.bodies):
            if not i or not b.shape or b.pos[0] > 5 or b.height <= S[0, 2] or (b.mass and b.shape[0] == GEOM_CYLINDER):
                continue
            c, s = math.cos(b.yaw), math.sin(b.yaw)
            R = np.array([[c, -s], [s, c]])
            o, d = (S[:, :2] - b.pos[:2]) @ R, (E - S)[:, :2] @ R
            if b.shape[0] == GEOM_BOX:
                h = np.array(b.shape[1][:2])
                d = np.where(np.abs(d) < 1e-9, 1e-9, d)
                t1, t2 = (-h - o) / d, (h - o) / d
                t0, t1 = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
                ok = (t0 <= t1) & (t0 > 0)
            else:
                A, B = (d * d).sum(1), (o * d).sum(1)
                disc = B * B - A * ((o * o).sum(1) - b.shape[1][0] ** 2)
                t0 = (-B - np.sqrt(np.maximum(disc, 0))) / A
                ok = (disc >= 0) & (t0 > 0)
            ok &= t0 < frac
            frac[ok], hit[ok] = t0[ok], i
        return [(int(i), -1, float(t), tuple(e), (0, 0, 0)) for i, t, e in zip(hit, frac, E)]

    # ---- simülasyon
    def stepSimulation(self):
        dt = self.dt
        self.contacts.clear()
        # 0. cisim zemindir; parktaki cisimler (50 m ötede) hesaba katılmaz
        act = [(i, b) for i, b in enumerate(self.bodies) if i and b.shape and b.pos[0] < 5]
        dyn = [(i, b) for i, b in act if b.mass > 0]
        static = [(i, b) for i, b in act if b.mass == 0]
        pins = [(i, b) for i, b in dyn if b.shape[0] == GEOM_CYLINDER]
        robots = [(i, b) for i, b in dyn if b.shape[0] == GEOM_BOX]
        for _, b in robots:
            b.vel = b.vel + b.force / b.mass * dt
            b.w += b.torque / b.iz * dt
        for _, b in pins:  # zemin sürtünmesi
            if not (b.vel[0] or b.vel[1] or b.w):
                continue
            sp = float(np.hypot(*b.vel))
            b.vel = b.vel * (max(0.0, sp - b.mu * 0.5 * G * dt) / sp if sp > 1e-9 else 0.0)
            b.w = b.w * max(0.0, 1 - 6 * dt) if abs(b.w) > 0.01 else 0.0
        for _, b in dyn:
            if not (b.mass > 1 or b.vel[0] or b.vel[1] or b.w):
                continue
            b.force, b.torque = np.zeros(2), 0.0
            b.pos[:2] += b.vel * dt
            if b.w:
                b.orn = _yaw_mul(b.w * dt, b.orn)
        movers = [(j, o, math.cos(o.yaw), math.sin(o.yaw)) for j, o in robots + static]
        for i, r in robots:
            for j, o, c, s in movers:
                if o.mass:
                    continue
                dx, dy = float(r.pos[0] - o.pos[0]), float(r.pos[1] - o.pos[1])
                hx, hy = o.shape[1][:2] if o.shape[0] == GEOM_BOX else (o.shape[1][0],) * 2
                reach = math.hypot(*r.shape[1][:2])
                if abs(c * dx + s * dy) > hx + reach or abs(c * dy - s * dx) > hy + reach:
                    continue
                if o.shape[0] == GEOM_BOX:
                    hit = _box_box(r, o)
                else:
                    hit = _push_out_of_box(o.pos[:2], o.shape[1][0], r)
                    hit = hit and (-hit[0], hit[1])
                if hit:
                    n, depth = hit
                    r.pos[:2] += n * depth
                    r.vel = r.vel - min(0.0, float(r.vel @ n)) * n
                    self.contacts.add((min(i, j), max(i, j)))
        # ucuz ön eleme: yalnızca yakındaki çiftler; duran pin'i sabit cisimlere karşı tekrar test etme
        for i, b in pins:
            moving = bool(b.vel[0] or b.vel[1] or b.w)
            for j, o, c, s in movers:
                if not moving and o.mass == 0 and j not in self.kinematic:
                    continue
                dx, dy = float(b.pos[0] - o.pos[0]), float(b.pos[1] - o.pos[1])
                hx, hy = o.shape[1][:2] if o.shape[0] == GEOM_BOX else (o.shape[1][0],) * 2
                if abs(c * dx + s * dy) < hx + b.reach and abs(c * dy - s * dx) < hy + b.reach:
                    self._pin_vs(i, b, j, o)
                    moving = moving or bool(b.vel[0] or b.vel[1])
        flat = [(b, float(b.pos[0]), float(b.pos[1]), bool(b.vel[0] or b.vel[1] or b.w)) for _, b in pins]
        for k, (a, ax, ay, am) in enumerate(flat):
            for b, bx, by, bm in flat[k + 1:]:
                if (am or bm) and abs(ax - bx) < 0.2 and abs(ay - by) < 0.2:
                    self._pin_pin(a, b)
        # robotla duvar arasında sıkışan pin duvarın içine/dışına itilmesin
        lim = min((max(abs(o.pos[:2])) - min(o.shape[1][:2]) for _, o in static
                   if o.shape[0] == GEOM_BOX and max(o.shape[1][:2]) > 1), default=math.inf)
        for _, b, *_ in pins:
            if max(abs(b.pos[0]), abs(b.pos[1])) > lim - b.reach:
                rad, offs = self._circles(b)
                ext = np.max(np.abs(offs), axis=0) + rad
                b.pos[:2] = np.clip(b.pos[:2], ext - lim, lim - ext)

    @staticmethod
    def _circles(b):
        """Yatan pin üç daire, dik pin tek daire olarak ele alınır."""
        r, length = b.shape[1]
        m = getMatrixFromQuaternion(b.orn)
        ax = np.array([m[2], m[5]]) * (length / 2 - r)
        return r, ([ax * k for k in (-1, 0, 1)] if np.hypot(*ax) > 0.01 else [np.zeros(2)])

    def _pin_vs(self, i, b, j, o):
        r, offs = self._circles(b)
        best = None
        for off in offs:
            pt = b.pos[:2] + off
            if o.shape[0] == GEOM_BOX:
                hit = _push_out_of_box(pt, r, o)
            else:
                d = pt - o.pos[:2]
                dist = max(float(np.hypot(*d)), 1e-6)
                hit = (d / dist, r + o.shape[1][0] - dist) if dist < r + o.shape[1][0] else None
            if hit and (best is None or hit[1] > best[1]):
                best = (hit[0], hit[1], off)
        if not best:
            return
        n, depth, off = best
        b.pos[:2] += n * depth
        rel = b.pos[:2] + off - o.pos[:2]
        vo = o.vel + o.w * np.array([-rel[1], rel[0]])
        dv = float((vo - b.vel) @ n)
        if dv > 0:
            b.vel = b.vel + dv * n
            b.w = max(-15.0, min(15.0, b.w + 60.0 * dv * float(off[0] * n[1] - off[1] * n[0])))
        self.contacts.add((min(i, j), max(i, j)))

    def _pin_pin(self, a, b):
        ra, oa = self._circles(a)
        rb, ob = self._circles(b)
        best = None
        for p in oa:
            for q in ob:
                d = (a.pos[:2] + p) - (b.pos[:2] + q)
                dist = max(float(np.hypot(*d)), 1e-6)
                if dist < ra + rb and (best is None or dist < best[1]):
                    best = (d / dist, dist)
        if best:
            n, dist = best
            a.pos[:2] += n * (ra + rb - dist) / 2
            b.pos[:2] -= n * (ra + rb - dist) / 2
            dv = float((b.vel - a.vel) @ n)
            if dv > 0:
                a.vel = a.vel + n * dv / 2
                b.vel = b.vel - n * dv / 2


def ensure():
    """Varsa gerçek PyBullet'i, yoksa bu modülü etkinleştir. Kullanılan fiziğin adını döndürür."""
    try:
        import pybullet
        if pybullet is not sys.modules.get(__name__):
            return "PyBullet"
    except ImportError:
        install()
    return "basit 2D (pybullet kurulu değil)"


def install():
    """Bu modülü `pybullet` adıyla kaydet (vex_override_env import edilmeden ÖNCE çağrılmalı)."""
    sys.modules["pybullet"] = sys.modules[__name__]
    data = types.ModuleType("pybullet_data")
    data.getDataPath = lambda: ""
    utils = types.ModuleType("pybullet_utils")
    utils.bullet_client = types.SimpleNamespace(BulletClient=PlanarClient)
    sys.modules["pybullet_data"], sys.modules["pybullet_utils"] = data, utils
