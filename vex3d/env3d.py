"""VEX Override 3D ortamı (MuJoCo).

Gerçek 3D fizik : robot gövdesi (6 serbestlik, devrilebilir), kaldırma, kafa dikleştirme, çarpışmalar, yerdeki parçalar.
Lastik modeli   : AXON motor eğrisi (200 dev/dk, 36:48 dişli, taraf başına 14 N) + yanal kayma sınırı.
Kurallı (yaklaşık): rulo intake, kavrama, goal'e oturma ve toggle teması; eşikler AXON mech.js'ten (14 mm, 38 mm/s, 0.12 s).

Parça ARKADAN alınır (tek parça taşınır), kafa dikleşir, ÖNDEN bırakılır.
Aksiyon (6): ileri, dönüş (+ sola), rulo, kaldırma hızı, kafa hızı, bırak.
"""
import heapq
import json
import math
import os

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .model import ASSETS, CLAW, GOAL_NAMES, HINGE, RGBA, TOGGLES, WHEELS, Z0, Config3D, axis_quat, build_xml

RED, NEUTRAL, BLUE = 1, 0, -1
WALL = 1.785
WEDGE = {"neu_left": "left", "red_left": "left", "neu_bottom": "bottom", "red_bottom": "bottom",
         "neu_top": "top", "blue_top": "top", "neu_right": "right", "blue_right": "right"}
HOLD_Q = {False: (.70711, -.70711, 0, 0), True: (.70711, .70711, 0, 0)}    # kıskaçta parça yönü (flip?)


class RouteField:
    """Robot merkezinin bir toggle'a, goal'lerin etrafından dolaşan en kısa yol uzunluğu (ızgara + Dijkstra)."""
    STEP, LO = .04, -1.8

    def __init__(self, blocks, toggle):
        n = self.n = int(round(3.6 / self.STEP)) + 1
        ax = self.LO + self.STEP * np.arange(n)
        X, Y = np.meshgrid(ax, ax, indexing="ij")
        # goal yakını ve saha çizgisi yasak değil, pahalı: alan her yerde tanımlı ve türevi dışarı doğru
        cost = np.ones((n, n))
        for p, clearance in blocks:         # goal'ler ve yerde dizili parçalar
            cost += 6.0 * (np.hypot(X - p[0], Y - p[1]) < clearance)
        cost += 6.0 * (X + Y > -.28)
        t = np.array(TOGGLES[toggle])
        src = (X * t[0] + Y * t[1] > 1.50) & (np.abs(-X * t[1] + Y * t[0]) < .25)
        D, heap = np.where(src, 0.0, np.inf), [(0.0, int(i), int(j)) for i, j in zip(*np.nonzero(src))]
        heapq.heapify(heap)
        while heap:
            d, i, j = heapq.heappop(heap)
            if d > D[i, j]:
                continue
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                p, q = i + a, j + b
                if 0 <= p < n and 0 <= q < n:
                    nd = d + self.STEP * math.hypot(a, b) * (cost[i, j] + cost[p, q]) / 2
                    if nd < D[p, q]:
                        D[p, q] = nd
                        heapq.heappush(heap, (nd, p, q))
        self.D = D

    def __call__(self, xy):
        u = np.clip((np.asarray(xy) - self.LO) / self.STEP, 0, self.n - 1.001)
        i, j = int(u[0]), int(u[1])
        a, b = u[0] - i, u[1] - j
        D = self.D
        return float((1 - a) * ((1 - b) * D[i, j] + b * D[i, j + 1]) + a * ((1 - b) * D[i + 1, j] + b * D[i + 1, j + 1]))


class Vex3DEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, seed=None):
        self.cfg = c = cfg or Config3D()
        with open(os.path.join(ASSETS, "layout.json")) as f:
            lay = json.load(f)
        xml, self.pins, self.seated0 = build_xml(c, lay)
        self.model = m = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(m)
        jid, gid = (lambda n: m.joint(n).id), (lambda n: m.geom(n).id)
        self.rb, self.hb = m.body("robot").id, m.body("head").id
        self.rq, self.rv = m.jnt_qposadr[jid("robot")], m.jnt_dofadr[jid("robot")]
        self.lq, self.pq = m.jnt_qposadr[jid("lift")], m.jnt_qposadr[jid("pitch")]
        for p in self.pins:
            p.update(q=m.jnt_qposadr[jid(p["name"])], v=m.jnt_dofadr[jid(p["name"])], g=gid(p["name"]),
                     w=m.equality("w" + p["name"]).id)
        self.held_geom = gid("heldpin")
        # itilince yolu tıkayabilen serbest cup'lar; corner = başlangıç kutusunun yanındaki
        self.cups = [b for b in range(m.nbody) if m.body(b).name.startswith("stack") and m.body_dofnum[b] > 0]
        self.tg_geom = {n: gid("toggle_" + n) for n in TOGGLES}
        self.goals = [dict(name=n, pos=np.array(g[:2]), h=g[2], side="mid" if n == "center" else "red" if g[0] + g[1] < 0 else "blue")
                      for n, g in zip(GOAL_NAMES, lay["goals"])]
        self.own = [g for g in self.goals if g["side"] == "red"]
        blocks = [(g["pos"], .27) for g in self.goals]
        blocks += [(np.array(i["pos"][:2]), .23) for i in lay["items"] if i["kind"] == "cup" and max(map(abs, i["pos"][:2])) < 1.6]
        self.route = {n: RouteField(blocks, n) for n in ("left", "bottom")}
        self.mass = float(m.body_subtreemass[self.rb])
        self.vmax = c.rpm / 60 * 2 * math.pi * c.wheel_r * c.gear
        self.dt, self.nsub = 1.0 / c.control_hz, int(round(1.0 / c.control_hz / c.dt))
        self.T, self.max_steps = c.seconds, int(round(c.seconds * c.control_hz))
        self.seat_tol = c.seat_tol          # eğitimde müfredat için geçici olarak gevşetilebilir
        self.rec, self.rec_every = None, 4  # video.py: ara kareleri kaydet
        self.demo_prob = 0.0                # eğitimde: bölümün referans otonomun ara bir anından başlama olasılığı
        self.assisted = False
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1, 1, (6,), np.float32)
        obs, _ = self.reset()
        self.observation_space = spaces.Box(-np.inf, np.inf, obs.shape, np.float32)

    # ---------------------------------------------------------------- durum
    def pose(self):
        """Robot merkezi (x, y) ve ileri yön açısı (0 = +x)."""
        q = self.data.qpos[self.rq:self.rq + 7]
        yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)) + math.pi / 2
        return q[:2].copy(), math.atan2(math.sin(yaw), math.cos(yaw))

    def up(self):
        x, y = self.data.qpos[self.rq + 4:self.rq + 6]
        return 1 - 2 * (x * x + y * y)

    def speeds(self):
        """(ileri, sola) hız ve dönüş hızı."""
        v, w = self.data.qvel[self.rv:self.rv + 2], float(self.data.qvel[self.rv + 5])
        _, yaw = self.pose()
        c, s = math.cos(yaw), math.sin(yaw)
        return float(v[0] * c + v[1] * s), float(-v[0] * s + v[1] * c), w

    @property
    def lift(self):
        return float(self.data.qpos[self.lq])

    @property
    def pitch(self):
        return float(self.data.qpos[self.pq])

    def claw_xy(self):
        pos, yaw = self.pose()
        a, r = self.pitch, CLAW - HINGE
        y = HINGE[1] + math.cos(a) * r[1] - math.sin(a) * r[2]
        return pos + y * np.array([math.cos(yaw), math.sin(yaw)])

    def claw_z(self):
        a, r = self.pitch, CLAW - HINGE
        return Z0 + self.lift + HINGE[2] + math.sin(a) * r[1] + math.cos(a) * r[2]

    def corners(self):
        pos, yaw = self.pose()
        f, r = np.array([math.cos(yaw), math.sin(yaw)]), np.array([math.sin(yaw), -math.cos(yaw)])
        return [pos + f * a + r * b for a in (.205, -.198) for b in (.177, -.18)]

    # ---------------------------------------------------------------- parçalar
    def _solid(self, pin, on):
        self.model.geom_contype[pin["g"]], self.model.geom_conaffinity[pin["g"]] = (2, 7) if on else (0, 0)

    def _held_solid(self, on):
        g = self.held_geom
        self.model.geom_contype[g], self.model.geom_conaffinity[g] = (1, 6) if on else (0, 0)

    def _place(self, pin, pos, quat):
        d = self.data
        d.qpos[pin["q"]:pin["q"] + 3], d.qpos[pin["q"] + 3:pin["q"] + 7] = pos, quat
        d.qvel[pin["v"]:pin["v"] + 6] = 0

    def _hold(self, pin, flip=False):
        self.held, pin["state"], pin["flip"] = pin, "held", flip
        self._solid(pin, False)
        self._held_solid(True)              # taşınan pin de çevreye çarpar (kafaya bağlı geom ile)
        self.model.eq_data[pin["w"]][6:10] = HOLD_Q[flip]
        self.data.eq_active[pin["w"]] = 1

    # ---------------------------------------------------------------- puan / AWP
    def owner(self, g):
        return NEUTRAL if g["name"] == "center" else self.toggles[WEDGE[g["name"]]]

    def goal_score(self, g):
        pts = halves = 0
        for h in (h for pin in self.stack[g["name"]] for h in pin):
            if h == "R":
                pts, halves = pts + 5, halves + 1
            elif h == "Y" and self.owner(g) == RED:
                pts, halves = pts + 10, halves + 1
        return pts, halves

    def awp_counts(self):
        hs = [self.goal_score(g)[1] for g in self.own]
        return sum(hs), sum(h >= 2 for h in hs)

    def points(self):
        return sum(self.goal_score(g)[0] for g in self.goals)

    def _progress(self):
        h, g = self.awp_counts()
        return min(h / self.cfg.awp_halves, 1) + min(g / self.cfg.awp_goals, 1)

    # ---------------------------------------------------------------- reset
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c, d, rng = self.cfg, self.data, self.rng
        mujoco.mj_resetData(self.model, d)
        x, y, yaw = c.start
        x, y = x + rng.uniform(-1, 1) * c.jitter_xy, y + rng.uniform(-1, 1) * c.jitter_xy
        yaw = yaw + rng.uniform(-1, 1) * c.jitter_yaw - math.pi / 2
        d.qpos[self.rq:self.rq + 7] = [x, y, Z0, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        for p in self.pins:
            p["state"], p["flip"] = "field", False
            self._solid(p, True)
            self._place(p, p["pos"], p["quat"])
        mujoco.mj_forward(self.model, d)
        self.feed = None
        self._hold(self.pins[0])            # preload kıskaçta
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, d.xquat[self.hb], np.array(HOLD_Q[False]))
        self._place(self.held, d.xpos[self.hb] + d.xmat[self.hb].reshape(3, 3) @ (CLAW - HINGE), q)
        mujoco.mj_forward(self.model, d)
        self.toggles = {n: NEUTRAL for n in TOGGLES}
        self._paint_toggles()
        self.stack = {g["name"]: ([self.seated0[g["name"]]] if g["name"] in self.seated0 else []) for g in self.goals}
        self.t, self.steps, self.scored = 0.0, 0, 0
        self.lift_cmd = self.pitch_cmd = self.release_t = 0.0
        self.violation = self.tipped = self.fast_paid = False
        self.last_a = np.zeros(6)
        self.cup0 = d.xpos[self.cups][:, :2].copy()
        self.corner = int(np.argmin(np.hypot(*(self.cup0 - [-1.2, -1.2]).T)))
        self.cup_moved = 0.0
        self.prev_prog, self.prev_phi = self._progress(), self._potential()
        self.assisted = rng.random() < self.demo_prob
        if self.assisted:
            from .scripted import Scripted3D, TwoPin3D
            demo = (TwoPin3D if c.two_pins else Scripted3D)(self)
            for _ in range(int(rng.integers(5, int(.85 * self.max_steps)))):
                if self.step(demo.act())[2]:            # devrilme vb.: normal başlangıca dön
                    self.demo_prob, p = 0.0, self.demo_prob
                    self.reset()
                    self.demo_prob = p
                    break
        return self._obs(), {}

    def _paint_toggles(self):
        for n, v in self.toggles.items():
            self.model.geom_rgba[self.tg_geom[n]] = [float(x) for x in RGBA[{RED: "R", NEUTRAL: "Y", BLUE: "B"}[v]].split()]

    # ---------------------------------------------------------------- fizik
    def _drive(self, left, right):
        """Motor eğrisi + lastik: her tekere zemin seviyesinde boyuna ve yanal kuvvet."""
        c, d = self.cfg, self.data
        R = d.xmat[self.rb]                 # satır öncelikli 3x3; 2. sütun = ileri
        d.qfrc_applied[self.rv:self.rv + 6] = 0
        if R[8] < .8:
            return
        n = math.hypot(R[1], R[4])
        fx, fy = R[1] / n, R[4] / n         # ileri; sağ = (fy, -fx)
        vx, vy, w = d.qvel[self.rv], d.qvel[self.rv + 1], d.qvel[self.rv + 5]
        vf, vs = vx * fx + vy * fy, vx * fy - vy * fx
        grip = c.traction * self.mass * 9.81 / 4
        Ff = tz = 0.0
        for (wx, _), cmd in zip(WHEELS, (right, right, left, left)):
            v = vf + w * wx
            motor = abs(v) / c.wheel_r / c.gear * c.rpm / 210           # 11 W güç sınırı / 2.1 Nm
            lim = c.side_force / 2 * min(1.0, 11 / max(.01, motor))
            lon = max(-lim, min(lim, 150 * (cmd * self.vmax - v)))
            Ff, tz = Ff + lon, tz + lon * wx
        # omni tekerler dönüşte yana kayar; gövdenin yana sürüklenmesine tutuş sınırına kadar direnç
        Fs = max(-4 * grip, min(4 * grip, -400 * vs))
        tz -= .05 * w
        F = np.array([Ff * fx + Fs * fy, Ff * fy - Fs * fx, 0.0])
        ground = np.array([d.xpos[self.rb][0], d.xpos[self.rb][1], 0.0])   # kuvvet yerde etkir -> devirme momenti doğal oluşur
        out = np.zeros(self.model.nv)
        mujoco.mj_applyFT(self.model, d, F, np.array([0, 0, tz]), ground, self.rb, out)
        d.qfrc_applied[self.rv:self.rv + 6] = out[self.rv:self.rv + 6]

    def _pin_axis(self, q):
        ax = np.zeros(3)
        mujoco.mju_rotVecQuat(ax, np.array([0, 0, 1.0]), q[3:7])
        return ax

    def _intake(self, cmd):
        """Arka rulolar: hizalı yatan parçayı çek, kıskaca ulaşınca kavra."""
        c, d = self.cfg, self.data
        if abs(cmd) < .3 or self.held or (self.feed is None and (self.lift > .01 or self.pitch > .04)):
            return
        pos, yaw = self.pose()
        fwd, right = np.array([math.cos(yaw), math.sin(yaw)]), np.array([math.sin(yaw), -math.cos(yaw)])
        if self.feed is None:
            if cmd < 0 or abs(self.speeds()[0]) > .235:
                return
            for p in self.pins:
                q = d.qpos[p["q"]:p["q"] + 7]
                if p["state"] != "field" or q[2] > .1:
                    continue
                rel = q[:2] - pos
                along = float(self._pin_axis(q)[:2] @ fwd)
                if -.33 < rel @ fwd < -.178 and abs(rel @ right) < c.intake_halfwidth and abs(along) > c.intake_angle:
                    p["state"] = "feed"
                    self._solid(p, False)
                    self.feed = dict(p=p, y=float(rel @ fwd), flip=along < 0, z=float(q[2]))
                    break
            return
        f = self.feed
        f["y"] += math.copysign(c.roller_speed * self.dt, cmd)
        if f["y"] >= CLAW[1]:
            self.feed = None
            self._hold(f["p"], f["flip"])
        elif f["y"] <= -.32:
            f["p"]["state"], self.feed = "field", None
            self._solid(f["p"], True)

    def _follow_feed(self):
        if self.feed:
            f = self.feed
            pos, yaw = self.pose()
            k = min(1, max(0, (f["y"] + .28) / (CLAW[1] + .28)))
            xy = pos + f["y"] * np.array([math.cos(yaw), math.sin(yaw)])
            a = yaw + (math.pi if f["flip"] else 0.0)
            self._place(f["p"], [*xy, f["z"] + (Z0 + CLAW[2] - f["z"]) * k], axis_quat([math.cos(a), math.sin(a), 0.0]))

    def seat_target(self):
        """Şu an bırakılırsa parçanın oturacağı goal (yoksa None) ve en yakın goal'e hiza hatası."""
        c, xy = self.cfg, self.claw_xy()
        g = min(self.goals, key=lambda g: np.hypot(*(g["pos"] - xy)))
        err = float(np.hypot(*(g["pos"] - xy)))
        v, _, w = self.speeds()
        ok = (err <= self.seat_tol and abs(v) + abs(w) * c.track / 2 < c.seat_speed * max(1.0, self.seat_tol / c.seat_tol)
              and self.pitch > 1.535 and not self.stack[g["name"]]      # pin üstüne pin için araya cup gerekir
              and self.claw_z() - .082 > g["h"] - .01)
        return (g if ok else None), err

    def _release(self, cmd):
        """Kıskacı aç; goal'e oturan parça varsa True."""
        if not self.held:
            return False
        g, _ = self.seat_target()
        want = cmd > 0 and (g is not None or not self.cfg.interlock)
        self.release_t = self.release_t + self.dt if want else 0.0
        if self.release_t < self.cfg.release_time - 1e-9:
            return False
        pin, self.held, self.release_t = self.held, None, 0.0
        self.data.eq_active[pin["w"]] = 0
        self._held_solid(False)
        if g is None:
            pin["state"] = "field"
            self._solid(pin, True)
            return False
        pin["state"], pin["seat"] = "seated", np.array([*g["pos"], g["h"] + .002])
        self.stack[g["name"]].append(pin["halves"])
        self.scored += 1
        return True

    def _touch_toggles(self):
        """Gövde veya dik kıskaç 336 mm yükseklikteki çubuğa değerse toggle kırmızıya döner."""
        pos, yaw = self.pose()
        pts = self.corners()
        pts += [(pts[0] + pts[1]) / 2, (pts[2] + pts[3]) / 2]
        top = Z0 + HINGE[2] + .024 + self.lift                  # dik kıskacın üst kenarı
        if self.pitch > 1.4 and top > .32 and top - .138 < .35:
            pts.append(pos + .289 * np.array([math.cos(yaw), math.sin(yaw)]))
        hit = []
        for n, t in TOGGLES.items():
            t = np.array(t)
            if self.toggles[n] != RED and any(WALL - q @ t < self.cfg.toggle_reach and abs(q @ [-t[1], t[0]]) < .328 for q in pts):
                self.toggles[n] = RED
                hit.append(n)
        if hit:
            self._paint_toggles()
        return hit

    # ---------------------------------------------------------------- ödül / gözlem
    def _fetch_cost(self):
        """Yerden alınabilecek en yakın pin için gereken robot pozuna uzaklık (arkası pine dönük, eksene hizalı)."""
        pos, yaw = self.pose()
        best = 3.0
        for p in self.pins:
            q = self.data.qpos[p["q"]:p["q"] + 7]
            if p["state"] != "field" or q[2] > .1 or "R" not in p["halves"] or q[0] + q[1] > .05:
                continue
            ax = self._pin_axis(q)[:2]
            ax = ax / max(1e-6, float(np.hypot(*ax)))
            for f in (ax, -ax):
                c = q[:2] + .24 * f
                over = c.sum() + .205 * abs(f.sum()) + .18 * abs(f[0] - f[1])        # en uç köşe çizgiyi geçmesin
                hit = any(abs((g["pos"] - c) @ f) < .27 and abs((g["pos"] - c) @ [-f[1], f[0]]) < .24 for g in self.goals)
                if over > self.cfg.line_tolerance + .02 or hit:
                    continue
                d = pos - c
                err = math.acos(max(-1.0, min(1.0, f[0] * math.cos(yaw) + f[1] * math.sin(yaw))))
                near = math.exp(-float(d @ d) / .09)
                best = min(best, float(np.hypot(*d)) + (.1 + .4 * near) * err)
        return best + .3 * self.pitch + self.lift

    def _cup_cost(self):
        """Köşedeki cup'ı yerinden oynatmanın ve boş goal'lerin önüne cup sürüklemenin bedeli (robot cup'ları görmez)."""
        xy = self.data.xpos[self.cups][:, :2]
        self.cup_moved = max(self.cup_moved, float(np.hypot(*(xy - self.cup0)[self.corner])))
        near = [max(0.0, 1 - float(np.hypot(*(xy - g["pos"]).T).min()) / .45) for g in self.own if not self.stack[g["name"]]]
        return 1.5 * min(self.cup_moved, .3) / .3 + 1.5 * max(near, default=0.0)

    def _potential_two(self, need):
        return self._milestones_two(need) - self._cup_cost()

    def _milestones_two(self, need):
        """2 pin + 2 toggle: biten işler basamak, sıradaki işe uzaklık eğim."""
        free = [g for g in self.own if not self.stack[g["name"]]]
        phi = 2.2 * (2 - len(need)) + 4.0 * self.scored
        if self.held and free:
            xy = self.claw_xy()
            d = min(float(np.hypot(*(g["pos"] - xy))) for g in free)
            return phi + 2.5 * (self.scored > 0) - min(d, 2.0) - .3 * (1.5708 - self.pitch) + .4 * math.exp(-d / .04) + .3 * math.exp(-d / .012)
        if self.scored == 1 and "left" not in need:
            return phi + .6 * float(self.feed is not None) - self._fetch_cost()
        if need:
            first = need[:1] if self.scored < 2 else need
            return phi - min(self.route[n](self.pose()[0]) for n in first) - .3 * max(0.0, 1.45 - self.pitch) * (first != ["left"])
        return phi

    def _potential(self):
        """Sıradaki alt hedefe yakınlık (potansiyel tabanlı şekillendirme)."""
        xy = self.claw_xy()
        need = [n for n in ("left", "bottom") if self.toggles[n] != RED]
        if self.cfg.two_pins:
            return self._potential_two(need)
        phi = -2.2 * len(need)
        if not need and self.scored:        # AWP tamam: kalan sürede yeni pin al, boş goal'e koy
            free = [g for g in self.own if not self.stack[g["name"]]]
            phi = 2.2 + 2.5 * (self.scored - 1)
            if not free:
                return phi
            if not self.held:
                return phi + .6 * float(self.feed is not None) - .4 * self._fetch_cost()
            phi += 1.2
        if self.held:
            d = min((float(np.hypot(*(g["pos"] - xy))) for g in self.own if not self.stack[g["name"]]), default=0.0)
            return phi - min(d, 2.0) - .3 * (1.5708 - self.pitch) + .4 * math.exp(-d / .04) + .3 * math.exp(-d / .012)
        if need:
            pos = self.pose()[0]
            phi += 2.2 - min(self.route[n](pos) for n in need) - .3 * max(0.0, 1.45 - self.pitch) - max(0.0, .04 - self.lift)
        return phi

    def _obs(self):
        c, rng = self.cfg, self.rng
        true_pos, true_yaw = self.pose()
        pos, yaw = true_pos + rng.normal(0, c.obs_noise_xy, 2), true_yaw + rng.normal(0, c.obs_noise_yaw)
        f, l, w = self.speeds()
        fwd, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        xy = pos + float(np.hypot(*(self.claw_xy() - true_pos))) * fwd
        o = [pos[0] / 1.8, pos[1] / 1.8, math.cos(yaw), math.sin(yaw), f / self.vmax, l / self.vmax, w / 3,
             self.lift / c.lift_max, self.pitch / 1.5708, 1 - self.t / self.T, float(self.held is not None),
             float(self.feed is not None), self.release_t / c.release_time, self.up(),
             self.toggles["left"], self.toggles["bottom"], float(self.violation)]
        for g in self.own:
            r = g["pos"] - xy
            a, b = float(r @ fwd), float(r @ left)
            o += [a, b, np.clip(a / .05, -1, 1), np.clip(b / .05, -1, 1), float(len(self.stack[g["name"]]) > 0)]
        for n in ("left", "bottom"):
            r = np.array(TOGGLES[n]) * WALL - xy
            o += [float(r @ fwd), float(r @ left)]
        rear, cand = pos - .255 * fwd, []
        for p in self.pins:
            q = self.data.qpos[p["q"]:p["q"] + 7]
            if p["state"] == "field" and q[0] + q[1] < .05:
                cand.append((math.hypot(q[0] - rear[0], q[1] - rear[1]), p, q))
        cand.sort(key=lambda z: z[0])
        for k in range(2):
            if k < len(cand):
                _, p, q = cand[k]
                ax, r = self._pin_axis(q)[:2], q[:2] - rear
                ca, sa = float(ax @ fwd), float(ax @ left)              # eksen yönsüz: çift açı
                o += [float(r @ fwd), float(r @ left), ca * ca - sa * sa, 2 * ca * sa, float("R" in p["halves"])]
            else:
                o += [0.0] * 5
        h, g = self.awp_counts()
        return np.array(o + [h / c.awp_halves, g / c.awp_goals], np.float32)

    # ---------------------------------------------------------------- adım
    def step(self, action):
        c, d = self.cfg, self.data
        a = np.clip(np.asarray(action, np.float64), -1, 1)
        thr, turn = a[:2] * np.sqrt(np.abs(a[:2]))          # sıfıra yakın ince kontrol
        turn *= c.turn_scale
        k = max(1.0, abs(thr) + abs(turn))
        left, right = (thr - turn) / k, (thr + turn) / k
        if self.feed:
            self.lift_cmd = self.pitch_cmd = 0.0
        else:
            self.lift_cmd = min(c.lift_max, max(0.0, self.lift_cmd + a[3] * c.lift_speed * self.dt))
            self.pitch_cmd = min(1.5708, max(0.0, self.pitch_cmd + a[4] * c.pitch_speed * self.dt))
        d.ctrl[:] = [self.lift_cmd, self.pitch_cmd]
        for k in range(self.nsub):
            self._drive(left, right)
            mujoco.mj_step(self.model, d)
            if self.rec is not None and (k + 1) % self.rec_every == 0:
                self.rec.append(d.qpos.copy())
        self._intake(a[2])
        self._follow_feed()
        for p in self.pins:
            if p["state"] == "seated":                      # goal'e oturan parça sabit (en fazla 1 m/s ile iner)
                q = d.qpos[p["q"]:p["q"] + 3]
                self._place(p, q + np.clip(p["seat"] - q, -self.dt, self.dt), [0, 1, 0, 0] if p["flip"] else [1, 0, 0, 0])
        got, flips = self._release(a[5]), self._touch_toggles()
        mujoco.mj_kinematics(self.model, d)
        self.t += self.dt
        self.steps += 1

        r = -.01 - .004 * float(np.abs(a - self.last_a).sum()) + 4.0 * got + 1.5 * sum(n in ("left", "bottom") for n in flips)
        self.last_a = a
        prog, phi = self._progress(), self._potential()
        r += 4.0 * (prog - self.prev_prog) + 3.0 * (phi - self.prev_phi)
        full = prog >= 2 and (not c.two_pins or (self.scored >= 2 and all(self.toggles[n] == RED for n in ("left", "bottom"))))
        if full and not self.fast_paid:                # AWP sayıları ne kadar erken tamamlanırsa o kadar iyi
            self.fast_paid = True
            r += 10.0 * (1 - self.t / self.T) + 15.0 * c.two_pins
        self.prev_prog, self.prev_phi = prog, phi
        cs = self.corners()
        if not self.violation and max(p[0] + p[1] for p in cs) > c.line_tolerance:
            self.violation = True
            r -= 15.0
        done = self.steps >= self.max_steps
        if self.up() < .8:
            self.tipped = done = True
            r -= 15.0
        info = {}
        if done:
            h, g = self.awp_counts()
            touch = any(max(abs(p[0]), abs(p[1])) > WALL - .01 for p in cs)
            awp = h >= c.awp_halves and g >= c.awp_goals and not (touch or self.violation or self.tipped)
            r += 20.0 * awp - 4.0 * touch
            info = dict(awp=bool(awp), halves=h, goals_ok=int(g), points=self.points(), violation=self.violation,
                        perimeter_touch=touch, assisted=self.assisted, agent_pins_scored=self.scored, tipped=self.tipped,
                        toggles=sum(v == RED for v in self.toggles.values()))
        return self._obs(), float(r), bool(done), False, info
