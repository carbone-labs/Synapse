"""Elle yazılmış 3D referans otonom: sol toggle -> preload'u red_left'e -> alt toggle.

Amaç, 3D ortamda 15 sn içinde AWP'nin gerçekten mümkün olduğunu göstermek ve RL'e karşılaştırma ölçütü olmak.
Ortamın gerçek durumunu okur; öğrenmede kullanılmaz.

  python -m vex3d.scripted --episodes 20
"""
import argparse
import math

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Scripted3D:
    def __init__(self, env):
        self.env = env
        self.reset()

    GAIN, SHARP = 4.5, 3
    SEAT_K, SEAT_V, SEAT_A = 3.0, .5, .25     # goal'e yanaşma: kazanç, azami hız (m/s), ilerleme için açı eşiği

    def reset(self):
        # (tür, hedef, ...) : "go" noktaya sür, "face" yöne dön, "seat" goal'e hizalan ve bırak, "touch" toggle'a değene dek ilerle
        self.plan = [("go", (-1.44, -.98), .05), ("go", (-1.47, -.27), .03), ("touch", "left", math.pi),
                     ("seat", "red_left"), ("back", .10), ("go", (-.93, -.42), .07), ("go", (-.90, -.86), .07),
                     ("go", (-.25, -.90), .06), ("touch", "bottom", -math.pi / 2), ("back", .10)]
        self.i, self.mark = 0, None

    def _wheels(self, v, w):
        c = self.env.cfg
        x = v / self.env.vmax, w * c.track / 2 / self.env.vmax / c.turn_scale
        return [math.copysign(min(1.0, abs(q)) ** (2 / 3), q) for q in x]     # step() içindeki a*sqrt|a| eşlemesinin tersi

    def act(self, obs=None):
        e = self.env
        pos, yaw = e.pose()
        a = np.zeros(6)
        a[4] = 1.0                                  # kafayı hemen dikleştir
        a[3] = 1.0 if e.lift < .05 else 0.0
        if self.i >= len(self.plan):
            return a
        k, *p = self.plan[self.i]
        v = w = 0.0
        if k == "go":
            d = np.array(p[0]) - pos
            dist = float(np.hypot(*d))
            err = wrap(math.atan2(d[1], d[0]) - yaw)
            if dist < p[1]:
                self.i += 1
            w = max(-3.2, min(3.2, self.GAIN * err))
            v = e.vmax * max(0.0, math.cos(err)) ** self.SHARP * min(1, dist / .06)
        elif k == "touch":
            if e.toggles[p[0]] == 1:
                self.i += 1
            err = wrap(p[1] - yaw)
            w = max(-3.2, min(3.2, self.GAIN * err))
            v = .4 if abs(err) < .12 else 0.0
        elif k == "seat":
            g = next(g for g in e.goals if g["name"] == p[0])
            d = g["pos"] - pos
            err, gap = wrap(math.atan2(d[1], d[0]) - yaw), float(np.hypot(*d)) - .2758
            a[5] = 1.0
            if not e.held:
                self.i += 1
            w = max(-3.0, min(3.0, self.GAIN * err))
            v = max(-.3, min(self.SEAT_V, self.SEAT_K * gap)) if abs(err) < self.SEAT_A else 0.0
        elif k == "back":
            if self.mark is None:
                self.mark = pos.copy()
            v = -.5
            if np.hypot(*(pos - self.mark)) > p[0]:
                self.i, self.mark = self.i + 1, None
        a[:2] = self._wheels(v, w)
        return a


class TwoPin3D(Scripted3D):
    """2 pin + 2 toggle: pin1 -> red_left, sol toggle, geri geri kümeden pin2, red_bottom, alt toggle."""
    GAIN, SHARP = 5.5, 1.5
    PIN = "pin982"                                  # (-.598, .481)
    # rota sayıları; tune_route.py bunları arar
    X = dict(x0=-1.5096, x1=-1.371, y1=-0.9158, r1=0.1104, b1=0.0465, x2=-1.4661, y2=-0.5675, r2=0.1659, x3=-1.4842, y3=-0.4229,
             r3=0.0897, x4=-1.7533, y4=-0.1036, rear=1.212, back=0.381, r5=0.1182, x6=-0.7983, y6=-0.5471, r6=0.2039,
             b2=0.0497, x7=-0.3933, y7=-1.0386, r7=0.1841, x8=-0.2431, y8=-1.6835, gain=7.5091, sharp=1.5549, sk=3.5082, sv=0.5737, sa=0.4602, slow=0.4242)

    def reset(self):
        x = self.X
        self.GAIN, self.SHARP, self.SEAT_K, self.SEAT_V, self.SEAT_A = x["gain"], x["sharp"], x["sk"], x["sv"], x["sa"]
        u = np.array([math.cos(x["rear"]), math.sin(x["rear"])])        # robotun arkası bu yöne bakarak pine yaklaşır
        pin = next(p for p in self.env.pins if p["name"] == self.PIN)["pos"][:2]
        # önce geri çekil: yerinde dönerse ön köşe yandaki serbest cup'ı savurup red_bottom yolunu tıkıyor
        self.plan = [("rev", (x["x0"], -1.375), .02), ("go", (x["x1"], x["y1"]), x["r1"]), ("seat", "red_left"), ("back", x["b1"]),
                     ("go", (x["x2"], x["y2"]), x["r2"]), ("go", (x["x3"], x["y3"]), x["r3"]), ("ram", "left", (x["x4"], x["y4"])),
                     ("rev", tuple(pin - x["back"] * u), x["r5"]), ("pick", x["rear"] + math.pi), ("go", (x["x6"], x["y6"]), x["r6"]),
                     ("seat", "red_bottom"), ("back", x["b2"]), ("go", (x["x7"], x["y7"]), x["r7"]), ("ram", "bottom", (x["x8"], x["y8"]))]
        self.i, self.mark = 0, None

    def act(self, obs=None):
        e = self.env
        if self.i >= len(self.plan) or self.plan[self.i][0] not in ("ram", "rev", "pick"):
            a = super().act(obs)
            if self.i < len(self.plan) and e.feed:
                a[2] = 1.0
            return a
        pos, yaw = e.pose()
        k, *p = self.plan[self.i]
        a, v, w = np.zeros(6), 0.0, 0.0
        need_low = k in ("rev", "pick")
        a[3], a[4] = (-1.0, -1.0) if need_low else (1.0 if e.lift < .05 else 0.0, 1.0)
        if k == "ram":
            d = np.array(p[1]) - pos
            err = wrap(math.atan2(d[1], d[0]) - yaw)
            v, w = e.vmax * max(0.0, math.cos(err)) ** self.SHARP, max(-3.2, min(3.2, self.GAIN * err))
            if e.toggles[p[0]] == 1:
                self.i += 1
        elif k == "rev":
            d = np.array(p[0]) - pos
            err = wrap(math.atan2(-d[1], -d[0]) - yaw)
            v, w = -e.vmax * max(0.0, math.cos(err)) ** self.SHARP, max(-3.2, min(3.2, self.GAIN * err))
            if np.hypot(*d) < p[1]:
                self.i += 1
        else:
            # pinin gerçek yeri ve ekseni: arkayı pine, gövdeyi eksene hizala
            q = e.data.qpos[next(x for x in e.pins if x["name"] == self.PIN)["q"]:][:2]
            d = q - pos
            err = wrap(math.atan2(-d[1], -d[0]) - yaw)
            dist = float(np.hypot(*d))
            a[2] = 1.0
            v = 0.0 if e.feed else -.5 if dist > self.X["slow"] else -.21
            v, w = v * max(0.0, math.cos(err)) ** self.SHARP, 0.0 if e.feed else max(-3.0, min(3.0, self.GAIN * err))
            if e.held or e.feed:
                self.i += 1
        a[:2] = self._wheels(v, w)
        return a


def main():
    from vex3d.env3d import Config3D, Vex3DEnv
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--two", action="store_true", help="2 pin + 2 toggle rotası")
    ap.add_argument("--trace", action="store_true", help="ilk bölümün adımlarını yazdır")
    a = ap.parse_args()
    env = Vex3DEnv(Config3D())
    pol, rows = (TwoPin3D if a.two else Scripted3D)(env), []
    for ep in range(a.episodes):
        env.reset(seed=10_000 + ep)
        pol.reset()
        done, ret, last = False, 0.0, -1
        while not done:
            if a.trace and ep == 0 and pol.i != last:
                last = pol.i
                print(f"t={env.t:5.2f}  {pol.plan[last] if last < len(pol.plan) else 'bitti'}  poz={env.pose()[0].round(3)} "
                      f"yön={math.degrees(env.pose()[1]):.0f}")
            _, r, done, _, info = env.step(pol.act())
            ret += r
        rows.append([info["awp"], info["points"], info["halves"], info["toggles"], info["violation"], info["tipped"], ret, info["agent_pins_scored"]])
    m = np.array(rows, float).mean(0)
    print(f"{a.episodes} bölüm | AWP {m[0]:.0%} | puan {m[1]:.1f} | yarım {m[2]:.2f} | toggle {m[3]:.2f} | ihlal {m[4]:.0%} "
          f"| devrilme {m[5]:.0%} | ödül {m[6]:.1f} | pin {m[7]:.2f}")


if __name__ == "__main__":
    main()
