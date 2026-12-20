"""Robotu klavyeyle sahada sür (üstten görünüş).

  python drive.py                  # serbest sürüş (süre sınırı yok)
  python drive.py --mode awp       # 15 sn otonom süresi, sonunda AWP sonucu
  python drive.py --mode skills    # 60 sn skills, sonunda puan

W/S ileri-geri | A/D sola-sağa dön | SHIFT yavaş | E (basılı) pin al | SPACE pin bırak/skorla
F toggle çevir | R sıfırla | ESC çıkış          (ok tuşları da sürer)
"""
import argparse
import math
import time
import tkinter as tk

import numpy as np

import planar_physics

PHYSICS = planar_physics.ensure()
import pybullet as p

from vex_override_env import EnvConfig, OverrideEnv

HZ = 60                # kontrol + görüntü frekansı (eğitimdeki 20 Hz sürüşte takılıyor gibi görünür)
TURN = 0.40            # A/D ile verilen teker hızı oranı
SLOW = 0.40            # SHIFT çarpanı
RAMP = 5.0             # komut değişim hızı (1/s): tuşa basınca ani sıçrama olmasın
HELP = "W/S ileri-geri   A/D dön   SHIFT yavaş   E pin al   SPACE skorla   F toggle   R sıfırla   ESC çıkış"
HALF_COLOR = {"R": "#e03c3c", "B": "#3f74f0", "Y": "#f2d024"}
OWNER_COLOR = {1: "#e03c3c", -1: "#3f74f0", 0: "#f2d024"}


def wheel_command(throttle, turn):
    """Arcade -> (sol, sağ) teker; doyumda dönüş oranı korunur. turn > 0 sola döner."""
    left, right = throttle - turn, throttle + turn
    m = max(1.0, abs(left), abs(right))
    return left / m, right / m


def approach(cur, target, step):
    return cur + max(-step, min(step, target - cur))


class Controls:
    """Basılı tuşlar (tk keysym, küçük harf) -> ortam aksiyonu."""

    def __init__(self):
        self.throttle = self.turn = 0.0

    def action(self, held):
        def down(*names):
            return any(n in held for n in names)

        speed = SLOW if down("shift_l", "shift_r") else 1.0
        fwd = (down("w", "up") - down("s", "down")) * speed
        turn = (down("a", "left") - down("d", "right")) * speed * TURN
        self.throttle = approach(self.throttle, fwd, RAMP / HZ)
        self.turn = approach(self.turn, turn, RAMP / HZ)
        left, right = wheel_command(self.throttle, self.turn)
        return np.array([left, right, down("e"), down("space"), down("f")], np.float32)


def make_env(mode="free", start="bottom", partner=False):
    cfg = EnvConfig(mode="awp" if mode == "free" else mode, control_hz=HZ, dr_enabled=False,
                    use_partner=partner, dr_start_choices=(start,))
    env = OverrideEnv(cfg=cfg)
    if mode == "free":
        env.max_steps = float("inf")
    return env


class App:
    def __init__(self, env, timed):
        self.env, self.timed = env, timed
        self.held, self.tapped = set(), set()
        self.root = tk.Tk()
        self.root.title(f"VEX Override - sürüş  [fizik: {PHYSICS}]")
        self.root.configure(bg="#1b1b1e")
        self.root.resizable(False, False)
        self.size = max(420, min(760, self.root.winfo_screenheight() - 220))
        self.scale = self.size / (2 * env.half + 0.12)
        self.hud = tk.Label(self.root, font=("Segoe UI", 13, "bold"), fg="#ffffff", bg="#1b1b1e", pady=6)
        self.hud.pack()
        self.cv = tk.Canvas(self.root, width=self.size, height=self.size, bg="#b9b9be", highlightthickness=0)
        self.cv.pack(padx=10)
        tk.Label(self.root, text=HELP, font=("Segoe UI", 9), fg="#c4c4ca", bg="#1b1b1e", pady=6).pack()
        self.root.bind("<KeyPress>", self.on_press)
        self.root.bind("<KeyRelease>", lambda e: self.held.discard(e.keysym.lower()))
        self.root.bind("<FocusOut>", lambda e: self.held.clear())  # pencere dışına çıkınca tuş takılı kalmasın
        self.reset()
        self.root.focus_force()

    def on_press(self, e):
        k = e.keysym.lower()
        if k == "escape":
            self.root.destroy()
        elif k == "r" and k not in self.held:
            self.reset()
        self.held.add(k)
        self.tapped.add(k)

    def reset(self):
        self.env.reset()
        self.controls = Controls()
        self.result = None

    # ---- döngü
    def tick(self):
        keys = self.held | self.tapped  # iki adım arasına sığan kısa basışlar kaybolmasın
        self.tapped.clear()
        if self.result is not None:
            return
        _, _, done, _, info = self.env.step(self.controls.action(keys))
        if done:
            self.result = f"BİTTİ   Puan {info['points']}   Yarım {info['halves']}   Goal {info['goals_ok']}"
            if not self.env.skills:
                self.result += f"   AWP {'EVET' if info['awp'] else 'HAYIR'}"
            self.result += "   (R: tekrar)"

    def loop(self):
        now = time.perf_counter()
        n = 0
        while self.next <= now and n < 4:
            self.tick()
            self.next += self.env.dt
            n += 1
        if self.next < now:  # geri kalındıysa hızlı sarma yapma
            self.next = now
        self.draw()
        self.root.after(max(1, int((self.next - time.perf_counter()) * 1000)), self.loop)

    def run(self):
        self.next = time.perf_counter()
        self.loop()
        self.root.mainloop()

    # ---- çizim
    def px(self, x, y):
        return self.size / 2 + x * self.scale, self.size / 2 - y * self.scale

    def poly(self, pts, **kw):
        self.cv.create_polygon([c for q in pts for c in self.px(*q)], **kw)

    def disc(self, x, y, r, **kw):
        self.cv.create_oval(*self.px(x - r, y + r), *self.px(x + r, y - r), **kw)

    def box(self, x, y, yaw, **kw):
        L, W = self.env.cfg.robot_length_m / 2, self.env.cfg.robot_width_m / 2
        c, s = math.cos(yaw), math.sin(yaw)
        self.poly([(x + c * a - s * b, y + s * a + c * b) for a, b in ((L, W), (L, -W), (-L, -W), (-L, W))], **kw)

    def draw(self):
        env, cv, H = self.env, self.cv, self.env.half
        cv.delete("all")
        cv.create_rectangle(*self.px(-H, H), *self.px(H, -H), fill="#37373c", outline="")
        m = env.mid_hw
        self.poly([(m, 0), (0, m), (-m, 0), (0, -m)], fill="#424249", outline="#8a8a94")
        cv.create_line(*self.px(-H, -H), *self.px(H, H), fill="#6c6c76")
        cv.create_line(*self.px(-H, H), *self.px(H, -H), fill="#f2f2f7", width=3)  # Autonomous Line
        for tg in env.toggles:
            (x, y), h = tg["pos"], 13.5 * 0.0254
            dx, dy = (h, 0) if abs(y) > abs(x) else (0, h)
            x, y = x * 0.985, y * 0.985
            cv.create_line(*self.px(x - dx, y - dy), *self.px(x + dx, y + dy), fill=OWNER_COLOR[tg["color"]], width=8)
        for l in env.loaders:
            stock = env.loader_stock.get(l["id"], 0)
            if stock:
                x, y = np.array(l["pos"]) * 0.0254
                self.disc(x, y, 0.06, fill="#37373c", outline=HALF_COLOR[env.loader_type[l["id"]][0]], width=3)
                cv.create_text(*self.px(x, y), text=str(stock), fill="white", font=("Segoe UI", 9, "bold"))
        for g in env.goals:
            x, y = g["pos"]
            col = {"alliance_red": "#e03c3c", "alliance_blue": "#3f74f0"}.get(g["kind"], "#f2d024")
            self.disc(x, y, env.cfg.goal_radius_m, fill="#1b1b1e", outline=col, width=4)
            for i, pn in enumerate(g["pins"]):  # goal'deki pin'ler: yan yana iki renkli kutucuk
                cx, cy = self.px(x, y)
                cx, cy = cx - 24 + 17 * i, cy - 32
                for k, ch in enumerate(pn["type"]):
                    cv.create_rectangle(cx + 7 * k, cy, cx + 7 * k + 7, cy + 13, fill=HALF_COLOR[ch], outline="#1b1b1e")
        r, half = env.cfg.pin_radius_m, env.cfg.pin_length_m / 2
        for pn in env.pins:
            if pn["status"] != "field":
                continue
            (x, y, _), orn = env.bc.getBasePositionAndOrientation(pn["body"])
            mat = p.getMatrixFromQuaternion(orn)
            ax, ay = mat[2] * half, mat[5] * half
            a, b = (HALF_COLOR[ch] for ch in pn["type"])
            if math.hypot(ax, ay) < 0.02:  # dik duran pin
                self.disc(x, y, r * 1.3, fill=a, outline=b, width=3)
            else:
                w = max(4, int(2 * r * self.scale))
                cv.create_line(*self.px(x + ax, y + ay), *self.px(x, y), fill=a, width=w)
                cv.create_line(*self.px(x, y), *self.px(x - ax, y - ay), fill=b, width=w)
        if env.partner_card is not None:
            self.box(*env.partner_pose, fill="#d9822b", outline="white")
        pos, yaw = env._pose()
        self.box(pos[0], pos[1], yaw, fill="#a82a2a", outline="white", width=2)
        c, s = math.cos(yaw), math.sin(yaw)
        self.poly([(pos[0] + c * a - s * b, pos[1] + s * a + c * b) for a, b in ((0.19, 0), (0.08, 0.08), (0.08, -0.08))],
                  fill="white")  # ön taraf
        for i, t in enumerate(env.inv):
            x, y = pos[0] - c * (0.03 + 0.06 * i), pos[1] - s * (0.03 + 0.06 * i)
            self.disc(x, y, 0.025, fill=HALF_COLOR[t[0]], outline=HALF_COLOR[t[1]], width=3)
        self.hud.config(text=self.hud_text())

    def hud_text(self):
        if self.result:
            return self.result
        env = self.env
        clock = f"Kalan {max(0.0, env.T - env.t):.1f} sn" if self.timed else f"Süre {env.t:.0f} sn"
        halves, goals = env._awp_counts()
        return (f"{clock}   Puan {env._points(only_agent=False)}   Pin {len(env.inv)}/{env.cfg.inventory_capacity}"
                f"   Yarım {halves}   Goal {goals}" + ("   ÇİZGİ İHLALİ" if self.timed and env.violation else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("free", "awp", "auton", "skills"), default="free")
    ap.add_argument("--start", choices=("bottom", "top"), default="bottom")
    ap.add_argument("--partner", action="store_true", help="partner robotu da sahaya koy (skills hariç)")
    a = ap.parse_args()
    App(make_env(a.mode, a.start, a.partner), timed=a.mode != "free").run()


if __name__ == "__main__":
    main()
