"""Privileged hand-written baseline (reads env.get_state()).  Purpose: prove that the environment CAN award AWP
and give a reference trajectory / sanity check.  It is NOT used for learning (the learned policy only sees obs)."""
import math
import numpy as np

IN = 0.0254


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class ScriptedAWP:
    """Left-toggle -> preload into red_left -> two RY pins from the (-23.8, 23.8) cluster into neu_left."""

    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        self.stage = 0
        self.hold = 0
        self.timeout = 0
        self.inv0 = None
        self.sub = 0

    # ---- primitives -------------------------------------------------------------------------------
    def _goto(self, s, target, yaw_final=None, tol=0.07, vmax=0.8):
        d = np.array(target) - s["pos"]
        dist = float(np.linalg.norm(d))
        if dist > tol:
            err = _wrap(math.atan2(d[1], d[0]) - s["yaw"])
            if abs(err) > math.radians(40):
                v, w = 0.0, 3.5 * err
            else:
                v = min(vmax, 1.6 * dist) * math.cos(err)
                w = 3.5 * err
            return self._wheels(v, w), False
        if yaw_final is None:
            return np.zeros(5, np.float32), True
        err = _wrap(yaw_final - s["yaw"])
        if abs(err) < math.radians(4):
            return np.zeros(5, np.float32), True
        return self._wheels(0.0, 3.5 * err), False

    def _wheels(self, v, w):
        c = self.env.cfg
        a = np.zeros(5, np.float32)
        a[0] = np.clip((v - w * c.track_width_m / 2) / c.v_max, -1, 1)
        a[1] = np.clip((v + w * c.track_width_m / 2) / c.v_max, -1, 1)
        return a

    def _face(self, s, point, tol_deg=4):
        d = np.array(point) - s["pos"]
        err = _wrap(math.atan2(d[1], d[0]) - s["yaw"])
        return self._wheels(0.0, 3.5 * err), abs(err) < math.radians(tol_deg)

    # ---- policy -----------------------------------------------------------------------------------
    def act(self, obs=None):
        env = self.env
        s = env.get_state()
        goals = {g["id"]: g for g in s["goals"]}
        a = np.zeros(5, np.float32)
        st = self.stage
        if st == 0:       # drive to the left toggle (avoid red_left goal)
            wps = [(-1.55, -0.95), (-1.55, -0.25), (-1.30, 0.0)]
            a, done = self._goto(s, wps[self.sub], yaw_final=math.pi if self.sub == 2 else None, tol=0.10)
            if done:
                self.sub += 1
                if self.sub == 3:
                    self.stage, self.sub, self.hold = 1, 0, 0
        elif st == 1:     # flip toggle
            a[4] = 1.0
            self.hold += 1
            if self.hold >= 3:
                self.stage, self.sub = 2, 0
        elif st == 2:     # stand north of red_left, face it
            g = goals["red_left"]["pos"]
            a, done = self._goto(s, (g[0], g[1] + 0.42), yaw_final=-math.pi / 2)
            if done:
                self.stage, self.hold = 3, 0
        elif st == 3:     # score preload
            a[3] = 1.0
            self.hold += 1
            if self.hold >= 2:
                self.stage, self.sub = 4, 0
                self.pin_ids = [(-23.8 * IN - 0.10, 23.8 * IN), (-23.8 * IN, 23.8 * IN - 0.10)]
                self.pin_i = 0
        elif st in (4, 5, 6):  # collect pin i from the red side (perpendicular to the Autonomous Line) then deliver
            pin = np.array(self.pin_ids[self.pin_i])
            n_red = np.array([-1.0, -1.0]) / math.sqrt(2)
            A = pin + 0.36 * n_red
            if st == 4:
                a, done = self._goto(s, A, yaw_final=math.pi / 4, tol=0.06)
                if done:
                    self.stage, self.inv0, self.timeout = 5, len(s["inv"]), 0
            elif st == 5:
                a = self._wheels(0.25, 0.0)
                a[2] = 1.0
                self.timeout += 1
                if len(s["inv"]) > self.inv0 or self.timeout > 30:
                    self.stage = 6
            else:
                g = goals["neu_left"]["pos"]
                u = s["pos"] - g
                u = u / np.linalg.norm(u)
                S = g + u * 0.42
                d = float(np.linalg.norm(S - s["pos"]))
                if d > 0.06:
                    a, _ = self._goto(s, S, tol=0.05)
                else:
                    a, ok = self._face(s, g)
                    if ok:
                        a = np.zeros(5, np.float32)
                        a[3] = 1.0          # env enforces a 0.4 s cool-down between pins
                        if len(s["inv"]) == 0:
                            self.stage = 7
        else:
            a = np.zeros(5, np.float32)
        return a
