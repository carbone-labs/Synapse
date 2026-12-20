"""VEX V5 Override 3D training environment (Gymnasium + PyBullet).

Physics (PyBullet, 3D): floor, perimeter, goals, loose pins, the robot (CAD box + CAD mesh) and a partner robot.
Game logic (symbolic): intake, scoring into goals, toggles, loaders, AWP / points evaluation.

The agent always plays RED (lower-left side, Autonomous Line x+y=0). For BLUE rotate the field 180 deg
(x,y)->(-x,-y), yaw+180 deg: the field is point-symmetric so the same policy can be used.
"""
from __future__ import annotations
import glob
import json
import math
import os
import random
from typing import Dict, List, Optional

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces
from pybullet_utils import bullet_client

from .config import IN, EnvConfig

HERE = os.path.dirname(os.path.abspath(__file__))
PIN_TYPES = ["RY", "BY", "YY", "RB"]
RED, BLUE, NEUTRAL = 1, -1, 0
WEDGE_COLOR = {"left": RED, "bottom": RED, "top": BLUE, "right": BLUE, "mid": NEUTRAL}
COLOR_NAME = {"red": RED, "blue": BLUE, "neutral": NEUTRAL}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class OverrideEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    # ------------------------------------------------------------------ construction
    def __init__(self, cfg: Optional[EnvConfig] = None, mode: Optional[str] = None,
                 render_mode: Optional[str] = None, partner_cards: Optional[List[dict]] = None,
                 layout_path: Optional[str] = None, seed: Optional[int] = None, **cfg_overrides):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        if mode:
            self.cfg.mode = mode
        for k, v in cfg_overrides.items():
            setattr(self.cfg, k, v)
        self.render_mode = render_mode
        self.layout = json.load(open(layout_path or os.path.join(HERE, "field_layout.json")))
        self.half = self.layout["field_half_in"] * IN
        self.mid_hw = self.layout["midfield_diamond_halfwidth_in"] * IN
        self.rng = np.random.default_rng(seed)
        if partner_cards is None:
            partner_cards = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "partner_cards", "*.json")))]
        self.partner_cards = partner_cards
        self.dt = 1.0 / self.cfg.control_hz
        self.substeps = self.cfg.physics_hz // self.cfg.control_hz
        self.skills = self.cfg.mode == "skills"
        self.T = self.cfg.skills_seconds if self.skills else self.cfg.auton_seconds
        self.max_steps = int(round(self.T * self.cfg.control_hz))
        self.has_partner = self.cfg.use_partner and not self.skills

        self.bc = None
        self._build_world()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)  # L, R, intake, score, toggle
        self.reset(seed=seed)
        n = self._obs().shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)

    # ------------------------------------------------------------------ world building
    def _build_world(self):
        c = self.cfg
        self.bc = bullet_client.BulletClient(connection_mode=p.DIRECT)
        bc = self.bc
        bc.setAdditionalSearchPath(pybullet_data.getDataPath())
        bc.setGravity(0, 0, -9.81)
        bc.setTimeStep(1.0 / c.physics_hz)
        bc.setPhysicsEngineParameter(numSolverIterations=c.solver_iterations)
        self.floor = bc.createMultiBody(0, bc.createCollisionShape(p.GEOM_BOX, halfExtents=[3, 3, 0.05]),
                                        bc.createVisualShape(p.GEOM_BOX, halfExtents=[self.half, self.half, 0.05],
                                                             rgbaColor=[0.16, 0.16, 0.17, 1]),
                                        basePosition=[0, 0, -0.05])
        bc.changeDynamics(self.floor, -1, lateralFriction=0.8)
        # perimeter walls
        self.walls = []
        t, h = 0.05, 0.15
        for sx, sy, hx, hy in [(0, self.half + t, self.half + 2 * t, t), (0, -self.half - t, self.half + 2 * t, t),
                               (self.half + t, 0, t, self.half), (-self.half - t, 0, t, self.half)]:
            w = bc.createMultiBody(0, bc.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, h]),
                                   bc.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, h], rgbaColor=[0.8, 0.8, 0.8, 1]),
                                   basePosition=[sx, sy, h])
            self.walls.append(w)
        # field markings (visual only)
        self._marking([0, 0, 0.002], -45, 2 * self.half * 1.414, 0.012, [0.95, 0.95, 1.0, 1])  # Autonomous Line (x+y=0)
        self._marking([0, 0, 0.002], 45, 2 * self.half * 1.414, 0.006, [0.6, 0.6, 0.65, 1])
        # goals: static cylinders
        self.goals: List[dict] = []
        for g in self.layout["goals"]:
            pos = np.array(g["pos"]) * IN
            col = {"alliance_red": [0.8, 0.1, 0.1, 1], "alliance_blue": [0.1, 0.3, 0.85, 1]}.get(g["kind"], [0.9, 0.8, 0.1, 1])
            hh = g["height_m"]
            body = bc.createMultiBody(0, bc.createCollisionShape(p.GEOM_CYLINDER, radius=c.goal_radius_m, height=hh),
                                      bc.createVisualShape(p.GEOM_CYLINDER, radius=c.goal_radius_m, length=hh, rgbaColor=col),
                                      basePosition=[pos[0], pos[1], hh / 2])
            side = "mid" if abs(pos[0] + pos[1]) < 1e-6 else ("red" if pos[0] + pos[1] < 0 else "blue")
            self.goals.append(dict(id=g["id"], pos=pos, kind=g["kind"], wedge=g["wedge"], side=side, body=body, pins=[]))
        # toggles (visual only, state kept symbolically)
        self.toggles = []
        for tg in self.layout["toggles"]:
            pos = np.array(tg["pos"]) * IN
            horiz = abs(pos[1]) > abs(pos[0])
            he = [tg["half_len_in"] * IN, 0.02, 0.02] if horiz else [0.02, tg["half_len_in"] * IN, 0.02]
            vb = bc.createMultiBody(0, -1, bc.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=[0.9, 0.8, 0.1, 1]),
                                    basePosition=[pos[0] * 0.985, pos[1] * 0.985, 0.03])
            self.toggles.append(dict(id=tg["id"], pos=pos, wedge=tg["wedge"], color=NEUTRAL, vis=vb))
        # loose pins: pre-create a pool, positioned in reset()
        self.pins: List[dict] = []
        n_pins = 4 * 4 + len(self.layout["singles"]) + 8 + 12
        for i in range(n_pins):
            r, L = c.pin_radius_m, c.pin_length_m
            cs = bc.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=L)
            vs = bc.createVisualShape(p.GEOM_CYLINDER, radius=r, length=L, rgbaColor=[0.9, 0.85, 0.1, 1])
            b = bc.createMultiBody(c.pin_mass_kg, cs, vs, basePosition=[50 + i * 0.2, 50, L / 2])
            bc.changeDynamics(b, -1, lateralFriction=0.6, rollingFriction=0.003, linearDamping=0.4, angularDamping=0.4)
            self.pins.append(dict(body=b, type="YY", status="parked", idx=i))
        # robot
        info = json.load(open(os.path.join(HERE, "assets", "robot_info.json")))
        L, W, H = c.robot_length_m, c.robot_width_m, c.robot_height_m
        cs = bc.createCollisionShape(p.GEOM_BOX, halfExtents=[L / 2, W / 2, H / 2])
        mesh = os.path.join(HERE, "assets", {"cad_hull": "robot_hull.obj", "cad_mesh": "robot_visual.obj"}.get(c.robot_visual, "none"))
        if os.path.exists(mesh):
            vs = bc.createVisualShape(p.GEOM_MESH, fileName=mesh, meshScale=[1, 1, 1], visualFramePosition=[0, 0, -H / 2],
                                      rgbaColor=[0.75, 0.15, 0.15, 1])
        else:
            vs = bc.createVisualShape(p.GEOM_BOX, halfExtents=[L / 2, W / 2, H / 2], rgbaColor=[0.75, 0.15, 0.15, 1])
        com = [c.robot_com_m[0], c.robot_com_m[1], c.robot_com_m[2] - H / 2]
        self.robot = bc.createMultiBody(c.robot_mass_kg, cs, vs, basePosition=[-1.4, -1.3, H / 2],
                                        baseInertialFramePosition=com)
        bc.changeDynamics(self.robot, -1, lateralFriction=0.05, linearDamping=0.02, angularDamping=0.02)
        self.Iz = bc.getDynamicsInfo(self.robot, -1)[2][2]
        # partner (kinematic)
        pcs = bc.createCollisionShape(p.GEOM_BOX, halfExtents=[L / 2, W / 2, H / 2])
        pvs = bc.createVisualShape(p.GEOM_BOX, halfExtents=[L / 2, W / 2, H / 2], rgbaColor=[0.9, 0.5, 0.1, 0.8])
        self.partner_body = bc.createMultiBody(0, pcs, pvs, basePosition=[50, 60, H / 2])
        self.loaders = [dict(l) for l in self.layout["loaders"]]

    def _marking(self, pos, yaw_deg, length, width, rgba):
        yaw = math.radians(yaw_deg)
        self.bc.createMultiBody(0, -1, self.bc.createVisualShape(p.GEOM_BOX, halfExtents=[length / 2, width, 0.001], rgbaColor=rgba),
                                basePosition=pos, baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]))

    # ------------------------------------------------------------------ helpers
    def _pose(self):
        pos, orn = self.bc.getBasePositionAndOrientation(self.robot)
        yaw = p.getEulerFromQuaternion(orn)[2]
        return np.array(pos[:2]), yaw

    def _vel(self):
        lin, ang = self.bc.getBaseVelocity(self.robot)
        pos, yaw = self._pose()
        v_f = lin[0] * math.cos(yaw) + lin[1] * math.sin(yaw)
        v_l = -lin[0] * math.sin(yaw) + lin[1] * math.cos(yaw)
        return v_f, v_l, ang[2]

    def _to_robot(self, world_delta, yaw):
        c, s = math.cos(-yaw), math.sin(-yaw)
        return np.array([c * world_delta[0] - s * world_delta[1], s * world_delta[0] + c * world_delta[1]])

    def _wedge(self, x, y):
        if abs(x) + abs(y) <= self.mid_hw:
            return "mid"
        if x < -abs(y):
            return "left"
        if y < -abs(x):
            return "bottom"
        if x > abs(y):
            return "right"
        return "top"

    def _in_midfield(self, pos):
        return abs(pos[0]) + abs(pos[1]) <= self.mid_hw

    def _park(self, pin):
        self.bc.resetBasePositionAndOrientation(pin["body"], [50 + pin["idx"] * 0.2, 50, self.cfg.pin_length_m / 2], [0, 0, 0, 1])
        self.bc.resetBaseVelocity(pin["body"], [0, 0, 0], [0, 0, 0])
        pin["status"] = "parked"

    def _place_pin(self, pin, ptype, x, y, yaw=0.0, lying=True):
        c = self.cfg
        if lying:
            orn = p.getQuaternionFromEuler([0, math.pi / 2, yaw])
            z = c.pin_radius_m + 0.001
        else:
            orn = [0, 0, 0, 1]
            z = c.pin_length_m / 2 + 0.001
        self.bc.resetBasePositionAndOrientation(pin["body"], [x, y, z], orn)
        self.bc.resetBaseVelocity(pin["body"], [0, 0, 0], [0, 0, 0])
        pin["type"] = ptype
        pin["status"] = "field"
        col = {"RY": [0.85, 0.15, 0.15, 1], "BY": [0.15, 0.3, 0.9, 1], "YY": [0.95, 0.85, 0.1, 1], "RB": [0.6, 0.2, 0.7, 1]}[ptype]
        self.bc.changeVisualShape(pin["body"], -1, rgbaColor=col)

    def _free_pin(self):
        for pn in self.pins:
            if pn["status"] == "parked":
                return pn
        return None

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c, bc, rng = self.cfg, self.bc, self.rng
        dr = c.dr_enabled
        for pn in self.pins:
            self._park(pn)
        # field objects
        jit = lambda: (rng.uniform(-c.dr_pin_xy_m, c.dr_pin_xy_m, 2) if dr else np.zeros(2))
        arms = self.layout["pin_cluster_arms"]
        dirs = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}
        for cl in self.layout["pin_clusters"]:
            cx, cy = np.array(cl["center"]) * IN
            for arm, (dx, dy) in dirs.items():
                j = jit()
                self._place_pin(self._free_pin(), arms[arm], cx + dx * 0.10 + j[0], cy + dy * 0.10 + j[1], math.atan2(dy, dx))
        for s in self.layout["singles"]:
            j = jit()
            self._place_pin(self._free_pin(), s["type"], s["pos"][0] * IN + j[0], s["pos"][1] * IN + j[1],
                            rng.uniform(0, math.pi), lying=(s["type"] == "RB"))
        # symbolic state
        for g in self.goals:
            g["pins"] = []
        for tg in self.toggles:
            tg["color"] = NEUTRAL
        self.loader_stock = {l["id"]: (l["stock"] if l["enabled"] else 0) for l in self.loaders}
        self.loader_type = {l["id"]: l["pin"] for l in self.loaders}
        if self.skills:  # manual RSC4: 3 RY + 4 BY come from the red loaders only (7 Cups ignored here)
            for l in self.loaders:
                self.loader_stock[l["id"]] = 0
            self.loader_stock["L_red_1"], self.loader_type["L_red_1"] = 3, "RY"
            self.loader_stock["L_red_2"], self.loader_type["L_red_2"] = 4, "BY"
        self.loader_cd = 0.0
        self.inv: List[str] = ["RY"]  # one Preload (red/yellow)
        self.t = 0.0
        self.steps = 0
        self.violation = False
        self.partner_contact = False
        self.cool_score = self.cool_toggle = 0.0
        self.last_action = np.zeros(5, np.float32)
        self.v_cmd = self.w_cmd = 0.0
        self.speed_scale = 1.0 + (rng.uniform(-c.dr_speed_scale, c.dr_speed_scale) if dr else 0.0)
        self.intake_q = rng.uniform(*c.dr_intake_success_prob) if dr else 1.0
        delay = int(rng.integers(0, c.dr_action_delay_steps + 1)) if dr else 0
        self._abuf = [np.zeros(5, np.float32) for _ in range(delay)]
        fr = rng.uniform(*c.dr_friction) if dr else 0.8
        bc.changeDynamics(self.floor, -1, lateralFriction=float(fr))
        # robot start
        start_key = str(rng.choice(c.dr_start_choices)) if dr else c.dr_start_choices[0]
        sx, sy, syaw = self.layout["start_poses_red"][start_key]
        self.start_key = start_key
        x = sx * IN + (rng.uniform(-c.dr_start_xy_m, c.dr_start_xy_m) if dr else 0)
        y = sy * IN + (rng.uniform(-c.dr_start_xy_m, c.dr_start_xy_m) if dr else 0)
        yaw = math.radians(syaw) + (math.radians(rng.uniform(-c.dr_start_yaw_deg, c.dr_start_yaw_deg)) if dr else 0)
        bc.resetBasePositionAndOrientation(self.robot, [x, y, c.robot_height_m / 2 + 0.002], p.getQuaternionFromEuler([0, 0, yaw]))
        bc.resetBaseVelocity(self.robot, [0, 0, 0], [0, 0, 0])
        # partner
        self.partner_pose = np.array([50.0, 60.0, 0.0])
        self.partner_card = None
        self.partner_events: List[dict] = []
        self.partner_failed_at = None
        if self.has_partner and self.partner_cards:
            card = self.partner_cards[int(rng.integers(len(self.partner_cards)))]
            self.partner_card = card
            other = "top" if start_key == "bottom" else "bottom"
            card_start = card.get("start", {}).get(other) or self.layout["start_poses_red"][other]
            self.partner_start = np.array([card_start[0] * IN, card_start[1] * IN, math.radians(card_start[2])])
            self.partner_wps = card.get("waypoints", {}).get(other, [])
            self.partner_events = [dict(e, done=False) for e in card.get("events", {}).get(other, [])]
            rel = card.get("reliability", 1.0)
            if dr and rng.random() < c.dr_partner_fail_prob + (1 - rel):
                self.partner_failed_at = rng.uniform(0, self.T)
            self.partner_pose = self.partner_start.copy()
        self._set_partner_body()
        for _ in range(5):
            bc.stepSimulation()
        self.prev_points = 0.0
        self.prev_awp = self._awp_progress()
        self.prev_phi = self._potential()
        self.agent_pins_scored = 0
        return self._obs(), {}

    # ------------------------------------------------------------------ partner (scripted, kinematic)
    def _set_partner_body(self):
        px, py, pyaw = self.partner_pose
        self.bc.resetBasePositionAndOrientation(self.partner_body, [px, py, self.cfg.robot_height_m / 2],
                                                p.getQuaternionFromEuler([0, 0, pyaw]))

    def _update_partner(self):
        if self.partner_card is None:
            return
        failed = self.partner_failed_at is not None and self.t >= self.partner_failed_at
        wps = self.partner_wps
        if not failed and wps:
            ts = [w[0] for w in wps]
            if self.t <= ts[0]:
                x, y, yw = wps[0][1], wps[0][2], wps[0][3]
            elif self.t >= ts[-1]:
                x, y, yw = wps[-1][1], wps[-1][2], wps[-1][3]
            else:
                k = int(np.searchsorted(ts, self.t) - 1)
                f = (self.t - ts[k]) / (ts[k + 1] - ts[k])
                x = wps[k][1] + f * (wps[k + 1][1] - wps[k][1])
                y = wps[k][2] + f * (wps[k + 1][2] - wps[k][2])
                yw = wps[k][3] + f * (wps[k + 1][3] - wps[k][3])
            self.partner_pose = np.array([x * IN, y * IN, math.radians(yw)])
        self._set_partner_body()
        if failed:
            return
        for e in self.partner_events:
            if not e["done"] and self.t >= e["t"]:
                e["done"] = True
                if e["type"] == "score":
                    g = next((g for g in self.goals if g["id"] == e["goal"]), None)
                    if g and len(g["pins"]) < self.cfg.goal_capacity_pins:
                        g["pins"].append(dict(type=e.get("pin", "RY"), by="partner"))
                elif e["type"] == "toggle":
                    tg = next((t for t in self.toggles if t["id"] == e["wall"]), None)
                    if tg:
                        tg["color"] = COLOR_NAME[e.get("color", "red")]

    # ------------------------------------------------------------------ scoring / rules
    def _goal_owner(self, g, end=False):
        if g["wedge"] == "mid":
            if not end:
                return NEUTRAL
            pos, _ = self._pose()
            mine = 1 if self._in_midfield(pos) else 0
            partner = 1 if (self.partner_card is not None and self._in_midfield(self.partner_pose[:2])) else 0
            return RED if mine + partner > 0 else NEUTRAL  # (no opponent robots simulated)
        tg = next(t for t in self.toggles if t["wedge"] == g["wedge"])
        return tg["color"]

    def _halves(self, g, end=False, only_agent=False, skills=None):
        """Return list of (colour_of_scoring_alliance, points) for visible halves of the red alliance."""
        skills = self.skills if skills is None else skills
        owner = self._goal_owner(g, end)
        pts, halves = 0, 0
        for pin in g["pins"]:
            if only_agent and pin["by"] != "agent":
                continue
            for ch in pin["type"]:
                if skills:
                    wc = WEDGE_COLOR[g["wedge"]]
                    if ch == "R" and wc in (RED, NEUTRAL):
                        pts += 5; halves += 1
                    elif ch == "B" and wc in (BLUE, NEUTRAL):
                        pts += 5; halves += 1
                    elif ch == "Y" and ((wc != NEUTRAL and owner == wc) or (wc == NEUTRAL and end and self._in_midfield(self._pose()[0]))):
                        pts += 10; halves += 1
                else:
                    if ch == "R":
                        pts += 5; halves += 1
                    elif ch == "Y" and owner == RED:
                        pts += 10; halves += 1
        return pts, halves

    def _points(self, end=False, only_agent=True):
        return sum(self._halves(g, end, only_agent)[0] for g in self.goals)

    def _awp_counts(self, end=False):
        halves = goals = 0
        for g in self.goals:
            if g["side"] != "red":
                continue
            _, h = self._halves(g, end, False, skills=False)
            halves += h
            goals += 1 if h >= 2 else 0
        return halves, goals

    def _awp_progress(self):
        h, g = self._awp_counts()
        return min(h / self.cfg.awp_halves, 1.0) + min(g / self.cfg.awp_goals, 1.0)

    def _footprint_corners(self):
        pos, yaw = self._pose()
        L, W = self.cfg.robot_length_m / 2, self.cfg.robot_width_m / 2
        cs = []
        for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            cs.append(pos + np.array([sx * L * math.cos(yaw) - sy * W * math.sin(yaw), sx * L * math.sin(yaw) + sy * W * math.cos(yaw)]))
        return cs

    def _touching_perimeter(self):
        for w in self.walls:
            if self.bc.getContactPoints(self.robot, w):
                return True
        return any(max(abs(c_[0]), abs(c_[1])) > self.half - self.cfg.perimeter_contact_margin_m for c_ in self._footprint_corners())

    def _crossed_line(self):
        return any((c_[0] + c_[1]) > self.cfg.line_tolerance_m for c_ in self._footprint_corners())

    # ------------------------------------------------------------------ dynamics
    def _apply_drive(self, a):
        c = self.cfg
        pos, yaw = self._pose()
        v_f, v_l, w = self._vel()
        noise = 1.0 + (self.rng.normal(0, c.drive_noise) if c.dr_enabled else 0.0)
        al, ar = float(a[0]), float(a[1])
        v_des = 0.5 * (al + ar) * c.v_max * self.speed_scale * noise
        w_des = (ar - al) * c.v_max * self.speed_scale / c.track_width_m
        m = c.robot_mass_kg
        fx = float(np.clip(25.0 * (v_des - v_f), -c.accel_max, c.accel_max)) * m
        fy = float(np.clip(25.0 * (0.0 - v_l), -2 * c.accel_max, 2 * c.accel_max)) * m
        cs, sn = math.cos(yaw), math.sin(yaw)
        F = [fx * cs - fy * sn, fx * sn + fy * cs, 0]
        self.bc.applyExternalForce(self.robot, -1, F, [pos[0], pos[1], 0.2], p.WORLD_FRAME)
        tau = float(np.clip(25.0 * (w_des - w), -c.ang_accel_max, c.ang_accel_max)) * self.Iz
        self.bc.applyExternalTorque(self.robot, -1, [0, 0, tau], p.WORLD_FRAME)

    def _level_robot(self):
        pos, orn = self.bc.getBasePositionAndOrientation(self.robot)
        yaw = p.getEulerFromQuaternion(orn)[2]
        lin, ang = self.bc.getBaseVelocity(self.robot)
        self.bc.resetBasePositionAndOrientation(self.robot, [pos[0], pos[1], self.cfg.robot_height_m / 2 + 0.002],
                                                p.getQuaternionFromEuler([0, 0, yaw]))
        self.bc.resetBaseVelocity(self.robot, [lin[0], lin[1], 0], [0, 0, ang[2]])

    # ------------------------------------------------------------------ mechanisms (symbolic)
    def _mechanisms(self, a):
        c = self.cfg
        thr = c.action_threshold
        pos, yaw = self._pose()
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        reward = 0.0
        # intake from field
        if a[2] > thr and len(self.inv) < c.inventory_capacity:
            for pn in self.pins:
                if pn["status"] != "field" or len(self.inv) >= c.inventory_capacity:
                    continue
                pp = np.array(self.bc.getBasePositionAndOrientation(pn["body"])[0][:2])
                rel = self._to_robot(pp - pos, yaw)
                if c.intake_zone_forward[0] <= rel[0] <= c.intake_zone_forward[1] and abs(rel[1]) <= c.intake_zone_half_width:
                    if self.rng.random() <= self.intake_q:
                        self.inv.append(pn["type"])
                        self._park(pn)
                        reward += c.r_intake
                    else:
                        self.bc.resetBaseVelocity(pn["body"], [fwd[0] * 0.6, fwd[1] * 0.6, 0], [0, 0, 0])
            # loaders
            self.loader_cd = max(0.0, self.loader_cd - self.dt)
            for l in self.loaders:
                if self.loader_stock.get(l["id"], 0) > 0 and self.loader_cd <= 0 and len(self.inv) < c.inventory_capacity:
                    if np.linalg.norm(np.array(l["pos"]) * IN - pos) <= c.loader_reach + 0.25:
                        self.inv.append(self.loader_type[l["id"]])
                        self.loader_stock[l["id"]] -= 1
                        self.loader_cd = c.loader_delay_s
                        reward += c.r_loader
        else:
            self.loader_cd = max(0.0, self.loader_cd - self.dt)
        self.cool_score = max(0.0, self.cool_score - self.dt)
        self.cool_toggle = max(0.0, self.cool_toggle - self.dt)
        # score into goal / drop on floor
        if a[3] > thr and self.inv and self.cool_score <= 0:
            best = None
            for g in self.goals:
                rel = self._to_robot(g["pos"] - pos, yaw)
                d = float(np.linalg.norm(rel))
                ang = abs(math.degrees(math.atan2(rel[1], rel[0])))
                if d <= c.score_reach and ang <= c.score_half_angle_deg and len(g["pins"]) < c.goal_capacity_pins:
                    if best is None or d < best[0]:
                        best = (d, g)
            if best:
                g = best[1]
                g["pins"].append(dict(type=self.inv.pop(), by="agent"))
                self.agent_pins_scored += 1
            else:  # outtake onto the floor in front of the robot
                fp = pos + fwd * (c.robot_length_m / 2 + 0.12)
                free = self._free_pin()
                if free is not None and max(abs(fp[0]), abs(fp[1])) < self.half - 0.05:
                    self._place_pin(free, self.inv.pop(), fp[0], fp[1], yaw)
            self.cool_score = 0.4
        # toggle
        if a[4] > thr and self.cool_toggle <= 0:
            for tg in self.toggles:
                rel = self._to_robot(tg["pos"] - pos, yaw)
                if np.linalg.norm(rel) <= c.toggle_reach + 0.3 and rel[0] > 0:
                    old = tg["color"]
                    tg["color"] = RED if c.toggle_mode == "set" else {NEUTRAL: RED, RED: BLUE, BLUE: NEUTRAL}[old]
                    if tg["color"] == RED and old != RED:
                        reward += c.r_toggle_set
                    self.cool_toggle = 0.5
                    break
        return reward

    # ------------------------------------------------------------------ shaping potential
    def _target(self):
        pos, yaw = self._pose()
        c = self.cfg
        if self.inv:
            best = None
            for g in self.goals:
                ok = (g["side"] in ("red", "mid") if self.skills else g["side"] == "red") and len(g["pins"]) < c.goal_capacity_pins
                if ok:
                    d = np.linalg.norm(g["pos"] - pos)
                    if best is None or d < best[0]:
                        best = (d, g["pos"])
            return None if best is None else best[1]
        if len(self.inv) < c.inventory_capacity:
            best = None
            for pn in self.pins:
                if pn["status"] == "field" and (pn["type"] == "RY" or (self.skills and pn["type"] in ("BY", "YY"))):
                    pp = np.array(self.bc.getBasePositionAndOrientation(pn["body"])[0][:2])
                    if not self.skills and pp[0] + pp[1] > 0:
                        continue
                    d = np.linalg.norm(pp - pos)
                    if best is None or d < best[0]:
                        best = (d, pp)
            return None if best is None else best[1]
        return None

    def _potential(self):
        tgt = self._target()
        if tgt is None:
            return 0.0
        pos, _ = self._pose()
        return -self.cfg.r_shaping * min(float(np.linalg.norm(tgt - pos)), 3.0)

    # ------------------------------------------------------------------ observation
    def _obs(self):
        c = self.cfg
        pos, yaw = self._pose()
        v_f, v_l, w = self._vel()
        H = self.half
        if c.dr_enabled:
            pos_o = pos + self.rng.normal(0, c.dr_obs_noise_xy_m, 2)
            yaw_o = yaw + math.radians(self.rng.normal(0, c.dr_obs_noise_yaw_deg))
        else:
            pos_o, yaw_o = pos, yaw
        o = [pos_o[0] / H, pos_o[1] / H, math.cos(yaw_o), math.sin(yaw_o), v_f / c.v_max, v_l / c.v_max, w / 6.0]
        o.append(max(0.0, 1.0 - self.t / self.T))
        cnt = [self.inv.count(t) / c.inventory_capacity for t in PIN_TYPES]
        o += cnt + [len(self.inv) / c.inventory_capacity]
        o += [tg["color"] for tg in self.toggles]
        # nearest loose pins
        loose = []
        for pn in self.pins:
            if pn["status"] == "field":
                pp = np.array(self.bc.getBasePositionAndOrientation(pn["body"])[0][:2])
                loose.append((np.linalg.norm(pp - pos), pp, pn["type"]))
        loose.sort(key=lambda z: z[0])
        for i in range(c.k_pins):
            if i < len(loose):
                rel = self._to_robot(loose[i][1] - pos, yaw)
                oh = [1.0 if loose[i][2] == t else 0.0 for t in PIN_TYPES]
                o += [rel[0] / H, rel[1] / H] + oh + [1.0]
            else:
                o += [0.0] * 7
        for g in self.goals:
            rel = self._to_robot(g["pos"] - pos, yaw)
            _, h = self._halves(g, False, False, skills=False)
            o += [rel[0] / H, rel[1] / H, h / 6.0, 1.0 - len(g["pins"]) / c.goal_capacity_pins]
        for tg in self.toggles:
            rel = self._to_robot(tg["pos"] - pos, yaw)
            o += [rel[0] / H, rel[1] / H]
        for l in self.loaders:
            if l["side"] == "neutral":
                continue
            rel = self._to_robot(np.array(l["approach"]) * IN - pos, yaw)
            o += [rel[0] / H, rel[1] / H, self.loader_stock.get(l["id"], 0) / 5.0]
        if self.has_partner and self.partner_card is not None:
            rel = self._to_robot(self.partner_pose[:2] - pos, yaw)
            pc = sum(1 for g in self.goals for pn in g["pins"] if pn["by"] == "partner") / 3.0
            o += [rel[0] / H, rel[1] / H, pc, 1.0]
        else:
            o += [0.0, 0.0, 0.0, 0.0]
        h, gg = self._awp_counts()
        o += [min(h / c.awp_halves, 1.0), min(gg / c.awp_goals, 1.0), float(self.violation)]
        # rays
        n = c.n_rays
        starts, ends = [], []
        for k in range(n):
            a_ = yaw + 2 * math.pi * k / n
            starts.append([pos[0], pos[1], 0.15])
            ends.append([pos[0] + c.ray_length_m * math.cos(a_), pos[1] + c.ray_length_m * math.sin(a_), 0.15])
        res = self.bc.rayTestBatch(starts, ends)
        o += [r[2] if r[0] not in (-1, self.robot) else 1.0 for r in res]
        return np.array(o, np.float32)

    # ------------------------------------------------------------------ step
    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        self._abuf.append(a)
        a_eff = self._abuf.pop(0)
        for _ in range(self.substeps):
            self._apply_drive(a_eff)
            self.bc.stepSimulation()
        self._level_robot()
        self.t += self.dt
        self.steps += 1
        self._update_partner()
        r = c.r_time
        r += self._mechanisms(a_eff)
        r += c.r_action_rate * float(np.abs(a - self.last_action).sum())
        self.last_action = a
        # points
        pts = self._points(end=False)
        w_pts = c.r_score_per_point * (0.3 if c.mode == "awp" else 1.0)
        r += w_pts * (pts - self.prev_points)
        self.prev_points = pts
        # AWP progress
        if not self.skills:
            prog = self._awp_progress()
            r += c.r_awp_progress * (prog - self.prev_awp)
            self.prev_awp = prog
        # shaping (potential based)
        phi = self._potential()
        r += c.gamma * phi - self.prev_phi
        self.prev_phi = phi
        # rules
        if not self.skills and self.t <= c.auton_seconds and not self.violation and self._crossed_line():
            self.violation = True
            r += c.r_violation
        if self._touching_perimeter():
            r += c.r_wall_contact_step
        if self.has_partner and self.partner_card is not None:
            hit = len(self.bc.getContactPoints(self.robot, self.partner_body)) > 0
            if hit and not self.partner_contact:
                r += c.r_collision_partner
            self.partner_contact = hit
        done = self.steps >= self.max_steps
        info: Dict = {}
        if done:
            r_end, info = self._final()
            r += r_end
        return self._obs(), float(r), bool(done), False, info

    def _final(self):
        c = self.cfg
        pos, _ = self._pose()
        touching = self._touching_perimeter()
        halves, goals = self._awp_counts(end=True)
        awp = (not self.skills) and (not self.violation) and (not touching) and halves >= c.awp_halves and goals >= c.awp_goals
        pts = self._points(end=True)
        in_mid = self._in_midfield(pos)
        r = 0.0
        if awp:
            r += c.r_awp_bonus if c.mode == "awp" else c.r_awp_bonus * 0.4
        if not self.skills and touching:
            r += c.r_perimeter_end
        if in_mid and (self.skills or c.mode == "auton"):
            r += c.r_midfield_end
        info = dict(awp=bool(awp), halves=int(halves), goals_ok=int(goals), points=int(pts + (8 if in_mid and self.skills else 0)),
                    violation=bool(self.violation), perimeter_touch=bool(touching), partner=(self.partner_card or {}).get("name"),
                    agent_pins_scored=int(self.agent_pins_scored), start=self.start_key)
        return r, info

    # ------------------------------------------------------------------ misc
    def get_state(self):
        """Privileged state dict (used by scripted baselines, never by the learned policy)."""
        pos, yaw = self._pose()
        pins = [dict(type=pn["type"], pos=np.array(self.bc.getBasePositionAndOrientation(pn["body"])[0][:2]))
                for pn in self.pins if pn["status"] == "field"]
        return dict(pos=pos, yaw=yaw, t=self.t, inv=list(self.inv), pins=pins, goals=self.goals, toggles=self.toggles,
                    loaders=self.loaders, loader_stock=self.loader_stock, partner_pose=self.partner_pose, violation=self.violation)

    def render(self):
        w = h = 480
        view = self.bc.computeViewMatrix([0, -2.4, 3.6], [0, 0, 0], [0, 0, 1])
        proj = self.bc.computeProjectionMatrixFOV(60, 1.0, 0.1, 20)
        img = self.bc.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER)[2]
        return np.reshape(img, (h, w, 4))[:, :, :3].astype(np.uint8)

    def close(self):
        if self.bc is not None:
            self.bc.disconnect()
            self.bc = None
