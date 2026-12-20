"""MuJoCo modeli (MJCF) ve 3D ortam ayarları: AXON CAD robotu + CAD saha ölçüleri."""
import math
import os
from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
Z0 = 0.2137                 # robot referansının zeminden yüksekliği (CAD merkezi)
HINGE = np.array([0.0, 0.0862, 0.0649])
CLAW = np.array([0.0, 0.0595, -0.125])      # kafa yatıkken parça merkezi (robot çerçevesi)
WHEELS = np.array([[0.1441, 0.156], [0.1441, -0.0853], [-0.1489, 0.156], [-0.1489, -0.0853]])
TOGGLES = {"left": (-1.0, 0.0), "bottom": (0.0, -1.0), "right": (1.0, 0.0), "top": (0.0, 1.0)}
GOAL_NAMES = ["neu_left", "neu_top", "neu_bottom", "neu_right", "red_left", "red_bottom", "blue_right", "blue_top", "center"]
RGBA = dict(R="0.89 0.11 0.25 1", B="0 0.54 0.89 1", Y="1 0.79 0.07 1", clear="0.83 0.9 0.95 0.55", dark="0.32 0.35 0.37 1")


@dataclass
class Config3D:
    seconds: float = 15.0
    control_hz: int = 10                # karar frekansı; fizik 200 Hz. Daha sık karar rastgele keşfi yerinde saydırıyor
    dt: float = 0.005
    # sürüş (AXON Studio varsayılanları)
    rpm: float = 200.0
    gear: float = 36 / 48
    wheel_r: float = 0.034925
    side_force: float = 14.0            # N, taraf başına
    traction: float = 0.7
    track: float = 0.298
    turn_scale: float = 0.8             # dönüş aksiyonunun azami teker hızına oranı
    # mekanizma
    lift_max: float = 0.303
    lift_speed: float = 0.35            # m/s VARSAYIM
    pitch_speed: float = 1.36           # rad/s (AXON)
    roller_speed: float = 0.31          # m/s (AXON)
    intake_halfwidth: float = 0.022     # AXON
    intake_angle: float = 0.93          # |cos| eşiği (AXON)
    seat_tol: float = 0.014             # AXON: 14 mm
    seat_speed: float = 0.038           # AXON: 38 mm/s
    release_time: float = 0.12          # AXON
    interlock: bool = True              # yazılım kilidi: hizalı goal yoksa kıskaç açılmaz (parça boşa düşmez)
    toggle_reach: float = 0.025         # gövde/kıskaç ucu çubuğa bu kadar yaklaşınca toggle döner VARSAYIM
    pin_mass: float = 0.080
    cup_mass: float = 0.065
    # AWP (vex_override_env/config.py ile aynı)
    two_pins: bool = False              # hedef sırası: pin1, sol toggle, kümeden pin2, alt toggle (70 puan)
    awp_halves: int = 6
    awp_goals: int = 2
    line_tolerance: float = 0.02
    # başlangıç ve küçük rastgelelik
    start: Tuple[float, float, float] = (-1.448, -1.372, 0.0)   # field_layout.json "bottom"
    jitter_xy: float = 0.03
    jitter_yaw: float = math.radians(3)
    obs_noise_xy: float = 0.002
    obs_noise_yaw: float = math.radians(0.3)
    visual: bool = False                # CAD mesh'lerini yükle (eğitimde gerekmez)


def fmt(v):
    return " ".join(f"{x:.5g}" for x in np.atleast_1d(v))


def axis_quat(ax):
    """+z'yi ax'e taşıyan kuaterniyon (w, x, y, z)."""
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    w = 1 + ax[2]
    if w < 1e-6:
        return np.array([0.0, 1, 0, 0])
    q = np.array([w, -ax[1], ax[0], 0.0])
    return q / np.linalg.norm(q)


def _inertial(lay, joints, size, offset=(0, 0, 0)):
    """CAD kütle tablosundan (mm, kg) kütle + merkez; atalet eşdeğer kutudan."""
    sel = [(np.array(r[1:4]) * 1e-3, r[4] * (0.5 if r[0] == 17 else 1.0)) for r in lay["mass_map"] if r[0] in joints]
    m = sum(s[1] for s in sel)
    c = sum(s[0] * s[1] for s in sel) / m - np.array(offset)
    x, y, z = size
    inertia = [m / 12 * (y * y + z * z), m / 12 * (x * x + z * z), m / 12 * (x * x + y * y)]
    return f'<inertial pos="{fmt(c)}" mass="{m:.4f}" diaginertia="{fmt(inertia)}"/>'


def _halves(it, visual):
    """Parçanın iki renkli yarısı; +z yönündeki yarım halves[0]."""
    out = ""
    for k, (hk, q) in enumerate(zip(it["halves"], ("1 0 0 0", "0 1 0 0"))):
        shape = (f'type="mesh" mesh="half_{hk}" quat="{q}"' if visual
                 else f'type="cylinder" size=".036 .04" pos="0 0 {.04 if k == 0 else -.04}"')
        out += f'<geom {shape} rgba="{RGBA[hk]}" class="vis"/>'
    return out


def _field(lay, v):
    W = []
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        W.append(f'<geom name="wall{sx}{sy}" type="box" size="{fmt([.03 if sx else 1.85, .03 if sy else 1.85, .15])}" '
                 f'pos="{fmt([sx * 1.818, sy * 1.818, .15])}" rgba="0.7 0.7 0.75 {0 if v else .4}" class="fix"/>')
    for n, (x, y) in TOGGLES.items():
        W.append(f'<geom name="toggle_{n}" type="box" size="{fmt([.02 if x else .328, .02 if y else .328, .022])}" '
                 f'pos="{fmt([x * 1.806, y * 1.806, .336])}" rgba="{RGBA["Y"]}" class="vis"/>')
    for (x, y, h), n in zip(lay["goals"], GOAL_NAMES):
        for r, hh in ((.071, .032), (.03, h / 2)):
            W.append(f'<geom type="cylinder" size="{r} {hh:.4f}" pos="{fmt([x, y, hh])}" '
                     f'rgba="0.5 0.5 0.5 {0 if v else 1}" class="fix"/>')
    return W


def _pieces(cfg, lay, W, B):
    """Sahadaki parçalar. Kırmızı tarafın erişebileceği parçalar serbest cisim, gerisi sabit."""
    v, items = cfg.visual, lay["items"]
    cups = [i for i in items if i["kind"] == "cup"]
    movable = lambda p: max(abs(p[0]), abs(p[1])) < 1.6 and p[0] + p[1] < 0.3
    used, loose, seated = set(), [], {}
    for it in (i for i in items if i["kind"] == "pin"):
        p = np.array(it["pos"])
        goal = next((n for (x, y, _), n in zip(lay["goals"], GOAL_NAMES) if np.hypot(x - p[0], y - p[1]) < .02), None)
        cup = next((c for c in cups if np.hypot(*(np.array(c["pos"][:2]) - p[:2])) < .012), None)
        if goal:                        # maç başında goal üstünde duran pin
            W.append(f'<body pos="{fmt(p)}" quat="{fmt(axis_quat(it["axis"]))}">{_halves(it, v)}</body>')
            W.append(f'<geom type="cylinder" size=".038 .042" pos="{fmt([p[0], p[1], p[2] + .04])}" rgba="0 0 0 0" class="fix"/>')
            seated[goal] = list(it["halves"])
        elif cup:                       # cup içinde duran pin: ikisi tek cisim gibi davranır
            used.add(cup["id"])
            cp = np.array(cup["pos"])
            mv = movable(cp)
            (B if mv else W).append(
                f'<body name="stack{it["id"]}" pos="{fmt(cp + [0, 0, .001])}">' + ("<freejoint/>" if mv else "")
                + f'<geom type="cylinder" size=".04 .1245" pos="0 0 .0425" mass="{cfg.pin_mass + cfg.cup_mass}" '
                  f'rgba="0 0 0 0" class="{"obj" if mv else "fix"}"/>'
                + f'<body pos="0 0 {p[2] - cp[2]:.4f}" quat="{fmt(axis_quat(it["axis"]))}">{_halves(it, v)}</body>'
                + f'<body quat="{fmt(axis_quat(cup["axis"]))}">{_halves(cup, v)}</body></body>')
        else:
            loose.append(it)
    for c in cups:
        if c["id"] in used:
            continue
        p = np.array(c["pos"])
        mv = movable(p)
        (B if mv else W).append(
            f'<body name="cup{c["id"]}" pos="{fmt(p + [0, 0, .001])}">' + ("<freejoint/>" if mv else "")
            + f'<geom type="cylinder" size=".04 .0823" mass="{cfg.cup_mass}" rgba="0 0 0 0" class="{"obj" if mv else "fix"}"/>'
            + f'<body quat="{fmt(axis_quat(c["axis"]))}">{_halves(c, v)}</body></body>')
    pins = []
    preload = dict(id="preload", halves=["Y", "R"], axis=[0, 0, 1], pos=[0, 0, .5])
    for it in [preload] + loose:
        if it["pos"][0] + it["pos"][1] >= .3 and it is not preload:
            W.append(f'<body pos="{fmt(it["pos"])}" quat="{fmt(axis_quat(it["axis"]))}">{_halves(it, v)}</body>')
            continue
        name = "pin" + it["id"]
        pins.append(dict(name=name, halves=list(it["halves"]), pos=np.array(it["pos"], float), quat=axis_quat(it["axis"])))
        B.append(f'<body name="{name}" pos="{fmt(it["pos"])}"><freejoint name="{name}"/><geom name="{name}" type="cylinder" '
                 f'size=".037 .075" mass="{cfg.pin_mass}" rgba="0 0 0 0" class="obj"/>{_halves(it, v)}</body>')
    return pins, seated


def _low_names():
    """Videodaki saydam robotlar için sadeleştirilmiş mesh'ler (varsa); pencerede gizli grup 4."""
    d = os.path.join(ASSETS, "lo")
    return sorted(f[:-4] for f in os.listdir(d)) if os.path.isdir(d) else []


def _robot(cfg, lay):
    v = cfg.visual
    low = _low_names()
    lift_j, mid_j = {17, 4, 5, 34, 30, 31}, {10, 11, 12, 13, 14, 15, 16}
    base_j = {r[0] for r in lay["mass_map"]} - lift_j - mid_j

    def vis(name, rgba, off=(0, 0, 0)):
        if not v:
            return ""
        lo = f'<geom type="mesh" mesh="lo_{name}" pos="{fmt(off)}" rgba="{rgba}" class="vis" group="4"/>' if name in low else ""
        return f'<geom type="mesh" mesh="{name}" pos="{fmt(off)}" rgba="{rgba}" class="vis"/>' + lo

    metal, box = "0.68 0.75 0.82 1", f'rgba="0.6 0.65 0.75 {0 if v else .5}"'
    feet = "".join(f'<geom type="sphere" size="{cfg.wheel_r}" pos="{x} {y} {cfg.wheel_r - Z0:.4f}" friction="0.001" mass="0" '
                   f'contype="1" conaffinity="4" condim="1" priority="1" rgba="0.1 0.1 0.1 {0 if v else 1}"/>' for x, y in WHEELS)
    return f'''<body name="robot" pos="0 0 {Z0}"><freejoint name="robot"/>{_inertial(lay, base_j, (.34, .38, .2))}
      <geom type="box" size=".045 .2 .0915" pos=".132 .005 -.1115" {box} class="rob"/>
      <geom type="box" size=".045 .2 .0915" pos="-.135 .005 -.1115" {box} class="rob"/>
      <geom type="box" size=".09 .15 .027" pos="0 .05 -.1657" {box} class="rob"/>
      <geom type="box" size=".09 .045 .035" pos="0 -.15 -.079" {box} class="rob"/>
      <geom type="box" size=".09 .065 .055" pos="0 -.035 -.085" {box} class="rob"/>
      <geom type="box" size=".175 .11 .115" pos="-.003 -.085 .095" {box} class="rob"/>
      {feet}{vis("chassis", metal)}{vis("rollers", "0.15 0.73 0.56 1")}{vis("bars", "0.46 0.66 0.92 1")}
      {"".join(vis(f"wheel{i}", "0.14 0.2 0.25 1") for i in range(4))}
      <body name="mid"><joint name="mid" type="slide" axis="0 0 1" range="0 .16"/>
        {_inertial(lay, mid_j, (.25, .2, .2))}{vis("mid", metal)}</body>
      <body name="carriage"><joint name="lift" type="slide" axis="0 0 1" range="0 {cfg.lift_max}" damping="20"/>
        {_inertial(lay, {17, 30, 31}, (.28, .06, .12))}{vis("carriage", metal)}
        <body name="head" pos="{fmt(HINGE)}"><joint name="pitch" type="hinge" axis="1 0 0" range="0 1.5708" damping=".15"/>
          {_inertial(lay, {17, 4, 5, 34}, (.16, .12, .16), HINGE)}
          <geom name="heldpin" type="cylinder" size=".034 .072" pos="{fmt(CLAW - HINGE)}" quat=".70711 -.70711 0 0" rgba="0 0 0 0" class="rob"/>
          <geom type="box" size=".06 .055 .05" pos="0 -.04 -.14" {box} class="rob"/>
          {vis("head", "1 0.69 0.35 1", -HINGE)}{vis("claw4", "0.27 0.87 0.99 1", -HINGE)}{vis("claw5", "0.27 0.87 0.99 1", -HINGE)}
        </body></body></body>'''


def has_meshes():
    return os.path.exists(os.path.join(ASSETS, "chassis.stl"))


def build_xml(cfg, lay):
    """(xml, serbest pin listesi, goal'de hazır duran pin'ler) döndürür."""
    if cfg.visual and not has_meshes():     # CAD yoksa aynı fizik, basit şekillerle çizilir
        cfg = replace(cfg, visual=False)
    v, A = cfg.visual, []
    W, B = _field(lay, v), []
    if v:
        A += [f'<mesh name="lo_{n}" file="lo/{n}.stl" inertia="shell"/>' for n in _low_names()]
        for f in sorted(os.listdir(ASSETS)):
            if not f.endswith(".stl") or f == "field_ffca11.stl":   # sarı toggle çubukları ayrı çizilir (renk değişir)
                continue
            A.append(f'<mesh name="{f[:-4]}" file="{f}" inertia="shell"/>')
            if f.startswith("field_"):
                rgb = [int(f[-10:-4][i:i + 2], 16) / 255 for i in (0, 2, 4)]
                W.append(f'<geom type="mesh" mesh="{f[:-4]}" rgba="{fmt(rgb)} {.16 if "clear" in f else 1}" class="vis"/>')
    pins, seated = _pieces(cfg, lay, W, B)
    # kavranan parça kafaya kaynaklanır: parça +z'si kafa +y'sine bakar (kafa dikleşince yukarı)
    welds = "".join(f'<weld name="w{p["name"]}" body1="head" body2="{p["name"]}" relpose="{fmt(CLAW - HINGE)} .70711 -.70711 0 0" '
                    f'active="false" solref="0.01 1"/>' for p in pins)
    xml = f'''<mujoco model="vex3d"><compiler angle="radian" meshdir="{ASSETS.replace(os.sep, "/")}" autolimits="true"/>
    <option timestep="{cfg.dt}" integrator="implicitfast" cone="pyramidal" iterations="20" ls_iterations="10"/>
    <visual><headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/><map znear=".01"/></visual>
    <default><default class="vis"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
      <default class="fix"><geom contype="4" conaffinity="3" friction=".4"/></default>
      <default class="rob"><geom contype="1" conaffinity="6" friction=".3" mass="0"/></default>
      <default class="obj"><geom contype="2" conaffinity="7" friction=".5 .005 .0005" condim="4"/></default></default>
    <asset><texture type="skybox" builtin="gradient" rgb1=".16 .18 .21" rgb2=".05 .055 .065" width="64" height="256"/>{"".join(A)}</asset>
    <worldbody><light pos="0 0 4" dir="0 0 -1" diffuse=".4 .4 .4"/>
      <geom name="floor" type="plane" size="2 2 .1" rgba="0.3 0.31 0.33 {0 if v else 1}" contype="4" conaffinity="3" friction=".5"/>
      <geom type="box" size="2.55 .006 .0005" pos="0 0 .003" euler="0 0 -.7854" rgba="1 1 1 .8" class="vis"/>
      {"".join(W)}{_robot(cfg, lay)}{"".join(B)}</worldbody>
    <contact><exclude body1="robot" body2="head"/><exclude body1="robot" body2="carriage"/></contact>
    <equality><joint joint1="mid" joint2="lift" polycoef="0 .5 0 0 0"/>{welds}</equality>
    <actuator><position name="lift" joint="lift" kp="1500" kv="80" forcerange="-60 60"/>
      <position name="pitch" joint="pitch" kp="40" kv="2" forcerange="-6 6"/></actuator></mujoco>'''
    return xml, pins, seated
