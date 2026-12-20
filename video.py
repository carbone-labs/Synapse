"""Demo videosu: her eğitim aşamasından çok sayıda gerçek deneme aynı sahada; en iyisi net, diğerleri hafif saydam.

  python video.py --run runs/v2_sifir --out runs/demo.mp4
  python video.py --run runs/v2_sifir --preview 6 20 40 --out runs/kare.png     # yalnızca bu saniyelerin kareleri

Sayaçtaki deneme numarası gerçektir: o ana kadarki eğitim adımı / bölüm uzunluğu. Robotlar aynı başlangıcın küçük
rastgelelikle (±3 cm, ±3°) ve örneklemeli politikayla oynanmış bölümleridir; fizikte birbirlerini etkilemezler.
"""
import argparse
import glob
import os
import re
import time

import mujoco
from mujoco.renderer import Renderer
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from vex3d.env3d import Config3D, Vex3DEnv
from vex3d.model import RGBA, has_meshes

REC_HZ, LAYERS = 50, 4
FONT = next((f for f in ("C:/Windows/Fonts/bahnschrift.ttf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "font.ttf")) if os.path.exists(f)), None)


def record(policy, n, seed):
    """n bölüm oyna; her biri için 50 Hz qpos, 10 Hz durum ve sonuç."""
    import torch
    torch.manual_seed(seed)
    env, runs = Vex3DEnv(Config3D()), []
    env.rec_every = int(round(1 / REC_HZ / env.cfg.dt))
    for k in range(n):
        env.rec = []
        obs, _ = env.reset(seed=seed + k)
        env.rec = [env.data.qpos.copy()]
        state, done, ret = [(0, 0, dict(env.toggles))], False, 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(obs))
            ret += r
            state.append((env.points(), env.awp_counts()[0], dict(env.toggles)))
        reach = next((i for i, s in enumerate(state) if s[0] == state[-1][0]), 0)     # son puana ulaşma anı
        runs.append(dict(q=np.array(env.rec, np.float32), state=state, info=info, ret=ret,
                         key=(info["awp"], info["points"], -reach, ret)))
    return runs


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Stage:
    """Sahneyi çizen taraf: ana robot + saha tek veriyle, diğer robotlar yalnızca robot geom'larıyla."""
    def __init__(self, w, h, ss):
        if not has_meshes():
            raise SystemExit("Video için CAD mesh'leri gerekir: python -m vex3d.import_axon <AXON-Studio.html>")
        self.env = e = Vex3DEnv(Config3D(visual=True))
        m = self.m = e.model
        self.w, self.h, self.ss = w, h, ss
        m.vis.global_.offwidth, m.vis.global_.offheight = w * ss, h * ss
        m.vis.quality.shadowsize, m.vis.quality.offsamples = 8192, 8
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = .38, .32
        m.light_diffuse[:], m.light_castshadow[:] = .55, 1
        m.light_pos[0], m.light_dir[0] = [-1.6, -2.4, 4.5], [.25, .42, -.87]
        pre = m.body("pinpreload").id
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if m.geom_rgba[g][3] == 0:
                m.geom_group[g] = 5
            elif m.geom_group[g] == 4:
                continue
            elif m.body_rootid[b] == e.rb or m.body_rootid[b] == pre:
                m.geom_group[g] = 2
        for g in range(m.ngeom):                        # saydamların taşıdığı pin de çizilsin
            if m.geom_bodyid[g] == pre and m.geom_group[g] == 2:
                m.geom_group[g] = 3
        self.opt_groups = [0, 1, 1, 1, 0, 0]
        self.lead = np.isin(m.geom_group, (2, 3)).astype(np.float32)
        for g in range(m.ngeom):                        # CAD karo mesh'i sadeleştirmede kırıntılı: düz zemin kullan
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name.startswith(("field_tile", "field_f6f6ef", "field_ffffff")):
                m.geom_group[g] = 5
        fl = m.geom("floor").id
        m.geom_pos[fl][2] = .0015                       # CAD'deki yarım çizgi kalıntılarını örter
        m.geom_group[fl], m.geom_size[fl][:2], m.geom_rgba[fl] = 1, [1.79, 1.79], [.30, .315, .34, 1]
        self.main, self.ghost = mujoco.MjData(m), mujoco.MjData(m)
        self.opt, self.gopt, self.fopt = mujoco.MjvOption(), mujoco.MjvOption(), mujoco.MjvOption()
        self.fopt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
        self.opt.geomgroup[:], self.gopt.geomgroup[:] = self.opt_groups, [0, 0, 0, 1, 1, 0]
        # Older imports have no low-detail robot meshes. Keep all links visible.
        detail = {m.mesh(m.geom_dataid[g]).name for g in np.flatnonzero(m.geom_group == 2)}
        low = {m.mesh(m.geom_dataid[g]).name for g in np.flatnonzero(m.geom_group == 4)}
        if not all("lo_" + name in low for name in detail):
            self.gopt.geomgroup[:] = [0, 0, 1, 1, 0, 0]
        self.r = Renderer(m, h * ss, w * ss, max_geom=8000)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.cam = mujoco.MjvCamera()

    def draw(self, qbest, toggles, ghosts, cam, alpha):
        m, scn = self.m, self.r.scene
        for n, v in toggles.items():
            m.geom_rgba[self.env.tg_geom[n]] = [float(x) for x in RGBA[{1: "R", 0: "Y", -1: "B"}[v]].split()]
        self.main.qpos[:] = qbest
        mujoco.mj_kinematics(m, self.main)
        mujoco.mj_comPos(m, self.main)
        mujoco.mj_camlight(m, self.main)
        self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = cam
        self.r.update_scene(self.main, self.cam, self.opt)
        base = self.r.render().astype(np.float32)
        if alpha > .01 and len(ghosts):
            # lider önde ve net kalsın: maskesinin içine saydam katman işlenmez
            self.r.enable_segmentation_rendering()
            self.r.update_scene(self.main, self.cam, self.opt)
            seg = self.r.render()
            self.r.disable_segmentation_rendering()
            ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], 0)
            mask = Image.fromarray((self.lead[ids] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8 * self.ss))
            keep = 1 - np.asarray(mask, np.float32)[..., None] / 255
            # her katman birkaç robotu opak çizer, sonra tek saydamlıkla karışır (parçalar birbirine binip bulanmaz)
            # gölgesiz boş sahaya göre fark eklenir: liderin ve sahanın gölgesi bozulmaz
            flags = scn.flags
            flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self.r.update_scene(self.main, self.cam, self.fopt)
            empty = self.r.render().astype(np.float32)
            out = np.zeros_like(base)
            for k in range(min(LAYERS, len(ghosts))):
                self.r.update_scene(self.main, self.cam, self.fopt)
                for q in ghosts[k::LAYERS]:
                    self.ghost.qpos[:] = q
                    mujoco.mj_kinematics(m, self.ghost)
                    mujoco.mjv_addGeoms(m, self.ghost, self.gopt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_ALL, scn)
                out += alpha * (self.r.render().astype(np.float32) - empty - out)
            flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
            base = base + keep * out
        im = Image.fromarray(np.clip(base + .5, 0, 255).astype(np.uint8))
        return im.resize((self.w, self.h), Image.LANCZOS) if self.ss > 1 else im


class Text:
    def __init__(self, w, h):
        self.w, self.h, self.u = w, h, w / 1080

    def font(self, size, weight="SemiBold"):
        if not FONT:
            return ImageFont.load_default(int(size * self.u))
        f = ImageFont.truetype(FONT, int(size * self.u))
        try:
            f.set_variation_by_name(weight)
        except OSError:
            pass
        return f

    def draw(self, im, title, sub, score, timer, fade=1.0):
        k = np.clip(1 - np.arange(self.h) / (.22 * self.h), 0, 1)[:, None, None] * .62     # yazı okunsun diye üstü hafif karart
        im = Image.fromarray((np.asarray(im, np.float32) * (1 - k)).astype(np.uint8))
        d = ImageDraw.Draw(im, "RGBA")
        u, a = self.u, int(255 * fade)
        x, y = 72 * u, 170 * u
        d.text((x, y), title, font=self.font(64), fill=(255, 255, 255, a))
        d.text((x, y + 78 * u), sub, font=self.font(36, "Regular"), fill=(255, 255, 255, int(a * .62)))
        d.text((self.w - x, y), score, font=self.font(64), fill=(255, 255, 255, a), anchor="ra")
        d.text((self.w - x, y + 78 * u), timer, font=self.font(36, "Regular"), fill=(255, 255, 255, int(a * .62)), anchor="ra")
        return im


def num(n):
    return f"{n:,}".replace(",", ".")


def timeline(gens):
    """Her aşama: kopyalar liderden ayrılır -> denemeler oynar -> lider başa sarar. (başlangıç, bitiş, aşama, tür)"""
    t, seg = 0.0, []
    for i, g in enumerate(gens):
        for kind, dur in (("split", .9), ("play", 15.0 / g["speed"]), ("hold", .7 if i < len(gens) - 1 else 2.2),
                          ("rewind", 1.1 if i < len(gens) - 1 else 0)):
            if dur:
                seg.append((t, t + dur, i, kind))
                t += dur
    return seg, t


def at(q, t):
    x = min(max(t, 0.0) * REC_HZ, len(q) - 1.001)
    i = int(x)
    return (1 - (x - i)) * q[i] + (x - i) * q[i + 1]


def frame(stage, text, gens, seg, total, t):
    a, b, i, kind = next((s for s in seg if t < s[1]), seg[-1])
    g, k = gens[i], (t - a) / (b - a)
    best, others = g["runs"][0], g["runs"][1:]
    alpha, fade = g["alpha"], 1.0
    if kind == "split":
        s, alpha, fade = 0.0, alpha * ease(k), ease(k * 2)
    elif kind == "play":
        s = k * 15.0
    elif kind == "hold":
        s = 15.0
        alpha *= 1 - ease(k * 1.5)          # kazanan sahnede tek başına kalır
    else:
        s, alpha = 15.0 * (1 - ease(k)), 0.0
        fade = 1 - ease(k * 2)
    qb = at(best["q"], s)
    st = best["state"][min(int(s * 10 + 1e-6), len(best["state"]) - 1)]
    orbit = t / total
    rq = stage.env.rq
    i0, hw = s * REC_HZ, 60                 # lideri yumuşat (±1.2 sn) ve kısmen izle
    idx = np.clip(np.arange(int(i0) - hw, int(i0) + hw + 1), 0, len(best["q"]) - 1)
    wt = np.exp(-.5 * ((np.arange(int(i0) - hw, int(i0) + hw + 1) - i0) / 28) ** 2)
    lead = (best["q"][idx, rq:rq + 2] * wt[:, None]).sum(0) / wt.sum()
    look = .42 * np.array([-.50, -.50]) + .58 * lead
    cam = ([look[0], look[1], .30], 4.5 - .3 * ease(orbit), 36 + 18 * orbit, -50 + 4 * math_sin(orbit))
    im = stage.draw(qb, st[2], [at(o["q"], s) for o in others], cam, alpha)
    title = f"Deneme {num(g['attempt'])}"
    won = sum(r["info"]["awp"] for r in g["runs"])
    sub = f"{len(g['runs'])} robot" if kind in ("split", "play") else f"AWP  {won} / {len(g['runs'])}"
    return text.draw(im, title, sub, str(st[0]), f"{s:04.1f} sn", fade)


def math_sin(x):
    return float(np.sin(np.pi * x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stages", type=int, nargs="+", default=None)
    ap.add_argument("--robots", type=int, default=24)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--ss", type=int, default=1, help="süper örnekleme")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=1, help="paralel çizim süreci (GPU'lu sunucuda 8)")
    ap.add_argument("--alpha", type=float, default=.20)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--preview", type=float, nargs="+")
    ap.add_argument("--out", default="runs/demo.mp4")
    ap.add_argument("--seconds", type=float, help="Render only the first N seconds of the montage")
    a = ap.parse_args()
    if a.jobs < 1 or a.robots < 1 or a.fps < 1 or (a.seconds is not None and not a.seconds * a.fps >= 1):
        ap.error("Expected positive jobs, robots, fps and at least one frame")
    if not has_meshes():
        ap.error("Import AXON-Studio.html or install the CAD package first")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    from policy import Policy
    files = {int(re.search(r"stage_(\d+)\.zip", f)[1]): f for f in glob.glob(os.path.join(a.run, "stages", "stage_*.zip"))}
    pcts = a.stages or sorted(files)
    if not pcts or set(pcts) - files.keys():
        ap.error("Missing requested stages in " + a.run)
    gens = []
    for j, p in enumerate(pcts):
        pol = Policy(files[p])
        runs = sorted(record(pol, a.robots, a.seed), key=lambda r: r["key"], reverse=True)
        gens.append(dict(runs=runs, attempt=pol.model.num_timesteps // 150, alpha=a.alpha, speed=1.0 if j == len(pcts) - 1 else 2.5))
        print(f"%{p}: en iyi {runs[0]['info']['points']} puan, AWP {sum(r['info']['awp'] for r in runs)}/{len(runs)}", flush=True)
    seg, total = timeline(gens)
    w, h = map(int, a.size.split("x"))
    if a.preview:
        stage, text = Stage(w, h, a.ss), Text(w, h)
        ims = [frame(stage, text, gens, seg, total, t) for t in a.preview]
        sheet = Image.new("RGB", (w * len(ims), h))
        for k, im in enumerate(ims):
            sheet.paste(im, (k * w, 0))
        sheet.save(a.out)
        print(f"toplam {total:.1f} sn")
        return
    import imageio_ffmpeg
    import multiprocessing as mp
    import subprocess
    n, t0 = int(total * a.fps), time.time()
    if a.seconds is not None:
        n = min(n, int(a.seconds * a.fps))
    a.jobs = min(a.jobs, n)
    cut = np.linspace(0, n, a.jobs + 1).astype(int)
    parts = [f"{a.out}.{k}.mp4" for k in range(a.jobs)]
    jobs = [(gens, seg, total, w, h, a.ss, a.fps, int(cut[k]), int(cut[k + 1]), parts[k], k) for k in range(a.jobs)]
    if a.jobs == 1:
        render_part(jobs[0])
    else:
        ps = [mp.get_context("spawn").Process(target=render_part, args=(x,)) for x in jobs]
        [p.start() for p in ps]
        [p.join() for p in ps]
        if any(p.exitcode for p in ps):
            raise SystemExit("bir parça çizilemedi")
    with open(a.out + ".txt", "w") as f:
        f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", a.out + ".txt", "-c", "copy",
                    "-movflags", "+faststart", a.out], check=True)
    for p in parts + [a.out + ".txt"]:
        os.remove(p)
    print(f"yazıldı: {a.out}  {n} kare, {n / a.fps:.1f} sn video, {time.time() - t0:.0f} sn sürdü")


def render_part(job):
    """[k0, k1) karelerini çizip tek parça dosyaya yazar; parçalar GPU'lara sırayla dağıtılır."""
    gens, seg, total, w, h, ss, fps, k0, k1, path, idx = job
    import imageio_ffmpeg
    stage, text = Stage(w, h, ss), Text(w, h)
    wr = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec="libx264", macro_block_size=2, quality=None,
                                     output_params=["-crf", "17", "-preset", "medium", "-threads", "4"])
    wr.send(None)
    for k in range(k0, k1):
        wr.send(np.asarray(frame(stage, text, gens, seg, total, k / fps).convert("RGB")).tobytes())
        if (k - k0) % 60 == 0:
            print(f"parça {idx}: {k - k0}/{k1 - k0}", flush=True)
    wr.close()


if __name__ == "__main__":
    main()
