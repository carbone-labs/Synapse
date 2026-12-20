"""3D (MuJoCo) aşamaları test et ve gerçek CAD robotuyla ekranda oynat.

  python watch3d.py --scripted                  # elle yazılmış referans otonom
  python watch3d.py --run runs/trpo3d           # 10 aşamayı test et, sonra her birini 15 sn oynat
  python watch3d.py --run runs/trpo3d --no-test --only 10 50 100

Pencerede: BOŞLUK duraklat | SAĞ OK sonraki aşama | AŞAĞI OK baştan | YUKARI OK kamera (takip/serbest)
            fare: sol tuş döndür, tekerlek yakınlaştır
"""
import argparse
import glob
import json
import os
import re
import time

import mujoco
import mujoco.viewer

from vex3d.env3d import Config3D, Vex3DEnv
from vex3d.scripted import Scripted3D

SHOW_SEED = 777


class Show:
    def __init__(self, stages, results):
        self.stages, self.results = stages, results          # [(başlık, anahtar, politika fabrikası)]
        self.env = Vex3DEnv(Config3D(visual=True))
        m = self.env.model
        visible = {m.mesh(m.geom_dataid[g]).name for g in range(m.ngeom)
                   if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_rgba[g, 3] > 0}
        fields = sum(name.startswith("field_") for name in visible)
        print(f"Live CAD: chassis={'chassis' in visible}, field meshes={fields}", flush=True)
        self.i, self.pause, self.restart, self.follow = 0, False, True, False

    def key(self, code):
        # harfler kullanılmaz: MuJoCo penceresi onları kendi görünüm kısayolları için kullanıyor (ör. W = tel kafes)
        if code == 32:
            self.pause = not self.pause
        elif code == 262:
            self.i, self.restart = (self.i + 1) % len(self.stages), True
        elif code == 264:
            self.restart = True
        elif code == 265:
            self.follow = not self.follow

    def camera(self, v):
        if self.follow:
            v.cam.lookat[:] = [*self.env.pose()[0], .2]
            v.cam.distance = 1.6

    def text(self, v, result):
        e, (title, key, _) = self.env, self.stages[self.i]
        r = self.results.get(str(key))
        left = f"{title}\nSure\nPuan\nYarim / Goal\nToggle"
        h, g = e.awp_counts()
        right = (f"{'test AWP %%%d' % round(100 * r['awp']) if r else ''}\n{e.t:.1f} / {e.T:.0f} sn\n{e.points()}\n{h}/6  {g}/2\n"
                 f"{sum(x == 1 for x in e.toggles.values())}")
        if result:
            left, right = left + "\nSONUC", right + "\n" + result
        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_200, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))

    def run(self, seconds=None):
        e, t0 = self.env, time.time()
        with mujoco.viewer.launch_passive(e.model, e.data, key_callback=self.key, show_left_ui=False, show_right_ui=False) as v:
            v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = [-.55, -.55, .1], 3.0, 60, -42
            first_frame = True
            result, wait, nxt = "", 0, time.perf_counter()
            while v.is_running() and (seconds is None or time.time() - t0 < seconds):
                if self.restart:
                    import torch
                    torch.manual_seed(SHOW_SEED)
                    with v.lock():
                        obs, _ = e.reset(seed=SHOW_SEED)
                    policy, result, wait, self.restart = self.stages[self.i][2](e), "", 0, False
                if not self.pause and not result:
                    with v.lock():
                        obs, _, done, _, info = e.step(policy(obs))
                    if done:
                        result = ("AWP EVET" if info["awp"] else "AWP HAYIR") + (" / CIZGI" if info["violation"] else "") \
                                 + (" / DEVRILDI" if info["tipped"] else "")
                elif result and not self.pause:
                    wait += 1
                    if wait > 50 and self.i < len(self.stages) - 1:
                        self.i, self.restart = self.i + 1, True
                self.camera(v)
                v.user_scn.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = 0
                self.text(v, result)
                v.sync()
                if first_frame:
                    print("MuJoCo viewer synced", flush=True)
                    first_frame = False
                nxt = max(nxt + e.dt, time.perf_counter() - .1)
                time.sleep(max(0.0, nxt - time.perf_counter()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/trpo3d")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--only", type=int, nargs="+", metavar="YÜZDE")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--deterministic", action="store_true", help="ekranda gürültüsüz politikayı oynat")
    ap.add_argument("--seconds", type=float, default=None, help="bu süre sonunda pencereyi kapat")
    a = ap.parse_args()
    # Small policies only need one CPU thread. Avoid lingering OpenMP workers on mjpython.
    import torch
    torch.set_num_threads(1)
    if a.scripted:
        Show([("Referans otonom", "scripted", lambda e: Scripted3D(e).act)], {}).run(a.seconds)
        return
    from watch import Policy, test_table
    files = {int(re.search(r"stage_(\d+)\.zip", f)[1]): f for f in glob.glob(os.path.join(a.run, "stages", "stage_*.zip"))}
    files = {k: f for k, f in sorted(files.items()) if not a.only or k in a.only}
    if not files:
        raise SystemExit(f"{a.run}/stages içinde istenen kayıt yok; önce: python train_trpo.py --env 3d")
    policies, out, results = {k: Policy(f) for k, f in files.items()}, os.path.join(a.run, "test_results.json"), {}
    if not a.no_test:
        results = test_table(Vex3DEnv(Config3D()), policies, a.episodes)
        with open(out if not a.only else out.replace(".json", "_partial.json"), "w") as f:
            json.dump(results, f, indent=1)
    elif os.path.exists(out):
        with open(out) as f:
            results = json.load(f)
    if not a.test_only:
        for p in policies.values():
            p.deterministic = a.deterministic
        Show([(f"EGITIM %{k}", k, lambda e, p=p: p) for k, p in policies.items()],
             results.get("deterministic" if a.deterministic else "sampled", {})).run(a.seconds)


if __name__ == "__main__":
    main()
