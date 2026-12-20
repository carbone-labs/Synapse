"""Eğitimin %10, %20 ... %100 aşamalarını test et ve her birini 15 sn ekranda oynat.

  python watch.py --run runs/trpo               # test (her aşama 30 bölüm) + ekranda gösterim
  python watch.py --run runs/trpo --no-test     # yalnızca gösterim (önceki test sonuçlarıyla)
  python watch.py --run runs/trpo --test-only   # yalnızca test tablosu

Politika iki şekilde test edilir: "örneklemeli" (eğitimdeki gibi, aksiyon dağılımından çekilir) ve "gürültüsüz"
(dağılımın ortalaması). Ekranda örneklemeli hali oynar; diğeri için --deterministic.

Pencerede: 1..9 ve 0 = %10..%90 ve %100 aşamasına geç | R baştan | BOŞLUK duraklat | ESC çıkış
"""
import argparse
import glob
import json
import os
import pickle
import re

import numpy as np

from policy import Policy
import drive
from train_trpo import stage_config
from vex_override_env import OverrideEnv

TEST_SEED, SHOW_SEED = 10_000, 777   # eğitimde kullanılmayan tohumlar; gösterim tohumu tüm aşamalarda aynı


def seed_sampling(seed):
    import torch
    torch.manual_seed(seed)


def test(env, policy, episodes, deterministic):
    policy.deterministic = deterministic
    seed_sampling(TEST_SEED)
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=TEST_SEED + ep)
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy(obs))
        rows.append([info[k] for k in ("awp", "points", "halves", "goals_ok", "violation", "perimeter_touch")])
    m = np.array(rows, float).mean(0)
    return dict(zip(("awp", "points", "halves", "goals", "violation", "wall"), m.round(3).tolist()), episodes=episodes)


def test_table(env, policies, episodes):
    """İki modda tüm aşamaları test et, tabloyu yazdır."""
    results = {}
    for kind, title in (("sampled", "örneklemeli"), ("deterministic", "gürültüsüz")):
        print(f"\n{title} ({episodes} bölüm)\n"
              f"{'aşama':>6} {'AWP':>6} {'puan':>6} {'yarım':>6} {'goal':>5} {'ihlal':>6} {'duvar':>6}")
        results[kind] = {}
        for pct, pol in policies.items():
            r = results[kind][str(pct)] = test(env, pol, episodes, kind == "deterministic")
            print(f"{'%' + str(pct):>6} {r['awp']:6.0%} {r['points']:6.1f} {r['halves']:6.2f} {r['goals']:5.2f} "
                  f"{r['violation']:6.0%} {r['wall']:6.0%}", flush=True)
    return results


class Viewer(drive.App):
    def __init__(self, env, policies, results, kind):
        self.policies, self.results, self.kind = policies, results, kind
        for pol in policies.values():
            pol.deterministic = kind == "deterministic"
        self.pcts = sorted(policies)
        self.idx, self.paused, self.wait = 0, False, 0
        super().__init__(env, timed=True)
        self.root.attributes("-topmost", True)  # diğer pencerelerin arkasında açılmasın
        self.root.after(1500, lambda: self.root.attributes("-topmost", False))
        self.root.title(f"VEX Override - eğitim aşamaları  [fizik: {drive.PHYSICS}]")

    def reset(self):
        self.obs, _ = self.env.reset(seed=SHOW_SEED)
        seed_sampling(SHOW_SEED)
        self.result, self.wait = None, 0

    def on_press(self, e):
        k = e.keysym.lower()
        if k == "space":
            self.paused = not self.paused
        elif k.isdigit():
            self.idx = min((int(k) or 10) - 1, len(self.pcts) - 1)
            self.reset()
        else:
            super().on_press(e)

    def tick(self):
        if self.paused:
            return
        if self.result is not None:
            self.wait += 1
            if self.wait > 2.5 / self.env.dt and self.idx < len(self.pcts) - 1:
                self.idx += 1
                self.reset()
            return
        self.obs, _, done, _, info = self.env.step(self.policies[self.pcts[self.idx]](self.obs))
        if done:
            self.result = (f"AWP {'EVET' if info['awp'] else 'HAYIR'}   Puan {info['points']}   Yarım {info['halves']}/6"
                           f"   Goal {info['goals_ok']}/2" + ("   ÇİZGİ İHLALİ" if info["violation"] else "")
                           + ("   DUVARA TEMAS" if info["perimeter_touch"] else ""))

    def hud_text(self):
        pct = self.pcts[self.idx]
        r = self.results.get(self.kind, {}).get(str(pct))
        head = f"EĞİTİM %{pct}" + (f"   (testte AWP %{100 * r['awp']:.0f}, ort. puan {r['points']:.1f})" if r else "")
        return head + "\n" + super().hud_text()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/trpo")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--deterministic", action="store_true", help="ekranda gürültüsüz politikayı oynat")
    ap.add_argument("--only", type=int, nargs="+", metavar="YÜZDE", help="yalnızca bu aşamalar, ör. --only 10 50")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--test-only", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(a.run, "run.json")) as f:
        run = json.load(f)
    if run["physics"] != drive.PHYSICS:
        print(f"UYARI: eğitim fiziği '{run['physics']}', şimdiki '{drive.PHYSICS}' - sonuçlar karşılaştırılamaz")
    env = OverrideEnv(cfg=stage_config(run["mode"], run["stage"], run["jitter"]))
    files = {int(re.search(r"stage_(\d+)\.zip", f)[1]): f for f in glob.glob(os.path.join(a.run, "stages", "stage_*.zip"))}
    if a.only:
        files = {k: f for k, f in files.items() if k in a.only}
    if not files:
        raise SystemExit(f"{a.run}/stages içinde istenen kayıt yok; önce train_trpo.py çalıştırın")
    policies = {k: Policy(f) for k, f in sorted(files.items())}
    out = os.path.join(a.run, "test_results.json")
    results = {}
    if not a.no_test:
        results = test_table(env, policies, a.episodes)
        with open(out if not a.only else out.replace(".json", "_partial.json"), "w") as f:
            json.dump(results, f, indent=1)
    elif os.path.exists(out):
        with open(out) as f:
            results = json.load(f)
    if not a.test_only:
        Viewer(env, policies, results, "deterministic" if a.deterministic else "sampled").run()


if __name__ == "__main__":
    main()
