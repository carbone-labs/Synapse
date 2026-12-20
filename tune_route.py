"""2 pin + 2 toggle referans rotasının sayılarını arar (çapraz entropi): en erken bitiş, cup'a dokunmadan, ihlalsiz.

  python tune_route.py --workers 22 --iters 20
"""
import argparse
import json
import multiprocessing as mp

import numpy as np

REL = {"gain": 1.0, "sharp": .4, "sk": 1.0, "sv": .12, "sa": .12, "slow": .04, "rear": .08}     # diğerleri metre: 4 cm
_env = None


def score(job):
    x, seeds = job
    global _env
    from vex3d.env3d import Vex3DEnv
    from vex3d.scripted import TwoPin3D
    e = _env = _env or Vex3DEnv()
    rows = []
    for s in seeds:
        e.reset(seed=int(s))
        e.max_steps = 180                   # 18 sn: geç kalanın ne kadar geç kaldığı da görünsün
        p, t = TwoPin3D(e), 19.0
        p.X = x
        p.reset()
        done, bad = False, False
        while not done:
            _, _, done, _, i = e.step(p.act())
            bad |= e.violation
            if e.scored >= 2 and all(e.toggles[n] == 1 for n in ("left", "bottom")):
                t = e.t
                break
        rows.append((t, bad or e.tipped or bool(done and t > 18), min(e.cup_moved, 1.0)))
    r = np.array(rows, float)
    return float(r[:, 0].mean() + .5 * r[:, 0].std() + 4 * r[:, 1].mean() + 3 * r[:, 2].mean()), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--pop", type=int, default=88)
    ap.add_argument("--out", default="runs/rota.json")
    a = ap.parse_args()
    from vex3d.scripted import TwoPin3D
    keys = list(TwoPin3D.X)
    mu = np.array([TwoPin3D.X[k] for k in keys])
    sd = np.array([REL.get(k, .04) for k in keys])
    lo = np.array([.02 if k[0] in "rb" and k != "rear" else 1.0 if k in ("gain", "sk") else .5 if k == "sharp" else .1 if k[0] == "s" else -9 for k in keys])
    rng, best = np.random.default_rng(0), (1e9, None)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for it in range(a.iters):
            Z = np.maximum(mu + sd * rng.normal(size=(a.pop, len(keys))), lo)
            Z[0] = np.maximum(mu, lo)
            if best[1] is not None:
                Z[1] = best[1]
            seeds = 30_000 + 100 * it + np.arange(8)
            J = [s for s, _ in pool.map(score, [(dict(zip(keys, z)), seeds) for z in Z], chunksize=1)]
            o = np.argsort(J)
            E = Z[o[:12]]
            mu, sd = .3 * mu + .7 * E.mean(0), .3 * sd + .7 * E.std(0) + 1e-3
            best = (J[o[0]], Z[o[0]])
            print(f"tur {it}: en iyi {J[o[0]]:.2f}  merkez {J[0]:.2f}", flush=True)
        for name, z in (("merkez", mu), ("en iyi", best[1]), ("eski", np.array([TwoPin3D.X[k] for k in keys]))):
            x = {k: round(float(v), 4) for k, v in zip(keys, z)}
            r = np.concatenate([q for _, q in pool.map(score, [(x, s) for s in np.array_split(np.arange(220) + 900_000, a.workers)])])
            print(f"{name}: 15 sn'de biten %{100 * np.mean((r[:, 0] <= 15) & (r[:, 1] == 0)):.1f}  bitiş ort {r[:, 0].mean():.2f} p95 "
                  f"{np.percentile(r[:, 0], 95):.2f}  cup {r[:, 2].mean():.3f}  kötü {r[:, 1].mean():.3f}", flush=True)
            print(json.dumps(x), flush=True)
            if name != "eski":
                json.dump(x, open(a.out.replace(".json", f"_{name.replace(' ', '')}.json"), "w"))


if __name__ == "__main__":
    main()
