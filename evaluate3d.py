"""3D politikayı (veya elle yazılmış rotayı) görülmemiş başlangıçlarda, gerçek 14 mm toleransla test eder.

  python evaluate3d.py models/awp_from_scratch/stages/stage_010.zip --episodes 100
  python evaluate3d.py --scripted            # 1 pin + 2 toggle referansı
  python evaluate3d.py --scripted --two      # 2 pin + 2 toggle referansı
"""
import argparse
import multiprocessing as mp

import numpy as np

KEYS = ("awp", "points", "agent_pins_scored", "toggles", "violation", "perimeter_touch", "tipped")


def play(job):
    path, two, sampled, seeds = job
    from vex3d.env3d import Vex3DEnv
    from vex3d.scripted import Scripted3D, TwoPin3D
    env, rows = Vex3DEnv(), []
    if path:
        import torch
        from policy import Policy
        torch.set_num_threads(1)
        torch.manual_seed(int(seeds[0]))
        policy = Policy(path)
        policy.deterministic = not sampled
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        act, done = policy if path else (TwoPin3D if two else Scripted3D)(env).act, False
        while not done:
            obs, _, done, _, info = env.step(act(obs))
        rows.append([float(info[k]) for k in KEYS])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="stage_XXX.zip (yanında stage_XXX_vecnorm.pkl olmalı)")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--two", action="store_true")
    ap.add_argument("--sampled", action="store_true", help="eğitimdeki aksiyon gürültüsüyle")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5_000_000)
    a = ap.parse_args()
    if not a.model and not a.scripted:
        ap.error("bir model yolu ya da --scripted ver")
    jobs = [(None if a.scripted else a.model, a.two, a.sampled, s)
            for s in np.array_split(np.arange(a.episodes) + a.seed, min(a.workers, a.episodes))]
    if len(jobs) == 1:
        rows = play(jobs[0])
    else:
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            rows = sum(pool.map(play, jobs), [])
    m = np.array(rows)
    print(f"episodes={len(m)}  " + "  ".join(f"{k}={v:.3f}" for k, v in zip(KEYS, m.mean(0)))
          + f"  full_2pin_2toggle={np.mean((m[:, 0] > 0) & (m[:, 2] >= 2) & (m[:, 3] >= 2)):.3f}")


if __name__ == "__main__":
    main()
