"""Evaluate a trained TRPO policy (or the scripted baseline) and optionally save snapshots.

  python evaluate.py --model runs/trpo/final_model.zip --vecnorm runs/trpo/vecnormalize.pkl --episodes 50
  python evaluate.py --scripted --episodes 20
"""
import argparse
import numpy as np
import planar_physics
planar_physics.ensure()
from vex_override_env import EnvConfig, OverrideEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="awp")
    ap.add_argument("--model")
    ap.add_argument("--vecnorm")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--snapshots", default=None, help="folder to save top-down PNG snapshots of episode 0")
    a = ap.parse_args()
    env = OverrideEnv(cfg=EnvConfig(mode=a.mode), seed=123)
    if a.scripted:
        from vex_override_env.scripted_policy import ScriptedAWP
        pol = ScriptedAWP(env)
        act = lambda o: pol.act(o)
    else:
        import pickle
        from sb3_contrib import TRPO
        model = TRPO.load(a.model, device="cpu")
        rms = pickle.load(open(a.vecnorm, "rb")).obs_rms if a.vecnorm else None
        def act(o):
            if rms is not None:
                o = np.clip((o - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10)
            return model.predict(o, deterministic=True)[0]
    res = []
    for ep in range(a.episodes):
        o, _ = env.reset(seed=1000 + ep)
        if a.scripted:
            pol.reset()
        done, R, k = False, 0.0, 0
        while not done:
            o, r, done, _, info = env.step(act(o)); R += r; k += 1
            if a.snapshots and ep == 0 and k % 40 == 0:
                import os; from PIL import Image
                os.makedirs(a.snapshots, exist_ok=True)
                Image.fromarray(env.render()).save(f"{a.snapshots}/ep0_step{k:04d}.png")
        res.append((info["awp"], info["points"], info["halves"], info["goals_ok"], info["violation"], R))
    r = np.array(res, float)
    print(f"episodes={a.episodes}  AWP rate={r[:,0].mean():.2f}  points={r[:,1].mean():.1f}  halves={r[:,2].mean():.1f}  "
          f"goals_ok={r[:,3].mean():.1f}  violation rate={r[:,4].mean():.2f}  return={r[:,5].mean():.1f}")


if __name__ == "__main__":
    main()
