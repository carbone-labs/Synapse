"""Ağı, elle yazılmış referans otonomu taklit ederek başlatır (DAgger); sonra train_trpo.py --resume ile RL devam eder.

  python imitate.py --out runs/taklit --workers 24
  python train_trpo.py --env 3d --resume runs/taklit/model.zip --warm 60_000 --timesteps 3_000_000 --out runs/v3
"""
import argparse
import multiprocessing as mp
import os

import numpy as np


def rollout(args):
    """Bölümleri oyna; her adımda referansın o durumda ne yapacağını etiket olarak kaydet."""
    weights, beta, seeds, two = args
    from vex3d.env3d import Vex3DEnv
    from vex3d.scripted import Scripted3D, TwoPin3D
    env, X, Y, won = Vex3DEnv(), [], [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        obs, _ = env.reset(seed=int(s))
        ref, done, lead = (TwoPin3D if two else Scripted3D)(env), False, rng.random() < beta
        while not done:
            lab = ref.act()
            X.append(obs)
            Y.append(lab)
            if weights is None or lead:
                a = np.asarray(lab) + rng.normal(0, .12, 6) * (rng.random() < .7)
            else:
                (mean, std), layers = weights[0], weights[1:]
                h = np.clip((obs - mean) / std, -10, 10)
                for i, (W, b) in enumerate(layers):
                    h = W @ h + b
                    if i < len(layers) - 1:
                        h = np.tanh(h)
                a = h + rng.normal(0, .08, 6)
            obs, _, done, _, info = env.step(a)
        won.append((weights is not None and not lead, info["awp"] and (not two or info["points"] >= 70)))
    return np.array(X, np.float32), np.array(Y, np.float32), won


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/taklit")
    ap.add_argument("--two", action="store_true", help="2 pin + 2 toggle rotası (başarı = 70 puan)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--episodes", type=int, default=480, help="tur başına bölüm")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--std", type=float, default=.2)
    a = ap.parse_args()
    import torch
    from sb3_contrib import TRPO
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
    from light_vec import LightVecEnv
    from vex3d.model import Config3D

    venv = VecNormalize(VecMonitor(LightVecEnv([Config3D()], seed=0)), gamma=.995, clip_obs=10.0)
    model = TRPO("MlpPolicy", venv, gamma=.995, gae_lambda=.95, learning_rate=1e-3, target_kl=.01, cg_max_steps=15, batch_size=256,
                 n_critic_updates=10, device="cpu", policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh))
    pol = model.policy
    net = [pol.mlp_extractor.policy_net[0], pol.mlp_extractor.policy_net[2], pol.action_net]
    params = [p for m in net for p in m.parameters()]
    X, Y, weights = [], [], None
    torch.set_num_threads(8)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r in range(a.rounds):
            seeds = np.arange(a.episodes) + 1_000_000 + 10_000 * r
            res = pool.map(rollout, [(weights, .25, s, a.two) for s in np.array_split(seeds, a.workers)])
            X += [x for x, _, _ in res]
            Y += [y for _, y, _ in res]
            own = [w for _, _, ws in res for mine, w in ws if mine]
            print(f"tur {r}: {sum(map(len, X)):,} örnek" + (f" | ağın başarı oranı %{100 * np.mean(own):.0f}" if own else ""), flush=True)
            x, y = np.concatenate(X), np.concatenate(Y)
            if r == 0:
                mean, var = x.mean(0), x.var(0) + 1e-4
                venv.obs_rms.mean, venv.obs_rms.var, venv.obs_rms.count = mean.astype(np.float64), var.astype(np.float64), 1e6
            std = np.sqrt(var + 1e-8)
            tx, ty = torch.as_tensor(np.clip((x - mean) / std, -10, 10), dtype=torch.float32), torch.as_tensor(y)
            epochs = 12 if r < a.rounds - 1 else 40
            opt = torch.optim.Adam(params, lr=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            for _ in range(epochs):
                perm = torch.randperm(len(tx))
                for i in range(0, len(tx), 512):
                    k = perm[i:i + 512]
                    loss = ((net[2](torch.tanh(net[1](torch.tanh(net[0](tx[k]))))) - ty[k]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
            weights = [(mean, std)] + [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in net]
        res = pool.map(rollout, [(weights, 0.0, s, a.two) for s in np.array_split(np.arange(240) + 9_000_000, a.workers)])
        print(f"son ağ: başarı %{100 * np.mean([w for _, _, ws in res for _, w in ws]):.0f} (240 bölüm)", flush=True)
    with torch.no_grad():
        pol.log_std.fill_(float(np.log(a.std)))
    os.makedirs(a.out, exist_ok=True)
    model.save(os.path.join(a.out, "model"))
    venv.save(os.path.join(a.out, "model_vecnorm.pkl"))
    venv.close()


if __name__ == "__main__":
    main()
