"""Train the VEX Override environment with TRPO (Trust Region Policy Optimization) from sb3-contrib.

Her %10'da bir aşama kaydı alır (<out>/stages/stage_010.zip ... stage_100.zip); watch.py bunları test edip ekranda oynatır.

Examples
  python train_trpo.py --mode awp --stage 1 --jitter --timesteps 1_000_000
  python train_trpo.py --mode awp --stage 2 --timesteps 5_000_000 --resume runs/trpo/final_model.zip
  python train_trpo.py --mode skills --timesteps 5_000_000
  python train_trpo.py --env 3d --timesteps 1_000_000 --out runs/trpo3d      # MuJoCo + AXON CAD robotu (izle: watch3d.py)
"""
import argparse
import json
import os
import time

import planar_physics

PHYSICS = planar_physics.ensure()
from vex_override_env import EnvConfig
TOL_START = 0.060   # 3D müfredat: goal'e oturma toleransı 60 mm'den başlar, robot başardıkça gerçek 14 mm'ye iner

# torch / SB3 main() içinde import edilir: Windows'ta işçi süreçleri bu dosyayı da yükler.
INFO_KEYS = ("awp", "halves", "goals_ok", "points", "violation", "perimeter_touch", "agent_pins_scored")


def stage_config(mode="awp", stage=1, jitter=False):
    cfg = EnvConfig(mode=mode)
    if stage == 1:          # learn the basic loop first: no partner, no randomisation
        cfg.use_partner, cfg.dr_enabled = False, False
        if jitter:          # only small start / pin / sensor noise, one start box, no delay or hardware faults
            cfg.dr_enabled = True
            cfg.dr_start_choices = ("bottom",)
            cfg.dr_action_delay_steps = 0
            cfg.dr_speed_scale = 0.0
            cfg.dr_intake_success_prob = (1.0, 1.0)
            cfg.dr_friction = (0.8, 0.8)
    return cfg              # stage 2: randomisation on, partner on (default config)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="2d", choices=["2d", "3d"])
    ap.add_argument("--mode", default="awp", choices=["awp", "auton", "skills"])
    ap.add_argument("--stage", type=int, default=2, choices=[1, 2])
    ap.add_argument("--jitter", action="store_true", help="stage 1 with small start/pin/sensor noise")
    ap.add_argument("--timesteps", type=lambda s: int(s.replace("_", "")), default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--demo", type=float, default=0.0, help="3D: bölümlerin bu oranı referans yolun ortasından başlar (yarı yolda 0'a iner)")
    ap.add_argument("--kl", type=float, default=0.01, help="TRPO güven bölgesi")
    ap.add_argument("--std", type=float, default=None, help="devam ederken aksiyon gürültüsünü en az buna yükselt (yeni keşif)")
    ap.add_argument("--two-pins", action="store_true", help="3D: 2 pin + 2 toggle hedefi")
    ap.add_argument("--warm", type=lambda s: int(s.replace("_", "")), default=0, help="ilk bu kadar adımda yalnızca değer ağı öğrenir")
    ap.add_argument("--batch", type=int, default=4096, help="güncelleme başına toplam adım")
    ap.add_argument("--config", default=None, help="3D: robot ayarları (JSON; Config3D alanları, ör. web sitesinden)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/trpo")
    ap.add_argument("--resume", default=None, help="path to a saved .zip model (vecnormalize.pkl beside it is used too)")
    a = ap.parse_args()
    is3d = a.env == "3d"
    if is3d:
        from vex3d.model import Config3D
        cfg, keys, physics = Config3D(two_pins=a.two_pins), INFO_KEYS + ("toggles", "tipped"), "MuJoCo 3D"
    else:
        cfg, keys, physics = stage_config(a.mode, a.stage, a.jitter), INFO_KEYS, PHYSICS

    if a.config:
        with open(a.config, encoding="utf-8") as f:
            over = json.load(f)
        bad = [k for k in over if not hasattr(cfg, k)]
        if bad:
            raise SystemExit(f"bilinmeyen ayar: {bad}")
        for k, v in over.items():
            setattr(cfg, k, type(getattr(cfg, k))(v))

    import torch
    from sb3_contrib import TRPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
    from light_vec import LightVecEnv

    stages = os.path.join(a.out, "stages")
    os.makedirs(stages, exist_ok=True)
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(dict(vars(a), physics=physics), f, indent=1)

    class Progress(BaseCallback):
        """Save a model every 10 % and print the mean episode results of the last iterations."""
        def __init__(self):
            super().__init__()
            self.next_stage, self.eps, self.t0 = 1, [], time.time()
            self.tol, self.recent = TOL_START if not a.resume else cfg.seat_tol, []

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.recent.append(float(info["agent_pins_scored"]))
                    if info.get("assisted"):        # istatistikler yalnızca gerçek başlangıçtan
                        continue
                    self.eps.append([float(info[k]) for k in keys] + [info["episode"]["r"]])
                    for k in keys:
                        self.logger.record_mean(f"task/{k}", float(info[k]))
            return True

        def _on_rollout_start(self):      # policy has just been updated with all samples so far
            self._save_due()
            if a.warm:
                self.model.target_kl = a.kl if self.num_timesteps - self.start >= a.warm else 1e-6
            if is3d:
                frac = (self.num_timesteps - self.start) / a.timesteps
                if len(self.recent) >= 50:
                    if sum(self.recent[-50:]) / 50 > 0.6 or frac > 0.7:
                        self.tol = max(cfg.seat_tol, self.tol * 0.95)
                    self.recent = self.recent[-25:]
                venv.set_attr("seat_tol", self.tol)
                venv.set_attr("demo_prob", a.demo * max(0.0, 1 - 2 * frac))

        def _on_training_end(self):
            self._save_due()

        def _save_due(self):
            while self.next_stage <= 10 and self.num_timesteps - self.start >= a.timesteps * self.next_stage / 10:
                pct = self.next_stage * 10
                self.model.save(os.path.join(stages, f"stage_{pct:03d}"))
                venv.save(os.path.join(stages, f"stage_{pct:03d}_vecnorm.pkl"))
                m = [sum(c) / len(c) for c in zip(*self.eps[-100:])] if self.eps else []
                print(f"%{pct:3d}  {self.num_timesteps:>9,} adım  {time.time() - self.t0:5.0f} sn | son 100 bölüm: "
                      + "  ".join(f"{k}={v:.2f}" for k, v in zip(keys + ("return",), m))
                      + (f"  tolerans={1000 * self.tol:.0f}mm" if is3d else ""), flush=True)
                self.next_stage += 1

        def _on_training_start(self):
            self.start = self.num_timesteps

    torch.set_num_threads(4)
    venv = VecMonitor(LightVecEnv([cfg] * a.n_envs, seed=a.seed))
    old_norm = a.resume.replace(".zip", "_vecnorm.pkl") if a.resume else None        # aşama kaydı
    if old_norm and not os.path.exists(old_norm):
        old_norm = os.path.join(os.path.dirname(a.resume), "vecnormalize.pkl")
    if old_norm and os.path.exists(old_norm):
        venv = VecNormalize.load(old_norm, venv)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=0.995, clip_obs=10.0)
    try:
        import tensorboard  # noqa: F401
        tb = os.path.join(a.out, "tb")
    except ImportError:
        tb = None

    hp = dict(
        policy="MlpPolicy",
        n_steps=max(a.batch // a.n_envs, 1),
        batch_size=256,             # minibatch for the critic (value function) updates
        gamma=0.995,
        gae_lambda=0.95,
        learning_rate=1e-3,         # critic learning rate (the actor uses the trust region instead)
        target_kl=a.kl,             # TRPO trust-region size (max KL divergence per update)
        cg_max_steps=15,            # conjugate-gradient iterations
        cg_damping=0.1,
        n_critic_updates=10,
        line_search_shrinking_factor=0.8,
        line_search_max_iter=10,
        normalize_advantage=True,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh),
        tensorboard_log=tb,
        seed=a.seed,
        device="cpu",
    )
    model = TRPO.load(a.resume, env=venv, device="cpu", target_kl=a.kl, n_steps=max(a.batch // a.n_envs, 1)) if a.resume else TRPO(env=venv, **hp)
    if a.std:
        with torch.no_grad():
            model.policy.log_std.clamp_(min=float(torch.log(torch.tensor(a.std))))
    print(f"fizik: {physics} | {a.n_envs} ortam | {a.timesteps:,} adım", flush=True)
    model.learn(a.timesteps, callback=Progress(), progress_bar=False, reset_num_timesteps=not a.resume)
    model.save(os.path.join(a.out, "final_model"))
    venv.save(os.path.join(a.out, "vecnormalize.pkl"))
    venv.close()
    print("saved to", a.out)


if __name__ == "__main__":
    main()
