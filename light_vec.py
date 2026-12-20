"""SB3 için hafif paralel ortam: işçi süreçleri torch yüklemez (işçi başına RAM çok daha az)."""
import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from light_worker import worker


class LightVecEnv(VecEnv):
    def __init__(self, cfgs, seed=0):
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for i, cfg in enumerate(cfgs):
            parent, child = ctx.Pipe()
            pr = ctx.Process(target=worker, args=(child, cfg, seed + i), daemon=True)
            pr.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(pr)
        spaces = [c.recv() for c in self.pipes]
        super().__init__(len(cfgs), *spaces[0])

    def reset(self):
        for c in self.pipes:
            c.send(("reset", None))
        return np.stack([c.recv() for c in self.pipes])

    def step_async(self, actions):
        for c, a in zip(self.pipes, actions):
            c.send(("step", a))

    def step_wait(self):
        obs, rew, done, infos = zip(*[c.recv() for c in self.pipes])
        return np.stack(obs), np.array(rew, np.float32), np.array(done), list(infos)

    def close(self):
        for c, pr in zip(self.pipes, self.procs):
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            pr.join(timeout=5)

    def get_attr(self, name, indices=None):
        if name == "render_mode":
            return [None] * self.num_envs
        raise AttributeError(name)

    def set_attr(self, name, value, indices=None):
        for c in self.pipes:            # adımlar arasında çağrılmalı; yanıt beklenmez
            c.send(("set", (name, value)))

    def env_method(self, name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
