"""Kayıtlı bir aşamayı (ağ + gözlem normalizasyonu) politika olarak yükler."""
import pickle

import numpy as np


class Policy:
    def __init__(self, path):
        self.deterministic = False
        from sb3_contrib import TRPO
        self.model = TRPO.load(path, device="cpu")
        with open(path.replace(".zip", "_vecnorm.pkl"), "rb") as f:
            self.rms = pickle.load(f).obs_rms

    def __call__(self, obs):
        o = np.clip((obs - self.rms.mean) / np.sqrt(self.rms.var + 1e-8), -10, 10).astype(np.float32)
        return self.model.predict(o, deterministic=self.deterministic)[0]
