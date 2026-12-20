from gymnasium.envs.registration import register

from .config import EnvConfig
from .env import OverrideEnv

for _mode in ("awp", "auton", "skills"):
    register(id=f"VexOverride-{_mode}-v0", entry_point="vex_override_env.env:OverrideEnv", kwargs={"mode": _mode})

__all__ = ["OverrideEnv", "EnvConfig"]
