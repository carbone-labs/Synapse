"""LightVecEnv işçisi. Buraya torch / stable_baselines3 import ETMEYİN."""
def worker(conn, cfg, seed):
    if type(cfg).__name__ == "Config3D":
        from vex3d.env3d import Vex3DEnv as Env
    else:
        import planar_physics
        planar_physics.ensure()
        from vex_override_env import OverrideEnv as Env
    env = Env(cfg=cfg, seed=seed)
    conn.send((env.observation_space, env.action_space))
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "step":
                obs, r, done, _, info = env.step(data)
                if done:
                    info["terminal_observation"] = obs
                    obs, _ = env.reset()
                conn.send((obs, r, done, info))
            elif cmd == "reset":
                conn.send(env.reset()[0])
            elif cmd == "set":
                setattr(env, *data)
            else:
                break
    except (EOFError, KeyboardInterrupt):
        pass
