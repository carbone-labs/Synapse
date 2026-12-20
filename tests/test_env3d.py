import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vex3d.env3d import Config3D, Vex3DEnv  # noqa: E402
from vex3d.scripted import Scripted3D, TwoPin3D  # noqa: E402


def play(env, act, seed):
    obs, _ = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        obs, _, done, _, info = env.step(act(obs))
    return info


def test_spaces_and_episode_length():
    env = Vex3DEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    done, n = False, 0
    while not done:
        obs, r, done, _, info = env.step(np.zeros(6))
        n += 1
        assert np.isfinite(obs).all() and np.isfinite(r)
    assert n == 150 and not info["awp"] and not info["tipped"]


def test_same_seed_gives_same_episode():
    a, b = (play(e, Scripted3D(e).act, 3) for e in (Vex3DEnv(), Vex3DEnv()))
    assert a == b


def test_scripted_route_earns_awp():
    env = Vex3DEnv()
    for seed in range(3):
        env.reset(seed=seed)
        assert play(env, Scripted3D(env).act, seed)["awp"]


def test_two_pin_route_leaves_corner_cup_alone():
    env = Vex3DEnv(Config3D(two_pins=True))
    env.reset(seed=0)
    info = play(env, TwoPin3D(env).act, 10_000)
    assert info["agent_pins_scored"] == 2 and env.cup_moved < .05


def test_viewer_model_builds_without_cad():
    Vex3DEnv(Config3D(visual=True)).reset(seed=0)


@pytest.mark.parametrize("name,pins", [("awp_from_scratch", 1), ("two_pins_two_toggles", 2)])
def test_trained_model_earns_awp(name, pins):
    pytest.importorskip("sb3_contrib")
    from policy import Policy
    p = Policy(os.path.join(ROOT, "models", name, "stages", "stage_010.zip"))
    p.deterministic = True
    env = Vex3DEnv()
    runs = [play(env, p, 5_000_000 + s) for s in range(5)]
    assert sum(r["awp"] and r["agent_pins_scored"] == pins for r in runs) >= 4
