# Synapse

[![tests](https://github.com/carbone-labs/Synapse/actions/workflows/tests.yml/badge.svg)](https://github.com/carbone-labs/Synapse/actions/workflows/tests.yml)

A robot simulation that learns its own autonomous for VEX V5 "Override". The robot runs in a MuJoCo 3D physics field, and reinforcement learning (TRPO) improves its 15-second routine over thousands of attempts.

[Türkçe README](README.tr.md)

![24 simulated attempts at once, the best one solid](docs/demo.gif)

[Full demo video](docs/demo.mp4). The solid robot is the best of 24 simultaneous attempts; the transparent ones are the others. "The winner multiplies" is a video edit, not evolution: every stage is one policy trained further.

## Results

All numbers are from simulation, on start positions not used in training, with the strict 14 mm seating tolerance. Nothing has been tested on a real robot yet.

| Model | How it was trained | Test | Result |
|---|---|---|---|
| `models/two_pins_two_toggles` | Imitates a hand-written route, then RL | 200 starts | **200/200** full routine (2 pins + 2 toggles, AWP), 70 points |
| `models/awp_from_scratch` | RL only, no demonstrations | two sets of 100 starts | AWP in **100/100** and **99/100**, 55 points |
| `models/learning_progress` | RL only, all 10 checkpoints | training log | AWP from 0% to 98% over 500k steps |
| Hand-written 2-pin route | Found by `tune_route.py` | 220 starts | 220/220, finishes in 12.8 s on average |

Starts vary by ±3 cm and ±3°, with small sensor noise.

## Quick start

Python 3.10 or newer.

```bash
git clone https://github.com/carbone-labs/Synapse
cd Synapse
pip install -r requirements.txt

python watch3d.py --run models/two_pins_two_toggles --no-test    # watch the best model
python watch3d.py --run models/learning_progress --no-test       # watch it learn, stage by stage
python evaluate3d.py models/two_pins_two_toggles/stages/stage_010.zip --episodes 200
```

Viewer keys: Space pause, Right next stage, Down restart, Up follow camera.

The robot is drawn with simple shapes because the CAD meshes are not distributed here. Physics is identical. If you have an `AXON-Studio.html` file and the right to use it, `python -m vex3d.import_axon AXON-Studio.html` adds the detailed look.

## Reproduce the CAD viewer and 24-attempt montage

Use a trusted checkout and trusted model files. The normalizers load through Python pickle.
Start in a fresh folder with Python 3.12 and a working desktop OpenGL driver.
No training server or CUDA installation is required.

On Windows, extract the entire transfer package first. In the demo folder run
`01-Setup.cmd` once, then `02-Live.cmd`, `03-Sample24.cmd` or `04-Full24.cmd`.
For a Git checkout without meshes, drag your authorized `AXON-Studio.html` onto
`01-Setup.cmd`. The setup uses the Windows Python launcher (`py -3.12`).
The equivalent manual steps from the repository root are below.

```bash
python -m venv .venv
# Windows Command Prompt
.venv\Scripts\activate.bat
# macOS or Linux instead
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m vex3d.import_axon "/path/to/AXON-Studio.html"
```

Skip the import if the matching STL package is already installed. Import rewrites
`vex3d/assets/layout.json`. The reference HTML has SHA-256
`fe6d5954039f7bdae6ada773ea28b873f3c822858ac187ba822e3d3c6856168f`.
It supplies the robot, field and game pieces. No separate STEP import is needed.
Expect 26 STL files in `vex3d/assets` and 12 smaller robot meshes in `lo/`.
The live window should report `chassis=True, field meshes=8` and a viewer sync.
The ninth field STL is replaced by separately colored toggles. Without CAD the
viewer falls back to simple geometry. The movie requires CAD.

```bash
# Windows and Linux live window. On macOS replace python with mjpython for watch3d.py only.
python watch3d.py --run models/learning_progress --only 10 20 30 40 --no-test

# Short sample, 24 complete trials at one checkpoint, first four seconds rendered
python video.py --run models/learning_progress --stages 10 --robots 24 --seed 4242 --size 360x640 --fps 10 --seconds 4 --out runs/sample24.mp4

# Four checkpoints, 24 trials per stage, original dimensions and frame rate
python video.py --run models/learning_progress --stages 10 20 30 40 --robots 24 --seed 4242 --size 720x1280 --fps 30 --out runs/demo24.mp4
```

The headings in `docs/demo.mp4` match attempts 354, 681, 1008 and 1335.
They correspond to `models/learning_progress/stages/stage_010.zip` through
`stage_040.zip` in increments of ten. Keep each matching `stage_NNN_vecnorm.pkl`
beside its ZIP. The window shows one sampled rollout at a time (seed 777).
The montage overlays independent rollouts and selects the leader by AWP, points,
time and return. The commands use the original single-pin environment and
proximity toggles from commit `14ae5c4`. The experimental physical-toggle and
score-first work is separate. Seed 4242 is the renderer default. Fonts, sampling
and graphics drivers can change the output. The original file is about 44.27 s.

Tested on macOS with Python 3.12, MuJoCo 3.17.0, Gymnasium 1.4.0, NumPy 2.5.5,
Torch 2.16.0, SB3 and sb3-contrib 2.9.2, Pillow 13.0.0 and imageio-ffmpeg 0.8.2.
These packages are covered by `requirements.txt`. On this Mac the window synced
but mjpython could stay alive after closing. Stop the remaining viewer with Ctrl+C.
The Windows launchers require verification on a Windows desktop.

## Train your own

```bash
# A. from scratch: 1 pin + 2 toggles
python train_trpo.py --env 3d --timesteps 1_000_000 --n-envs 8 --kl 0.02 --out runs/mine

# B. 2 pins + 2 toggles: imitate the hand-written route, then improve with RL
python imitate.py --two --workers 8 --episodes 720 --rounds 8 --out runs/imitation
python train_trpo.py --env 3d --two-pins --resume runs/imitation/model.zip --warm 80_000 --batch 8000 --timesteps 3_000_000 --out runs/two
```

A checkpoint is saved every 10%. Training is CPU-bound, so more cores help more than a GPU.

`--config robot.json` overrides any `Config3D` field in `vex3d/model.py`, for example:

```json
{"rpm": 200, "gear": 0.75, "wheel_r": 0.034925, "track": 0.298, "lift_speed": 0.35}
```

This changes drive and mechanism numbers. Body shape and mass still come from the sample robot.

## How it works

- **Action (6 values, 10 Hz):** forward, turn, roller, lift rate, head pitch rate, release. Physics runs at 200 Hz.
- **Observation:** robot pose and speed, mechanism state, time left, goals and toggles relative to the claw, and the two nearest loose pins.
- **Reward:** progress toward the next sub-goal, points, AWP and finishing early. Crossing the autonomous line, tipping over, touching the perimeter at the end and knocking the corner cup into the path cost points.
- **Curriculum:** from-scratch training starts with a 60 mm seating tolerance and tightens to 14 mm as the robot succeeds.

**Simulated physically:** chassis (it can tip), lift, head, collisions, loose pieces, motor curve.
**Rule-based approximations:** roller intake, gripping, seating on a goal, toggle contact.

### Measure these on a real robot

- Lift speed, assumed 0.35 m/s
- A toggle flips when the robot comes within 25 mm
- Pre-seated yellow pins on neutral goals count toward AWP
- The claw stays closed unless it is aligned with a goal (software interlock)

## Files

| Path | Purpose |
|---|---|
| `vex3d/env3d.py`, `vex3d/model.py` | 3D environment, reward, robot and field model |
| `vex3d/scripted.py` | Hand-written reference routes |
| `train_trpo.py`, `imitate.py`, `tune_route.py` | RL, imitation learning, route search |
| `evaluate3d.py`, `watch3d.py`, `video.py` | Testing, 3D viewer, demo video (needs CAD meshes) |
| `menu.py` | Text menu for your runs; copy `server.example.json` to `server.json` to sync from a training server |
| `vex_override_env/`, `drive.py`, `watch.py`, `evaluate.py` | Earlier 2D environment, with WASD driving |
| `docs/2d-training-variables.md` | 2D environment variables (Turkish) |
| `tests/` | `python -m pytest -q tests` |

Model files are Python pickles. Load only models you trust.

## Roadmap

- Try the routine on a real robot
- Interface where a team uploads its CAD and trains its own autonomous
- Two-robot alliance autonomous
- More programs, such as VEX IQ, FTC and FRC

## License

[Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party material. Not affiliated with or endorsed by VEX Robotics.
