"""All tunable variables of the VEX V5 Override training environment in ONE place.

Anything marked ASSUMPTION is not taken from the CAD file or the field image and must be
checked against the official game manual before the trained policy is trusted.
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple

IN = 0.0254  # inch -> metre


@dataclass
class EnvConfig:
    # ------------------------------------------------------------------ episode / modes
    mode: str = "awp"                 # "awp" | "auton" | "skills"
    auton_seconds: float = 15.0       # manual: Autonomous Period = 15 s
    skills_seconds: float = 60.0      # manual: Robot Skills = 1 minute
    control_hz: int = 20              # policy frequency
    physics_hz: int = 120             # PyBullet step frequency (120 Hz + 15 solver iterations ~ 500 control steps/s/core)
    solver_iterations: int = 15
    awp_halves: int = 6               # standard events (7 at Region Championship / Signature Events)
    awp_goals: int = 2                # standard events (3 at Region Championship / Signature Events)

    # ------------------------------------------------------------------ robot (CAD-derived unless noted)
    robot_length_m: float = 0.4307    # CAD bbox (forward axis = CAD Z)         [CAD]
    robot_width_m: float = 0.3671     # CAD bbox (lateral axis = CAD X)         [CAD]
    robot_height_m: float = 0.4273    # CAD bbox (up axis = CAD Y)              [CAD]
    robot_com_m: Tuple[float, float, float] = (-0.0151, 0.0009, 0.1037)  # [CAD] centre of mass
    robot_mass_kg: float = 7.5        # ASSUMPTION (CAD volume is a solid-steel-free estimate only)
    track_width_m: float = 0.30       # ASSUMPTION wheel-to-wheel distance for tank drive
    v_max: float = 1.40               # m/s  ASSUMPTION (blue-cartridge 4" omni drive ~1.4 m/s)
    accel_max: float = 3.5            # m/s^2 ASSUMPTION
    ang_accel_max: float = 12.0       # rad/s^2 ASSUMPTION
    drive_noise: float = 0.03         # fractional multiplicative noise on wheel speeds
    robot_visual: str = "cad_hull"    # "cad_hull" (clean silhouette) | "cad_mesh" (decimated CAD, noisy) | "box"

    # ------------------------------------------------------------------ mechanism abstraction (ASSUMPTIONS)
    inventory_capacity: int = 3       # pins the hopper holds
    intake_zone_forward: Tuple[float, float] = (0.15, 0.45)  # m ahead of the robot centre
    intake_zone_half_width: float = 0.24
    score_reach: float = 0.55         # m from robot centre to goal centre for placing a pin
    score_half_angle_deg: float = 40.0
    goal_capacity_pins: int = 3
    toggle_reach: float = 0.55
    toggle_mode: str = "set"          # "set" (flip to own colour) | "cycle" (neutral->red->blue->neutral)
    loader_reach: float = 0.55
    loader_delay_s: float = 0.5       # time between two pins coming out of a loader
    action_threshold: float = 0.3     # mechanism action fires above this value

    # ------------------------------------------------------------------ game objects (ASSUMPTIONS: sizes)
    pin_length_m: float = 0.15
    pin_radius_m: float = 0.025
    pin_mass_kg: float = 0.08
    goal_radius_m: float = 0.06

    # ------------------------------------------------------------------ rules approximations
    line_tolerance_m: float = 0.02    # footprint beyond the Autonomous Line by more than this = violation
    perimeter_contact_margin_m: float = 0.015

    # ------------------------------------------------------------------ reward weights
    r_time: float = -0.005            # per control step
    r_intake: float = 1.0             # first time a field pin is taken
    r_loader: float = 0.5
    r_score_per_point: float = 0.10   # per game point gained (5 per colour half, 10 per owned yellow half)
    r_toggle_set: float = 1.5         # toggle changed to own colour
    r_awp_progress: float = 4.0       # x delta of AWP progress in [0,2]
    r_awp_bonus: float = 30.0         # at the end if AWP earned
    r_midfield_end: float = 2.0       # skills / auton: robot ends in midfield (8 pts)
    r_violation: float = -20.0        # crossed the Autonomous Line during auton
    r_perimeter_end: float = -8.0     # touching the perimeter when the autonomous period ends (kills AWP)
    r_collision_partner: float = -2.0
    r_wall_contact_step: float = -0.02
    r_action_rate: float = -0.01      # |a_t - a_{t-1}| penalty
    r_shaping: float = 0.5            # potential-based distance shaping weight (gamma-consistent)
    gamma: float = 0.995

    # ------------------------------------------------------------------ observation
    k_pins: int = 6                   # nearest loose pins in the observation
    n_rays: int = 12
    ray_length_m: float = 1.5

    # ------------------------------------------------------------------ domain randomisation
    dr_enabled: bool = True
    dr_start_xy_m: float = 0.03       # +- start position jitter
    dr_start_yaw_deg: float = 3.0
    dr_pin_xy_m: float = 0.03
    dr_speed_scale: float = 0.10      # +-10 % wheel speed
    dr_friction: Tuple[float, float] = (0.6, 1.2)
    dr_obs_noise_xy_m: float = 0.015  # odometry noise on the observed pose
    dr_obs_noise_yaw_deg: float = 1.0
    dr_action_delay_steps: int = 1    # 0..N random delay (steps of 50 ms)
    dr_start_choices: Tuple[str, ...] = ("bottom", "top")
    dr_partner_fail_prob: float = 0.1  # partner robot stops / does not score (AWP robustness)
    dr_intake_success_prob: Tuple[float, float] = (0.85, 1.0)  # intake sometimes misses a pin

    # ------------------------------------------------------------------ partner
    use_partner: bool = True          # only in "awp"/"auton" mode
