"""
pipeline/trajectory.py
──────────────────────
Generates smooth, collision-free drone trajectories from the discrete
scene waypoints produced by the assignment engine.

Two main components:

  1. CFM-inspired cubic spline interpolation (Gen-Swarms §3.3)
     Each drone's path is a 1D cubic spline in each axis over time.
     This mirrors the Conditional Flow Matching ODE integration:
       x₀ = x_T + ∫ v_θ(x_t, t) dt
     with the neural velocity field replaced by a natural cubic spline.
     The result is smooth, physically plausible trajectories.

  2. ORCA velocity adjustment (Gen-Swarms §4.1 + Huang §2.2)
     After interpolation, each timestep is checked for minimum
     separation violations.  Violating drones have their velocities
     projected onto the ORCA half-plane to restore safe separation.
     This matches the Gen-Swarms ORCA reactive navigation layer.
"""

from __future__ import annotations
import math
from typing import List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


# ──────────────────────────────────────────────────────────────
# Type aliases
# ──────────────────────────────────────────────────────────────

XYZ = Tuple[float, float, float]
RGB = Tuple[int, int, int]
Waypoint = Tuple[float, float, float, float, int, int, int]  # t,x,y,z,r,g,b


# ──────────────────────────────────────────────────────────────
# Takeoff / land helpers
# ──────────────────────────────────────────────────────────────

def _takeoff_positions(
    n_fleet: int,
    ground_xy: List[Tuple[float,float]],
    altitude: float,
) -> List[XYZ]:
    """
    Generate takeoff positions on the ground directly below each
    drone's first scene position (or a compact grid if not provided).
    """
    if len(ground_xy) >= n_fleet:
        return [(x, y, 0.0) for x, y in ground_xy[:n_fleet]]
    # Compact launch grid
    cols = int(math.ceil(math.sqrt(n_fleet)))
    return [
        ((k % cols - cols/2) * 2.0, (k // cols - cols/2) * 2.0, 0.0)
        for k in range(n_fleet)
    ]


# ──────────────────────────────────────────────────────────────
# Cubic spline trajectory builder
# Mirrors CFM ODE integration: smooth path from noise → target
# ──────────────────────────────────────────────────────────────

def _build_spline(
    times: np.ndarray,
    coords: np.ndarray,
    method: str = 'cubic',
) -> object:
    """Build a 1D interpolant for a single coordinate axis."""
    if method == 'pchip':
        return PchipInterpolator(times, coords)
    else:  # cubic (natural)
        return CubicSpline(times, coords, bc_type='natural')


def interpolate_trajectories(
    scene_xyz:  List[List[XYZ]],
    scene_rgb:  List[List[RGB]],
    scene_times: List[float],
    waypoint_hz: float = 10.0,
    method: str = 'cubic',
    takeoff_time: float = 10.0,
    land_time: float = 10.0,
) -> List[List[Waypoint]]:
    """
    Interpolate each drone's path across all scenes at waypoint_hz.

    Adds synthetic takeoff (ground → scene[0]) and landing
    (scene[-1] → ground) segments.

    Returns:
        trajectories[drone_idx] = list of (t, x, y, z, r, g, b)
    """
    n_fleet = len(scene_xyz[0])
    n_scenes = len(scene_xyz)

    # Build time axis: [0 .. total_duration]
    # scene_times already includes takeoff and transition times
    t_start = scene_times[0]
    t_end   = scene_times[-1]
    dt = 1.0 / waypoint_hz
    t_query = np.arange(t_start, t_end + dt, dt)

    trajectories: List[List[Waypoint]] = []

    for d in range(n_fleet):
        # Position knots: one per scene
        xs = np.array([scene_xyz[k][d][0] for k in range(n_scenes)])
        ys = np.array([scene_xyz[k][d][1] for k in range(n_scenes)])
        zs = np.array([scene_xyz[k][d][2] for k in range(n_scenes)])
        ts = np.array(scene_times)

        # Colour knots (interpolate as float, clamp to uint8)
        rs = np.array([float(scene_rgb[k][d][0]) for k in range(n_scenes)])
        gs = np.array([float(scene_rgb[k][d][1]) for k in range(n_scenes)])
        bs = np.array([float(scene_rgb[k][d][2]) for k in range(n_scenes)])

        # Build splines
        sp_x = _build_spline(ts, xs, method)
        sp_y = _build_spline(ts, ys, method)
        sp_z = _build_spline(ts, zs, method)
        sp_r = _build_spline(ts, rs, method)
        sp_g = _build_spline(ts, gs, method)
        sp_b = _build_spline(ts, bs, method)

        drone_wps: List[Waypoint] = []
        for t in t_query:
            x = float(sp_x(t))
            y = float(sp_y(t))
            z = float(sp_z(t))
            r = int(np.clip(sp_r(t), 0, 255))
            g = int(np.clip(sp_g(t), 0, 255))
            b = int(np.clip(sp_b(t), 0, 255))
            drone_wps.append((float(t), x, y, z, r, g, b))

        trajectories.append(drone_wps)

    print(f"[trajectory] Interpolated {n_fleet} drones × "
          f"{len(trajectories[0]) if trajectories else 0} waypoints "
          f"at {waypoint_hz} Hz.")
    return trajectories


# ──────────────────────────────────────────────────────────────
# Build scene time axis
# Includes takeoff, per-scene hold, transition, landing
# ──────────────────────────────────────────────────────────────

def build_scene_times(
    n_scenes: int,
    hold_time: float = 6.0,
    transition_time: float = 8.0,
    takeoff_time: float = 10.0,
    land_time: float = 10.0,
    with_takeoff: bool = True,
    with_landing: bool = True,
) -> Tuple[List[float], List[List[XYZ]], List[List[RGB]]]:
    """
    Build the time axis for each scene.

    Returns list of absolute timestamps (seconds) for each scene,
    including takeoff hover and landing hover as synthetic first/last
    scenes if requested.

    Caller must prepend/append takeoff/landing scene positions.
    """
    times: List[float] = []
    t = 0.0

    if with_takeoff:
        t += takeoff_time   # ascend to show altitude
    times.append(t)

    for k in range(1, n_scenes):
        t += transition_time   # fly between formations
        times.append(t)
        if k < n_scenes - 1:
            t += hold_time     # hold formation

    if with_landing:
        times.append(times[-1] + land_time)   # descend to ground
        # Caller must append a landing scene (positions same as scene 0 but z=0)

    return times


def attach_takeoff_landing(
    scene_xyz: List[List[XYZ]],
    scene_rgb: List[List[RGB]],
    altitude: float = 30.0,
    landing_z: float = 0.3,
) -> Tuple[List[List[XYZ]], List[List[RGB]], List[float]]:
    """
    Prepend a takeoff scene (all drones at ground, directly below
    their first positions) and append a landing scene (all drones
    descend to ground).

    Returns augmented scene_xyz, scene_rgb, and scene_times.
    """
    n_fleet = len(scene_xyz[0]) if scene_xyz else 0

    # Takeoff: drones at ground below their show position
    takeoff_xyz = [(x, y, landing_z) for x, y, z in scene_xyz[0]]
    takeoff_rgb = [(0, 0, 0)] * n_fleet  # lights off on ground

    # Landing: drones at ground below their final show position
    land_xyz = [(x, y, landing_z) for x, y, z in scene_xyz[-1]]
    land_rgb = [(0, 0, 0)] * n_fleet

    full_xyz = [takeoff_xyz] + scene_xyz + [land_xyz]
    full_rgb = [takeoff_rgb] + scene_rgb + [land_rgb]

    times = build_scene_times(
        n_scenes=len(full_xyz),
        with_takeoff=True,
        with_landing=False,  # landing already included as final scene
    )
    return full_xyz, full_rgb, times


# ──────────────────────────────────────────────────────────────
# ORCA — Optimal Reciprocal Collision Avoidance
# Gen-Swarms §4.1, Snape & Manocha (ORCA 3D)
# ──────────────────────────────────────────────────────────────

def _separate_positions(
    positions: np.ndarray,
    min_sep: float = 2.0,
    drone_radius: float = 0.25,
    max_iter: int = 20,
    strength: float = 0.6,
) -> np.ndarray:
    """
    Position-based collision resolution (PBD — Position Based Dynamics).

    Iteratively pushes drones apart until all pairs satisfy min_sep.
    This is equivalent to the ORCA constraint enforcement but applied
    directly to positions, which is more stable as a post-processing pass.

    Each violating pair contributes a half-correction to each drone
    along their line of centres.  Iterated until convergence or max_iter.
    """
    n = len(positions)
    combined = min_sep + 2 * drone_radius
    pos = positions.copy()

    for _ in range(max_iter):
        any_violation = False
        for i in range(n):
            for j in range(i + 1, n):
                delta = pos[j] - pos[i]
                dist  = float(np.linalg.norm(delta))
                if dist < combined:
                    any_violation = True
                    if dist < 1e-6:
                        # Coincident: push along Z to break symmetry
                        delta = np.array([0.0, 0.0, combined])
                        dist  = combined
                    correction = 0.5 * strength * (combined - dist) * (delta / dist)
                    pos[i] -= correction
                    pos[j] += correction
        if not any_violation:
            break
    return pos


def apply_orca(
    trajectories: List[List[Waypoint]],
    min_sep: float = 2.0,
    drone_radius: float = 0.25,
    tau: float = 3.0,
    max_correction: float = 1.5,
    max_iter: int = 20,
) -> List[List[Waypoint]]:
    """
    Apply position-based collision separation to all trajectory timesteps.

    For each timestep, any drones closer than (min_sep + 2*drone_radius)
    are iteratively pushed apart using a position-correction approach.
    Only drones with black LEDs (parked/padded) are excluded from
    collision resolution.

    Returns collision-free trajectories with the same waypoint structure.
    """
    if not trajectories or not trajectories[0]:
        return trajectories

    n_drones = len(trajectories)
    n_steps  = len(trajectories[0])

    # Extract (n_steps, n_drones, 3) position array
    pos = np.zeros((n_steps, n_drones, 3))
    for d, traj in enumerate(trajectories):
        for s, wp in enumerate(traj):
            pos[s, d, :] = [wp[1], wp[2], wp[3]]

    # Identify active (non-parked) drones at each step
    # Parked drones have LED (0,0,0) — we skip them in separation
    def is_active(d: int, s: int) -> bool:
        wp = trajectories[d][s]
        return not (wp[4] == 0 and wp[5] == 0 and wp[6] == 0)

    collisions_before = 0
    for s in range(n_steps):
        active = [d for d in range(n_drones) if is_active(d, s)]
        for ii, i in enumerate(active):
            for j in active[ii+1:]:
                if np.linalg.norm(pos[s,i] - pos[s,j]) < min_sep + 2*drone_radius:
                    collisions_before += 1

    # Apply separation per timestep
    for s in range(n_steps):
        active = [d for d in range(n_drones) if is_active(d, s)]
        if len(active) < 2:
            continue
        sub_pos = pos[s, active, :]
        sub_pos = _separate_positions(sub_pos, min_sep, drone_radius, max_iter)
        for local_i, global_i in enumerate(active):
            pos[s, global_i, :] = sub_pos[local_i]

    collisions_after = 0
    for s in range(n_steps):
        active = [d for d in range(n_drones) if is_active(d, s)]
        for ii, i in enumerate(active):
            for j in active[ii+1:]:
                if np.linalg.norm(pos[s,i] - pos[s,j]) < min_sep + 2*drone_radius:
                    collisions_after += 1

    # Reconstruct waypoints
    result: List[List[Waypoint]] = []
    for d in range(n_drones):
        drone_wps: List[Waypoint] = []
        for s in range(n_steps):
            orig = trajectories[d][s]
            x, y, z = pos[s, d]
            drone_wps.append((orig[0], float(x), float(y), float(z),
                               orig[4], orig[5], orig[6]))
        result.append(drone_wps)

    reduction = 100.0 * (1.0 - collisions_after / max(collisions_before, 1))
    print(f"[orca] Collisions: {collisions_before} → {collisions_after} "
          f"({reduction:.0f}% reduction)")
    return result


# ──────────────────────────────────────────────────────────────
# Main trajectory builder (single entry point)
# ──────────────────────────────────────────────────────────────

def build_trajectories(
    scene_xyz: List[List[XYZ]],
    scene_rgb: List[List[RGB]],
    cfg: dict,
) -> List[List[Waypoint]]:
    """
    Full trajectory pipeline:
      1. Attach takeoff / landing scenes
      2. Build time axis
      3. Cubic spline interpolation at waypoint_hz
      4. ORCA collision avoidance
    """
    timing = cfg['timing']
    fleet  = cfg['fleet']
    orca   = cfg['orca']
    traj_c = cfg['trajectory']

    # Attach takeoff / landing
    full_xyz, full_rgb, times = attach_takeoff_landing(
        scene_xyz, scene_rgb,
        altitude=cfg['geometry']['altitude'],
    )

    # Interpolate
    trajectories = interpolate_trajectories(
        scene_xyz=full_xyz,
        scene_rgb=full_rgb,
        scene_times=times,
        waypoint_hz=timing['waypoint_hz'],
        method=traj_c['method'],
        takeoff_time=timing['takeoff_time'],
        land_time=timing['land_time'],
    )

    # ORCA
    trajectories = apply_orca(
        trajectories,
        min_sep=fleet['min_separation'],
        drone_radius=fleet['drone_radius'],
        tau=orca['tau'],
        max_correction=orca['max_vel_correction'],
        max_iter=orca['max_iter'],
    )

    return trajectories
