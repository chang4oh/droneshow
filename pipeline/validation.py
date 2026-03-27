"""
pipeline/validation.py
──────────────────────
PSO kinematic constraint checker and swarm diversity monitor.

Sources:
  • Rosas-Carrillo et al. 2025 (PSO UAV path planning) — Equations 2-4
    Turn angle θ, elevation angle ψ, altitude bounds z
  • Moon et al. 2021 (Hungarian algorithm) — diversity metrics
  • Rosas-Carrillo 2025 — D^P, D^V, D^C swarm diversity metrics
    (Equations 19-21)

The validation layer serves as a quality gate: trajectories failing
kinematic constraints are flagged for review, not discarded.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import numpy as np


Waypoint = Tuple[float, float, float, float, int, int, int]  # t,x,y,z,r,g,b


# ──────────────────────────────────────────────────────────────
# Kinematic constraint checks
# Rosas-Carrillo 2025, §2.1 Equations 2-4
# ──────────────────────────────────────────────────────────────

def _turn_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Compute the turn angle θ at waypoint p1 between segments p0→p1 and p1→p2.
    θ = arctan2(|cross|, dot) in radians.   Equation 2.
    """
    v1 = p1 - p0
    v2 = p2 - p1
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_t = np.dot(v1, v2) / (n1 * n2)
    cos_t = float(np.clip(cos_t, -1.0, 1.0))
    return math.acos(cos_t)


def _elevation_angle(p0: np.ndarray, p1: np.ndarray) -> float:
    """
    Elevation angle ψ of segment p0→p1 relative to horizontal.
    ψ = arctan(Δz / |ΔXY|).   Equation 3.
    """
    dxy = math.sqrt((p1[0]-p0[0])**2 + (p1[1]-p0[1])**2)
    dz  = p1[2] - p0[2]
    if dxy < 1e-9:
        return math.pi / 2
    return math.atan(abs(dz) / dxy)


def _segment_speed(p0: np.ndarray, p1: np.ndarray, dt: float) -> float:
    """Speed in m/s between two waypoints."""
    dist = float(np.linalg.norm(p1 - p0))
    return dist / max(dt, 1e-9)


# ──────────────────────────────────────────────────────────────
# Swarm diversity metrics
# Rosas-Carrillo 2025, §4.2 Equations 19-21
# ──────────────────────────────────────────────────────────────

def position_diversity(positions: np.ndarray) -> float:
    """
    D^P — average distance of each particle from the swarm centroid.
    Equation 19:  D^P = (1/m) Σ_j (1/n) Σ_i |x_ij - x̄_j|
    where m=dimensions, n=particles.
    """
    if len(positions) < 2:
        return 0.0
    centroid = positions.mean(axis=0)
    return float(np.mean(np.linalg.norm(positions - centroid, axis=1)))


def velocity_diversity(velocities: np.ndarray) -> float:
    """
    D^V — average deviation of each velocity from the swarm mean.
    Equation 20:  D^V = (1/m) Σ_j (1/n) Σ_i |v_ij - v̄_j|
    """
    if len(velocities) < 2:
        return 0.0
    mean_vel = velocities.mean(axis=0)
    return float(np.mean(np.linalg.norm(velocities - mean_vel, axis=1)))


def cognitive_diversity(pbests: np.ndarray) -> float:
    """
    D^C — average deviation of personal bests from the swarm mean.
    Equation 21.  In our context, pbest = last known good position.
    """
    if len(pbests) < 2:
        return 0.0
    mean_pb = pbests.mean(axis=0)
    return float(np.mean(np.linalg.norm(pbests - mean_pb, axis=1)))


# ──────────────────────────────────────────────────────────────
# Per-drone constraint check result
# ──────────────────────────────────────────────────────────────

@dataclass
class DroneValidation:
    drone_id: int
    n_violations: int = 0
    max_turn_angle: float = 0.0
    max_elevation: float = 0.0
    max_speed: float = 0.0
    altitude_violations: int = 0
    speed_violations: int = 0
    turn_violations: int = 0
    elevation_violations: int = 0
    is_valid: bool = True
    violation_steps: List[int] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────
# Per-frame diversity snapshot
# ──────────────────────────────────────────────────────────────

@dataclass
class FrameMetrics:
    timestep: int
    time: float
    dp: float = 0.0   # position diversity
    dv: float = 0.0   # velocity diversity
    dc: float = 0.0   # cognitive diversity
    n_collisions: int = 0   # pairs within min_sep
    confidence: float = 1.0


# ──────────────────────────────────────────────────────────────
# Full validation report
# ──────────────────────────────────────────────────────────────

@dataclass
class ValidationReport:
    total_drones: int
    total_steps: int
    valid_drones: int = 0
    total_violations: int = 0
    max_turn_angle: float = 0.0
    max_elevation: float = 0.0
    max_speed: float = 0.0
    drone_reports: List[DroneValidation] = field(default_factory=list)
    frame_metrics: List[FrameMetrics] = field(default_factory=list)
    review_frames: List[int] = field(default_factory=list)  # frames to review
    confidence_mean: float = 1.0
    passed: bool = True

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[validation] {status} — "
            f"{self.valid_drones}/{self.total_drones} drones valid, "
            f"{self.total_violations} violations total, "
            f"confidence={self.confidence_mean:.2f}, "
            f"{len(self.review_frames)} frames flagged for review."
        )


# ──────────────────────────────────────────────────────────────
# Main validator
# ──────────────────────────────────────────────────────────────

class TrajectoryValidator:
    """
    Validates interpolated drone trajectories against PSO kinematic
    constraints and computes per-frame swarm diversity metrics.
    """

    def __init__(self, cfg: dict):
        c = cfg['constraints']
        self.theta_max = c['theta_max']   # max turn angle (rad)
        self.psi_max   = c['psi_max']     # max elevation angle (rad)
        self.z_min     = c['z_min']       # min altitude (m)
        self.z_max     = c['z_max']       # max altitude (m)
        self.v_max     = c['v_max']       # max speed (m/s)
        self.a_max     = c['a_max']       # max acceleration (m/s²)
        self.min_sep   = cfg['fleet']['min_separation']
        self.dp_thresh = cfg['diversity']['dp_collapse_threshold']
        self.conf_min  = cfg['diversity']['confidence_min']

    def validate(
        self,
        trajectories: List[List[Waypoint]],
        scene_times: Optional[List[float]] = None,
    ) -> ValidationReport:
        """
        Run full validation on all drone trajectories.

        Args:
            trajectories: list of drone paths, each a list of
                          (t, x, y, z, r, g, b) waypoints.
            scene_times: optional list of scene boundary timestamps.
                         Turn-angle and elevation checks are skipped
                         at scene transitions (large deliberate turns
                         are expected there).

        Returns:
            ValidationReport with per-drone and per-frame results.
        """
        n_drones = len(trajectories)
        n_steps  = len(trajectories[0]) if trajectories else 0

        # Build set of "transition" timestep indices to skip for turn check
        skip_steps: Set[int] = set()
        if scene_times and trajectories:
            ts_arr = [wp[0] for wp in trajectories[0]]
            for st in scene_times:
                # Find closest timestep index to each scene boundary
                closest = min(range(len(ts_arr)), key=lambda i: abs(ts_arr[i]-st))
                for offset in range(-3, 4):
                    skip_steps.add(closest + offset)

        report = ValidationReport(
            total_drones=n_drones,
            total_steps=n_steps,
        )

        # ── Per-drone kinematic checks ──────────────────────────
        for d, traj in enumerate(trajectories):
            dv = DroneValidation(drone_id=d)

            pts = np.array([[wp[1], wp[2], wp[3]] for wp in traj])
            ts  = np.array([wp[0] for wp in traj])

            for s in range(1, len(pts)):
                dt = float(ts[s] - ts[s-1])

                # Altitude bounds
                z = pts[s][2]
                if z < self.z_min or z > self.z_max:
                    dv.altitude_violations += 1
                    dv.n_violations += 1
                    dv.violation_steps.append(s)

                # Speed
                speed = _segment_speed(pts[s-1], pts[s], dt)
                dv.max_speed = max(dv.max_speed, speed)
                if speed > self.v_max:
                    dv.speed_violations += 1
                    dv.n_violations += 1
                    dv.violation_steps.append(s)

                # Turn angle (needs 3 consecutive points)
                if s >= 2 and s not in skip_steps:
                    theta = _turn_angle(pts[s-2], pts[s-1], pts[s])
                    dv.max_turn_angle = max(dv.max_turn_angle, theta)
                    if theta > self.theta_max:
                        dv.turn_violations += 1
                        dv.n_violations += 1
                        dv.violation_steps.append(s)

                # Elevation angle — skip extreme vertical (takeoff/land) steps
                if s not in skip_steps:
                    psi = _elevation_angle(pts[s-1], pts[s])
                    dv.max_elevation = max(dv.max_elevation, psi)
                    if psi > self.psi_max:
                        dv.elevation_violations += 1
                        dv.n_violations += 1
                        dv.violation_steps.append(s)

            dv.is_valid = (dv.n_violations == 0)
            report.drone_reports.append(dv)
            report.total_violations += dv.n_violations
            report.max_turn_angle = max(report.max_turn_angle, dv.max_turn_angle)
            report.max_elevation  = max(report.max_elevation,  dv.max_elevation)
            report.max_speed      = max(report.max_speed,      dv.max_speed)

        report.valid_drones = sum(1 for dv in report.drone_reports if dv.is_valid)

        # ── Per-timestep diversity metrics ──────────────────────
        if n_steps > 0 and n_drones > 1:
            # Stack all drone positions at each timestep
            pos_all  = np.array([[[wp[1],wp[2],wp[3]] for wp in traj]
                                   for traj in trajectories])
            # shape: (n_drones, n_steps, 3)

            # Compute velocities (finite difference)
            vel_all = np.zeros_like(pos_all)
            ts_arr  = np.array([wp[0] for wp in trajectories[0]])
            dts = np.diff(ts_arr)
            for s in range(1, n_steps):
                dt = max(dts[s-1], 1e-9)
                vel_all[:, s, :] = (pos_all[:, s, :] - pos_all[:, s-1, :]) / dt

            dp_initial = position_diversity(pos_all[:, 0, :])

            for s in range(n_steps):
                positions  = pos_all[:, s, :]     # (n_drones, 3)
                velocities = vel_all[:, s, :]
                pbests     = pos_all[:, max(0,s-1), :]

                dp = position_diversity(positions)
                dv = velocity_diversity(velocities)
                dc = cognitive_diversity(pbests)

                # Count close pairs
                n_coll = 0
                for i in range(n_drones):
                    for j in range(i+1, n_drones):
                        dist = np.linalg.norm(positions[i] - positions[j])
                        if dist < self.min_sep:
                            n_coll += 1

                # Confidence: 1.0 = perfect, 0.0 = review required
                dp_ratio = dp / max(dp_initial, 1e-6)
                coll_penalty = min(n_coll * 0.1, 0.5)
                confidence = max(0.0, min(1.0, dp_ratio - coll_penalty))

                fm = FrameMetrics(
                    timestep=s,
                    time=float(ts_arr[s]),
                    dp=float(dp), dv=float(dv), dc=float(dc),
                    n_collisions=n_coll,
                    confidence=float(confidence),
                )
                report.frame_metrics.append(fm)

                if confidence < self.conf_min or n_coll > 0:
                    report.review_frames.append(s)

        # Overall confidence
        if report.frame_metrics:
            report.confidence_mean = float(
                np.mean([fm.confidence for fm in report.frame_metrics])
            )

        report.passed = (report.total_violations == 0 and
                         report.confidence_mean >= self.conf_min)

        print(report.summary())
        return report


def print_validation_report(report: ValidationReport) -> None:
    """Pretty-print the validation report."""
    print("\n" + "="*60)
    print("VALIDATION REPORT")
    print("="*60)
    print(f"  Drones:        {report.total_drones}")
    print(f"  Timesteps:     {report.total_steps}")
    print(f"  Valid drones:  {report.valid_drones}/{report.total_drones}")
    print(f"  Violations:    {report.total_violations}")
    print(f"  Max turn:      {math.degrees(report.max_turn_angle):.1f}°")
    print(f"  Max elevation: {math.degrees(report.max_elevation):.1f}°")
    print(f"  Max speed:     {report.max_speed:.2f} m/s")
    print(f"  Confidence:    {report.confidence_mean:.3f}")
    print(f"  Review frames: {len(report.review_frames)}")
    if report.review_frames[:5]:
        print(f"  First flags:   {report.review_frames[:5]}")
    print(f"  Status:        {'PASS' if report.passed else 'FAIL'}")
    print("="*60 + "\n")
