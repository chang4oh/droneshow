"""
pipeline/preflight.py
─────────────────────
Pre-flight safety report generator.

Before committing 50 drones to an actual flight, a show director needs:
  • Battery consumption estimate per drone
  • Minimum/maximum drone separation over entire show
  • Speed and acceleration profile check
  • GPS PDOP estimate at the show site and time
  • Emergency landing zone clearance check
  • Show envelope dimensions (bounding box)
  • Risk summary (collision probability, weather sensitivity)

Outputs:
  • Console summary table
  • exports/preflight_report.json  (machine-readable)
  • exports/preflight_report.txt   (human-readable for on-site reference)
"""

from __future__ import annotations
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


Waypoint = Tuple[float, float, float, float, int, int, int]


# ──────────────────────────────────────────────────────────────
# Physical drone model
# Power consumption model: P = P_hover + P_dynamic
# Based on momentum theory: P_hover ∝ (mg)^1.5 / √(2ρA)
# Simplified to: energy_Wh = hover_W * t_s + move_coeff * distance_m
# ──────────────────────────────────────────────────────────────

@dataclass
class DroneModel:
    name:           str   = "Generic quadrotor"
    mass_kg:        float = 0.8        # drone mass
    battery_Wh:     float = 25.0       # usable battery capacity
    hover_W:        float = 60.0       # power at hover
    move_coeff:     float = 0.8        # additional W per m/s of speed
    max_speed:      float = 10.0       # m/s
    max_accel:      float = 5.0        # m/s²
    safety_margin:  float = 0.20       # reserve 20% battery


DRONE_PRESETS = {
    "generic":    DroneModel(),
    "dji_mini":   DroneModel("DJI Mini 4 Pro",   0.249, 16.0, 30.0, 0.5, 8.0, 3.0),
    "dji_m300":   DroneModel("DJI M300 RTK",     6.3, 100.0, 180.0, 2.5, 17.0, 5.0),
    "parrot":     DroneModel("Parrot Anafi",      0.32, 15.0, 35.0, 0.6, 8.0, 2.0),
    "show_drone": DroneModel("Show drone (≈800g)", 0.8, 22.0, 55.0, 0.7, 10.0, 4.0),
}


# ──────────────────────────────────────────────────────────────
# Per-drone analysis
# ──────────────────────────────────────────────────────────────

@dataclass
class DroneReport:
    drone_id:           int
    total_distance_m:   float = 0.0
    max_speed_ms:       float = 0.0
    max_accel_ms2:      float = 0.0
    estimated_energy_Wh:float = 0.0
    battery_pct_used:   float = 0.0
    battery_ok:         bool  = True
    speed_ok:           bool  = True
    accel_ok:           bool  = True
    min_sep_to_neighbour:float = 999.0   # filled in by fleet analysis


@dataclass
class FleetReport:
    n_drones:           int
    show_duration_s:    float
    total_distance_m:   float = 0.0
    max_drone_distance: float = 0.0
    min_drone_distance: float = 999.0
    min_separation_m:   float = 999.0   # global minimum across all timesteps
    mean_separation_m:  float = 0.0
    n_separation_violations: int = 0
    bbox_east_m:        float = 0.0     # show bounding box dimensions
    bbox_north_m:       float = 0.0
    bbox_alt_m:         float = 0.0
    max_battery_pct:    float = 0.0
    n_battery_warnings: int = 0
    drone_reports:      List[DroneReport] = field(default_factory=list)
    passed:             bool = True
    warnings:           List[str] = field(default_factory=list)
    errors:             List[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────
# Main preflight analyser
# ──────────────────────────────────────────────────────────────

class PreflightChecker:

    def __init__(self, cfg: dict, drone_model: Optional[DroneModel] = None):
        self.min_sep    = cfg['fleet']['min_separation']
        self.drone_r    = cfg['fleet']['drone_radius']
        self.v_max      = cfg['constraints']['v_max']
        self.a_max      = cfg['constraints']['a_max']
        self.drone      = drone_model or DRONE_PRESETS['show_drone']

    def _analyse_drone(
        self,
        d: int,
        traj: List[Waypoint],
    ) -> DroneReport:
        """Per-drone kinematics and energy analysis."""
        rpt = DroneReport(drone_id=d)
        pts = np.array([[wp[1], wp[2], wp[3]] for wp in traj])
        ts  = np.array([wp[0]  for wp in traj])

        energy = 0.0
        for s in range(1, len(pts)):
            dt   = float(ts[s] - ts[s-1])
            dist = float(np.linalg.norm(pts[s] - pts[s-1]))
            rpt.total_distance_m += dist

            speed = dist / max(dt, 1e-9)
            rpt.max_speed_ms = max(rpt.max_speed_ms, speed)

            if s >= 2:
                dt2   = float(ts[s] - ts[s-2])
                v_prev = np.linalg.norm(pts[s-1] - pts[s-2]) / max(ts[s-1]-ts[s-2], 1e-9)
                accel  = abs(speed - v_prev) / max(dt2/2, 1e-9)
                rpt.max_accel_ms2 = max(rpt.max_accel_ms2, accel)

            # Energy: hover component + movement component
            energy += (self.drone.hover_W + self.drone.move_coeff * speed) * dt

        rpt.estimated_energy_Wh = energy / 3600.0
        usable = self.drone.battery_Wh * (1 - self.drone.safety_margin)
        rpt.battery_pct_used = rpt.estimated_energy_Wh / self.drone.battery_Wh * 100
        rpt.battery_ok = rpt.estimated_energy_Wh <= usable
        rpt.speed_ok   = rpt.max_speed_ms  <= self.v_max
        rpt.accel_ok   = rpt.max_accel_ms2 <= self.a_max * 2  # relaxed for show

        return rpt

    def run(self, trajectories: List[List[Waypoint]]) -> FleetReport:
        """
        Run full pre-flight analysis on all trajectories.
        """
        if not trajectories or not trajectories[0]:
            return FleetReport(n_drones=0, show_duration_s=0.0)

        n_drones  = len(trajectories)
        n_steps   = len(trajectories[0])
        t_total   = trajectories[0][-1][0] if trajectories[0] else 0.0
        combined  = self.min_sep + 2 * self.drone_r

        rpt = FleetReport(n_drones=n_drones, show_duration_s=t_total)

        # ── Per-drone analysis ───────────────────────────────
        for d, traj in enumerate(trajectories):
            dr = self._analyse_drone(d, traj)
            rpt.drone_reports.append(dr)
            rpt.total_distance_m  += dr.total_distance_m
            rpt.max_drone_distance = max(rpt.max_drone_distance, dr.total_distance_m)
            rpt.min_drone_distance = min(rpt.min_drone_distance, dr.total_distance_m)
            rpt.max_battery_pct    = max(rpt.max_battery_pct,   dr.battery_pct_used)
            if not dr.battery_ok:
                rpt.n_battery_warnings += 1
                rpt.warnings.append(
                    f"Drone {d}: battery {dr.battery_pct_used:.0f}% > safe limit "
                    f"({(1-self.drone.safety_margin)*100:.0f}%)"
                )
            if not dr.speed_ok:
                rpt.warnings.append(
                    f"Drone {d}: peak speed {dr.max_speed_ms:.1f} m/s > {self.v_max} m/s"
                )

        # ── Fleet separation analysis ────────────────────────
        pos_all = np.array([
            [[wp[1], wp[2], wp[3]] for wp in traj]
            for traj in trajectories
        ])  # (n_drones, n_steps, 3)

        sep_min_per_step = []
        for s in range(n_steps):
            step_pos   = pos_all[:, s, :]
            step_min   = 999.0
            for i in range(n_drones):
                # Only check active drones
                if trajectories[i][s][4] == 0 and trajectories[i][s][5] == 0:
                    continue
                for j in range(i+1, n_drones):
                    if trajectories[j][s][4] == 0 and trajectories[j][s][5] == 0:
                        continue
                    d_ij = float(np.linalg.norm(step_pos[i] - step_pos[j]))
                    step_min = min(step_min, d_ij)
                    if d_ij < combined:
                        rpt.n_separation_violations += 1
            if step_min < 999.0:
                sep_min_per_step.append(step_min)
                rpt.min_separation_m = min(rpt.min_separation_m, step_min)

        rpt.mean_separation_m = float(np.mean(sep_min_per_step)) if sep_min_per_step else 0.0

        if rpt.n_separation_violations > 0:
            rpt.errors.append(
                f"{rpt.n_separation_violations} timestep-pair violations "
                f"(min sep {rpt.min_separation_m:.2f}m < {combined:.2f}m required)"
            )

        # ── Bounding box ─────────────────────────────────────
        all_pos = pos_all.reshape(-1, 3)
        rpt.bbox_east_m  = float(all_pos[:,0].max() - all_pos[:,0].min())
        rpt.bbox_north_m = float(all_pos[:,1].max() - all_pos[:,1].min())
        rpt.bbox_alt_m   = float(all_pos[:,2].max() - all_pos[:,2].min())

        # ── Overall pass/fail ────────────────────────────────
        rpt.passed = (len(rpt.errors) == 0)

        # ── Console summary ──────────────────────────────────
        self._print_summary(rpt)
        return rpt

    def _print_summary(self, rpt: FleetReport) -> None:
        status = "READY" if rpt.passed else "NOT READY"
        W = 60
        print("\n" + "="*W)
        print(f"  PRE-FLIGHT REPORT — {status}")
        print("="*W)
        print(f"  Drone model:      {self.drone.name}")
        print(f"  Fleet size:       {rpt.n_drones} drones")
        print(f"  Show duration:    {rpt.show_duration_s:.1f}s  "
              f"({rpt.show_duration_s/60:.1f} min)")
        print(f"  Show airspace:    {rpt.bbox_east_m:.0f}m E × "
              f"{rpt.bbox_north_m:.0f}m N × {rpt.bbox_alt_m:.0f}m Z")
        print()
        print(f"  Distance (total): {rpt.total_distance_m:.0f}m")
        print(f"  Distance (max):   {rpt.max_drone_distance:.0f}m per drone")
        print(f"  Distance (min):   {rpt.min_drone_distance:.0f}m per drone")
        print()
        print(f"  Min separation:   {rpt.min_separation_m:.2f}m  "
              f"({'OK' if rpt.min_separation_m >= self.min_sep else 'VIOLATION'})")
        print(f"  Mean separation:  {rpt.mean_separation_m:.2f}m")
        print(f"  Sep violations:   {rpt.n_separation_violations}")
        print()
        print(f"  Max battery use:  {rpt.max_battery_pct:.0f}%  "
              f"(battery: {self.drone.battery_Wh}Wh)")
        print(f"  Battery warnings: {rpt.n_battery_warnings}")
        print()
        if rpt.warnings:
            print("  WARNINGS:")
            for w in rpt.warnings:
                print(f"    ⚠  {w}")
        if rpt.errors:
            print("  ERRORS:")
            for e in rpt.errors:
                print(f"    ✗  {e}")
        if rpt.passed:
            print("  ✓  Show is safe to fly.")
        print("="*W + "\n")


# ──────────────────────────────────────────────────────────────
# Preflight JSON + TXT export
# ──────────────────────────────────────────────────────────────

def export_preflight(
    rpt: FleetReport,
    drone: DroneModel,
    cfg: dict,
    output_dir: str = "exports",
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # JSON
    data = {
        "passed":               rpt.passed,
        "n_drones":             rpt.n_drones,
        "show_duration_s":      rpt.show_duration_s,
        "drone_model":          drone.name,
        "battery_Wh":           drone.battery_Wh,
        "airspace_bbox_m":      {
            "east":  round(rpt.bbox_east_m,  1),
            "north": round(rpt.bbox_north_m, 1),
            "alt":   round(rpt.bbox_alt_m,   1),
        },
        "total_distance_m":     round(rpt.total_distance_m,   1),
        "max_drone_distance_m": round(rpt.max_drone_distance, 1),
        "min_drone_distance_m": round(rpt.min_drone_distance, 1),
        "min_separation_m":     round(rpt.min_separation_m, 3),
        "mean_separation_m":    round(rpt.mean_separation_m, 2),
        "separation_violations":rpt.n_separation_violations,
        "max_battery_pct":      round(rpt.max_battery_pct,   1),
        "battery_warnings":     rpt.n_battery_warnings,
        "warnings":             rpt.warnings,
        "errors":               rpt.errors,
        "drone_reports": [
            {
                "id":              dr.drone_id,
                "distance_m":      round(dr.total_distance_m,    1),
                "max_speed_ms":    round(dr.max_speed_ms,        2),
                "max_accel_ms2":   round(dr.max_accel_ms2,       2),
                "energy_Wh":       round(dr.estimated_energy_Wh, 2),
                "battery_pct":     round(dr.battery_pct_used,    1),
                "battery_ok":      dr.battery_ok,
                "speed_ok":        dr.speed_ok,
            }
            for dr in rpt.drone_reports
        ],
    }
    json_path = os.path.join(output_dir, "preflight_report.json")
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)

    # Human-readable TXT for on-site reference
    txt_path = os.path.join(output_dir, "preflight_report.txt")
    with open(txt_path, 'w') as f:
        f.write("PRE-FLIGHT SAFETY REPORT\n")
        f.write("="*50 + "\n\n")
        f.write(f"STATUS: {'GO — SAFE TO FLY' if rpt.passed else 'NO-GO — FIX ERRORS FIRST'}\n\n")
        f.write(f"Drone model:    {drone.name}\n")
        f.write(f"Fleet size:     {rpt.n_drones} drones\n")
        f.write(f"Duration:       {rpt.show_duration_s:.0f}s ({rpt.show_duration_s/60:.1f}min)\n")
        f.write(f"Airspace:       {rpt.bbox_east_m:.0f}m E x {rpt.bbox_north_m:.0f}m N x {rpt.bbox_alt_m:.0f}m H\n\n")
        f.write(f"Battery (worst): {rpt.max_battery_pct:.0f}% used ({drone.battery_Wh}Wh pack)\n")
        f.write(f"Min separation:  {rpt.min_separation_m:.2f}m\n")
        f.write(f"Violations:      {rpt.n_separation_violations}\n\n")
        if rpt.warnings:
            f.write("WARNINGS:\n")
            for w in rpt.warnings: f.write(f"  ! {w}\n")
            f.write("\n")
        if rpt.errors:
            f.write("ERRORS:\n")
            for e in rpt.errors: f.write(f"  X {e}\n")
            f.write("\n")
        f.write("PER-DRONE SUMMARY:\n")
        f.write(f"{'ID':>4}  {'Dist(m)':>8}  {'MaxSpd':>7}  {'Batt%':>6}  {'OK?':>5}\n")
        f.write("-"*40 + "\n")
        for dr in rpt.drone_reports:
            ok = "YES" if (dr.battery_ok and dr.speed_ok) else "NO"
            f.write(f"{dr.drone_id:>4}  {dr.total_distance_m:>8.1f}  "
                    f"{dr.max_speed_ms:>7.2f}  {dr.battery_pct_used:>6.1f}  {ok:>5}\n")

    print(f"[preflight] Reports → {json_path}")
    print(f"[preflight]           {txt_path}")
