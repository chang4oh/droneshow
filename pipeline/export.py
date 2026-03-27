"""
pipeline/export.py
──────────────────
Export finished drone show trajectories to industry-standard formats.

Formats supported:
  • Skybrush JSON    — native format for Skybrush Studio / Player
  • MAVLink XML      — standard waypoint file (QGroundControl, ArduPilot)
  • Litchi CSV       — DJI Litchi mission planner
  • Huang XML        — waypoint format from Huang et al. 2021 (§3.1)
    fields: Lon, Lat, H, R, G, B, T
  • Preview CSV      — for 3D visualisation and debugging

Reference:
  Huang et al. 2021, §3.1 Figure 5 — waypoint information structure:
    Lon | Lat | H | R | G | B | T
"""

from __future__ import annotations
import csv
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

from pipeline.trajectory import Waypoint
from pipeline.ingestion import local_to_gps


# ──────────────────────────────────────────────────────────────
# Coordinate helpers
# ──────────────────────────────────────────────────────────────

def _wp_to_gps(
    wp: Waypoint,
    ref_lat: float,
    ref_lon: float,
) -> Tuple[float, float, float]:
    """Convert local (east, north, up) to (lat, lon, alt_msl)."""
    east, north, alt = wp[1], wp[2], wp[3]
    lat, lon = local_to_gps(east, north, ref_lat, ref_lon)
    return lat, lon, alt


# ──────────────────────────────────────────────────────────────
# Skybrush JSON
# https://doc.collmot.com/public/skybrush-live-doc/latest/
# ──────────────────────────────────────────────────────────────

def export_skybrush(
    trajectories: List[List[Waypoint]],
    output_path: str,
    ref_lat: float,
    ref_lon: float,
    show_title: str = "DroneShow",
) -> None:
    """
    Export to Skybrush JSON format.
    Each drone becomes a UAV entry with a list of waypoints.
    """
    drones = []
    for d, traj in enumerate(trajectories):
        waypoints = []
        for wp in traj:
            t, x, y, z, r, g, b = wp
            lat, lon, alt = _wp_to_gps(wp, ref_lat, ref_lon)
            waypoints.append({
                "t": round(t, 3),
                "x": round(x, 4),
                "y": round(y, 4),
                "z": round(z, 4),
                "lat": round(lat, 8),
                "lon": round(lon, 8),
                "alt": round(alt, 2),
                "color": [r, g, b],
            })
        drones.append({
            "id": d,
            "name": f"Drone_{d:03d}",
            "waypoints": waypoints,
        })

    show = {
        "version": "1.0",
        "title": show_title,
        "metadata": {
            "format": "skybrush",
            "ref_lat": ref_lat,
            "ref_lon": ref_lon,
            "n_drones": len(trajectories),
            "duration": round(trajectories[0][-1][0], 1) if trajectories else 0,
        },
        "drones": drones,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(show, f, indent=2)
    print(f"[export] Skybrush JSON → {output_path}")


# ──────────────────────────────────────────────────────────────
# MAVLink XML waypoints
# QGroundControl / ArduPilot / PX4 compatible
# ──────────────────────────────────────────────────────────────

def export_mavlink_xml(
    trajectories: List[List[Waypoint]],
    output_dir: str,
    ref_lat: float,
    ref_lon: float,
) -> None:
    """
    Export one MAVLink waypoint XML file per drone.
    Format: QGroundControl Waypoint File v110
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for d, traj in enumerate(trajectories):
        root = ET.Element("mavlink")
        mission = ET.SubElement(root, "mission", {
            "count": str(len(traj)),
            "drone_id": str(d),
        })

        # Home waypoint
        home = traj[0]
        h_lat, h_lon, h_alt = _wp_to_gps(home, ref_lat, ref_lon)
        ET.SubElement(mission, "item", {
            "seq": "0", "command": "16",  # MAV_CMD_NAV_WAYPOINT
            "frame": "3",  # MAV_FRAME_GLOBAL_RELATIVE_ALT
            "autoContinue": "1",
            "param1": "0", "param2": "0", "param3": "0", "param4": "0",
            "x": str(round(h_lat, 8)),
            "y": str(round(h_lon, 8)),
            "z": str(round(h_alt, 2)),
        })

        for seq, wp in enumerate(traj, start=1):
            t, x, y, z, r, g, b = wp
            lat, lon, alt = _wp_to_gps(wp, ref_lat, ref_lon)

            # LED colour via MAV_CMD_DO_SET_SERVO or custom command
            item = ET.SubElement(mission, "item", {
                "seq": str(seq),
                "command": "16",
                "frame": "3",
                "autoContinue": "1",
                "param1": "0",   # hold time
                "param2": "1.0", # acceptance radius (m)
                "param3": "0",
                "param4": "0",
                "x": str(round(lat, 8)),
                "y": str(round(lon, 8)),
                "z": str(round(alt, 2)),
            })
            # Embed LED as attributes (non-standard but widely parsed)
            item.set("led_r", str(r))
            item.set("led_g", str(g))
            item.set("led_b", str(b))
            item.set("time", str(round(t, 3)))

        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        out_path = os.path.join(output_dir, f"drone_{d:03d}.xml")
        tree.write(out_path, encoding="utf-8", xml_declaration=True)

    print(f"[export] MAVLink XML → {output_dir}/ ({len(trajectories)} files)")


# ──────────────────────────────────────────────────────────────
# Huang 2021 waypoint XML (§3.1 Figure 5)
# Fields: Lon, Lat, H, R, G, B, T
# ──────────────────────────────────────────────────────────────

def export_huang_xml(
    trajectories: List[List[Waypoint]],
    output_path: str,
    ref_lat: float,
    ref_lon: float,
    hold_time: float = 6.0,
) -> None:
    """
    Export in the Huang et al. 2021 waypoint format (Figure 5).
    One XML file covering the full fleet scenario.
    """
    root = ET.Element("scenario", {"n_drones": str(len(trajectories))})

    for d, traj in enumerate(trajectories):
        drone_el = ET.SubElement(root, "drone", {"id": str(d)})
        for wp in traj:
            t, x, y, z, r, g, b = wp
            lat, lon, alt = _wp_to_gps(wp, ref_lat, ref_lon)
            ET.SubElement(drone_el, "waypoint", {
                "Lon": str(round(lon, 8)),
                "Lat": str(round(lat, 8)),
                "H":   str(round(alt, 2)),
                "R":   str(r), "G": str(g), "B": str(b),
                "T":   str(round(t, 3)),
            })

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    print(f"[export] Huang XML → {output_path}")


# ──────────────────────────────────────────────────────────────
# Litchi CSV (DJI mission planner)
# ──────────────────────────────────────────────────────────────

def export_litchi_csv(
    trajectories: List[List[Waypoint]],
    output_dir: str,
    ref_lat: float,
    ref_lon: float,
) -> None:
    """
    Export Litchi waypoint CSV, one file per drone.
    Litchi header:
      latitude,longitude,altitude(m),heading(deg),curvesize(m),
      rotationdir,gimbalmode,gimbalpitchangle,actiontype1,...,
      speed(m/s),poi_latitude,poi_longitude,poi_altitude(m),
      photo_timeinterval,photo_distinterval
    """
    LITCHI_HEADER = [
        "latitude","longitude","altitude(m)","heading(deg)","curvesize(m)",
        "rotationdir","gimbalmode","gimbalpitchangle",
        "actiontype1","actionparam1",
        "actiontype2","actionparam2",
        "speed(m/s)","poi_latitude","poi_longitude","poi_altitude(m)",
        "photo_timeinterval","photo_distinterval"
    ]

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for d, traj in enumerate(trajectories):
        out_path = os.path.join(output_dir, f"litchi_drone_{d:03d}.csv")
        with open(out_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(LITCHI_HEADER)
            prev_lat, prev_lon = None, None
            for idx, wp in enumerate(traj):
                t, x, y, z, r, g, b = wp
                lat, lon, alt = _wp_to_gps(wp, ref_lat, ref_lon)

                # Compute heading from previous waypoint
                heading = 0.0
                if prev_lat is not None:
                    dlat = lat - prev_lat
                    dlon = lon - prev_lon
                    heading = math.degrees(math.atan2(dlon, dlat)) % 360

                writer.writerow([
                    round(lat, 8), round(lon, 8), round(alt, 2),
                    round(heading, 1), 0,       # curvesize=0 (straight)
                    0,                          # rotationdir=CW
                    0,                          # gimbalmode=disabled
                    -90,                        # gimbal pitch
                    1, 0,                       # action: stay for 0s
                    0, 0,                       # no second action
                    5.0,                        # speed m/s
                    0, 0, 0,                    # no POI
                    -1, -1,                     # no photos
                ])
                prev_lat, prev_lon = lat, lon

    print(f"[export] Litchi CSV → {output_dir}/ ({len(trajectories)} files)")


# ──────────────────────────────────────────────────────────────
# Preview CSV (for 3D viewer / debugging)
# ──────────────────────────────────────────────────────────────

def export_preview_csv(
    trajectories: List[List[Waypoint]],
    output_path: str,
    ref_lat: float,
    ref_lon: float,
) -> None:
    """
    Export a single flat CSV with all drones × all timesteps.
    Columns: drone_id, t, x_local, y_local, z_local, lat, lon, alt, r, g, b
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "drone_id","t","x","y","z","lat","lon","alt","r","g","b"
        ])
        for d, traj in enumerate(trajectories):
            for wp in traj:
                t, x, y, z, r, g, b = wp
                lat, lon, alt = _wp_to_gps(wp, ref_lat, ref_lon)
                writer.writerow([
                    d, round(t,3),
                    round(x,4), round(y,4), round(z,4),
                    round(lat,8), round(lon,8), round(alt,2),
                    r, g, b
                ])
    print(f"[export] Preview CSV → {output_path}")


# ──────────────────────────────────────────────────────────────
# Validation report export
# ──────────────────────────────────────────────────────────────

def export_validation_report(report, output_path: str) -> None:
    """Export validation report as JSON for downstream QA tools."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    data = {
        "passed": report.passed,
        "total_drones": report.total_drones,
        "total_steps": report.total_steps,
        "valid_drones": report.valid_drones,
        "total_violations": report.total_violations,
        "confidence_mean": report.confidence_mean,
        "review_frames": report.review_frames[:100],  # truncate for readability
        "drone_reports": [
            {
                "drone_id": dv.drone_id,
                "valid": dv.is_valid,
                "violations": dv.n_violations,
                "max_turn_deg": round(math.degrees(dv.max_turn_angle), 1),
                "max_elevation_deg": round(math.degrees(dv.max_elevation), 1),
                "max_speed": round(dv.max_speed, 2),
                "turn_violations": dv.turn_violations,
                "elevation_violations": dv.elevation_violations,
                "speed_violations": dv.speed_violations,
                "altitude_violations": dv.altitude_violations,
            }
            for dv in report.drone_reports
        ],
        "summary_metrics": {
            "max_turn_deg": round(math.degrees(report.max_turn_angle), 1),
            "max_elevation_deg": round(math.degrees(report.max_elevation), 1),
            "max_speed": round(report.max_speed, 2),
        }
    }
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"[export] Validation report → {output_path}")


# ──────────────────────────────────────────────────────────────
# Master export entry point
# ──────────────────────────────────────────────────────────────

def run_all_exports(
    trajectories: List[List[Waypoint]],
    validation_report,
    cfg: dict,
    show_title: str = "DroneShow",
) -> None:
    """
    Run all enabled exporters from a single call.
    """
    out_dir = cfg['export']['output_dir']
    ref_lat = cfg['geometry']['ref_lat']
    ref_lon = cfg['geometry']['ref_lon']

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    if cfg['export'].get('skybrush', True):
        export_skybrush(
            trajectories,
            os.path.join(out_dir, 'show_skybrush.json'),
            ref_lat, ref_lon, show_title,
        )

    if cfg['export'].get('mavlink', True):
        export_mavlink_xml(
            trajectories,
            os.path.join(out_dir, 'mavlink'),
            ref_lat, ref_lon,
        )

    if cfg['export'].get('litchi', True):
        export_litchi_csv(
            trajectories,
            os.path.join(out_dir, 'litchi'),
            ref_lat, ref_lon,
        )

    # Always export Huang XML (the reference format from Paper 5)
    export_huang_xml(
        trajectories,
        os.path.join(out_dir, 'show_huang.xml'),
        ref_lat, ref_lon,
    )

    if cfg['export'].get('preview_csv', True):
        export_preview_csv(
            trajectories,
            os.path.join(out_dir, 'preview.csv'),
            ref_lat, ref_lon,
        )

    # Always export validation report
    export_validation_report(
        validation_report,
        os.path.join(out_dir, 'validation_report.json'),
    )

    print(f"\n[export] All outputs written to: {os.path.abspath(out_dir)}/")
