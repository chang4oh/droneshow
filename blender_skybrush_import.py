"""
blender_skybrush_import.py
══════════════════════════
Blender Python script — import DroneShow pipeline output directly
into Skybrush Studio (Blender add-on).

HOW TO USE:
  1. Open Blender with the Skybrush add-on enabled.
  2. Open the Scripting workspace.
  3. Load this file and set SHOW_JSON or PREVIEW_CSV below.
  4. Optionally set SHOW_TITLE, FRAME_RATE, SCALE.
  5. Press Run Script.

The script creates:
  • One Blender object per drone (Empty, Sphere, or Light)
  • Keyframes for position and LED colour at every waypoint
  • A Skybrush storyboard entry per scene
  • Sky Brush formations collection

Compatible with:
  • Skybrush Studio for Blender 2.x
  • show_skybrush.json  (primary — full trajectory)
  • preview.csv         (fallback — same data, CSV format)

Dependencies: only standard Blender Python (bpy, mathutils).
No pip packages required — runs inside Blender's bundled Python.
"""

import bpy
import csv
import json
import math
import os
from collections import defaultdict
from mathutils import Vector, Color


# ╔══════════════════════════════════════════════════════════════╗
# ║                      CONFIGURATION                          ║
# ╚══════════════════════════════════════════════════════════════╝

# Path to the pipeline output — use either JSON or CSV
SHOW_JSON    = "//exports/show_skybrush.json"   # ← recommended
PREVIEW_CSV  = "//exports/preview.csv"           # ← fallback

# Which file to load: 'json' or 'csv'
LOAD_FROM    = "json"

# Show title (used for collection names)
SHOW_TITLE   = "DroneShow"

# Blender frame rate (must match timeline settings)
FRAME_RATE   = 24

# Spatial scale: 1.0 = 1 metre per Blender unit (recommended)
SCALE        = 1.0

# Drone representation in Blender
# 'empty'  — lightweight, fastest viewport
# 'sphere' — visible mesh sphere (radius = drone body size)
# 'light'  — point light (realistic LED glow in Eevee/Cycles)
DRONE_TYPE   = "light"

# LED light radius for 'light' mode (Blender units)
LIGHT_RADIUS = 0.3

# Keyframe every N waypoints (1 = all, 5 = every 0.5s at 10Hz)
# Higher values = faster import, fewer keyframes, slightly less accurate
KEYFRAME_EVERY = 2

# Formation names from the show (optional — for storyboard labels)
# Leave empty to auto-generate ("Scene 1", "Scene 2", ...)
SCENE_NAMES = []

# ╚══════════════════════════════════════════════════════════════╝


def _resolve_path(blender_path: str) -> str:
    """Resolve Blender // relative path to absolute."""
    return bpy.path.abspath(blender_path)


def _rgb_to_blender(r: int, g: int, b: int):
    """Convert 0-255 RGB to Blender linear-space (r, g, b, a)."""
    return (r / 255.0) ** 2.2, (g / 255.0) ** 2.2, (b / 255.0) ** 2.2, 1.0


def _time_to_frame(t: float) -> int:
    """Convert time in seconds to Blender frame number."""
    return int(round(t * FRAME_RATE))


# ──────────────────────────────────────────────────────────────
# Data loaders
# ──────────────────────────────────────────────────────────────

def load_from_json(path: str):
    """
    Load drone trajectories from show_skybrush.json.
    Returns: list of drones, each a list of (t, x, y, z, r, g, b).
    """
    with open(path) as f:
        show = json.load(f)

    drones = []
    for drone in show["drones"]:
        traj = []
        for wp in drone["waypoints"]:
            t = wp["t"]
            x = wp["x"] * SCALE
            y = wp["y"] * SCALE
            z = wp["z"] * SCALE
            r, g, b = wp["color"]
            traj.append((t, x, y, z, r, g, b))
        drones.append(traj)

    return drones, show.get("metadata", {})


def load_from_csv(path: str):
    """
    Load drone trajectories from preview.csv.
    Returns: list of drones (indexed by drone_id), each a list of waypoints.
    """
    raw = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            d = int(row["drone_id"])
            raw[d].append((
                float(row["t"]),
                float(row["x"]) * SCALE,
                float(row["y"]) * SCALE,
                float(row["z"]) * SCALE,
                int(row["r"]), int(row["g"]), int(row["b"]),
            ))

    n = max(raw.keys()) + 1
    drones = [raw[d] for d in range(n)]
    return drones, {}


# ──────────────────────────────────────────────────────────────
# Blender object creation
# ──────────────────────────────────────────────────────────────

def _create_drone_object(name: str, collection):
    """Create the Blender object representing one drone."""
    if DRONE_TYPE == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=LIGHT_RADIUS, location=(0, 0, 0))
        obj = bpy.context.active_object
        obj.name = name
        # White emissive material
        mat = bpy.data.materials.new(name=f"{name}_mat")
        mat.use_nodes = True
        mat.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 5.0
        obj.data.materials.append(mat)

    elif DRONE_TYPE == "light":
        light_data = bpy.data.lights.new(name=f"{name}_light", type="POINT")
        light_data.energy   = 50.0
        light_data.shadow_soft_size = LIGHT_RADIUS
        obj = bpy.data.objects.new(name, light_data)
        bpy.context.scene.collection.objects.link(obj)

    else:  # empty
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_type = "SPHERE"
        obj.empty_display_size = LIGHT_RADIUS
        bpy.context.scene.collection.objects.link(obj)

    # Move to target collection
    if obj.name not in collection.objects:
        collection.objects.link(obj)
    # Unlink from scene root if sphere (sphere adds itself there)
    if DRONE_TYPE == "sphere":
        if obj.name in bpy.context.scene.collection.objects:
            bpy.context.scene.collection.objects.unlink(obj)

    return obj


def _set_position_keyframe(obj, frame: int, x: float, y: float, z: float):
    """Insert a location keyframe on obj at given frame."""
    obj.location = (x, y, z)
    obj.keyframe_insert(data_path="location", frame=frame)


def _set_color_keyframe(obj, frame: int, r: int, g: int, b: int):
    """Insert an emission colour keyframe (works for light and sphere)."""
    lr, lg, lb, _ = _rgb_to_blender(r, g, b)

    if DRONE_TYPE == "light":
        obj.data.color = (lr, lg, lb)
        obj.data.keyframe_insert(data_path="color", frame=frame)
        # Dim energy if LED is off
        energy = 0.0 if (r == 0 and g == 0 and b == 0) else 50.0
        obj.data.energy = energy
        obj.data.keyframe_insert(data_path="energy", frame=frame)

    elif DRONE_TYPE == "sphere" and obj.data.materials:
        mat   = obj.data.materials[0]
        nodes = mat.node_tree.nodes
        bsdf  = nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Emission Color"].default_value = (lr, lg, lb, 1.0)
            bsdf.inputs["Emission Color"].keyframe_insert(
                data_path="default_value", frame=frame
            )


# ──────────────────────────────────────────────────────────────
# Main import
# ──────────────────────────────────────────────────────────────

def import_drone_show():
    """
    Main entry point.  Loads the show data and builds the Blender scene.
    """
    print(f"\n[Skybrush Import] Loading show data...")

    # Resolve paths
    json_path = _resolve_path(SHOW_JSON)
    csv_path  = _resolve_path(PREVIEW_CSV)

    if LOAD_FROM == "json" and os.path.exists(json_path):
        drones, metadata = load_from_json(json_path)
        print(f"  Loaded from JSON: {json_path}")
    elif os.path.exists(csv_path):
        drones, metadata = load_from_csv(csv_path)
        print(f"  Loaded from CSV: {csv_path}")
    else:
        print(f"[ERROR] Neither show file found.")
        print(f"  JSON: {json_path}")
        print(f"  CSV:  {csv_path}")
        return

    n_drones = len(drones)
    if n_drones == 0:
        print("[ERROR] No drones found in show file.")
        return

    n_steps = len(drones[0])
    t_end   = drones[0][-1][0] if drones[0] else 0
    print(f"  Drones: {n_drones}, Waypoints: {n_steps}, Duration: {t_end:.1f}s")

    # Set timeline to match show duration
    bpy.context.scene.render.fps = FRAME_RATE
    total_frames = _time_to_frame(t_end) + 1
    bpy.context.scene.frame_end = total_frames
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_set(0)

    # Create / get main collection
    coll_name = SHOW_TITLE
    if coll_name in bpy.data.collections:
        coll = bpy.data.collections[coll_name]
    else:
        coll = bpy.data.collections.new(coll_name)
        bpy.context.scene.collection.children.link(coll)

    # ── Create drone objects and keyframe ──────────────────────
    print(f"  Creating {n_drones} drone objects...")
    for d, traj in enumerate(drones):
        name = f"Drone_{d:03d}"
        print(f"    [{d+1}/{n_drones}] {name}  ({len(traj)} waypoints)")

        obj = _create_drone_object(name, coll)

        # Set initial position so object is visible immediately
        if traj:
            t0, x0, y0, z0, r0, g0, b0 = traj[0]
            obj.location = (x0, y0, z0)

        # Insert keyframes
        last_r, last_g, last_b = -1, -1, -1
        for step_idx, wp in enumerate(traj):
            if step_idx % KEYFRAME_EVERY != 0 and step_idx != len(traj) - 1:
                continue

            t, x, y, z, r, g, b = wp
            frame = _time_to_frame(t)

            _set_position_keyframe(obj, frame, x, y, z)

            # Only insert colour keyframe when colour changes
            if (r, g, b) != (last_r, last_g, last_b):
                _set_color_keyframe(obj, frame, r, g, b)
                last_r, last_g, last_b = r, g, b

        # Set interpolation to LINEAR for crisp trajectory
        if obj.animation_data and obj.animation_data.action:
            for fcurve in obj.animation_data.action.fcurves:
                for kp in fcurve.keyframe_points:
                    kp.interpolation = "LINEAR"

    # ── Skybrush storyboard integration ───────────────────────
    # If Skybrush add-on is active, create storyboard entries.
    # We detect Skybrush by checking for the 'skybrush' property group.
    if hasattr(bpy.context.scene, "skybrush") and metadata:
        print("  Skybrush add-on detected — setting up storyboard...")
        try:
            sb = bpy.context.scene.skybrush
            # Skybrush's storyboard is accessed via operators
            # We create a simple marker per scene for now
            markers = bpy.context.scene.timeline_markers
            n_scenes = metadata.get("n_scenes", 5)
            dt = t_end / max(n_scenes, 1)
            for k in range(n_scenes):
                label = (SCENE_NAMES[k] if k < len(SCENE_NAMES)
                         else f"Scene_{k+1}")
                frame = _time_to_frame(k * dt)
                if label not in [m.name for m in markers]:
                    markers.new(label, frame=frame)
            print(f"  Created {n_scenes} timeline markers.")
        except Exception as e:
            print(f"  [warn] Storyboard setup failed: {e}")
    else:
        # Fallback: add timeline markers for each scene
        markers = bpy.context.scene.timeline_markers
        n_scenes = 5  # default
        dur_per_scene = t_end / max(n_scenes, 1)
        for k in range(n_scenes):
            label = (SCENE_NAMES[k] if k < len(SCENE_NAMES)
                     else f"Scene_{k+1}")
            frame = _time_to_frame(k * dur_per_scene)
            if label not in [m.name for m in markers]:
                markers.new(label, frame=frame)

    # Set view to frame 0
    bpy.context.scene.frame_set(0)

    print(f"\n[Skybrush Import] Done.")
    print(f"  Collection '{coll_name}' contains {n_drones} drone objects.")
    print(f"  Timeline: 0 → frame {total_frames} ({t_end:.1f}s at {FRAME_RATE}fps)")
    print(f"  Press SPACE in the 3D viewport to preview the show.")


# ──────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import_drone_show()
