"""
pipeline/colors.py
──────────────────
LED color choreography engine for drone shows.

A real show needs more than white dots.  This module provides:

  1. Scene palettes  — assign a base colour palette per scene
  2. Effects engine  — apply time-varying colour effects:
       • solid        — flat colour per drone
       • gradient     — colour sweep by drone spatial position
       • pulse        — brightness oscillation at a given BPM
       • sweep        — rolling colour wave across the swarm
       • rainbow      — HSV rotation over time
       • formation    — colour-by-formation-shape (centre vs edge)
       • twinkle      — random short flashes

  3. Transition blender — cross-fade LED colours across scene changes

The engine outputs per-drone per-timestep (r, g, b) tuples that
replace the flat colour values produced by ingestion.

Usage:
    from pipeline.colors import ColorEngine
    engine = ColorEngine(cfg)
    trajectories = engine.apply(trajectories, scene_times, scene_xyz)
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


RGB = Tuple[int, int, int]
Waypoint = Tuple[float, float, float, float, int, int, int]  # t,x,y,z,r,g,b


# ──────────────────────────────────────────────────────────────
# Colour utilities
# ──────────────────────────────────────────────────────────────

def _hsv_to_rgb(h: float, s: float, v: float) -> RGB:
    """Convert HSV (h∈[0,360], s,v∈[0,1]) → (R,G,B) in 0-255."""
    h = h % 360
    c = v * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = v - c
    if   h < 60:  r,g,b = c,x,0
    elif h < 120: r,g,b = x,c,0
    elif h < 180: r,g,b = 0,c,x
    elif h < 240: r,g,b = 0,x,c
    elif h < 300: r,g,b = x,0,c
    else:         r,g,b = c,0,x
    return int((r+m)*255), int((g+m)*255), int((b+m)*255)


def _hex_to_rgb(h: str) -> RGB:
    h = h.lstrip('#')
    return int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)


def _lerp_rgb(a: RGB, b: RGB, t: float) -> RGB:
    return (
        int(a[0] + (b[0]-a[0])*t),
        int(a[1] + (b[1]-a[1])*t),
        int(a[2] + (b[2]-a[2])*t),
    )


def _scale_rgb(c: RGB, v: float) -> RGB:
    return (int(c[0]*v), int(c[1]*v), int(c[2]*v))


# ──────────────────────────────────────────────────────────────
# Built-in palettes
# ──────────────────────────────────────────────────────────────

PALETTES: Dict[str, List[RGB]] = {
    "white":    [(255,255,255)],
    "red":      [(255, 30, 30)],
    "blue":     [(30,  80, 255)],
    "green":    [(30, 220, 80)],
    "gold":     [(255,200, 30)],
    "cyan":     [(30, 220,220)],
    "magenta":  [(220, 30,220)],
    "warm":     [(255,140, 40), (255,200, 60), (255, 80, 20)],
    "cool":     [(40, 80, 255), (80,160,255), (40,200,220)],
    "fire":     [(255, 20, 0), (255,100, 0), (255,200, 0)],
    "ice":      [(180,220,255), (60,120,220), (200,240,255)],
    "sunset":   [(255, 60, 0), (255,150, 0), (220, 30,100)],
    "ocean":    [(0,  60,180), (0, 150,220), (30, 200,200)],
    "rgb":      [(255, 0, 0), (0,255, 0), (0,  0,255)],
    "olympic":  [(0, 130,200),(255,200, 0),(0,150, 80),(255, 50, 30),(40, 40, 40)],
    "rainbow":  [_hsv_to_rgb(h,1,1) for h in range(0,360,36)],
}


def get_palette(name: str) -> List[RGB]:
    if name in PALETTES:
        return PALETTES[name]
    # Try parsing as hex colour
    if name.startswith('#') and len(name) in (7,4):
        return [_hex_to_rgb(name)]
    # Try comma-separated R,G,B
    if ',' in name:
        parts = [int(p.strip()) for p in name.split(',')]
        if len(parts) == 3:
            return [tuple(parts)]
    return [(255,255,255)]  # fallback white


# ──────────────────────────────────────────────────────────────
# Scene colour spec
# ──────────────────────────────────────────────────────────────

@dataclass
class SceneColor:
    """Colour programming for one scene."""
    palette:    str   = "white"    # palette name or hex or R,G,B
    effect:     str   = "solid"    # solid|gradient|pulse|sweep|rainbow|formation|twinkle
    bpm:        float = 60.0       # beats per minute for pulse/sweep
    direction:  str   = "x"       # gradient/sweep axis: x|y|z|radial
    speed:      float = 1.0       # effect speed multiplier
    brightness: float = 1.0       # master brightness 0-1

    def colours(self) -> List[RGB]:
        return get_palette(self.palette)


# ──────────────────────────────────────────────────────────────
# Effect generators
# ──────────────────────────────────────────────────────────────

def _drone_axis_value(
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    direction: str,
) -> float:
    """
    Return a normalised [0,1] value for a drone's position along
    the given axis, relative to the bounding box of all drones.
    Used by gradient, sweep, and formation effects.
    """
    idx = {'x':0, 'y':1, 'z':2}.get(direction, 0)
    vals = [p[idx] for p in all_pos]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-6:
        return 0.5
    return (pos[idx] - lo) / (hi - lo)


def _radial_value(
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
) -> float:
    """Normalised distance from swarm centroid [0,1]."""
    cx = sum(p[0] for p in all_pos) / len(all_pos)
    cy = sum(p[1] for p in all_pos) / len(all_pos)
    dist = math.sqrt((pos[0]-cx)**2 + (pos[1]-cy)**2)
    max_d = max(
        math.sqrt((p[0]-cx)**2 + (p[1]-cy)**2)
        for p in all_pos
    ) + 1e-6
    return dist / max_d


def _apply_solid(
    colours: List[RGB],
    drone_idx: int,
    n_drones: int,
    t: float,
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    spec: SceneColor,
) -> RGB:
    """Each drone gets one colour from the palette (cycled by drone index)."""
    return colours[drone_idx % len(colours)]


def _apply_gradient(
    colours: List[RGB],
    drone_idx: int,
    n_drones: int,
    t: float,
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    spec: SceneColor,
) -> RGB:
    """
    Interpolate across the palette based on spatial position.
    Drones at one end of the axis get colours[0], other end colours[-1].
    """
    if spec.direction == 'radial':
        v = _radial_value(pos, all_pos)
    else:
        v = _drone_axis_value(pos, all_pos, spec.direction)

    # Map v → palette index
    n = len(colours)
    if n == 1:
        return colours[0]
    segment = v * (n - 1)
    lo = int(segment)
    hi = min(lo + 1, n - 1)
    frac = segment - lo
    return _lerp_rgb(colours[lo], colours[hi], frac)


def _apply_pulse(
    colours: List[RGB],
    drone_idx: int,
    n_drones: int,
    t: float,
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    spec: SceneColor,
) -> RGB:
    """
    Sinusoidal brightness pulse at spec.bpm.
    All drones pulse together; offset by drone index for a wave effect.
    """
    beat_hz   = spec.bpm / 60.0
    phase_off = (drone_idx / max(n_drones, 1)) * math.pi * 0.5
    v = 0.5 + 0.5 * math.sin(2 * math.pi * beat_hz * t * spec.speed - phase_off)
    base = colours[drone_idx % len(colours)]
    return _scale_rgb(base, v)


def _apply_sweep(
    colours: List[RGB],
    drone_idx: int,
    n_drones: int,
    t: float,
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    spec: SceneColor,
) -> RGB:
    """
    A colour wave sweeps across the swarm from one side to the other.
    The phase depends on spatial position + time.
    """
    if spec.direction == 'radial':
        spatial = _radial_value(pos, all_pos)
    else:
        spatial = _drone_axis_value(pos, all_pos, spec.direction)

    beat_hz = spec.bpm / 60.0
    phase   = spatial - beat_hz * t * spec.speed
    v       = 0.5 + 0.5 * math.sin(2 * math.pi * phase)
    n       = len(colours)
    seg     = (phase % 1.0) * n
    lo      = int(seg) % n
    hi      = (lo + 1) % n
    frac    = seg - int(seg)
    base    = _lerp_rgb(colours[lo], colours[hi], frac)
    return _scale_rgb(base, max(v, 0.15))  # keep minimum brightness


def _apply_rainbow(
    colours: List[RGB],
    drone_idx: int,
    n_drones: int,
    t: float,
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    spec: SceneColor,
) -> RGB:
    """
    Full HSV rainbow rotation.  Each drone has a phase offset so all
    colours are visible simultaneously.
    """
    hue_offset = (drone_idx / max(n_drones, 1)) * 360.0
    hue = (hue_offset + t * 30.0 * spec.speed) % 360
    return _hsv_to_rgb(hue, 1.0, 1.0)


def _apply_formation(
    colours: List[RGB],
    drone_idx: int,
    n_drones: int,
    t: float,
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    spec: SceneColor,
) -> RGB:
    """
    Colour by formation role: centre drones get colours[0], edge colours[-1].
    This makes the shape of the formation visually clear.
    """
    v = _radial_value(pos, all_pos)
    n = len(colours)
    if n == 1:
        return colours[0]
    seg  = v * (n - 1)
    lo   = int(seg)
    hi   = min(lo + 1, n - 1)
    frac = seg - lo
    return _lerp_rgb(colours[lo], colours[hi], frac)


def _apply_twinkle(
    colours: List[RGB],
    drone_idx: int,
    n_drones: int,
    t: float,
    pos: Tuple[float,float,float],
    all_pos: List[Tuple[float,float,float]],
    spec: SceneColor,
) -> RGB:
    """
    Random short flashes.  Each drone has an independent noise-based brightness.
    """
    # Deterministic "random" flash based on drone_id + time bucket
    bucket = int(t * spec.bpm / 60.0 * spec.speed * 3)
    seed   = hash((drone_idx, bucket)) & 0xFFFF
    rng    = random.Random(seed)
    v      = rng.random() ** 2   # bias towards off
    base   = colours[drone_idx % len(colours)]
    return _scale_rgb(base, v)


_EFFECT_FN = {
    'solid':     _apply_solid,
    'gradient':  _apply_gradient,
    'pulse':     _apply_pulse,
    'sweep':     _apply_sweep,
    'rainbow':   _apply_rainbow,
    'formation': _apply_formation,
    'twinkle':   _apply_twinkle,
}


# ──────────────────────────────────────────────────────────────
# Transition blender
# ──────────────────────────────────────────────────────────────

def _blend_colours(c_from: RGB, c_to: RGB, alpha: float) -> RGB:
    """Cross-fade between two colours.  alpha=0→c_from, 1→c_to."""
    return _lerp_rgb(c_from, c_to, min(1.0, max(0.0, alpha)))


# ──────────────────────────────────────────────────────────────
# Default scene colour schedule
# ──────────────────────────────────────────────────────────────

DEFAULT_SCHEDULE = [
    SceneColor(palette="white",   effect="solid"),
    SceneColor(palette="warm",    effect="gradient",  direction="radial"),
    SceneColor(palette="cool",    effect="sweep",     direction="x", bpm=40),
    SceneColor(palette="rainbow", effect="rainbow",   speed=1.5),
    SceneColor(palette="fire",    effect="pulse",     bpm=60),
    SceneColor(palette="ice",     effect="formation"),
    SceneColor(palette="gold",    effect="twinkle",   bpm=80),
    SceneColor(palette="ocean",   effect="gradient",  direction="y"),
]


# ──────────────────────────────────────────────────────────────
# Main colour engine
# ──────────────────────────────────────────────────────────────

class ColorEngine:
    """
    Applies programmatic LED colour effects to drone trajectories.

    The engine replaces the flat (r,g,b) values in each waypoint with
    time-varying colours computed from the scene colour schedule.

    Constructor parameters (from config['colors'] section):
        schedule:  list of scene colour specs (one per scene)
                   Each entry: {palette, effect, bpm, direction, speed, brightness}
        fade_time: cross-fade duration between scenes (seconds)
    """

    def __init__(self, cfg: dict):
        color_cfg = cfg.get('colors', {})
        self.fade_time = float(color_cfg.get('fade_time', 2.0))

        # Load schedule from config or use defaults
        raw_schedule = color_cfg.get('schedule', [])
        if raw_schedule:
            self.schedule = []
            for entry in raw_schedule:
                self.schedule.append(SceneColor(
                    palette    = entry.get('palette',    'white'),
                    effect     = entry.get('effect',     'solid'),
                    bpm        = float(entry.get('bpm',       60.0)),
                    direction  = entry.get('direction',  'x'),
                    speed      = float(entry.get('speed',     1.0)),
                    brightness = float(entry.get('brightness',1.0)),
                ))
        else:
            self.schedule = DEFAULT_SCHEDULE

    def _scene_colour_at(
        self,
        scene_idx: int,
        drone_idx: int,
        n_drones: int,
        t: float,
        pos: Tuple[float,float,float],
        all_pos: List[Tuple[float,float,float]],
    ) -> RGB:
        """Compute the colour for one drone at one timestep within a scene."""
        spec   = self.schedule[scene_idx % len(self.schedule)]
        fn     = _EFFECT_FN.get(spec.effect, _apply_solid)
        colour = fn(spec.colours(), drone_idx, n_drones, t, pos, all_pos, spec)
        return _scale_rgb(colour, spec.brightness)

    def apply(
        self,
        trajectories: List[List[Waypoint]],
        scene_times: List[float],
        scene_xyz: List[List[Tuple[float,float,float]]],
    ) -> List[List[Waypoint]]:
        """
        Replace LED colours in all waypoints with choreographed colours.

        Args:
            trajectories:  list of (t,x,y,z,r,g,b) per drone
            scene_times:   absolute start time of each scene (includes
                           takeoff and landing scenes)
            scene_xyz:     drone positions per scene (for spatial effects)

        Returns:
            Updated trajectories with new (r,g,b) values.
        """
        if not trajectories or not scene_times:
            return trajectories

        n_drones = len(trajectories)
        n_steps  = len(trajectories[0]) if trajectories else 0

        # Build scene boundaries as (t_start, t_end, scene_idx) sorted list
        # scene_times includes takeoff[0] and landing[-1]
        # We skip the first (takeoff) and last (landing) pseudo-scenes
        show_scenes = scene_times[1:-1] if len(scene_times) > 2 else scene_times

        def scene_index_at(t: float) -> Tuple[int, float]:
            """Return (scene_idx, blend_alpha) at time t."""
            if not show_scenes:
                return 0, 1.0
            for k in range(len(show_scenes)-1, -1, -1):
                if t >= show_scenes[k]:
                    # How far into this scene?
                    if k+1 < len(show_scenes):
                        scene_dur = show_scenes[k+1] - show_scenes[k]
                        elapsed   = t - show_scenes[k]
                        # Blend alpha for fade in/out at scene boundaries
                        fade = self.fade_time
                        if elapsed < fade:
                            # Fading in from previous scene
                            alpha = elapsed / fade
                            return k, alpha
                        elif elapsed > scene_dur - fade:
                            # Fading out to next scene
                            alpha = 1.0 - (elapsed - (scene_dur - fade)) / fade
                            return k, alpha
                    return k, 1.0
            return 0, 1.0

        # Build per-scene all_pos (spatial reference for gradient effects)
        # Use the non-padded (active) scene formations
        actual_scenes = scene_xyz[1:-1] if len(scene_xyz) > 2 else scene_xyz

        def get_all_pos(scene_idx: int) -> List[Tuple[float,float,float]]:
            k = min(scene_idx, len(actual_scenes)-1)
            return actual_scenes[k] if actual_scenes else []

        # Apply to all waypoints
        result: List[List[Waypoint]] = []
        for d, traj in enumerate(trajectories):
            new_traj: List[Waypoint] = []
            for wp in traj:
                t, x, y, z, r, g, b = wp

                # Is this drone active (non-parked)?
                if r == 0 and g == 0 and b == 0:
                    new_traj.append(wp)
                    continue

                # During takeoff and landing keep dim white
                t0 = scene_times[0] if scene_times else 0
                t_last = scene_times[-1] if scene_times else 0
                takeoff_fade = scene_times[1] - t0 if len(scene_times) > 1 else 10.0
                land_start = scene_times[-2] if len(scene_times) > 2 else t_last

                if t < t0 + takeoff_fade:
                    # Ramp up brightness during takeoff
                    alpha = min(1.0, (t - t0) / max(takeoff_fade, 1.0))
                    c     = _scale_rgb((255, 255, 255), alpha * 0.3)
                    new_traj.append((t, x, y, z, *c))
                    continue
                elif t > land_start:
                    # Ramp down during landing
                    alpha = max(0.0, 1.0 - (t - land_start) / max(t_last - land_start, 1.0))
                    c     = _scale_rgb((255, 255, 255), alpha * 0.3)
                    new_traj.append((t, x, y, z, *c))
                    continue

                # Show colour
                scene_idx, blend = scene_index_at(t)
                all_pos = get_all_pos(scene_idx)

                c_cur  = self._scene_colour_at(scene_idx, d, n_drones, t, (x,y,z), all_pos)

                if blend < 1.0 and scene_idx > 0:
                    # Cross-fade from previous scene
                    all_pos_prev = get_all_pos(scene_idx - 1)
                    c_prev = self._scene_colour_at(
                        scene_idx - 1, d, n_drones, t, (x,y,z), all_pos_prev
                    )
                    c_cur = _blend_colours(c_prev, c_cur, blend)

                new_traj.append((t, x, y, z, c_cur[0], c_cur[1], c_cur[2]))
            result.append(new_traj)

        print(f"[colors] Applied choreographed LED colours to {n_drones} drones.")
        return result


# ──────────────────────────────────────────────────────────────
# Quick palette preview helper
# ──────────────────────────────────────────────────────────────

def list_palettes() -> None:
    """Print all available palette names to stdout."""
    print("Available colour palettes:")
    for name, colours in PALETTES.items():
        swatches = "  ".join(f"rgb({r},{g},{b})" for r,g,b in colours[:4])
        print(f"  {name:<12} {swatches}")
