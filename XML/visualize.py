"""
pipeline/visualize.py
─────────────────────
3D visualization of drone show trajectories using matplotlib.

Provides:
  • Static multi-panel plot: all drone paths + scene formations
  • Per-frame snapshot: drone positions at any timestep
  • Validation heatmap: confidence + diversity over time
  • Export to PNG for documentation
"""

from __future__ import annotations
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')   # non-interactive backend (works without display)
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    MPL_OK = True
except ImportError:
    MPL_OK = False


Waypoint = Tuple[float, float, float, float, int, int, int]


def _check_mpl():
    if not MPL_OK:
        print("[visualize] matplotlib not available. Skipping plots.")
        return False
    return True


# ──────────────────────────────────────────────────────────────
# Colour helper
# ──────────────────────────────────────────────────────────────

def _rgb_to_mpl(r: int, g: int, b: int) -> Tuple[float,float,float]:
    return r/255.0, g/255.0, b/255.0


# ──────────────────────────────────────────────────────────────
# Full trajectory plot
# ──────────────────────────────────────────────────────────────

def plot_trajectories(
    trajectories: List[List[Waypoint]],
    scene_xyz: Optional[List[List[Tuple[float,float,float]]]] = None,
    output_path: str = "exports/trajectories.png",
    title: str = "Drone Show Trajectories",
) -> None:
    """
    3D plot of all drone flight paths with formation scene markers.
    Each drone's path is drawn in a distinct colour; scene positions
    are shown as large markers.
    """
    if not _check_mpl():
        return

    fig = plt.figure(figsize=(14, 10))
    ax  = fig.add_subplot(111, projection='3d')

    n_drones = len(trajectories)
    cmap     = plt.cm.get_cmap('tab20', max(n_drones, 1))

    for d, traj in enumerate(trajectories):
        xs = [wp[1] for wp in traj]
        ys = [wp[2] for wp in traj]
        zs = [wp[3] for wp in traj]
        color = cmap(d / max(n_drones, 1))

        # Path line
        ax.plot(xs, ys, zs, lw=0.8, alpha=0.7, color=color)

        # Start / end markers
        ax.scatter([xs[0]], [ys[0]], [zs[0]], c=[color], s=40, marker='o', zorder=5)
        ax.scatter([xs[-1]], [ys[-1]], [zs[-1]], c=[color], s=40, marker='^', zorder=5)

    # Scene formation overlays
    if scene_xyz:
        scene_colors = plt.cm.cool(np.linspace(0, 1, len(scene_xyz)))
        for k, scene in enumerate(scene_xyz):
            sx = [p[0] for p in scene]
            sy = [p[1] for p in scene]
            sz = [p[2] for p in scene]
            ax.scatter(sx, sy, sz, c=[scene_colors[k]]*len(scene),
                       s=60, marker='D', alpha=0.5,
                       label=f"Scene {k+1}" if k < 6 else None)

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Altitude (m)")
    ax.set_title(title)
    if scene_xyz and len(scene_xyz) <= 6:
        ax.legend(loc='upper left', fontsize=7)

    # Night sky style
    ax.set_facecolor('#0a0a1a')
    fig.patch.set_facecolor('#0a0a1a')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.zaxis.label.set_color('white')
    ax.title.set_color('white')

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[visualize] Trajectory plot → {output_path}")


# ──────────────────────────────────────────────────────────────
# Per-scene formation snapshot
# ──────────────────────────────────────────────────────────────

def plot_formations(
    scene_xyz: List[List[Tuple[float,float,float]]],
    scene_rgb: List[List[Tuple[int,int,int]]],
    output_path: str = "exports/formations.png",
    frame_ids: Optional[List[str]] = None,
) -> None:
    """
    Plot each scene formation as a 2D top-down view in a grid.
    """
    if not _check_mpl():
        return

    n = len(scene_xyz)
    cols = min(4, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(4*cols, 4*rows),
        subplot_kw={'aspect': 'equal'},
    )
    fig.patch.set_facecolor('#0a0a1a')

    # Flatten axes array
    if n == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    axes_flat = [ax for row in axes for ax in (row if hasattr(row,'__iter__') else [row])]

    for k in range(n):
        ax = axes_flat[k]
        ax.set_facecolor('#0a0a1a')
        ax.tick_params(colors='grey')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333')

        pts = scene_xyz[k]
        clrs = scene_rgb[k]
        for idx, (p, c) in enumerate(zip(pts, clrs)):
            r, g, b = c
            mcolor = (r/255, g/255, b/255)
            if r == 0 and g == 0 and b == 0:
                continue  # hidden pad drone
            ax.scatter(p[0], p[1], color=mcolor, s=80, zorder=3)
            ax.text(p[0]+0.3, p[1]+0.3, str(idx),
                    color='white', fontsize=6, zorder=4)

        label = (frame_ids[k] if frame_ids and k < len(frame_ids)
                 else f"Scene {k+1}")
        ax.set_title(label, color='white', fontsize=9, pad=4)
        ax.set_xlabel("East (m)", color='grey', fontsize=7)
        ax.set_ylabel("North (m)", color='grey', fontsize=7)

    # Hide unused subplots
    for k in range(n, len(axes_flat)):
        axes_flat[k].set_visible(False)

    plt.suptitle("Formation Scenes", color='white', fontsize=13, y=1.01)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[visualize] Formation grid → {output_path}")


# ──────────────────────────────────────────────────────────────
# Validation / diversity dashboard
# ──────────────────────────────────────────────────────────────

def plot_validation_dashboard(
    validation_report,
    output_path: str = "exports/validation_dashboard.png",
) -> None:
    """
    4-panel dashboard:
      Top left:  Position diversity D^P over time
      Top right: Velocity diversity D^V over time
      Bottom left: Confidence score over time (with threshold line)
      Bottom right: Collision count per frame
    """
    if not _check_mpl():
        return

    fm = validation_report.frame_metrics
    if not fm:
        print("[visualize] No frame metrics to plot.")
        return

    times = [m.time   for m in fm]
    dps   = [m.dp     for m in fm]
    dvs   = [m.dv     for m in fm]
    dcs   = [m.dc     for m in fm]
    confs = [m.confidence for m in fm]
    colls = [m.n_collisions for m in fm]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.patch.set_facecolor('#0a0a1a')

    panel_style = dict(facecolor='#12122a')
    line_colors = ['#4fc3f7', '#81c784', '#ffb74d', '#ef9a9a']

    for ax in axes.flat:
        ax.set_facecolor('#12122a')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')

    # D^P
    axes[0,0].plot(times, dps, color=line_colors[0], lw=1.2)
    axes[0,0].fill_between(times, dps, alpha=0.15, color=line_colors[0])
    axes[0,0].set_title("Position Diversity D^P")
    axes[0,0].set_xlabel("Time (s)")
    axes[0,0].set_ylabel("D^P (m)")

    # D^V
    axes[0,1].plot(times, dvs, color=line_colors[1], lw=1.2)
    axes[0,1].fill_between(times, dvs, alpha=0.15, color=line_colors[1])
    axes[0,1].set_title("Velocity Diversity D^V")
    axes[0,1].set_xlabel("Time (s)")
    axes[0,1].set_ylabel("D^V (m/s)")

    # Confidence
    axes[1,0].plot(times, confs, color=line_colors[2], lw=1.2)
    axes[1,0].axhline(y=0.55, color='red', lw=0.8, ls='--', label='review threshold')
    axes[1,0].fill_between(times, confs, alpha=0.15, color=line_colors[2])
    axes[1,0].set_title("Assignment Confidence")
    axes[1,0].set_xlabel("Time (s)")
    axes[1,0].set_ylabel("Confidence")
    axes[1,0].set_ylim(0, 1.05)
    axes[1,0].legend(fontsize=7, labelcolor='white')

    # Collisions
    axes[1,1].bar(times, colls, color=line_colors[3], width=(times[-1]-times[0])/(len(times)+1))
    axes[1,1].set_title("Collision Count per Frame")
    axes[1,1].set_xlabel("Time (s)")
    axes[1,1].set_ylabel("# Pairs within min_sep")

    plt.suptitle("Validation Dashboard", color='white', fontsize=13, y=1.01)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[visualize] Validation dashboard → {output_path}")


# ──────────────────────────────────────────────────────────────
# Top-down show preview (bird's eye)
# ──────────────────────────────────────────────────────────────

def plot_topdown_preview(
    trajectories: List[List[Waypoint]],
    n_snapshots: int = 6,
    output_path: str = "exports/topdown_preview.png",
) -> None:
    """
    Grid of top-down snapshots at evenly spaced times through the show.
    Simulates how the show looks from directly above (e.g. drone camera).
    """
    if not _check_mpl() or not trajectories:
        return

    n_steps = len(trajectories[0])
    step_indices = [int(i * (n_steps-1) / (n_snapshots-1))
                    for i in range(n_snapshots)]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.patch.set_facecolor('#000010')
    axes_flat = [ax for row in axes for ax in row]

    for panel, step in enumerate(step_indices):
        ax = axes_flat[panel]
        ax.set_facecolor('#000010')
        ax.set_aspect('equal')

        t = trajectories[0][step][0]
        ax.set_title(f"t = {t:.1f}s", color='white', fontsize=10)

        for d, traj in enumerate(trajectories):
            wp = traj[step]
            x, y = wp[1], wp[2]
            r, g, b = wp[4], wp[5], wp[6]
            if r == 0 and g == 0 and b == 0:
                continue  # off/parked drone
            color = (r/255, g/255, b/255)
            # Glow effect: large faint circle + small bright dot
            ax.scatter(x, y, s=120, color=color, alpha=0.25, zorder=2)
            ax.scatter(x, y, s=20,  color=color, alpha=1.0, zorder=3)

        for spine in ax.spines.values():
            spine.set_edgecolor('#222')
        ax.tick_params(colors='grey', labelsize=7)
        ax.set_xlabel("East (m)", color='grey', fontsize=7)
        ax.set_ylabel("North (m)", color='grey', fontsize=7)

    plt.suptitle("Show Preview — Top Down", color='white', fontsize=14, y=1.01)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[visualize] Top-down preview → {output_path}")


# ──────────────────────────────────────────────────────────────
# Master visualize entry point
# ──────────────────────────────────────────────────────────────

def run_all_visualizations(
    trajectories: List[List[Waypoint]],
    scene_xyz: List[List[Tuple[float,float,float]]],
    scene_rgb: List[List[Tuple[int,int,int]]],
    validation_report,
    frame_ids: Optional[List[str]],
    cfg: dict,
    show_title: str = "DroneShow",
) -> None:
    out_dir = cfg['export']['output_dir']

    plot_formations(
        scene_xyz, scene_rgb,
        output_path=os.path.join(out_dir, 'formations.png'),
        frame_ids=frame_ids,
    )
    plot_trajectories(
        trajectories, scene_xyz,
        output_path=os.path.join(out_dir, 'trajectories.png'),
        title=f"{show_title} — 3D Trajectories",
    )
    plot_topdown_preview(
        trajectories,
        output_path=os.path.join(out_dir, 'topdown_preview.png'),
    )
    plot_validation_dashboard(
        validation_report,
        output_path=os.path.join(out_dir, 'validation_dashboard.png'),
    )
