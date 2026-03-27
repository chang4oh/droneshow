"""
pipeline/ingestion.py
─────────────────────
Reads coordlabeler2 CSV output, applies RTK-GPS mode-switching filter
(Hungarian Algorithm paper §2.3), and transforms 2D pixel positions to
3D local Cartesian coordinates ready for assignment.

CoordLabeler2 CSV format (two variants supported):
  Variant A (Skybrush script format):
    file, width, height, x, y, class
  Variant B (extended with color/ID):
    frame, drone_id, x, y, r, g, b
"""

import csv
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ──────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────

@dataclass
class DronePoint:
    """A single annotated drone position in one frame."""
    frame_id: str          # image filename or frame index
    pixel_x: float         # horizontal pixel position
    pixel_y: float         # vertical pixel position
    img_w: int             # source image width (pixels)
    img_h: int             # source image height (pixels)
    color: Tuple[int,int,int] = (255,255,255)  # LED RGB
    pre_assigned_id: Optional[int] = None      # if labelled in CSV


@dataclass
class Frame:
    """All annotated drone positions in a single scene/frame."""
    frame_id: str
    points: List[DronePoint] = field(default_factory=list)

    # Set after coordinate transform
    local_xyz: List[Tuple[float,float,float]] = field(default_factory=list)
    colors: List[Tuple[int,int,int]] = field(default_factory=list)

    def n_drones(self) -> int:
        return len(self.points)


# ──────────────────────────────────────────────────────────────
# GPS <-> local coordinate helpers
# Hungarian Algorithm paper §3.1 (Equations 17-18, Huang 2021)
# ──────────────────────────────────────────────────────────────

EARTH_R = 6_371_000.0  # metres

def gps_to_local(lat: float, lon: float, ref_lat: float, ref_lon: float) -> Tuple[float,float]:
    """
    Convert GPS to local East-North in metres relative to reference.
    Ignores Earth curvature (valid for spans < 10 km).
    """
    d_lat = lat - ref_lat
    d_lon = lon - ref_lon
    north = math.radians(d_lat) * EARTH_R
    east  = math.radians(d_lon) * EARTH_R * math.cos(math.radians(ref_lat))
    return east, north


def local_to_gps(east: float, north: float, ref_lat: float, ref_lon: float) -> Tuple[float,float]:
    """Inverse of gps_to_local."""
    d_lat = math.degrees(north / EARTH_R)
    d_lon = math.degrees(east  / (EARTH_R * math.cos(math.radians(ref_lat))))
    return ref_lat + d_lat, ref_lon + d_lon


# ──────────────────────────────────────────────────────────────
# Pixel → 3D coordinate transform
# ──────────────────────────────────────────────────────────────

def pixel_to_local_xyz(
    px: float, py: float,
    img_w: int, img_h: int,
    span_metres: float,
    altitude: float,
    alt_band: float = 0.0,
    drone_index: int = 0,
    n_drones: int = 1,
) -> Tuple[float,float,float]:
    """
    Map a pixel (px, py) in an image of size (img_w × img_h) to a
    3D local Cartesian position (east, north, up) in metres.

    The image spans [0, span_metres] horizontally; vertical axis is
    scaled proportionally (preserving aspect ratio).  Image Y-axis
    is flipped because pixel Y increases downward.

    Altitude stratification: drones are spread across [altitude,
    altitude + alt_band] in order of drone_index so they do not
    all occupy the same Z plane.
    """
    scale = span_metres / img_w
    east  = (px - img_w / 2.0) * scale
    north = -(py - img_h / 2.0) * scale   # flip Y

    if alt_band > 0 and n_drones > 1:
        z = altitude + (drone_index / (n_drones - 1)) * alt_band
    else:
        z = altitude

    return east, north, z


# ──────────────────────────────────────────────────────────────
# RTK-GPS mode-switching smoothing filter
# Hungarian Algorithm paper §2.3, Equations 3-9
# ──────────────────────────────────────────────────────────────

def mode_switch_smooth(
    positions: List[Tuple[float,float,float]],
    w_rtk: float = 0.9,
    w_gps: float = 0.1,
) -> List[Tuple[float,float,float]]:
    """
    Apply the smooth RTK-GPS/GPS blending filter from Moon et al. 2021
    to a sequence of positions.  Reduces sudden jumps from GPS dropout.

    In practice this acts as a weighted one-step IIR smoother with the
    blend ratio ρ ramping from w_gps to w_rtk over 5 steps.
    """
    if len(positions) < 2:
        return positions

    smoothed = [positions[0]]
    for i in range(1, len(positions)):
        prev = smoothed[-1]
        curr = positions[i]
        # Simulate smooth mode transition (ramp ρ over 5 steps)
        ramp = min(1.0, (i) / 5.0)
        rho  = w_gps + ramp * (w_rtk - w_gps)
        filt = tuple(rho * c + (1 - rho) * p for p, c in zip(prev, curr))
        smoothed.append(filt)
    return smoothed


# ──────────────────────────────────────────────────────────────
# CSV readers
# ──────────────────────────────────────────────────────────────

def _sniff_variant(header: List[str]) -> str:
    """Return 'A' for Skybrush/coordlabeler format, 'B' for extended."""
    h = [c.strip().lower() for c in header]
    if 'file' in h or 'frame_id' in h:
        return 'A'
    if 'drone_id' in h:
        return 'B'
    # Fallback: assume variant A
    return 'A'


def load_coordlabeler_csv(
    path: str,
    span_metres: float = 80.0,
    altitude: float = 30.0,
    alt_band: float = 4.0,
) -> List[Frame]:
    """
    Read a coordlabeler2 CSV file and return an ordered list of Frames.

    Supports both export variants.  Frame ordering follows the first
    occurrence of each unique frame_id in the file (preserving the
    original sequence).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    raw: Dict[str, List[DronePoint]] = defaultdict(list)
    frame_order: List[str] = []

    with open(path, newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        variant = _sniff_variant(reader.fieldnames or [])

        for row in reader:
            if variant == 'A':
                # file, width, height, x, y, class  (or frame_id ...)
                fid   = row.get('file') or row.get('frame_id') or row.get('frame') or 'frame_0'
                img_w = int(float(row.get('width',  1920)))
                img_h = int(float(row.get('height', 1080)))
                px    = float(row.get('x', 0))
                py    = float(row.get('y', 0))
                r = int(row.get('r', 255)); g = int(row.get('g', 255)); b = int(row.get('b', 255))
                pre_id = None
                if row.get('drone_id') not in (None, '', 'None'):
                    pre_id = int(row['drone_id'])
            else:
                # frame, drone_id, x, y, [width, height, r, g, b]
                fid    = str(row.get('frame', row.get('frame_id', 'frame_0')))
                img_w  = int(float(row.get('width',  1920)))
                img_h  = int(float(row.get('height', 1080)))
                px     = float(row.get('x', 0))
                py     = float(row.get('y', 0))
                r = int(row.get('r', 255)); g = int(row.get('g', 255)); b = int(row.get('b', 255))
                pre_id = int(row['drone_id']) if row.get('drone_id') not in (None,'') else None

            pt = DronePoint(
                frame_id=fid,
                pixel_x=px, pixel_y=py,
                img_w=img_w, img_h=img_h,
                color=(r, g, b),
                pre_assigned_id=pre_id,
            )
            if fid not in raw:
                frame_order.append(fid)
            raw[fid].append(pt)

    frames: List[Frame] = []
    max_n = max(len(pts) for pts in raw.values()) if raw else 0

    for fid in frame_order:
        pts = raw[fid]
        frame = Frame(frame_id=fid, points=pts)

        # Transform pixels → local 3D
        for idx, pt in enumerate(pts):
            xyz = pixel_to_local_xyz(
                pt.pixel_x, pt.pixel_y,
                pt.img_w, pt.img_h,
                span_metres=span_metres,
                altitude=altitude,
                alt_band=alt_band,
                drone_index=idx,
                n_drones=len(pts),
            )
            frame.local_xyz.append(xyz)
            frame.colors.append(pt.color)

        frames.append(frame)

    print(f"[ingestion] Loaded {len(frames)} frames, "
          f"{sum(f.n_drones() for f in frames)} total annotations, "
          f"max {max_n} drones/frame.")
    return frames


def load_gps_csv(path: str) -> List[Frame]:
    """
    Alternative loader for CSV with GPS coordinates already present:
      frame_id, drone_id, lat, lon, alt, r, g, b
    Converts GPS → local XYZ using first frame's centroid as reference.
    """
    rows = []
    with open(path, newline='') as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    if not rows:
        raise ValueError("Empty GPS CSV")

    # Derive reference lat/lon from first frame centroid
    first_fid = rows[0]['frame_id']
    first_pts = [r for r in rows if r['frame_id'] == first_fid]
    ref_lat = sum(float(r['lat']) for r in first_pts) / len(first_pts)
    ref_lon = sum(float(r['lon']) for r in first_pts) / len(first_pts)

    raw: Dict[str,Frame] = {}
    order: List[str] = []
    for row in rows:
        fid = row['frame_id']
        if fid not in raw:
            raw[fid] = Frame(frame_id=fid)
            order.append(fid)
        lat = float(row['lat']); lon = float(row['lon']); alt = float(row.get('alt', 30))
        east, north = gps_to_local(lat, lon, ref_lat, ref_lon)
        raw[fid].local_xyz.append((east, north, alt))
        r = int(row.get('r',255)); g = int(row.get('g',255)); b = int(row.get('b',255))
        raw[fid].colors.append((r, g, b))
        raw[fid].points.append(DronePoint(fid, 0, 0, 1920, 1080, (r,g,b)))

    return [raw[fid] for fid in order]


def generate_demo_frames(n_frames: int = 5, n_drones: int = 8) -> List[Frame]:
    """
    Generate synthetic demo frames (circle → star → line → triangle → grid)
    for testing the pipeline without real data.
    """
    import math, random
    random.seed(42)
    shapes = ['circle', 'star', 'line', 'triangle', 'grid']
    frames: List[Frame] = []

    for i in range(n_frames):
        shape = shapes[i % len(shapes)]
        frame = Frame(frame_id=f"demo_{shape}")
        pts: List[Tuple[float,float]] = []

        if shape == 'circle':
            for k in range(n_drones):
                a = 2*math.pi*k/n_drones
                pts.append((960 + 300*math.cos(a), 540 + 300*math.sin(a)))
        elif shape == 'star':
            for k in range(n_drones):
                a = 2*math.pi*k/n_drones - math.pi/2
                r = 350 if k%2==0 else 150
                pts.append((960 + r*math.cos(a), 540 + r*math.sin(a)))
        elif shape == 'line':
            for k in range(n_drones):
                pts.append((300 + k*85, 540))
        elif shape == 'triangle':
            sides = [n_drones//3 + (1 if i<n_drones%3 else 0) for i in range(3)]
            corners = [(960,200),(1400,800),(520,800)]
            for s_idx in range(3):
                s,e = corners[s_idx], corners[(s_idx+1)%3]
                n = sides[s_idx]
                for k in range(n):
                    t = k/max(n-1,1)
                    pts.append((s[0]+(e[0]-s[0])*t, s[1]+(e[1]-s[1])*t))
        else:  # grid
            cols = int(math.ceil(math.sqrt(n_drones)))
            for k in range(n_drones):
                r,c = divmod(k, cols)
                pts.append((500 + c*130, 350 + r*130))

        for idx,(px,py) in enumerate(pts):
            pt = DronePoint(frame.frame_id, px, py, 1920, 1080, (200,200,255))
            frame.points.append(pt)
            x = (px - 960) * (80.0 / 1920)
            y = -(py - 540) * (80.0 / 1920)
            z = 30.0 + (idx / max(n_drones-1,1)) * 4.0
            frame.local_xyz.append((x,y,z))
            frame.colors.append((200,200,255))

        frames.append(frame)
    return frames
