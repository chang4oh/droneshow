# DroneShow Automation Pipeline

Converts **CoordLabeler2** drone annotations into production-ready drone show
scripts — Skybrush JSON, MAVLink XML, Litchi CSV, and Huang waypoint XML —
with full trajectory planning, collision avoidance, and kinematic validation.

---

## Architecture

```
CoordLabeler2 CSV ──→ Ingestion ──→ Assignment ──→ Trajectory ──→ Validation ──→ Export
                                                                                    │
                       Gen-Swarms       Fair         CFM spline    PSO checks      ├─ Skybrush JSON
                       demo shapes      Hungarian    + ORCA        D^P D^V D^C     ├─ MAVLink XML
                                        + Dynamic                                   ├─ Litchi CSV
                                        TAP                                         ├─ Huang XML
                                                                                    ├─ Preview CSV
                                                                                    └─ PNGs + HTML
```

| Stage | Paper | Key algorithm |
|-------|-------|---------------|
| Ingestion | Moon et al. 2021 §2.3 | RTK-GPS mode-switching smoothing |
| Assignment | Moon et al. 2021 §3 | Fair Hungarian (minimax matching) |
| Dynamic TAP | Huang et al. 2021 §2.3 | Connected-component local re-solve |
| Trajectory | Gen-Swarms §3.3, §4.1 | CFM cubic spline + ORCA separation |
| Validation | Rosas-Carrillo 2025 §2.1, §4.2 | PSO θ/ψ constraints + D^P/D^V/D^C |
| Export | Huang 2021 Fig. 5 | Lon/Lat/H/R/G/B/T waypoint format |

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Demo (no input needed)
python main.py

# 3. From your CoordLabeler2 export
python main.py --input path/to/annotations.csv --title "My Show"

# 4. Custom config
python main.py --input annotations.csv --config config.yaml --title "Olympic Show"
```

---

## Input: CoordLabeler2 CSV format

The pipeline accepts either CoordLabeler2 export variant:

**Variant A** (standard — from Skybrush script export):
```csv
file,width,height,x,y,class
circle.png,1920,1080,960.0,540.0,points
circle.png,1920,1080,1260.0,280.0,points
star.png,1920,1080,960.0,130.0,points
...
```

**Variant B** (extended — with drone IDs and colour):
```csv
frame,drone_id,x,y,width,height,r,g,b
0,0,960,540,1920,1080,255,100,0
0,1,1260,280,1920,1080,0,255,100
1,0,960,130,1920,1080,255,255,255
...
```

- Each unique value in `file` / `frame` becomes one scene.
- Scenes are ordered by first occurrence in the file.
- Drone count may vary between scenes (padding is automatic).
- The `class` column is ignored.

---

## Configuration (config.yaml)

```yaml
geometry:
  ref_lat: 37.7749          # GPS reference latitude (show centre)
  ref_lon: -122.4194        # GPS reference longitude
  span_metres: 80.0         # Horizontal show airspace width (metres)
  altitude: 30.0            # Operating altitude AGL (metres)
  alt_band: 4.0             # Altitude spread across fleet (metres)

fleet:
  max_drones: 50            # Maximum physical drones
  min_separation: 2.0       # ORCA safety distance (metres)
  drone_radius: 0.25        # Drone body radius (metres)

timing:
  waypoint_hz: 10           # Waypoint output rate (Hz)
  hold_time: 6.0            # Per-scene hold duration (seconds)
  transition_time: 8.0      # Scene-to-scene flight time (seconds)
  takeoff_time: 10.0        # Ascent duration (seconds)
  land_time: 10.0           # Descent duration (seconds)
```

**Key parameters to adjust for your show:**
- Set `ref_lat` / `ref_lon` to your actual launch site GPS.
- Set `span_metres` to match your physical show footprint.
- Set `max_drones` to your actual fleet size.
- Increase `transition_time` for taller/wider formations.

---

## Output files

After running, everything lands in `exports/`:

```
exports/
├── show_skybrush.json        # Skybrush Studio / Player
├── show_huang.xml            # Huang 2021 format (Lon,Lat,H,R,G,B,T)
├── mavlink/
│   ├── drone_000.xml         # QGroundControl / ArduPilot / PX4
│   ├── drone_001.xml
│   └── ...
├── litchi/
│   ├── litchi_drone_000.csv  # DJI Litchi mission planner
│   └── ...
├── preview.csv               # Flat CSV: drone_id,t,x,y,z,lat,lon,alt,r,g,b
├── validation_report.json    # Per-drone quality report
├── formations.png            # Top-down scene grid
├── trajectories.png          # 3D flight paths (night sky style)
├── topdown_preview.png       # 6-panel show snapshots
└── validation_dashboard.png  # D^P, D^V, confidence, collision charts
```

---

## Blender / Skybrush import

After running the pipeline, import the show into Blender:

1. Open Blender with the Skybrush add-on enabled.
2. Open the **Scripting** workspace.
3. Load `blender_skybrush_import.py`.
4. Set `SHOW_JSON = "//exports/show_skybrush.json"` (or the full path).
5. Set `DRONE_TYPE = "light"` for a realistic LED preview.
6. Press **Run Script**.

The script creates one Light object per drone with position and colour
keyframes at every waypoint. Press Space in the 3D viewport to preview.

---

## Web preview

Open `preview.html` in a browser and drag-and-drop `exports/preview.csv`
or `exports/show_skybrush.json` onto the page.

Controls:
- **Drag** the canvas to orbit.
- **Scroll** to zoom.
- **Space** to play/pause.
- **Arrow keys** to scrub frame by frame.

No server required — runs entirely in the browser.

---

## Pipeline API (Python)

```python
import yaml
from pipeline import (
    load_coordlabeler_csv,
    AssignmentEngine,
    build_trajectories,
    TrajectoryValidator,
    run_all_exports,
    run_all_visualizations,
)

cfg    = yaml.safe_load(open("config.yaml"))
frames = load_coordlabeler_csv("annotations.csv",
                               span_metres=cfg["geometry"]["span_metres"],
                               altitude=cfg["geometry"]["altitude"])

engine      = AssignmentEngine(cfg)
scene_xyz, scene_rgb = engine.assign(frames)

trajectories = build_trajectories(scene_xyz, scene_rgb, cfg)

validator    = TrajectoryValidator(cfg)
report       = validator.validate(trajectories)

run_all_exports(trajectories, report, cfg, show_title="My Show")
run_all_visualizations(trajectories, scene_xyz, scene_rgb,
                       report, [f.frame_id for f in frames], cfg)
```

---

## Validation report

`exports/validation_report.json` contains per-drone results:

```json
{
  "passed": true,
  "total_drones": 8,
  "valid_drones": 8,
  "total_violations": 0,
  "confidence_mean": 0.929,
  "drone_reports": [
    {
      "drone_id": 0,
      "valid": true,
      "violations": 0,
      "max_turn_deg": 10.5,
      "max_speed": 5.11
    }
  ]
}
```

Frames in `review_frames` had confidence below the threshold (default 0.55)
and should be manually checked before the show.

---

## CLI reference

```
python main.py [OPTIONS]

Options:
  --input FILE      CoordLabeler2 CSV annotation file
                    (omit to run 5-scene synthetic demo)
  --config FILE     YAML config file (default: config.yaml)
  --title TEXT      Show title in exports (default: DroneShow)
  --demo-frames N   Scenes in demo mode (default: 5)
  --demo-drones N   Drones in demo mode (default: 12)
```

---

## Research papers implemented

| # | Paper | What's implemented |
|---|-------|-------------------|
| 1 | Plou et al. 2025 — Gen-Swarms | Synthetic scene generation, CFM path conventions, ORCA collision avoidance |
| 2 | Moon et al. 2021 — Fair Hungarian | Minimax bipartite matching, Hall condition, layer separation |
| 3 | Huang et al. 2021 — UAV-LS | Dynamic TAP, connected components, APF forces, Lon/Lat/H/R/G/B/T format |
| 4 | Rosas-Carrillo 2025 — PSO UAV | Turn/elevation constraints, D^P/D^V/D^C diversity metrics |
| 5 | Aldao et al. 2025 — TPR | KD-Tree spatial indexing for cost matrix construction |

---

## Troubleshooting

**"No module named pipeline"**
Run from the `droneshow/` directory: `cd droneshow && python main.py`

**Drones too close together**
Reduce `alt_band` or increase `min_separation` in config.yaml.
If your annotations place drones < 2m apart by design, set
`min_separation: 1.0` and `drone_radius: 0.15`.

**Poor trajectory smoothness**
Increase `transition_time` (8–15s recommended for large formations).
Change `trajectory.method: pchip` for monotone interpolation.

**Validation FAIL on speed**
Increase `transition_time` so drones don't rush between formations.
Or increase `constraints.v_max` if your drones support higher speeds.

**Blender script not finding files**
Set `SHOW_JSON` to an absolute path, e.g.:
`SHOW_JSON = "/home/user/droneshow/exports/show_skybrush.json"`
