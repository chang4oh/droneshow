"""
pipeline/sequencer.py
─────────────────────
Show sequencer — compose a full drone show from multiple annotation
sources with custom ordering, repeats, and scene-level overrides.

Problem: CoordLabeler2 exports one CSV per annotation session.
A full show might have 10 different formation sets annotated
separately.  The sequencer lets you stitch them into one show:

  show.yaml:
    title: "Olympic Opening 2026"
    ref_lat: 37.7749
    ref_lon: -122.4194
    span_metres: 80.0
    altitude: 30.0

    sequence:
      - source: circle.csv          # file path
        scenes: all                  # use all scenes in file
        color: {palette: white, effect: solid}

      - source: star.csv
        scenes: [0, 2]              # use only scenes 0 and 2
        color: {palette: gold, effect: pulse, bpm: 60}
        hold_time: 8.0              # override global hold time

      - source: circle.csv
        scenes: [0]                 # reuse circle as finale
        color: {palette: rainbow, effect: rainbow}
        transition_time: 12.0

The sequencer flattens this into an ordered list of Frames that
the standard pipeline processes normally.
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from pipeline.ingestion import Frame, load_coordlabeler_csv
from pipeline.colors import SceneColor


# ──────────────────────────────────────────────────────────────
# Sequence entry
# ──────────────────────────────────────────────────────────────

@dataclass
class SequenceEntry:
    """One entry in the show sequence."""
    source:          str                      # path to CSV or 'demo'
    scenes:          Union[str, List[int]]    # 'all' or list of scene indices
    color:           Optional[SceneColor]     # per-entry colour override
    hold_time:       Optional[float]          # seconds to hold this formation
    transition_time: Optional[float]          # seconds to transition to next
    repeat:          int = 1                  # how many times to repeat this entry
    label:           Optional[str] = None     # optional name for this scene group


# ──────────────────────────────────────────────────────────────
# Show definition
# ──────────────────────────────────────────────────────────────

@dataclass
class ShowDefinition:
    title:           str
    ref_lat:         float
    ref_lon:         float
    span_metres:     float
    altitude:        float
    sequence:        List[SequenceEntry]
    max_drones:      int = 50
    min_separation:  float = 2.0
    waypoint_hz:     float = 10.0
    default_hold:    float = 6.0
    default_trans:   float = 8.0
    takeoff_time:    float = 10.0
    land_time:       float = 10.0


# ──────────────────────────────────────────────────────────────
# YAML loader
# ──────────────────────────────────────────────────────────────

def _parse_color(raw: Optional[Dict]) -> Optional[SceneColor]:
    if not raw:
        return None
    return SceneColor(
        palette    = raw.get('palette',    'white'),
        effect     = raw.get('effect',     'solid'),
        bpm        = float(raw.get('bpm',       60.0)),
        direction  = raw.get('direction',  'x'),
        speed      = float(raw.get('speed',     1.0)),
        brightness = float(raw.get('brightness', 1.0)),
    )


def load_show_yaml(path: str) -> ShowDefinition:
    """
    Load a show definition from YAML file.

    Returns a ShowDefinition with all sequence entries parsed.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)

    entries: List[SequenceEntry] = []
    base_dir = os.path.dirname(os.path.abspath(path))

    for item in raw.get('sequence', []):
        src = item.get('source', 'demo')
        # Resolve relative paths
        if src != 'demo' and not os.path.isabs(src):
            src = os.path.join(base_dir, src)

        scenes = item.get('scenes', 'all')
        if isinstance(scenes, str) and scenes != 'all':
            scenes = [int(s) for s in scenes.split(',')]

        entries.append(SequenceEntry(
            source          = src,
            scenes          = scenes,
            color           = _parse_color(item.get('color')),
            hold_time       = item.get('hold_time'),
            transition_time = item.get('transition_time'),
            repeat          = int(item.get('repeat', 1)),
            label           = item.get('label'),
        ))

    return ShowDefinition(
        title           = raw.get('title',           'DroneShow'),
        ref_lat         = float(raw.get('ref_lat',         37.7749)),
        ref_lon         = float(raw.get('ref_lon',        -122.4194)),
        span_metres     = float(raw.get('span_metres',     80.0)),
        altitude        = float(raw.get('altitude',        30.0)),
        sequence        = entries,
        max_drones      = int(raw.get('max_drones',        50)),
        min_separation  = float(raw.get('min_separation',   2.0)),
        waypoint_hz     = float(raw.get('waypoint_hz',      10.0)),
        default_hold    = float(raw.get('default_hold',     6.0)),
        default_trans   = float(raw.get('default_trans',    8.0)),
        takeoff_time    = float(raw.get('takeoff_time',     10.0)),
        land_time       = float(raw.get('land_time',        10.0)),
    )


# ──────────────────────────────────────────────────────────────
# Sequencer
# ──────────────────────────────────────────────────────────────

class ShowSequencer:
    """
    Flattens a ShowDefinition into an ordered list of Frames
    and a matching per-frame colour schedule.

    Also returns a merged cfg dict compatible with the main pipeline.
    """

    def __init__(self, show: ShowDefinition, base_cfg: dict):
        self.show     = show
        self.base_cfg = base_cfg
        self._cache: Dict[str, List[Frame]] = {}

    def _load_source(self, entry: SequenceEntry) -> List[Frame]:
        """Load frames from a source CSV, with caching."""
        src = entry.source
        if src == 'demo':
            from pipeline.ingestion import generate_demo_frames
            return generate_demo_frames(n_frames=5, n_drones=8)

        if src not in self._cache:
            self._cache[src] = load_coordlabeler_csv(
                src,
                span_metres = self.show.span_metres,
                altitude    = self.show.altitude,
                alt_band    = self.base_cfg['geometry'].get('alt_band', 4.0),
            )
        return self._cache[src]

    def build(self) -> tuple[List[Frame], List[Optional[SceneColor]], List[float], List[float]]:
        """
        Build the full show frame list.

        Returns:
            frames:       ordered list of Frame objects
            color_specs:  per-frame colour spec (or None for default)
            hold_times:   per-frame hold time (seconds)
            trans_times:  per-frame transition time to next scene (seconds)
        """
        frames:      List[Frame]             = []
        color_specs: List[Optional[SceneColor]] = []
        hold_times:  List[float]             = []
        trans_times: List[float]             = []

        for entry in self.show.sequence:
            source_frames = self._load_source(entry)

            # Select which scenes to include
            if entry.scenes == 'all':
                selected = source_frames
            else:
                selected = [source_frames[i] for i in entry.scenes
                            if i < len(source_frames)]

            # Repeat
            selected = selected * entry.repeat

            for f in selected:
                # Give each frame a unique ID
                label = entry.label or os.path.basename(entry.source)
                f_copy = Frame(
                    frame_id   = f"{label}:{f.frame_id}",
                    points     = f.points,
                    local_xyz  = list(f.local_xyz),
                    colors     = list(f.colors),
                )
                frames.append(f_copy)
                color_specs.append(entry.color)
                hold_times.append(entry.hold_time or self.show.default_hold)
                trans_times.append(
                    entry.transition_time or self.show.default_trans
                )

        print(f"[sequencer] Show '{self.show.title}': "
              f"{len(frames)} scenes from {len(self.show.sequence)} entries.")
        return frames, color_specs, hold_times, trans_times

    def merged_cfg(self) -> dict:
        """Return a merged config dict incorporating show-level settings."""
        cfg = dict(self.base_cfg)
        cfg['geometry'] = dict(cfg.get('geometry', {}))
        cfg['geometry']['ref_lat']     = self.show.ref_lat
        cfg['geometry']['ref_lon']     = self.show.ref_lon
        cfg['geometry']['span_metres'] = self.show.span_metres
        cfg['geometry']['altitude']    = self.show.altitude

        cfg['fleet'] = dict(cfg.get('fleet', {}))
        cfg['fleet']['max_drones']     = self.show.max_drones
        cfg['fleet']['min_separation'] = self.show.min_separation

        cfg['timing'] = dict(cfg.get('timing', {}))
        cfg['timing']['waypoint_hz']     = self.show.waypoint_hz
        cfg['timing']['takeoff_time']    = self.show.takeoff_time
        cfg['timing']['land_time']       = self.show.land_time

        return cfg


# ──────────────────────────────────────────────────────────────
# Generate example show.yaml
# ──────────────────────────────────────────────────────────────

EXAMPLE_SHOW_YAML = """\
# DroneShow sequence file
# Run: python main.py --show show.yaml

title: "My Drone Show"
ref_lat: 37.7749
ref_lon: -122.4194
span_metres: 80.0
altitude: 30.0
max_drones: 50
default_hold: 6.0
default_trans: 8.0
takeoff_time: 10.0
land_time: 10.0

sequence:
  # Scene 1: circle formation, white solid
  - source: demo/sample_annotations.csv
    scenes: [0]
    label: "opening"
    color:
      palette: white
      effect: solid

  # Scene 2: star, gold pulse synced to 80 BPM
  - source: demo/sample_annotations.csv
    scenes: [1]
    label: "star"
    hold_time: 8.0
    color:
      palette: gold
      effect: pulse
      bpm: 80

  # Scene 3: line, cool sweep left-to-right
  - source: demo/sample_annotations.csv
    scenes: [2]
    label: "line"
    color:
      palette: cool
      effect: sweep
      direction: x
      bpm: 40

  # Scene 4: triangle, rainbow rotation
  - source: demo/sample_annotations.csv
    scenes: [3]
    label: "triangle"
    transition_time: 12.0
    color:
      palette: rainbow
      effect: rainbow
      speed: 1.5

  # Finale: repeat opening with fire effect
  - source: demo/sample_annotations.csv
    scenes: [0]
    label: "finale"
    hold_time: 10.0
    color:
      palette: fire
      effect: formation
      brightness: 1.0
"""


def write_example_show(path: str = "show.yaml") -> None:
    with open(path, 'w') as f:
        f.write(EXAMPLE_SHOW_YAML)
    print(f"[sequencer] Example show file written: {path}")
