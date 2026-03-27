#!/usr/bin/env python3
"""DroneShow Automation Pipeline — see python main.py --help"""
import argparse, os, sys, time
from pathlib import Path
import yaml

def load_config(p):
    with open(p) as f: cfg = yaml.safe_load(f)
    if 'colors'    not in cfg: cfg['colors']    = {'fade_time':2.0,'schedule':[]}
    if 'diversity' not in cfg: cfg['diversity']  = {'dp_collapse_threshold':0.25,'confidence_min':0.55}
    return cfg

def run_pipeline(input_csv=None, config_path='config.yaml', show_yaml=None,
                 show_title='DroneShow', drone_preset='show_drone',
                 demo_frames=5, demo_drones=12, skip_viz=False):
    t0 = time.time()
    print('\n'+'='*60+'\n  DroneShow Automation Pipeline\n'+'='*60)
    cfg = load_config(config_path)
    out_dir = cfg['export']['output_dir']
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    print('\n[1/6] Ingestion')
    from pipeline.ingestion import load_coordlabeler_csv, generate_demo_frames
    from pipeline.colors    import ColorEngine
    scene_times_override = None

    if show_yaml and Path(show_yaml).exists():
        from pipeline.sequencer import ShowSequencer, load_show_yaml
        show_def = load_show_yaml(show_yaml)
        show_title = show_def.title
        seq = ShowSequencer(show_def, cfg)
        frames, _, _, _ = seq.build()
        cfg = seq.merged_cfg()
    elif input_csv and Path(input_csv).exists():
        frames = load_coordlabeler_csv(input_csv,
            span_metres=cfg['geometry']['span_metres'],
            altitude=cfg['geometry']['altitude'],
            alt_band=cfg['geometry'].get('alt_band', 4.0))
    else:
        if input_csv: print(f'  [warn] Not found: {input_csv} — demo mode.')
        else: print('  No input — synthetic demo.')
        frames = generate_demo_frames(n_frames=demo_frames,
                     n_drones=min(demo_drones, cfg['fleet']['max_drones']))
    frame_ids = [f.frame_id for f in frames]
    print(f'  {len(frames)} scenes, {max(f.n_drones() for f in frames)} drones max.')

    print('\n[2/6] Assignment  (Fair Hungarian + Dynamic TAP)')
    from pipeline.assignment import AssignmentEngine
    scene_xyz, scene_rgb = AssignmentEngine(cfg).assign(frames)

    print('\n[3/6] Trajectory  (CFM spline + ORCA)')
    from pipeline.trajectory import build_trajectories, attach_takeoff_landing
    trajectories = build_trajectories(scene_xyz, scene_rgb, cfg)
    full_xyz, full_rgb, scene_times = attach_takeoff_landing(
        scene_xyz, scene_rgb, altitude=cfg['geometry']['altitude'])

    print('\n[3b/6] LED colour choreography')
    trajectories = ColorEngine(cfg).apply(trajectories, scene_times, full_xyz)

    print('\n[4/6] Validation  (PSO constraints + diversity)')
    from pipeline.validation import TrajectoryValidator, print_validation_report
    validator = TrajectoryValidator(cfg)
    report    = validator.validate(trajectories, scene_times=scene_times)
    print_validation_report(report)
    if not report.passed:
        print('  [warn] Constraint warnings — see validation_report.json.')

    print('\n[5/6] Pre-flight safety check')
    from pipeline.preflight import PreflightChecker, DRONE_PRESETS, export_preflight
    drone_model = DRONE_PRESETS.get(drone_preset, DRONE_PRESETS['show_drone'])
    pf_checker  = PreflightChecker(cfg, drone_model)
    pf_report   = pf_checker.run(trajectories)
    export_preflight(pf_report, drone_model, cfg, out_dir)

    print('\n[6/6] Export')
    from pipeline.export import run_all_exports
    run_all_exports(trajectories, report, cfg, show_title=show_title)

    if not skip_viz and cfg['export'].get('visualize', True):
        print('\n[6b/6] Visualisation')
        from pipeline.visualize import run_all_visualizations
        run_all_visualizations(trajectories, scene_xyz, scene_rgb,
                               report, frame_ids, cfg, show_title)

    elapsed  = time.time() - t0
    n_d      = len(trajectories)
    n_s      = len(trajectories[0]) if trajectories else 0
    dur      = trajectories[0][-1][0] if trajectories else 0
    print(f'\n{"="*60}\n  Complete\n{"="*60}')
    print(f'  Show:      {show_title}')
    print(f'  Scenes:    {len(frames)}')
    print(f'  Fleet:     {n_d} drones  ({drone_model.name})')
    print(f'  Duration:  {dur:.1f}s  ({dur/60:.1f} min)')
    print(f'  Waypoints: {n_s}/drone  ({n_d*n_s:,} total)')
    print(f'  Validation:{" PASS" if report.passed else " WARN"}  (conf {report.confidence_mean:.3f})')
    print(f'  Pre-flight:{" GO" if pf_report.passed else " NO-GO"}  '
          f'(batt {pf_report.max_battery_pct:.0f}%, sep {pf_report.min_separation_m:.2f}m)')
    print(f'  Wall time: {elapsed:.1f}s')
    print(f'  Output:    {os.path.abspath(out_dir)}/')
    print('='*60+'\n')

def run_watch(watch_path, config_path, show_title, drone_preset, serve_port):
    from pipeline.watcher import run_watch_mode
    cfg = load_config(config_path)
    def fn(csv_path):
        run_pipeline(input_csv=csv_path, config_path=config_path,
                     show_title=show_title, drone_preset=drone_preset)
    run_watch_mode(watch_path=watch_path, pipeline_fn=fn,
                   serve_port=serve_port, export_dir=cfg['export']['output_dir'])

def main():
    p = argparse.ArgumentParser(description='Automated Drone Light Show Pipeline')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--input', '-i', metavar='CSV',  help='CoordLabeler2 CSV')
    g.add_argument('--show',  '-s', metavar='YAML', help='Show definition YAML')
    g.add_argument('--watch', '-w', metavar='PATH', help='Watch folder/file (live mode)')
    p.add_argument('--config','-c', default='config.yaml')
    p.add_argument('--title', '-t', default='DroneShow')
    p.add_argument('--drone', '-d', default='show_drone',
                   choices=['generic','dji_mini','dji_m300','parrot','show_drone'])
    p.add_argument('--demo-frames', type=int, default=5)
    p.add_argument('--demo-drones', type=int, default=12)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--no-server', action='store_true')
    p.add_argument('--no-viz', action='store_true')
    p.add_argument('--list-palettes', action='store_true')
    p.add_argument('--init-show',     action='store_true')
    a = p.parse_args()

    if a.list_palettes:
        from pipeline.colors import list_palettes; list_palettes(); sys.exit(0)
    if a.init_show:
        from pipeline.sequencer import write_example_show; write_example_show(); sys.exit(0)

    cfg_path = a.config
    if not Path(cfg_path).exists():
        alt = Path(__file__).parent/'config.yaml'
        if alt.exists(): cfg_path = str(alt)
        else: print(f'[error] Config not found: {a.config}'); sys.exit(1)

    if a.watch:
        run_watch(a.watch, cfg_path, a.title, a.drone,
                  0 if a.no_server else a.port)
    else:
        run_pipeline(input_csv=a.input, config_path=cfg_path, show_yaml=a.show,
                     show_title=a.title, drone_preset=a.drone,
                     demo_frames=a.demo_frames, demo_drones=a.demo_drones,
                     skip_viz=a.no_viz)

if __name__ == '__main__':
    main()
