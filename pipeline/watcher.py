"""
pipeline/watcher.py
────────────────────
Watch mode — monitors a folder for new/modified CoordLabeler2 CSV files
and automatically re-runs the full pipeline, updating all exports.

This closes the loop between CoordLabeler2 annotation and show preview:
  1. Annotate formations in CoordLabeler2 → auto-saves CSV
  2. Watcher detects the change within 1 second
  3. Full pipeline runs (typically 5-15s for 50 drones)
  4. Web preview (preview.html) reloads → instant show preview

Usage:
    python main.py --watch annotations/    # monitor folder
    python main.py --watch out.csv         # monitor single file

Press Ctrl+C to stop.
"""

from __future__ import annotations
import os
import sys
import time
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Set


# ──────────────────────────────────────────────────────────────
# File system poll-based watcher
# (no external dependencies — works on all platforms)
# ──────────────────────────────────────────────────────────────

class FileWatcher:
    """
    Polls a directory or single file for changes at a given interval.
    Calls on_change(path) when a new or modified .csv or .json is detected.
    """

    def __init__(
        self,
        watch_path: str,
        on_change: Callable[[str], None],
        poll_interval: float = 1.0,
        extensions: tuple = ('.csv', '.json'),
    ):
        self.watch_path    = Path(watch_path).resolve()
        self.on_change     = on_change
        self.poll_interval = poll_interval
        self.extensions    = extensions
        self._state:  Dict[str, float] = {}   # path → mtime
        self._stop    = threading.Event()
        self._thread  = None

    def _scan(self) -> Set[str]:
        """Return all matching files under watch_path."""
        if self.watch_path.is_file():
            return {str(self.watch_path)}
        result = set()
        for root, _, files in os.walk(self.watch_path):
            for fn in files:
                if any(fn.endswith(ext) for ext in self.extensions):
                    # Skip output files the pipeline itself writes
                    if not any(skip in fn for skip in [
                        'show_skybrush', 'show_huang', 'preview',
                        'validation', 'preflight', 'litchi',
                    ]):
                        result.add(os.path.join(root, fn))
        return result

    def _poll_loop(self):
        print(f"[watcher] Monitoring: {self.watch_path}")
        print(f"[watcher] Poll interval: {self.poll_interval}s  "
              f"(extensions: {self.extensions})")
        print("[watcher] Press Ctrl+C to stop.\n")

        # Initialise state without triggering
        for path in self._scan():
            try:
                self._state[path] = os.path.getmtime(path)
            except FileNotFoundError:
                pass

        while not self._stop.is_set():
            time.sleep(self.poll_interval)
            current = self._scan()

            for path in current:
                try:
                    mtime = os.path.getmtime(path)
                except FileNotFoundError:
                    continue

                if path not in self._state:
                    # New file
                    self._state[path] = mtime
                    print(f"[watcher] New file: {os.path.basename(path)}")
                    self._trigger(path)
                elif mtime > self._state[path] + 0.1:
                    # Modified file
                    self._state[path] = mtime
                    print(f"[watcher] Changed: {os.path.basename(path)}")
                    self._trigger(path)

    def _trigger(self, path: str):
        try:
            self.on_change(path)
        except Exception as e:
            print(f"[watcher] Pipeline error: {e}")

    def start(self, blocking: bool = True):
        """Start watching.  If blocking=True, runs until Ctrl+C."""
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        if blocking:
            try:
                while self._thread.is_alive():
                    self._thread.join(timeout=1.0)
            except KeyboardInterrupt:
                print("\n[watcher] Stopping.")
                self._stop.set()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


# ──────────────────────────────────────────────────────────────
# Pipeline runner (debounced)
# ──────────────────────────────────────────────────────────────

class DebouncedRunner:
    """
    Wraps a pipeline run function with debouncing so rapid successive
    file saves (e.g. CoordLabeler2 auto-save) don't trigger multiple
    concurrent runs.

    Waits debounce_s after the last change before running.
    """

    def __init__(self, run_fn: Callable[[str], None], debounce_s: float = 2.0):
        self.run_fn     = run_fn
        self.debounce_s = debounce_s
        self._pending:  Optional[str]            = None
        self._timer:    Optional[threading.Timer]= None
        self._lock      = threading.Lock()

    def __call__(self, path: str):
        with self._lock:
            self._pending = path
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self.debounce_s, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def _fire(self):
        with self._lock:
            path = self._pending
            self._pending = None
            self._timer   = None
        if path:
            print(f"\n[watcher] Running pipeline on: {os.path.basename(path)}")
            t0 = time.time()
            self.run_fn(path)
            print(f"[watcher] Done in {time.time()-t0:.1f}s — "
                  f"waiting for next change...\n")


# ──────────────────────────────────────────────────────────────
# Live HTML auto-reload server (optional)
# Opens a tiny HTTP server so preview.html can poll for updates
# ──────────────────────────────────────────────────────────────

def start_preview_server(
    export_dir: str = "exports",
    port: int = 8765,
) -> None:
    """
    Start a minimal HTTP server serving the exports directory.
    Adds a /updated endpoint that returns the last-modified timestamp.

    The preview.html can poll /updated every 2 seconds and reload
    preview.csv automatically when the timestamp changes.

    Call this in a daemon thread before starting the watcher.
    """
    import http.server
    import socketserver
    import json as _json

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=os.path.abspath(export_dir), **kwargs)

        def do_GET(self):
            if self.path == '/updated':
                csv_path = os.path.join(os.path.abspath(export_dir), 'preview.csv')
                ts = os.path.getmtime(csv_path) if os.path.exists(csv_path) else 0
                body = _json.dumps({"mtime": ts}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', len(body))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(body)
            else:
                super().do_GET()

        def log_message(self, *args):
            pass  # suppress HTTP access log

    def serve():
        with socketserver.TCPServer(("", port), Handler) as httpd:
            httpd.serve_forever()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    print(f"[watcher] Preview server: http://localhost:{port}/preview.html")
    print(f"[watcher] Auto-reload:    http://localhost:{port}/updated")


# ──────────────────────────────────────────────────────────────
# Entry point for watch mode
# ──────────────────────────────────────────────────────────────

def run_watch_mode(
    watch_path: str,
    pipeline_fn: Callable[[str], None],
    debounce_s: float = 2.0,
    poll_interval: float = 1.0,
    serve_port: Optional[int] = 8765,
    export_dir: str = "exports",
) -> None:
    """
    Full watch mode entry point.

    Args:
        watch_path:   folder or file to monitor
        pipeline_fn:  function(csv_path) to call on change
        debounce_s:   seconds to wait after last change before running
        poll_interval:seconds between filesystem polls
        serve_port:   if set, start HTTP preview server on this port
        export_dir:   directory served by the HTTP server
    """
    if serve_port:
        try:
            start_preview_server(export_dir=export_dir, port=serve_port)
        except OSError as e:
            print(f"[watcher] Could not start preview server: {e}")

    runner  = DebouncedRunner(pipeline_fn, debounce_s=debounce_s)
    watcher = FileWatcher(watch_path, runner, poll_interval=poll_interval)
    watcher.start(blocking=True)  # blocks until Ctrl+C
