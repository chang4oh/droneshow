"""
pipeline/assignment.py
──────────────────────
Implements the two-stage drone ID assignment engine:

  Stage 1 — Global Fair Hungarian (Moon et al. 2021, §3)
    Offline, once per scene transition.  Finds the minimax-optimal
    bipartite matching using binary search + Hall condition check.
    This minimises the MAXIMUM movement distance across all drones,
    not just the sum — critical for battery fairness in drone shows.

  Stage 2 — Dynamic TAP (Huang et al. 2021, §2.3)
    Online, per-frame.  When any two assigned drones come within ρ₀
    of each other, a local TAP is re-solved only within that connected
    component.  Avoids expensive global re-solves at every frame.

Both stages use scipy.optimize.linear_sum_assignment internally,
with the Fair Hungarian wrapper pruning the cost graph first.
"""

from __future__ import annotations
import math
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from pipeline.ingestion import Frame


# ──────────────────────────────────────────────────────────────
# Euclidean distance helpers
# ──────────────────────────────────────────────────────────────

def _dist3(a: Tuple[float,float,float], b: Tuple[float,float,float]) -> float:
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def _build_cost_matrix(
    src: List[Tuple[float,float,float]],
    dst: List[Tuple[float,float,float]],
) -> np.ndarray:
    """
    Build the N×M Euclidean distance cost matrix C where
    C[i,j] = ||src[i] - dst[j]||.
    Used by both Fair Hungarian and local TAP solvers.
    """
    n, m = len(src), len(dst)
    C = np.zeros((n, m))
    for i, s in enumerate(src):
        for j, d in enumerate(dst):
            C[i, j] = _dist3(s, d)
    return C


# ──────────────────────────────────────────────────────────────
# Hall condition check
# Moon et al. 2021, §3.3 — Equation 14
# ──────────────────────────────────────────────────────────────

def _hall_condition_satisfied(adj: np.ndarray) -> bool:
    """
    Check Hall's marriage theorem for a 0/1 adjacency matrix adj[N×N].
    A perfect matching exists iff for every subset S ⊆ X the
    neighbourhood N(S) ⊆ Y satisfies |N(S)| ≥ |S|.

    We use augmenting-path maximum bipartite matching (Hopcroft-Karp
    light version) — O(E√V).  Returns True iff matching size == N.
    """
    n = adj.shape[0]
    match_l = [-1] * n   # match_l[x] = y matched to x
    match_r = [-1] * n   # match_r[y] = x matched to y

    def _bfs_layers():
        dist = [float('inf')] * n
        queue = deque()
        for u in range(n):
            if match_l[u] == -1:
                dist[u] = 0
                queue.append(u)
        found = False
        while queue:
            u = queue.popleft()
            for v in range(n):
                if adj[u, v] == 0:
                    continue
                w = match_r[v]
                if w == -1:
                    found = True
                elif dist[w] == float('inf'):
                    dist[w] = dist[u] + 1
                    queue.append(w)
        return found, dist

    def _dfs(u, dist):
        for v in range(n):
            if adj[u, v] == 0:
                continue
            w = match_r[v]
            if w == -1 or (dist[w] == dist[u]+1 and _dfs(w, dist)):
                match_l[u] = v
                match_r[v] = u
                return True
        dist[u] = float('inf')
        return False

    matched = 0
    while True:
        found, dist = _bfs_layers()
        if not found:
            break
        for u in range(n):
            if match_l[u] == -1:
                if _dfs(u, dist):
                    matched += 1
    return matched == n


# ──────────────────────────────────────────────────────────────
# Fair Hungarian algorithm
# Moon et al. 2021, §3.2 — Algorithm 2
# ──────────────────────────────────────────────────────────────

def fair_hungarian(
    C: np.ndarray,
    hall_tol: float = 1e-4,
) -> List[int]:
    """
    Solve the fair (minimax) linear assignment problem.

    Returns assignment[i] = j meaning source drone i is assigned to
    target position j.

    Algorithm:
      1. Sort all edge weights W in ascending order.
      2. Binary search for the minimum threshold W_m such that
         removing all edges > W_m still admits a perfect matching
         (Hall condition).
      3. Run standard Hungarian on the pruned graph.

    This minimises max(C[i, assignment[i]]) across all drones
    rather than sum(C[i, assignment[i]]).  Ensures battery equity.
    """
    n = C.shape[0]
    if n == 0:
        return []

    # Pad to square if rectangular
    n_rows, n_cols = C.shape
    n_sq = max(n_rows, n_cols)
    if n_rows != n_cols:
        C_sq = np.full((n_sq, n_sq), C.max() * 10.0)
        C_sq[:n_rows, :n_cols] = C
        C = C_sq

    # Sort unique weights
    W = np.sort(np.unique(C.ravel()))

    # Binary search for minimum feasible threshold
    lo, hi = 0, len(W) - 1
    best_m = hi  # conservative default
    hall_tol = float(hall_tol)

    while lo < hi:
        mid = (lo + hi) // 2
        threshold = float(W[mid])
        adj = (C <= threshold + hall_tol).astype(np.uint8)
        if _hall_condition_satisfied(adj):
            best_m = mid
            hi = mid
        else:
            lo = mid + 1

    # Build pruned cost matrix — set pruned edges to large penalty
    threshold = float(W[best_m])
    C_pruned = C.copy()
    C_pruned[C_pruned > threshold + hall_tol] = 1e9

    # Standard Hungarian on pruned graph (scipy is O(N³))
    row_ind, col_ind = linear_sum_assignment(C_pruned)

    # Return only the original n_rows assignments
    assignment = [int(col_ind[i]) for i in range(n_rows)]
    return assignment


# ──────────────────────────────────────────────────────────────
# Connected component detection
# Huang et al. 2021, §2.3.1
# ──────────────────────────────────────────────────────────────

def _find_connected_components(
    positions: List[Tuple[float,float,float]],
    rho_0: float,
) -> List[List[int]]:
    """
    Build adjacency matrix A where A[i,j]=1 if dist(i,j)<ρ₀ and i≠j.
    Return list of connected components as lists of indices.
    Implements depth-first search (Tarjan 1972, referenced in Huang 2021).
    """
    n = len(positions)
    visited = [False] * n
    components: List[List[int]] = []

    def dfs(start: int) -> List[int]:
        stack = [start]
        comp = []
        while stack:
            node = stack.pop()
            if visited[node]:
                continue
            visited[node] = True
            comp.append(node)
            for neighbor in range(n):
                if not visited[neighbor] and neighbor != node:
                    if _dist3(positions[node], positions[neighbor]) < rho_0:
                        stack.append(neighbor)
        return comp

    for i in range(n):
        if not visited[i]:
            comp = dfs(i)
            components.append(comp)

    return components


# ──────────────────────────────────────────────────────────────
# Dynamic TAP (local re-assignment)
# Huang et al. 2021, §2.3.2 — Algorithm 2
# ──────────────────────────────────────────────────────────────

def dynamic_tap_reassign(
    current_positions: List[Tuple[float,float,float]],
    current_assignment: List[int],
    target_positions: List[Tuple[float,float,float]],
    rho_0: float = 3.0,
) -> List[int]:
    """
    Conditionally re-solve the TAP only within connected components
    where drones are within ρ₀ of each other.

    This is the critical performance optimisation: instead of re-running
    O(N³) global Hungarian every frame, we run O(k³) local solves where
    k is the small cluster size.

    current_positions: positions at current timestep
    current_assignment: assignment[i] = which target drone i is heading to
    target_positions: all target waypoints
    rho_0: proximity threshold to trigger local TAP (metres)
    """
    if not current_positions:
        return current_assignment

    components = _find_connected_components(current_positions, rho_0)
    new_assignment = list(current_assignment)

    for comp in components:
        if len(comp) <= 1:
            continue  # singleton — no reassignment needed

        # Local TAP: only re-solve within this component
        # src = current positions of drones in component
        # dst = target positions currently assigned to those drones
        src = [current_positions[i] for i in comp]
        dst_indices = [current_assignment[i] for i in comp]
        dst = [target_positions[j] for j in dst_indices]

        C_local = _build_cost_matrix(src, dst)
        local_assign = fair_hungarian(C_local)

        # Map local assignment back to global indices
        for local_i, local_j in enumerate(local_assign):
            global_i = comp[local_i]
            new_assignment[global_i] = dst_indices[local_j]

    return new_assignment


# ──────────────────────────────────────────────────────────────
# Padding: equalise drone counts across frames
# ──────────────────────────────────────────────────────────────

def _pad_frame(
    frame: Frame,
    target_n: int,
    hover_z: float = 30.0,
) -> Tuple[List[Tuple[float,float,float]], List[Tuple[int,int,int]]]:
    """
    Pad a frame's positions to target_n drones by adding hover waypoints
    (positioned just below the show zone so they are invisible).
    Pad drones have black LEDs (0,0,0).
    """
    xyz   = list(frame.local_xyz)
    colors = list(frame.colors)
    while len(xyz) < target_n:
        # Park extra drones at edges, 5m below show floor
        angle = 2 * math.pi * len(xyz) / target_n
        park_x = 200 * math.cos(angle)   # far outside show zone
        park_y = 200 * math.sin(angle)
        xyz.append((park_x, park_y, hover_z - 10.0))
        colors.append((0, 0, 0))
    return xyz, colors


# ──────────────────────────────────────────────────────────────
# Main assignment pipeline
# ──────────────────────────────────────────────────────────────

class AssignmentEngine:
    """
    Assigns consistent drone IDs across all frames using the two-stage
    Fair Hungarian + Dynamic TAP pipeline.

    Usage:
        engine = AssignmentEngine(cfg)
        scenes = engine.assign(frames)
        # scenes[f][d] = (x, y, z, r, g, b) for frame f, drone d
    """

    def __init__(self, cfg: dict):
        self.max_drones   = cfg['fleet']['max_drones']
        self.min_sep      = cfg['fleet']['min_separation']
        self.hall_tol     = cfg['assignment']['hall_tol']
        self.local_rho    = cfg['assignment']['local_tap_radius']
        self.max_cost     = cfg['assignment']['max_assignment_cost']
        self.altitude     = cfg['geometry']['altitude']

    def assign(
        self, frames: List[Frame]
    ) -> Tuple[List[List[Tuple[float,float,float]]], List[List[Tuple[int,int,int]]]]:
        """
        Run the full assignment pipeline.

        Returns:
          scene_xyz[frame_idx][drone_idx] = (east, north, up)
          scene_rgb[frame_idx][drone_idx] = (r, g, b)
        """
        if not frames:
            return [], []

        # Determine fleet size: max drones in any frame, capped
        n_fleet = min(
            self.max_drones,
            max(f.n_drones() for f in frames)
        )
        print(f"[assignment] Fleet size: {n_fleet} drones, {len(frames)} scenes.")

        # Pad all frames to uniform fleet size
        scene_xyz: List[List[Tuple[float,float,float]]] = []
        scene_rgb: List[List[Tuple[int,int,int]]]       = []

        for frame in frames:
            xyz, rgb = _pad_frame(frame, n_fleet, self.altitude)
            scene_xyz.append(xyz[:n_fleet])
            scene_rgb.append(rgb[:n_fleet])

        # ── Stage 1: Global Fair Hungarian between consecutive scenes ──
        # Drone i in scene k → drone assignment[i] in scene k+1
        # We maintain a persistent ID mapping across the whole show.

        # Initialise identity mapping for frame 0
        id_mapping: List[int] = list(range(n_fleet))  # id_mapping[d] = d

        reordered_xyz: List[List[Tuple[float,float,float]]] = [scene_xyz[0]]
        reordered_rgb: List[List[Tuple[int,int,int]]]       = [scene_rgb[0]]

        for k in range(1, len(frames)):
            src = reordered_xyz[-1]   # current drone positions (scene k-1)
            dst = scene_xyz[k]        # candidate target positions (scene k)

            # Build cost matrix
            C = _build_cost_matrix(src, dst)

            # Fair Hungarian (minimax)
            assignment = fair_hungarian(C, hall_tol=self.hall_tol)

            # Apply assignment: reorder scene k to match drone IDs
            new_xyz = [dst[assignment[i]] for i in range(n_fleet)]
            new_rgb = [scene_rgb[k][assignment[i]] for i in range(n_fleet)]

            reordered_xyz.append(new_xyz)
            reordered_rgb.append(new_rgb)

        # ── Stage 2: Dynamic TAP within scenes (collision zones) ──
        # For each scene, check if any drones are within ρ₀ and
        # re-solve locally.  This is a post-processing pass here;
        # in a real-time system it would run per-frame.

        for k in range(1, len(reordered_xyz)):
            curr = reordered_xyz[k-1]
            tgt  = reordered_xyz[k]
            assignment_k = list(range(n_fleet))

            refined = dynamic_tap_reassign(
                current_positions=curr,
                current_assignment=assignment_k,
                target_positions=tgt,
                rho_0=self.local_rho,
            )
            reordered_xyz[k] = [tgt[refined[i]] for i in range(n_fleet)]
            reordered_rgb[k] = [reordered_rgb[k][refined[i]] for i in range(n_fleet)]

        n_assigned = sum(1 for k in range(1, len(frames))
                         for i in range(n_fleet))
        print(f"[assignment] Assigned {n_assigned} drone-scene pairs. Done.")
        return reordered_xyz, reordered_rgb
