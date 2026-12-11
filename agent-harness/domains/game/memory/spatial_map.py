"""
General 2D Visual Spatial Memory, Pose-Graph SLAM, Occupancy Grid & Semantic Landmark Index.

Clean first-principles separation:
  1. **Visual Localization (`Sparse Keyframes` + `2-DoF RANSAC` + `Pose-Graph Optimization`)**:
     - Maintains a sparse pool of static-masked keyframes (`>=135px` apart) without HUD, avatar,
       or virtual joystick smudges.
     - Relocalizes new frames (`relocalize(bgr)`) across sessions in ~30ms using SIFT + RANSAC,
       with gated loop-closure edges (`inliers >= 18`, error `<= 120px`) preventing perceptual
       aliasing between visually identical rooms (e.g. Ward 1 vs Ward 3).
  2. **Navigation Map (`OccupancyGrid` + `C-Space Dilation` + `A*`)**:
     - Persistent grid (`cell_px=20`) tracking `free_hits` (proven walked footprints),
       `blocked_hits` (physical collision barriers with decay when later walked through),
       and `static_wall_prior` (derived from the clean Voronoi static mosaic).
  3. **Semantic Landmark Index (`landmarks`)**:
     - Named points `(x_world, y_world)` with aliases, observation counts, and timestamps
       so S2 can command `delegate_task(skill='navigate_to_target', target_landmark='药膳厅')`
       directly upon re-entering a previously mapped scene.
  4. **Cross-Session Persistence (`save` / `load`)**:
     - Persists per `(game_id, scene)` under `runs/maps/<game_id>/<scene>/` (`meta.json`,
       `keyframes.npz`, `occupancy.npz`) so every session incrementally enriches the map.
"""

from __future__ import annotations

import heapq
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class ObstacleHit:
    x_px: float
    y_px: float
    angle_deg: float
    hits: int = 1


@dataclass
class KeyframeNode:
    idx: int
    x: float
    y: float
    bgr: np.ndarray
    kp_pts: np.ndarray | None = None  # (N, 2) float32
    desc: np.ndarray | None = None  # (N, 128) float32
    ts: float = 0.0
    is_pan: bool = False


@dataclass
class PoseGraphEdge:
    i: int
    j: int
    dx: float
    dy: float
    inliers: int
    is_loop: bool = False


@dataclass
class SemanticLandmark:
    name: str
    x_px: float
    y_px: float
    aliases: list[str] = field(default_factory=list)
    hits: int = 1
    updated_ms: int = field(default_factory=lambda: int(time.time() * 1000))


class SpatialMapMemory:
    """
    Persistent 2D Visual Pose-Graph SLAM + OccupancyGrid + Semantic Landmark Memory.

    Can operate purely in-memory for one session or backed by `map_root_dir` (`runs/maps/<game_id>`)
    for automatic cross-session loading, relocalization, incremental mapping, and saving.
    """

    STATE_KEY = "_spatial_map"

    def __init__(
        self,
        *,
        canvas_w: int = 2400,
        canvas_h: int = 2800,
        cell_px: int = 20,
        playfield_norm: tuple[float, float, float, float] = (0.06, 0.16, 0.87, 0.77),
        avatar_center_norm: tuple[float, float] = (0.50, 0.50),
        joystick_anchor_norm: tuple[float, float] = (0.50, 0.70),
        joystick_radius_norm: float = 0.19,
        keyframe_spacing_px: float = 135.0,
        map_root_dir: Path | str | None = None,
        game_id: str = "generic",
    ) -> None:
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.cell_px = cell_px
        self.playfield_norm = playfield_norm
        self.avatar_center_norm = avatar_center_norm
        self.joystick_anchor_norm = joystick_anchor_norm
        self.joystick_radius_norm = joystick_radius_norm
        self.keyframe_spacing_px = keyframe_spacing_px
        self.map_root_dir = Path(map_root_dir) if map_root_dir is not None else None
        self.game_id = game_id

        self.origin_x = canvas_w / 2.0
        self.origin_y = canvas_h / 2.0

        # Derived Voronoi clean static mosaic & exploration weight
        self.canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        self.best_weight = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        self.explored_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

        # Persistent Grid Evidence (same grid dimensions as canvas // cell_px)
        self.gw = canvas_w // cell_px
        self.gh = canvas_h // cell_px
        self.free_hits = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.blocked_hits = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.static_wall_cost = np.full((self.gh, self.gw), 16.0, dtype=np.float32)

        self.scene: str = "unknown"
        self.avatar_xy: tuple[float, float] = (0.0, 0.0)
        self.camera_xy: tuple[float, float] = (0.0, 0.0)
        self.target_xy: tuple[float, float] | None = None
        self.target_label: str = ""
        self.trail: list[tuple[float, float]] = [(0.0, 0.0)]
        self.obstacles: list[ObstacleHit] = []

        self.keyframes: list[KeyframeNode] = []
        self.edges: list[PoseGraphEdge] = []
        self.landmarks: dict[str, SemanticLandmark] = {}
        self.loaded_from_disk: bool = False
        self.last_relocalized_kf: int | None = None

        self._sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.016, edgeThreshold=12)
        self._bf = cv2.BFMatcher(cv2.NORM_L2)
        self._mask_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._last_frame_bgr: np.ndarray | None = None
        self._frame_w: int = 496
        self._frame_h: int = 1080
        self._initialized: bool = False
        self._mosaic_dirty: bool = False
        self._loaded_scenes: set[str] = set()

    def reset(self, *, scene: str = "unknown") -> None:
        self.canvas.fill(0)
        self.best_weight.fill(0.0)
        self.explored_mask.fill(0)
        self.free_hits.fill(0.0)
        self.blocked_hits.fill(0.0)
        self.static_wall_cost.fill(16.0)
        self.scene = scene
        self.avatar_xy = (0.0, 0.0)
        self.camera_xy = (0.0, 0.0)
        self.target_xy = None
        self.target_label = ""
        self.trail = [(0.0, 0.0)]
        self.obstacles.clear()
        self.keyframes.clear()
        self.edges.clear()
        self.landmarks.clear()
        self.loaded_from_disk = False
        self.last_relocalized_kf = None
        self._last_frame_bgr = None
        self._initialized = False
        self._mosaic_dirty = False
        self._loaded_scenes.discard(scene)

    # ------------------------------------------------------------------ #
    # Static Background Masking & 2-DoF RANSAC Visual Odometry
    # ------------------------------------------------------------------ #
    def _static_mask_and_weights(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        cached = self._mask_cache.get((h, w))
        if cached is not None:
            return cached
        m = np.zeros((h, w), dtype=np.uint8)
        x0n, y0n, x1n, y1n = self.playfield_norm
        m[
            max(0, int(round(h * y0n))) : min(h, int(round(h * y1n))),
            max(0, int(round(w * x0n))) : min(w, int(round(w * x1n))),
        ] = 255
        # Cut out common top-left quest alert banner & top-right event buttons
        m[: int(round(h * 0.27)), : int(round(w * 0.43))] = 0
        m[: int(round(h * 0.30)), int(round(w * 0.72)) :] = 0
        # Cut out avatar bounding box (plus overhead speech bubble margin)
        ax_n, ay_n = self.avatar_center_norm
        m[
            max(0, int(round(h * (ay_n - 0.08)))) : min(h, int(round(h * (ay_n + 0.08)))),
            max(0, int(round(w * (ax_n - 0.12)))) : min(w, int(round(w * (ax_n + 0.12)))),
        ] = 0
        # Cut out virtual joystick circle
        jx = int(round(w * self.joystick_anchor_norm[0]))
        jy = int(round(h * self.joystick_anchor_norm[1]))
        jr = max(12, int(round(w * self.joystick_radius_norm)))
        cv2.circle(m, (jx, jy), jr, 0, -1)

        dist_w = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32)
        self._mask_cache[(h, w)] = (m, dist_w)
        return m, dist_w

    def _extract_features(self, bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        h, w = bgr.shape[:2]
        mask, dist_w = self._static_mask_and_weights(h, w)
        # Erode mask by 8px so SIFT octaves do not pick up HUD/avatar edges, while passing the
        # UNMASKED `gray` image (never zero-fill outside mask, which creates artificial mask-edge corners!).
        interior_mask = np.where(dist_w >= 8.0, np.uint8(255), np.uint8(0))
        if int((interior_mask > 0).sum()) < 256:
            interior_mask = mask
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        kps, desc = self._sift.detectAndCompute(gray, interior_mask)
        if not kps or desc is None or len(kps) == 0:
            return None, None
        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        return pts, np.asarray(desc, dtype=np.float32)

    def _match_descriptors(
        self,
        pts1: np.ndarray | None,
        desc1: np.ndarray | None,
        pts2: np.ndarray | None,
        desc2: np.ndarray | None,
        *,
        min_inliers: int = 8,
        tol_px: float = 6.0,
    ) -> tuple[float, float, int] | None:
        if (
            pts1 is None
            or desc1 is None
            or pts2 is None
            or desc2 is None
            or len(desc1) < 6
            or len(desc2) < 6
        ):
            return None
        matches = self._bf.knnMatch(desc1, desc2, k=2)
        good = [
            pair[0]
            for pair in matches
            if len(pair) == 2 and pair[0].distance < 0.77 * pair[1].distance
        ]
        if len(good) < min_inliers:
            return None
        q_idx = [m.queryIdx for m in good]
        t_idx = [m.trainIdx for m in good]
        diffs = pts2[t_idx] - pts1[q_idx]
        best_inl = None
        best_cnt = 0
        for i in range(len(diffs)):
            inl = np.linalg.norm(diffs - diffs[i], axis=1) < tol_px
            cnt = int(inl.sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_inl = inl
        if best_inl is None or best_cnt < min_inliers:
            return None
        med = np.median(diffs[best_inl], axis=0)
        # World pixels shift opposite to camera displacement
        return -float(med[0]), -float(med[1]), best_cnt

    def _estimate_frame_delta(
        self,
        prev_bgr: np.ndarray,
        cur_bgr: np.ndarray,
        *,
        allow_template_fallback: bool = True,
        min_inliers: int = 8,
    ) -> tuple[float, float] | None:
        p1, d1 = self._extract_features(prev_bgr)
        p2, d2 = self._extract_features(cur_bgr)
        res = self._match_descriptors(p1, d1, p2, d2, min_inliers=min_inliers)
        if res is not None:
            return res[0], res[1]

        if not allow_template_fallback:
            return None

        h, w = prev_bgr.shape[:2]
        x0, y0, x1, y1 = int(w * 0.12), int(h * 0.27), int(w * 0.84), int(h * 0.74)
        if y1 - y0 < 32 or x1 - x0 < 32:
            return None
        s1 = cv2.resize(
            cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY),
            (0, 0),
            fx=0.35,
            fy=0.35,
            interpolation=cv2.INTER_AREA,
        )
        s2 = cv2.resize(
            cv2.cvtColor(cur_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY),
            (0, 0),
            fx=0.35,
            fy=0.35,
            interpolation=cv2.INTER_AREA,
        )
        sh, sw = s1.shape
        th, tw = max(16, int(sh * 0.28)), max(16, int(sw * 0.28))
        ty0, tx0 = (sh - th) // 2, (sw - tw) // 2
        res_cc = cv2.matchTemplate(s2, s1[ty0 : ty0 + th, tx0 : tx0 + tw], cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res_cc)
        if max_v >= 0.48:
            return -float((max_loc[0] - tx0) / 0.35), -float((max_loc[1] - ty0) / 0.35)
        return None

    # ------------------------------------------------------------------ #
    # Sparse Keyframe Promotion, Pose-Graph Optimization & Relocalization
    # ------------------------------------------------------------------ #
    def relocalize(
        self,
        bgr: np.ndarray,
        *,
        hint_xy: tuple[float, float] | None = None,
        max_hint_dist_px: float | None = None,
        min_inliers: int = 12,
    ) -> tuple[int, float, float, int] | None:
        """
        Match `bgr` against stored sparse keyframes via static-masked SIFT + RANSAC.
        Returns `(kf_idx, cam_x, cam_y, inliers)` or `None` if no geometric match passes.
        """
        if not self.keyframes:
            return None
        pts_q, desc_q = self._extract_features(bgr)
        if pts_q is None or desc_q is None:
            return None

        candidates = self.keyframes
        if hint_xy is not None and max_hint_dist_px is not None:
            near = [
                k
                for k in self.keyframes
                if math.hypot(k.x - hint_xy[0], k.y - hint_xy[1]) <= max_hint_dist_px
            ]
            if near:
                candidates = near

        best: tuple[int, float, float, int] | None = None
        for kf in candidates:
            m = self._match_descriptors(kf.kp_pts, kf.desc, pts_q, desc_q, min_inliers=min_inliers)
            if m is None:
                continue
            dx, dy, inl = m
            if best is None or inl > best[3]:
                best = (kf.idx, kf.x + dx, kf.y + dy, inl)
        return best

    def _add_keyframe_and_optimize(
        self,
        bgr: np.ndarray,
        pose_xy: tuple[float, float],
        *,
        ts: float = 0.0,
        is_pan: bool = False,
        force: bool = False,
    ) -> KeyframeNode | None:
        if not force and self.keyframes:
            min_d = min(math.hypot(k.x - pose_xy[0], k.y - pose_xy[1]) for k in self.keyframes)
            if min_d < self.keyframe_spacing_px:
                return None

        pts, desc = self._extract_features(bgr)
        if pts is None or desc is None or len(desc) < 12:
            # Allow KF0 even on low-texture start frame so pose-graph always has root
            if self.keyframes:
                return None

        new_idx = len(self.keyframes)
        node = KeyframeNode(
            idx=new_idx,
            x=float(pose_xy[0]),
            y=float(pose_xy[1]),
            bgr=bgr.copy(),
            kp_pts=pts,
            desc=desc,
            ts=ts,
            is_pan=is_pan,
        )
        self.keyframes.append(node)

        # Link to spatially nearby keyframes with anti-aliasing gating
        added_edge = False
        for kf in self.keyframes[:-1]:
            pred_dx = node.x - kf.x
            pred_dy = node.y - kf.y
            dist = math.hypot(pred_dx, pred_dy)
            if dist > 360.0:
                continue
            m = self._match_descriptors(kf.kp_pts, kf.desc, node.kp_pts, node.desc, min_inliers=10)
            if m is None:
                continue
            dx, dy, inl = m
            # Anti-aliasing gate: non-immediate or long-jump loop closures require >=18 inliers & <=120px error
            is_loop = (new_idx - kf.idx) > 1
            if is_loop and (inl < 18 or math.hypot(dx - pred_dx, dy - pred_dy) > 120.0):
                continue
            if not is_loop and math.hypot(dx - pred_dx, dy - pred_dy) > 150.0:
                continue
            self.edges.append(PoseGraphEdge(i=kf.idx, j=new_idx, dx=dx, dy=dy, inliers=inl, is_loop=is_loop))
            added_edge = True

        # Fallback sequential odometry constraint to nearest prior node if no direct visual overlap was found
        if not added_edge and new_idx > 0:
            nearest = min(self.keyframes[:-1], key=lambda k: math.hypot(k.x - node.x, k.y - node.y))
            self.edges.append(
                PoseGraphEdge(
                    i=nearest.idx,
                    j=new_idx,
                    dx=node.x - nearest.x,
                    dy=node.y - nearest.y,
                    inliers=12,
                    is_loop=False,
                )
            )

        # Re-solve Pose Graph whenever a genuine loop closure arrives (keep sparse cost < 2ms)
        if any(e.is_loop and e.j == new_idx for e in self.edges):
            self._optimize_pose_graph()

        self._paste_keyframe_voronoi(node)
        return node

    def _optimize_pose_graph(self) -> None:
        n = len(self.keyframes)
        if n <= 1 or not self.edges:
            return
        adj: dict[int, list[int]] = {i: [] for i in range(n)}
        for e in self.edges:
            adj[e.i].append(e.j)
            adj[e.j].append(e.i)
        vis = {0}
        q = [0]
        while q:
            u = q.pop()
            for v in adj[u]:
                if v not in vis:
                    vis.add(v)
                    q.append(v)
        active = [e for e in self.edges if e.i in vis and e.j in vis]
        if not active:
            return

        A = np.zeros((len(active) + 1, n), dtype=np.float64)
        bx = np.zeros(len(active) + 1, dtype=np.float64)
        by = np.zeros(len(active) + 1, dtype=np.float64)
        for ri, e in enumerate(active):
            wt = math.sqrt(max(1.0, float(e.inliers)))
            A[ri, e.i] = -wt
            A[ri, e.j] = wt
            bx[ri] = wt * e.dx
            by[ri] = wt * e.dy
        A[-1, 0] = 100.0
        ox, *_ = np.linalg.lstsq(A, bx, rcond=None)
        oy, *_ = np.linalg.lstsq(A, by, rcond=None)
        for k in self.keyframes:
            if k.idx in vis:
                k.x = float(ox[k.idx])
                k.y = float(oy[k.idx])
        self._rebuild_voronoi_mosaic()

    def _paste_keyframe_voronoi(self, kf: KeyframeNode) -> None:
        h, w = kf.bgr.shape[:2]
        self._frame_w, self._frame_h = w, h
        _, dist_w = self._static_mask_and_weights(h, w)
        px = int(round(self.origin_x + kf.x - w * 0.5))
        py = int(round(self.origin_y + kf.y - h * 0.5))
        if px < 0 or py < 0 or px + w > self.canvas_w or py + h > self.canvas_h:
            return
        cur_best = self.best_weight[py : py + h, px : px + w]
        take = (dist_w > 0.0) & (dist_w >= cur_best)
        if not np.any(take):
            return
        cur_best[take] = dist_w[take]
        self.canvas[py : py + h, px : px + w][take] = kf.bgr[take]
        self.explored_mask[py : py + h, px : px + w][take] = 255
        self._update_static_wall_priors_rect(px, py, px + w, py + h)

    def _rebuild_voronoi_mosaic(self) -> None:
        self.canvas.fill(0)
        self.best_weight.fill(0.0)
        self.explored_mask.fill(0)
        for kf in self.keyframes:
            h, w = kf.bgr.shape[:2]
            _, dist_w = self._static_mask_and_weights(h, w)
            px = int(round(self.origin_x + kf.x - w * 0.5))
            py = int(round(self.origin_y + kf.y - h * 0.5))
            if px < 0 or py < 0 or px + w > self.canvas_w or py + h > self.canvas_h:
                continue
            cur_best = self.best_weight[py : py + h, px : px + w]
            take = (dist_w > 0.0) & (dist_w >= cur_best)
            cur_best[take] = dist_w[take]
            self.canvas[py : py + h, px : px + w][take] = kf.bgr[take]
            self.explored_mask[py : py + h, px : px + w][take] = 255
        self._recompute_all_static_wall_priors()

    # ------------------------------------------------------------------ #
    # Persistent OccupancyGrid Evidence Updates
    # ------------------------------------------------------------------ #
    def _world_to_canvas(self, wx: float, wy: float) -> tuple[int, int]:
        return int(round(self.origin_x + wx)), int(round(self.origin_y + wy))

    def _world_to_rc(self, wx: float, wy: float) -> tuple[int, int]:
        cx, cy = self._world_to_canvas(wx, wy)
        r = max(0, min(self.gh - 1, cy // self.cell_px))
        c = max(0, min(self.gw - 1, cx // self.cell_px))
        return r, c

    def _rc_to_world(self, r: int, c: int) -> tuple[float, float]:
        cx = c * self.cell_px + self.cell_px * 0.5
        cy = r * self.cell_px + self.cell_px * 0.5
        return (cx - self.origin_x, cy - self.origin_y)

    def _update_static_wall_priors_rect(self, px0: int, py0: int, px1: int, py1: int) -> None:
        c0 = max(0, px0 // self.cell_px)
        r0 = max(0, py0 // self.cell_px)
        c1 = min(self.gw, (px1 + self.cell_px - 1) // self.cell_px)
        r1 = min(self.gh, (py1 + self.cell_px - 1) // self.cell_px)
        if c1 <= c0 or r1 <= r0:
            return
        x_s, x_e = c0 * self.cell_px, c1 * self.cell_px
        y_s, y_e = r0 * self.cell_px, r1 * self.cell_px
        crop = self.canvas[y_s:y_e, x_s:x_e]
        exp = self.explored_mask[y_s:y_e, x_s:x_e]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        cell = self.cell_px
        for rr in range(r1 - r0):
            for cc in range(c1 - c0):
                ep = exp[rr * cell : (rr + 1) * cell, cc * cell : (cc + 1) * cell]
                if ep.mean() < 128.0:
                    continue
                pg = grad[rr * cell : (rr + 1) * cell, cc * cell : (cc + 1) * cell]
                pv = gray[rr * cell : (rr + 1) * cell, cc * cell : (cc + 1) * cell]
                edge_frac = float((pg > 48.0).mean())
                dark_frac = float((pv < 32).mean())
                mean_v = float(pv.mean())
                if dark_frac > 0.28 or mean_v < 36.0 or edge_frac > 0.28:
                    self.static_wall_cost[r0 + rr, c0 + cc] = 75.0
                else:
                    self.static_wall_cost[r0 + rr, c0 + cc] = 1.0 + 18.0 * edge_frac

    def _recompute_all_static_wall_priors(self) -> None:
        nz = np.argwhere(self.explored_mask > 0)
        if len(nz) == 0:
            return
        y0, x0 = nz.min(axis=0)
        y1, x1 = nz.max(axis=0)
        self._update_static_wall_priors_rect(int(x0), int(y0), int(x1) + 1, int(y1) + 1)

    def _carve_free_segment(self, p0: tuple[float, float], p1: tuple[float, float]) -> None:
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(1, int(dist / (self.cell_px * 0.5)))
        for s in range(steps + 1):
            u = s / steps
            wx = p0[0] + (p1[0] - p0[0]) * u
            wy = p0[1] + (p1[1] - p0[1]) * u
            r, c = self._world_to_rc(wx, wy)
            self.free_hits[r, c] = min(20.0, self.free_hits[r, c] + 1.0)
            # Walking through a cell decays any transient NPC collision barrier recorded earlier
            if self.blocked_hits[r, c] > 0.0:
                self.blocked_hits[r, c] = max(0.0, self.blocked_hits[r, c] - 1.5)

    # ------------------------------------------------------------------ #
    # Public Scene Observation, Walk Updates, Pan Grounding, Landmarks
    # ------------------------------------------------------------------ #
    def _ensure_scene_loaded(self, scene: str) -> None:
        if (
            not scene
            or scene == "unknown"
            or self.map_root_dir is None
            or scene in self._loaded_scenes
        ):
            return
        self._loaded_scenes.add(scene)
        scene_dir = self.map_root_dir / self.game_id / scene
        if (scene_dir / "meta.json").exists():
            self.load(scene_dir)

    def sync_scene(self, scene: str, *, is_modal: bool = False) -> bool:
        """
        Enforce single-scene map isolation before ingesting any visual frames.
        Returns `True` if `SpatialMapMemory` is in a non-modal physical context and ready
        for frame ingestion; `False` when frozen (e.g. `modal_popup`).
        """
        if is_modal:
            return False
        if not scene or scene == "unknown":
            return True
        if self.scene not in ("unknown", scene) and (self._initialized or self.keyframes):
            self.save_active_scene()
            self.reset(scene=scene)
        self.scene = scene
        self._ensure_scene_loaded(scene)
        return True

    def is_closed_loop_pan(
        self,
        pre_bgr: np.ndarray,
        end_bgr: np.ndarray,
        *,
        max_static_mad: float = 10.5,
        max_shift_px: float = 36.0,
    ) -> bool:
        """
        Verify geometrically that `pre_bgr` and `end_bgr` depict the same static world camera pose
        (a closed-loop camera pan-and-snapback preview, NOT a scene switch or persistent UI panel).
        """
        if pre_bgr.shape[:2] != end_bgr.shape[:2]:
            return False
        h, w = pre_bgr.shape[:2]
        mask, _ = self._static_mask_and_weights(h, w)
        if int((mask > 0).sum()) < 256:
            return False
        g1 = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(end_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        static_mad = float(np.mean(np.abs(g1[mask > 0] - g2[mask > 0])))
        if static_mad > max_static_mad:
            return False
        # Confirm via background SIFT that static scene didn't permanently pan or replace with UI
        delta = self._estimate_frame_delta(pre_bgr, end_bgr, allow_template_fallback=False, min_inliers=10)
        if delta is None:
            return False
        return math.hypot(delta[0], delta[1]) <= max_shift_px

    def observe_avatar_frame(
        self,
        bgr: np.ndarray,
        *,
        scene: str | None = None,
        is_modal: bool = False,
        assumed_avatar_offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """
        Register an avatar-centered settled frame.
        Automatically loads persisted scene map on first encounter and relocalizes against stored
        sparse keyframes so cross-session coordinates align seamlessly.
        """
        if not self.sync_scene(scene or self.scene, is_modal=is_modal):
            return

        h, w = bgr.shape[:2]
        self._frame_w, self._frame_h = w, h

        if not self._initialized and not self.keyframes:
            self.avatar_xy = (0.0, 0.0)
            self.camera_xy = (0.0, 0.0)
            self._add_keyframe_and_optimize(bgr, self.camera_xy, force=True)
            self._carve_free_segment((0.0, 0.0), (0.0, 0.0))
            self._last_frame_bgr = bgr.copy()
            self._initialized = True
            return

        # Try global relocalization against existing sparse keyframes (especially after loading disk map!)
        if not self._initialized and self.keyframes:
            reloc = self.relocalize(bgr, min_inliers=12)
            if reloc is not None:
                kf_id, rx, ry, _ = reloc
                self.avatar_xy = (rx, ry)
                self.camera_xy = (rx, ry)
                self.trail = [self.avatar_xy]
                self.last_relocalized_kf = kf_id
                self._initialized = True
                self._carve_free_segment(self.avatar_xy, self.avatar_xy)
                self._add_keyframe_and_optimize(bgr, self.camera_xy)
                self._last_frame_bgr = bgr.copy()
                return
            # Unseen sub-region of an existing map: reset local coordinates if disconnected
            self.avatar_xy = (0.0, 0.0)
            self.camera_xy = (0.0, 0.0)
            self._initialized = True
            self._last_frame_bgr = bgr.copy()
            return

        approx = (
            self.avatar_xy[0] + assumed_avatar_offset[0],
            self.avatar_xy[1] + assumed_avatar_offset[1],
        )
        reloc = self.relocalize(bgr, hint_xy=approx, max_hint_dist_px=340.0, min_inliers=10)
        if reloc is not None:
            kf_id, rx, ry, _ = reloc
            if math.hypot(rx - approx[0], ry - approx[1]) <= 180.0 or assumed_avatar_offset == (0.0, 0.0):
                self.avatar_xy = (rx, ry)
                self.last_relocalized_kf = kf_id
        elif self._last_frame_bgr is not None:
            delta = self._estimate_frame_delta(self._last_frame_bgr, bgr, allow_template_fallback=False)
            if delta is not None:
                self.avatar_xy = (self.avatar_xy[0] + delta[0], self.avatar_xy[1] + delta[1])
            elif assumed_avatar_offset != (0.0, 0.0):
                self.avatar_xy = approx

        self.camera_xy = self.avatar_xy
        if math.hypot(self.avatar_xy[0] - self.trail[-1][0], self.avatar_xy[1] - self.trail[-1][1]) >= 8.0:
            self._carve_free_segment(self.trail[-1], self.avatar_xy)
            self.trail.append(self.avatar_xy)
        self._add_keyframe_and_optimize(bgr, self.camera_xy)
        self._last_frame_bgr = bgr.copy()

    def record_walk_step(
        self,
        *,
        step_dx_px: float,
        step_dy_px: float,
        frame_bgr: np.ndarray | None = None,
    ) -> None:
        """Advance avatar pose after an S1-B walk leg, carve free cells, and promote sparse KFs."""
        if not self._initialized and frame_bgr is not None:
            self.observe_avatar_frame(frame_bgr)
            return
        prev_xy = self.avatar_xy
        approx = (prev_xy[0] + step_dx_px, prev_xy[1] + step_dy_px)
        new_pose = approx

        if frame_bgr is not None:
            if self._last_frame_bgr is not None:
                sift_delta = self._estimate_frame_delta(
                    self._last_frame_bgr, frame_bgr, allow_template_fallback=False, min_inliers=10
                )
                if sift_delta is not None:
                    # Guard against spurious zero-shift matches on repeating tiles when LK clearly moved
                    lk_dist = math.hypot(step_dx_px, step_dy_px)
                    sift_dist = math.hypot(sift_delta[0], sift_delta[1])
                    if lk_dist < 25.0 or (
                        sift_dist >= 0.4 * lk_dist
                        and math.hypot(sift_delta[0] - step_dx_px, sift_delta[1] - step_dy_px) <= max(65.0, 0.55 * lk_dist)
                    ):
                        approx = (prev_xy[0] + sift_delta[0], prev_xy[1] + sift_delta[1])
                        new_pose = approx
            reloc = self.relocalize(frame_bgr, hint_xy=approx, max_hint_dist_px=320.0, min_inliers=14)
            if reloc is not None:
                kf_id, rx, ry, _ = reloc
                if math.hypot(rx - approx[0], ry - approx[1]) <= 80.0:
                    new_pose = (rx, ry)
                    self.last_relocalized_kf = kf_id

        self.avatar_xy = new_pose
        self.camera_xy = self.avatar_xy
        if math.hypot(self.avatar_xy[0] - prev_xy[0], self.avatar_xy[1] - prev_xy[1]) >= 8.0:
            self._carve_free_segment(prev_xy, self.avatar_xy)
        if math.hypot(self.avatar_xy[0] - self.trail[-1][0], self.avatar_xy[1] - self.trail[-1][1]) >= 12.0:
            self.trail.append(self.avatar_xy)
        if frame_bgr is not None:
            self._add_keyframe_and_optimize(frame_bgr, self.camera_xy)
            self._last_frame_bgr = frame_bgr.copy()

    def record_obstacle(
        self,
        *,
        angle_deg: float,
        at_xy: tuple[float, float] | None = None,
        offset_px: float = 26.0,
    ) -> None:
        """Record a physical wall/obstacle collision barrier ahead of the avatar on the OccupancyGrid."""
        ax, ay = at_xy if at_xy is not None else self.avatar_xy
        rad = math.radians(angle_deg)
        bx = ax + math.sin(rad) * offset_px
        by = ay - math.cos(rad) * offset_px

        tang_rad = math.radians(angle_deg + 90.0)
        for s in (-1.0, -0.5, 0.0, 0.5, 1.0):
            wx = bx + math.sin(tang_rad) * (s * 24.0)
            wy = by - math.cos(tang_rad) * (s * 24.0)
            r, c = self._world_to_rc(wx, wy)
            self.blocked_hits[r, c] = min(15.0, self.blocked_hits[r, c] + 1.0)
            dr, dc = self._world_to_rc(wx + math.sin(rad) * self.cell_px, wy - math.cos(rad) * self.cell_px)
            self.blocked_hits[dr, dc] = min(15.0, self.blocked_hits[dr, dc] + 1.0)

        for obs in self.obstacles:
            ang_diff = abs(((obs.angle_deg - angle_deg + 180.0) % 360.0) - 180.0)
            if math.hypot(obs.x_px - bx, obs.y_px - by) < 20.0 and ang_diff < 35.0:
                obs.hits += 1
                return
        self.obstacles.append(ObstacleHit(x_px=bx, y_px=by, angle_deg=angle_deg))

    def record_pan_sequence(
        self,
        samples_bgr: list[np.ndarray],
        *,
        peak_idx: int,
        terminal_bgr: np.ndarray,
        target_label: str = "target",
    ) -> tuple[float, float, float] | None:
        """
        Integrate camera trajectory across a transient pan-and-snapback sequence, promoting
        sparse clean keyframes along the path and pinning `self.target_xy` accurately.
        """
        if not samples_bgr:
            return None
        if not self.is_closed_loop_pan(samples_bgr[0], terminal_bgr):
            return None
        if not self._initialized:
            self.observe_avatar_frame(samples_bgr[0])

        seq = list(samples_bgr) + [terminal_bgr]
        reloc_start = self.relocalize(seq[0], hint_xy=self.avatar_xy, max_hint_dist_px=300.0, min_inliers=12)
        base_xy = (reloc_start[1], reloc_start[2]) if reloc_start is not None else self.avatar_xy
        self.avatar_xy = base_xy

        peak_bgr = samples_bgr[peak_idx]
        p_th = cv2.resize(cv2.cvtColor(peak_bgr, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)

        def _mad_peak(fr: np.ndarray) -> float:
            th = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
            return float(np.mean(np.abs(th - p_th)))

        p_start = peak_idx
        while p_start > 0 and _mad_peak(samples_bgr[p_start - 1]) < 4.5:
            p_start -= 1
        p_end = peak_idx
        while p_end + 1 < len(samples_bgr) and _mad_peak(samples_bgr[p_end + 1]) < 4.5:
            p_end += 1

        # If peak_bgr already matches a historical keyframe in persisted map, snap directly!
        reloc_peak = self.relocalize(peak_bgr, min_inliers=18)
        if reloc_peak is not None and math.hypot(reloc_peak[1] - base_xy[0], reloc_peak[2] - base_xy[1]) >= 25.0:
            tx, ty = reloc_peak[1], reloc_peak[2]
            self.target_xy = (tx, ty)
            self.target_label = target_label
            self.camera_xy = self.avatar_xy
            dx, dy = tx - self.avatar_xy[0], ty - self.avatar_xy[1]
            ang = math.degrees(math.atan2(dx, -dy)) % 360.0
            return (round(dx, 1), round(dy, 1), round(ang, 1))

        # Forward poses (0 -> p_start)
        fwd_poses: list[tuple[float, float]] = [base_xy]
        cx, cy = base_xy
        fwd_ok = 0
        for i in range(0, p_start):
            d = self._estimate_frame_delta(seq[i], seq[i + 1], allow_template_fallback=True)
            if d is not None:
                cx += d[0]
                cy += d[1]
                fwd_ok += 1
            fwd_poses.append((cx, cy))

        # Backward poses anchored at settled terminal (= avatar) back to p_end
        reloc_end = self.relocalize(terminal_bgr, hint_xy=self.avatar_xy, max_hint_dist_px=300.0, min_inliers=12)
        end_xy = (reloc_end[1], reloc_end[2]) if reloc_end is not None else self.avatar_xy
        ret_poses: dict[int, tuple[float, float]] = {len(seq) - 1: end_xy}
        rx, ry = end_xy
        ret_ok = 0
        for i in range(len(seq) - 1, p_end, -1):
            d = self._estimate_frame_delta(seq[i - 1], seq[i], allow_template_fallback=True)
            if d is not None:
                rx -= d[0]
                ry -= d[1]
                ret_ok += 1
            ret_poses[i - 1] = (rx, ry)

        fwd_vec = (fwd_poses[-1][0] - base_xy[0], fwd_poses[-1][1] - base_xy[1])
        ret_vec = (ret_poses[p_end][0] - end_xy[0], ret_poses[p_end][1] - end_xy[1])
        if ret_ok >= 2 and (math.hypot(*ret_vec) >= math.hypot(*fwd_vec) or fwd_ok < 2):
            tx, ty = ret_poses[p_end]
            for idx, pose in sorted(ret_poses.items(), reverse=True):
                self._add_keyframe_and_optimize(seq[idx], pose, is_pan=True)
        elif fwd_ok >= 2:
            tx, ty = fwd_poses[-1]
            for idx, pose in enumerate(fwd_poses):
                self._add_keyframe_and_optimize(seq[idx], pose, is_pan=True)
        else:
            return None

        dx = tx - self.avatar_xy[0]
        dy = ty - self.avatar_xy[1]
        if math.hypot(dx, dy) < 25.0:
            return None
        self.target_xy = (tx, ty)
        self.target_label = target_label
        self.camera_xy = self.avatar_xy
        ang = math.degrees(math.atan2(dx, -dy)) % 360.0
        return (round(dx, 1), round(dy, 1), round(ang, 1))

    # ------------------------------------------------------------------ #
    # Semantic Landmarks
    # ------------------------------------------------------------------ #
    def register_landmark(
        self,
        name: str,
        *,
        world_xy: tuple[float, float] | None = None,
        screen_norm: tuple[float, float] | None = None,
        aliases: list[str] | None = None,
    ) -> SemanticLandmark:
        """
        Bind a semantic room/object name (e.g. '3号病房', '药膳厅') to exact world coordinates.
        If `screen_norm` is supplied, converts from current `camera_xy` screen coordinates.
        """
        clean = name.strip()
        if not clean:
            raise ValueError("Landmark name must be non-empty.")
        if world_xy is not None:
            wx, wy = float(world_xy[0]), float(world_xy[1])
        elif screen_norm is not None:
            wx = self.camera_xy[0] + (float(screen_norm[0]) - self.avatar_center_norm[0]) * self._frame_w
            wy = self.camera_xy[1] + (float(screen_norm[1]) - self.avatar_center_norm[1]) * self._frame_h
        else:
            wx, wy = self.avatar_xy

        existing = self.landmarks.get(clean)
        if existing is not None:
            # Exponential moving average blend toward latest observation
            existing.x_px = round(0.6 * existing.x_px + 0.4 * wx, 1)
            existing.y_px = round(0.6 * existing.y_px + 0.4 * wy, 1)
            existing.hits += 1
            existing.updated_ms = int(time.time() * 1000)
            if aliases:
                for al in aliases:
                    if al not in existing.aliases:
                        existing.aliases.append(al)
            return existing

        lm = SemanticLandmark(
            name=clean,
            x_px=round(wx, 1),
            y_px=round(wy, 1),
            aliases=list(aliases or []),
        )
        self.landmarks[clean] = lm
        return lm

    def resolve_landmark(self, query: str) -> SemanticLandmark | None:
        """Look up a landmark by exact name, alias, or substring match."""
        q = query.strip().lower()
        if not q:
            return None
        for lm in self.landmarks.values():
            if lm.name.lower() == q or any(al.lower() == q for al in lm.aliases):
                return lm
        best: tuple[int, SemanticLandmark] | None = None
        for lm in self.landmarks.values():
            names = [lm.name.lower()] + [a.lower() for a in lm.aliases]
            for nm in names:
                if q in nm or nm in q:
                    score = len(nm)
                    if best is None or score > best[0]:
                        best = (score, lm)
        return best[1] if best is not None else None

    # ------------------------------------------------------------------ #
    # Occupancy Cost Grid + A* Planner
    # ------------------------------------------------------------------ #
    def _active_bounds_rc(self, *, goal_xy: tuple[float, float] | None = None, margin_cells: int = 5) -> tuple[int, int, int, int]:
        nz = np.argwhere(self.explored_mask > 0)
        pts_rc: list[tuple[int, int]] = [self._world_to_rc(*self.avatar_xy)]
        if goal_xy is not None:
            pts_rc.append(self._world_to_rc(*goal_xy))
        if len(nz) > 0:
            y0, x0 = nz.min(axis=0)
            y1, x1 = nz.max(axis=0)
            pts_rc.append((int(y0) // self.cell_px, int(x0) // self.cell_px))
            pts_rc.append((int(y1) // self.cell_px, int(x1) // self.cell_px))
        r_min = max(0, min(r for r, _ in pts_rc) - margin_cells)
        r_max = min(self.gh - 1, max(r for r, _ in pts_rc) + margin_cells)
        c_min = max(0, min(c for _, c in pts_rc) - margin_cells)
        c_max = min(self.gw - 1, max(c for _, c in pts_rc) + margin_cells)
        return r_min, c_min, r_max + 1, c_max + 1

    def _compute_cost_and_occ_window(
        self,
        r0: int,
        c0: int,
        r1: int,
        c1: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return `(occ_win, cost_win)` where:
          occ: 0=unexplored, 1=free, 2=cspace_buffer, 3=wall/blocked
        """
        base_cost = self.static_wall_cost[r0:r1, c0:c1].copy()
        free_h = self.free_hits[r0:r1, c0:c1]
        blk_h = self.blocked_hits[r0:r1, c0:c1]

        # Track explored cells inside window
        exp_grid = np.zeros_like(base_cost, dtype=bool)
        for rr in range(r1 - r0):
            y_s = (r0 + rr) * self.cell_px
            for cc in range(c1 - c0):
                x_s = (c0 + cc) * self.cell_px
                if self.explored_mask[y_s : y_s + self.cell_px, x_s : x_s + self.cell_px].mean() >= 128.0:
                    exp_grid[rr, cc] = True

        occ = np.zeros(base_cost.shape, dtype=np.uint8)
        occ[exp_grid & (base_cost >= 40.0)] = 3
        occ[exp_grid & (base_cost < 40.0)] = 1

        # C-Space safety buffer (1 cell = 20px) around visual walls
        wall_mask = (occ == 3).astype(np.uint8)
        dil = cv2.dilate(wall_mask, np.ones((3, 3), np.uint8))
        occ[(dil > 0) & (occ == 1)] = 2
        cost_inf = cv2.dilate(base_cost, np.ones((3, 3), np.float32))

        # Proven physical free footprints override visual wall/buffer priors unless strongly blocked
        proven_free = free_h > (blk_h * 1.5)
        occ[proven_free] = 1
        cost_inf[proven_free] = 1.0

        # Physical collision hits (blocked_hits >= 1 and not overridden by stronger free hits)
        hard_blocked = (blk_h >= 1.0) & (blk_h >= free_h * 0.7)
        occ[hard_blocked] = 3
        cost_inf[hard_blocked] = 1e6

        return occ, cost_inf

    def plan_world_path(self, goal_xy: tuple[float, float] | None = None) -> list[tuple[float, float]]:
        """Plan an obstacle-aware world-pixel polyline from `avatar_xy` to `goal_xy`."""
        target = goal_xy or self.target_xy
        if target is None or not self._initialized:
            return []

        r0, c0, r1, c1 = self._active_bounds_rc(goal_xy=target, margin_cells=5)
        gh_w, gw_w = r1 - r0, c1 - c0
        _, cost_inf = self._compute_cost_and_occ_window(r0, c0, r1, c1)

        sr_g, sc_g = self._world_to_rc(*self.avatar_xy)
        tr_g, tc_g = self._world_to_rc(*target)
        sr, sc = max(0, min(gh_w - 1, sr_g - r0)), max(0, min(gw_w - 1, sc_g - c0))
        tr, tc = max(0, min(gh_w - 1, tr_g - r0)), max(0, min(gw_w - 1, tc_g - c0))

        cost_inf[sr, sc] = 1.0
        if cost_inf[tr, tc] >= 1e5:
            cost_inf[tr, tc] = 10.0

        pq: list[tuple[float, int, int]] = [(0.0, sr, sc)]
        dist: dict[tuple[int, int], float] = {(sr, sc): 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        while pq:
            f, r, c = heapq.heappop(pq)
            if (r, c) == (tr, tc):
                break
            d = dist[(r, c)]
            if f > d + math.hypot(tr - r, tc - c) + 1e-4:
                continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < gh_w and 0 <= nc < gw_w):
                        continue
                    nd = d + (1.414 if (dr and dc) else 1.0) * float(cost_inf[nr, nc])
                    if nd < dist.get((nr, nc), 1e18):
                        dist[(nr, nc)] = nd
                        parent[(nr, nc)] = (r, c)
                        heapq.heappush(pq, (nd + math.hypot(tr - nr, tc - nc), nr, nc))

        if (tr, tc) not in parent and (sr, sc) != (tr, tc):
            return [target]

        raw_pts: list[tuple[float, float]] = []
        cur = (tr, tc)
        while cur in parent:
            raw_pts.append(self._rc_to_world(r0 + cur[0], c0 + cur[1]))
            cur = parent[cur]
        raw_pts.append(self.avatar_xy)
        raw_pts.reverse()
        raw_pts[-1] = target
        return self._simplify_polyline(raw_pts, tol_px=26.0)

    @staticmethod
    def _simplify_polyline(pts: list[tuple[float, float]], tol_px: float = 26.0) -> list[tuple[float, float]]:
        if len(pts) <= 2:
            return pts
        p0, p1 = pts[0], pts[-1]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        norm = math.hypot(dx, dy)
        best_i, best_d = 0, -1.0
        for i in range(1, len(pts) - 1):
            px, py = pts[i]
            if norm < 1e-6:
                d = math.hypot(px - p0[0], py - p0[1])
            else:
                d = abs(dy * px - dx * py + p1[0] * p0[1] - p1[1] * p0[0]) / norm
            if d > best_d:
                best_d = d
                best_i = i
        if best_d > tol_px:
            left = SpatialMapMemory._simplify_polyline(pts[: best_i + 1], tol_px)
            right = SpatialMapMemory._simplify_polyline(pts[best_i:], tol_px)
            return left[:-1] + right
        return [p0, p1]

    def next_screen_waypoints(
        self,
        *,
        goal_xy: tuple[float, float] | None = None,
        avatar_center_norm: tuple[float, float] = (0.50, 0.50),
        max_leg_px: float = 340.0,
        max_points: int = 3,
    ) -> tuple[list[tuple[float, float]], bool]:
        world_path = self.plan_world_path(goal_xy)
        if len(world_path) < 2:
            return [], True

        ax, ay = self.avatar_xy
        w = max(320, self._frame_w)
        h = max(480, self._frame_h)
        out: list[tuple[float, float]] = []
        cum_dist = 0.0
        reaches_goal = False

        prev = (ax, ay)
        for idx, pt in enumerate(world_path[1:], start=1):
            seg = math.hypot(pt[0] - prev[0], pt[1] - prev[1])
            if seg < 10.0 and idx < len(world_path) - 1:
                continue
            if cum_dist + seg > max_leg_px and prev != (ax, ay):
                rem = max(40.0, max_leg_px - cum_dist)
                ratio = rem / max(1e-6, seg)
                pt = (prev[0] + (pt[0] - prev[0]) * ratio, prev[1] + (pt[1] - prev[1]) * ratio)
                nx = max(0.08, min(0.92, avatar_center_norm[0] + (pt[0] - ax) / w))
                ny = max(0.12, min(0.86, avatar_center_norm[1] + (pt[1] - ay) / h))
                out.append((round(nx, 3), round(ny, 3)))
                break
            if seg > max_leg_px and prev == (ax, ay):
                ratio = max_leg_px / seg
                pt = (ax + (pt[0] - ax) * ratio, ay + (pt[1] - ay) * ratio)
                nx = max(0.08, min(0.92, avatar_center_norm[0] + (pt[0] - ax) / w))
                ny = max(0.12, min(0.86, avatar_center_norm[1] + (pt[1] - ay) / h))
                out.append((round(nx, 3), round(ny, 3)))
                break

            nx = max(0.08, min(0.92, avatar_center_norm[0] + (pt[0] - ax) / w))
            ny = max(0.12, min(0.86, avatar_center_norm[1] + (pt[1] - ay) / h))
            out.append((round(nx, 3), round(ny, 3)))
            cum_dist += seg
            prev = pt
            if idx == len(world_path) - 1:
                reaches_goal = True
                break
            if len(out) >= max_points:
                break

        return out, reaches_goal

    # ------------------------------------------------------------------ #
    # Rendering (Bird's-Eye Static Mosaic + OccupancyGrid Panel)
    # ------------------------------------------------------------------ #
    def render_birdseye_jpeg(
        self,
        *,
        planned_path: list[tuple[float, float]] | None = None,
        max_dim: int = 720,
        jpeg_quality: int = 82,
    ) -> bytes | None:
        if not self._initialized and not self.keyframes:
            return None
        r0, c0, r1, c1 = self._active_bounds_rc(goal_xy=self.target_xy, margin_cells=2)
        x0, y0 = c0 * self.cell_px, r0 * self.cell_px
        x1, y1 = c1 * self.cell_px, r1 * self.cell_px
        vis = self.canvas[y0:y1, x0:x1].copy()

        def _pt(wx: float, wy: float) -> tuple[int, int]:
            cx, cy = self._world_to_canvas(wx, wy)
            return int(cx - x0), int(cy - y0)

        for a, b in zip(self.trail, self.trail[1:]):
            cv2.line(vis, _pt(*a), _pt(*b), (60, 220, 100), 2)

        path = planned_path if planned_path is not None else self.plan_world_path()
        for a, b in zip(path, path[1:]):
            cv2.line(vis, _pt(*a), _pt(*b), (0, 235, 255), 2)

        for obs in self.obstacles:
            ox, oy = _pt(obs.x_px, obs.y_px)
            cv2.line(vis, (ox - 6, oy - 6), (ox + 6, oy + 6), (40, 60, 255), 2)
            cv2.line(vis, (ox - 6, oy + 6), (ox + 6, oy - 6), (40, 60, 255), 2)

        for lm in self.landmarks.values():
            lx, ly = _pt(lm.x_px, lm.y_px)
            cv2.drawMarker(vis, (lx, ly), (255, 190, 90), cv2.MARKER_DIAMOND, 14, 2)
            cv2.putText(vis, lm.name[:12], (lx + 9, ly - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 120), 1)

        if self._initialized:
            ax, ay = _pt(*self.avatar_xy)
            cv2.circle(vis, (ax, ay), 13, (255, 220, 0), 3)
            cv2.putText(vis, "AVATAR", (ax + 15, ay + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 0), 2)

        if self.target_xy is not None:
            tx, ty = _pt(*self.target_xy)
            cv2.circle(vis, (tx, ty), 13, (60, 255, 90), 3)
            cv2.putText(vis, "TARGET", (tx + 15, ty + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 255, 90), 2)

        vh, vw = vis.shape[:2]
        scale = min(1.0, max_dim / max(1, max(vh, vw)))
        if scale < 1.0:
            vis = cv2.resize(vis, (max(1, int(vw * scale)), max(1, int(vh * scale))), interpolation=cv2.INTER_AREA)

        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        return bytes(enc) if ok else None

    def render_occupancy_jpeg(
        self,
        *,
        planned_path: list[tuple[float, float]] | None = None,
        max_dim: int = 680,
        jpeg_quality: int = 82,
    ) -> bytes | None:
        """Render the discrete C-Space OccupancyGrid (Green=Free, Orange=Buffer, Red=Wall, Cyan=A*)."""
        if not self._initialized and not self.keyframes:
            return None
        r0, c0, r1, c1 = self._active_bounds_rc(goal_xy=self.target_xy, margin_cells=2)
        occ, _ = self._compute_cost_and_occ_window(r0, c0, r1, c1)
        gh_w, gw_w = occ.shape
        cell = self.cell_px
        vis = np.zeros((gh_w * cell, gw_w * cell, 3), dtype=np.uint8)
        palette = {
            0: (28, 30, 36),
            1: (54, 130, 74),
            2: (45, 130, 195),
            3: (48, 52, 215),
        }
        for r in range(gh_w):
            for c in range(gw_w):
                vis[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = palette[int(occ[r, c])]
                cv2.rectangle(vis, (c * cell, r * cell), ((c + 1) * cell, (r + 1) * cell), (18, 20, 24), 1)

        def _pt(wx: float, wy: float) -> tuple[int, int]:
            cx, cy = self._world_to_canvas(wx, wy)
            return int(cx - c0 * cell), int(cy - r0 * cell)

        path = planned_path if planned_path is not None else self.plan_world_path()
        for a, b in zip(path, path[1:]):
            cv2.line(vis, _pt(*a), _pt(*b), (0, 245, 255), 3)

        if self._initialized:
            cv2.circle(vis, _pt(*self.avatar_xy), 9, (255, 220, 0), -1)
        if self.target_xy is not None:
            cv2.circle(vis, _pt(*self.target_xy), 9, (60, 255, 90), -1)

        vh, vw = vis.shape[:2]
        scale = min(1.0, max_dim / max(1, max(vh, vw)))
        if scale < 1.0:
            vis = cv2.resize(vis, (max(1, int(vw * scale)), max(1, int(vh * scale))), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        return bytes(enc) if ok else None

    # ------------------------------------------------------------------ #
    # Cross-Session Persistence (`save` / `load`)
    # ------------------------------------------------------------------ #
    def save(self, scene_dir: Path | str) -> Path:
        out_dir = Path(scene_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata & semantic landmarks
        meta = {
            "game_id": self.game_id,
            "scene": self.scene,
            "canvas_w": self.canvas_w,
            "canvas_h": self.canvas_h,
            "cell_px": self.cell_px,
            "frame_w": self._frame_w,
            "frame_h": self._frame_h,
            "edges": [
                {"i": e.i, "j": e.j, "dx": e.dx, "dy": e.dy, "inliers": e.inliers, "is_loop": e.is_loop}
                for e in self.edges
            ],
            "obstacles": [
                {"x_px": o.x_px, "y_px": o.y_px, "angle_deg": o.angle_deg, "hits": o.hits}
                for o in self.obstacles
            ],
            "landmarks": {
                k: {
                    "name": v.name,
                    "x_px": v.x_px,
                    "y_px": v.y_px,
                    "aliases": v.aliases,
                    "hits": v.hits,
                    "updated_ms": v.updated_ms,
                }
                for k, v in self.landmarks.items()
            },
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        # Save compact keyframe JPEG bytes & poses + occupancy grid evidence
        kf_poses = np.array([[k.x, k.y, k.ts, 1.0 if k.is_pan else 0.0] for k in self.keyframes], dtype=np.float32)
        kf_jpgs = np.empty(len(self.keyframes), dtype=object)
        for idx, k in enumerate(self.keyframes):
            ok, enc = cv2.imencode(".jpg", k.bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            kf_jpgs[idx] = np.frombuffer(enc.tobytes(), dtype=np.uint8) if ok else np.zeros(0, dtype=np.uint8)
        np.savez_compressed(out_dir / "keyframes.npz", poses=kf_poses, jpgs=kf_jpgs)

        np.savez_compressed(
            out_dir / "occupancy.npz",
            free_hits=self.free_hits,
            blocked_hits=self.blocked_hits,
            static_wall_cost=self.static_wall_cost,
        )
        return out_dir

    def load(self, scene_dir: Path | str) -> bool:
        in_dir = Path(scene_dir)
        meta_path = in_dir / "meta.json"
        kf_path = in_dir / "keyframes.npz"
        occ_path = in_dir / "occupancy.npz"
        if not (meta_path.exists() and kf_path.exists() and occ_path.exists()):
            return False

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.scene = str(meta.get("scene") or self.scene)
        self._frame_w = int(meta.get("frame_w") or self._frame_w)
        self._frame_h = int(meta.get("frame_h") or self._frame_h)
        self.edges = [
            PoseGraphEdge(
                i=int(e["i"]),
                j=int(e["j"]),
                dx=float(e["dx"]),
                dy=float(e["dy"]),
                inliers=int(e["inliers"]),
                is_loop=bool(e.get("is_loop", False)),
            )
            for e in meta.get("edges", [])
        ]
        self.obstacles = [
            ObstacleHit(
                x_px=float(o["x_px"]),
                y_px=float(o["y_px"]),
                angle_deg=float(o["angle_deg"]),
                hits=int(o.get("hits", 1)),
            )
            for o in meta.get("obstacles", [])
        ]
        self.landmarks = {
            k: SemanticLandmark(
                name=str(v["name"]),
                x_px=float(v["x_px"]),
                y_px=float(v["y_px"]),
                aliases=list(v.get("aliases") or []),
                hits=int(v.get("hits", 1)),
                updated_ms=int(v.get("updated_ms", 0)),
            )
            for k, v in (meta.get("landmarks") or {}).items()
        }

        kf_npz = np.load(kf_path, allow_pickle=True)
        poses = kf_npz["poses"]
        jpgs = kf_npz["jpgs"]
        self.keyframes.clear()
        for idx in range(len(poses)):
            buf = np.asarray(jpgs[idx], dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if len(buf) > 0 else None
            if bgr is None:
                continue
            pts, desc = self._extract_features(bgr)
            self.keyframes.append(
                KeyframeNode(
                    idx=len(self.keyframes),
                    x=float(poses[idx, 0]),
                    y=float(poses[idx, 1]),
                    bgr=bgr,
                    kp_pts=pts,
                    desc=desc,
                    ts=float(poses[idx, 2]),
                    is_pan=bool(poses[idx, 3] > 0.5),
                )
            )

        self._rebuild_voronoi_mosaic()

        occ_npz = np.load(occ_path)
        if occ_npz["free_hits"].shape == self.free_hits.shape:
            self.free_hits = occ_npz["free_hits"].astype(np.float32)
            self.blocked_hits = occ_npz["blocked_hits"].astype(np.float32)
            self.static_wall_cost = occ_npz["static_wall_cost"].astype(np.float32)

        self.loaded_from_disk = True
        return True

    def save_active_scene(self) -> Path | None:
        if self.map_root_dir is None or self.scene in ("", "unknown") or not self.keyframes:
            return None
        return self.save(self.map_root_dir / self.game_id / self.scene)

    def summary_text(self) -> str:
        if not self._initialized and not self.keyframes:
            return ""
        src_tag = " [persisted]" if self.loaded_from_disk else ""
        parts = [
            f"[Spatial SLAM Map · scene={self.scene}{src_tag}]",
            f"Avatar world pose: ({self.avatar_xy[0]:+.0f}, {self.avatar_xy[1]:+.0f})px | "
            f"Sparse KFs: {len(self.keyframes)} | Obstacles: {len(self.obstacles)} | Trail pts: {len(self.trail)}",
        ]
        if self.landmarks:
            lm_strs = []
            for lm in list(self.landmarks.values())[:8]:
                d = math.hypot(lm.x_px - self.avatar_xy[0], lm.y_px - self.avatar_xy[1])
                lm_strs.append(f"{lm.name}@({lm.x_px:+.0f},{lm.y_px:+.0f})[d={d:.0f}px]")
            parts.append("Known Landmarks (navigable by `target_landmark`): " + ", ".join(lm_strs))
        if self.target_xy is not None:
            dx = self.target_xy[0] - self.avatar_xy[0]
            dy = self.target_xy[1] - self.avatar_xy[1]
            dist = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(dx, -dy)) % 360.0
            parts.append(
                f"Pinned target '{self.target_label}': ({self.target_xy[0]:+.0f}, {self.target_xy[1]:+.0f})px | "
                f"delta=({dx:+.0f}, {dy:+.0f})px (dist={dist:.0f}px, {ang:.0f}deg). "
                "Use `delegate_task(skill='navigate_to_target')` to auto-route around walls via A*!"
            )
        return "\n".join(parts)
