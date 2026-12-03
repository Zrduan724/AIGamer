from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class MotionEstimate:
    """Single-step background motion & modal popup estimate between consecutive BGR frames."""

    dx: float
    dy: float
    displacement_px: float
    inlier_count: int
    movement_detected: bool
    popup_interrupt: bool
    popup_reason: str = ""
    brightness_ratio: float = 1.0


@dataclass
class MotionStateSnapshot:
    """Compact motion & stuck state passed directly into System One Decision API."""

    last_direction: str | None = None
    movement_detected: bool = True
    movement_duration_ms: int = 0
    consecutive_stuck_count: int = 0
    blocked_directions: list[str] = field(default_factory=list)
    popup_interrupt: bool = False
    popup_reason: str = ""

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "last_direction": self.last_direction,
            "movement_detected": self.movement_detected,
            "movement_duration_ms": self.movement_duration_ms,
            "consecutive_stuck_count": self.consecutive_stuck_count,
            "blocked_directions": list(self.blocked_directions),
        }


class MotionStateEstimator:
    """
    Fast (~4 ms) ego-motion & modal-popup detector tuned for 2.5D top-down mobile games.

    Uses Shi-Tomasi corners + Lucas-Kanade pyramid optical flow on the interior playfield
    (downsampled 2x, excluding outer HUD strips and center avatar box):
    - Accurately measures large camera motion (10-80 px / 250ms) when the character runs
    - Filters out idle NPC/animation jitter (displacement < 2.5 px)
    - Detects full-screen modal popups ('恭喜获得', '离线收入') via sudden perimeter dimming
      and reward ribbon HSV signature so the joystick immediately executes touch_up.
    """

    def __init__(
        self,
        *,
        min_displacement_px: float = 2.0,
        min_tracked_points: int = 12,
        dark_overlay_ratio: float = 0.78,
        dark_overlay_max_luma: float = 56.0,
        stuck_threshold: int = 3,
        banner_config: dict[str, Any] | None = None,
    ) -> None:
        self.min_displacement_px = min_displacement_px
        self.min_tracked_points = min_tracked_points
        self.dark_overlay_ratio = dark_overlay_ratio
        self.dark_overlay_max_luma = dark_overlay_max_luma
        self.stuck_threshold = stuck_threshold
        # Optional game-specific HSV banner heuristic injected from GameProfile.perception.popup_banner
        self.banner_config = banner_config

        self._prev_roi: np.ndarray | None = None
        self._prev_mean_luma: float | None = None

        self._last_direction: str | None = None
        self._dir_started_ms: int = 0
        self._consecutive_stuck: int = 0
        self._blocked: list[str] = []

    def reset(self) -> None:
        self._prev_roi = None
        self._prev_mean_luma = None
        self._last_direction = None
        self._dir_started_ms = 0
        self._consecutive_stuck = 0
        self._blocked.clear()

    @staticmethod
    def _extract_playfield_roi(gray: np.ndarray) -> tuple[np.ndarray, float]:
        """Crop interior playfield (excluding top/bottom/right HUD) and downsample to ~240px wide."""
        h, w = gray.shape[:2]
        crop = gray[int(h * 0.20) : int(h * 0.74), int(w * 0.14) : int(w * 0.76)]
        scale = 240.0 / max(1, crop.shape[1])
        if scale < 0.95:
            small = cv2.resize(
                crop,
                (240, max(16, int(round(crop.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = crop
            scale = 1.0
        return small, scale

    def _detect_modal_popup(
        self, bgr: np.ndarray, gray: np.ndarray
    ) -> tuple[bool, str, float]:
        """Fast (<2 ms) detector for full-screen dimmed modal overlays and reward banners."""
        h, w = gray.shape[:2]
        play = gray[int(h * 0.18) : int(h * 0.74), int(w * 0.08) : int(w * 0.76)]
        mean_luma = float(play.mean())

        ratio = 1.0
        if self._prev_mean_luma is not None and self._prev_mean_luma > 30.0:
            ratio = mean_luma / self._prev_mean_luma
            if ratio < self.dark_overlay_ratio and mean_luma < self.dark_overlay_max_luma:
                return True, f"sudden_screen_dimming(ratio={ratio:.2f},luma={mean_luma:.1f})", ratio

        # Optional game-specific HSV reward banner detector configured via GameProfile
        cfg = self.banner_config
        if cfg is None:
            # Backward-compatible default when no profile is passed
            cfg = {
                "enabled": True,
                "roi_norm": (0.12, 0.24, 0.88, 0.42),
                "hsv_lower": (95, 90, 100),
                "hsv_upper": (130, 255, 255),
                "min_fraction": 0.08,
                "label": "reward_banner",
            }
        if cfg.get("enabled", False):
            x1n, y1n, x2n, y2n = cfg.get("roi_norm", (0.12, 0.24, 0.88, 0.42))
            banner = bgr[int(h * y1n) : int(h * y2n), int(w * x1n) : int(w * x2n)]
            if banner.size > 0:
                hsv = cv2.cvtColor(banner, cv2.COLOR_BGR2HSV)
                lo = tuple(int(v) for v in cfg.get("hsv_lower", (95, 90, 100)))
                hi = tuple(int(v) for v in cfg.get("hsv_upper", (130, 255, 255)))
                mask = cv2.inRange(hsv, lo, hi)
                frac = float((mask > 0).mean())
                if frac >= float(cfg.get("min_fraction", 0.08)):
                    lbl = str(cfg.get("label", "reward_banner"))
                    return True, f"{lbl}_detected(frac={frac:.2f})", ratio

        return False, "", ratio

    def update(
        self,
        bgr: np.ndarray,
        *,
        active_direction: str | None = None,
        dt_ms: int = 250,
    ) -> tuple[MotionEstimate, MotionStateSnapshot]:
        """Process a new BGR frame and update movement / stuck / popup state."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        popup_hit, popup_reason, luma_ratio = self._detect_modal_popup(bgr, gray)
        roi, scale = self._extract_playfield_roi(gray)

        dx, dy, disp, tracked = 0.0, 0.0, 0.0, 0
        moved = False

        if self._prev_roi is not None and not popup_hit:
            # Exclude center avatar box inside the ROI when seeding corners
            rh, rw = self._prev_roi.shape[:2]
            corner_mask = np.full((rh, rw), 255, dtype=np.uint8)
            corner_mask[int(rh * 0.35) : int(rh * 0.68), int(rw * 0.32) : int(rw * 0.68)] = 0

            pts = cv2.goodFeaturesToTrack(
                self._prev_roi,
                maxCorners=120,
                qualityLevel=0.05,
                minDistance=8,
                mask=corner_mask,
            )
            if pts is not None and len(pts) >= self.min_tracked_points:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_roi,
                    roi,
                    pts,
                    None,
                    winSize=(19, 19),
                    maxLevel=3,
                )
                if nxt is not None and st is not None:
                    good_mask = st.ravel() == 1
                    good0 = pts[good_mask].reshape(-1, 2)
                    good1 = nxt[good_mask].reshape(-1, 2)
                    tracked = len(good0)
                    if tracked >= self.min_tracked_points:
                        deltas = (good1 - good0) / scale
                        med = np.median(deltas, axis=0)
                        dx = float(med[0])
                        dy = float(med[1])
                        disp = float(np.hypot(dx, dy))
                        # Scale displacement threshold with image width (reference width=900px)
                        width_scale = max(0.35, gray.shape[1] / 900.0)
                        eff_min_disp = self.min_displacement_px * width_scale
                        # Guard against full-screen scene cuts (absurd jump > 120px in one step)
                        moved = eff_min_disp <= disp <= (150.0 * width_scale)

        if not popup_hit:
            h, w = gray.shape[:2]
            play = gray[int(h * 0.18) : int(h * 0.74), int(w * 0.08) : int(w * 0.76)]
            self._prev_mean_luma = float(play.mean())

        self._prev_roi = roi

        if active_direction is not None:
            if active_direction != self._last_direction:
                self._last_direction = active_direction
                self._dir_started_ms = dt_ms
                self._consecutive_stuck = 0
            else:
                self._dir_started_ms += dt_ms

            if popup_hit:
                self._consecutive_stuck = 0
            elif moved:
                self._consecutive_stuck = 0
                if active_direction in self._blocked:
                    self._blocked.remove(active_direction)
            else:
                self._consecutive_stuck += 1
                if (
                    self._consecutive_stuck >= self.stuck_threshold
                    and active_direction not in self._blocked
                ):
                    self._blocked.append(active_direction)

        est = MotionEstimate(
            dx=dx,
            dy=dy,
            displacement_px=disp,
            inlier_count=tracked,
            movement_detected=moved,
            popup_interrupt=popup_hit,
            popup_reason=popup_reason,
            brightness_ratio=luma_ratio,
        )
        snap = MotionStateSnapshot(
            last_direction=self._last_direction,
            movement_detected=moved,
            movement_duration_ms=self._dir_started_ms,
            consecutive_stuck_count=self._consecutive_stuck,
            blocked_directions=list(self._blocked),
            popup_interrupt=popup_hit,
            popup_reason=popup_reason,
        )
        return est, snap


COMPASS_DIRECTIONS: list[tuple[str, float]] = [
    ("move_N", 0.0),
    ("move_NE", 45.0),
    ("move_E", 90.0),
    ("move_SE", 135.0),
    ("move_S", 180.0),
    ("move_SW", 225.0),
    ("move_W", 270.0),
    ("move_NW", 315.0),
]


def render_compass_overlay(
    bgr: np.ndarray,
    *,
    center_norm: tuple[float, float] = (0.50, 0.50),
    ray_radius_norm: float = 0.28,
    blocked_directions: list[str] | None = None,
    resize_width: int = 450,
    jpeg_quality: int = 75,
) -> bytes:
    """
    Overlay an 8-direction visual compass on a resized screenshot for zero-shot
    Decision API navigation (Jev / OpenAI), marking blocked directions in red.
    """
    import math

    h, w = bgr.shape[:2]
    if resize_width > 0 and w != resize_width:
        scale = resize_width / float(w)
        img = cv2.resize(bgr, (resize_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        img = bgr.copy()

    ih, iw = img.shape[:2]
    cx, cy = int(round(center_norm[0] * iw)), int(round(center_norm[1] * ih))
    radius = int(round(ray_radius_norm * min(iw, ih)))
    blocked = set(blocked_directions or [])

    cv2.circle(img, (cx, cy), 10, (0, 255, 255), 2, cv2.LINE_AA)

    for idx, (name, deg) in enumerate(COMPASS_DIRECTIONS, start=1):
        rad = math.radians(deg)
        ex = int(round(cx + math.sin(rad) * radius))
        ey = int(round(cy - math.cos(rad) * radius))
        lx = int(round(cx + math.sin(rad) * (radius + 22)))
        ly = int(round(cy - math.cos(rad) * (radius + 22)))
        is_blocked = name in blocked
        color = (40, 40, 240) if is_blocked else (40, 230, 80)
        cv2.arrowedLine(img, (cx, cy), (ex, ey), color, 2, cv2.LINE_AA, tipLength=0.18)

        short = name.replace("move_", "")
        label = f"{idx}:{short}" + ("(X)" if is_blocked else "")
        pos = (max(4, min(iw - 62, lx - 20)), max(16, min(ih - 8, ly + 5)))
        cv2.putText(img, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)

    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Failed to encode compass overlay JPEG.")
    return enc.tobytes()


def render_coordinate_grid_overlay(
    bgr: np.ndarray,
    *,
    resize_width: int = 480,
    jpeg_quality: int = 80,
    avatar_center_norm: tuple[float, float] = (0.50, 0.50),
) -> bytes:
    """
    Overlay a subtle normalized [0.1..0.9] coordinate grid + avatar center reticle onto
    screenshots shown to System Two so the planner can issue exact screen-space waypoints
    (`walk_to_point(target_x_norm, target_y_norm)`) to doorways, corridors, and pickups.
    """
    h, w = bgr.shape[:2]
    if resize_width > 0 and w != resize_width:
        scale = resize_width / float(w)
        img = cv2.resize(bgr, (resize_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        img = bgr.copy()

    ih, iw = img.shape[:2]
    overlay = img.copy()

    # Subtle translucent grid lines every 0.1 normalized unit (x: 0.2..0.8, y: 0.2..0.8)
    grid_color = (220, 240, 255)
    for k in range(1, 10):
        frac = k / 10.0
        gx = int(round(frac * iw))
        gy = int(round(frac * ih))
        thickness = 1
        cv2.line(overlay, (gx, 0), (gx, ih), grid_color, thickness, cv2.LINE_AA)
        cv2.line(overlay, (0, gy), (iw, gy), grid_color, thickness, cv2.LINE_AA)

    # Blend grid lightly (alpha=0.24) so game textures, coins, and doorways stay crystal clear
    cv2.addWeighted(overlay, 0.24, img, 0.76, 0.0, img)

    # Crisp edge coordinate labels (x along top-mid margin, y along left edge)
    for k in (2, 4, 5, 6, 8):
        frac = k / 10.0
        gx = int(round(frac * iw))
        gy = int(round(frac * ih))
        lbl = f".{k}"
        cv2.putText(img, lbl, (max(2, gx - 10), 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, lbl, (max(2, gx - 10), 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, lbl, (3, max(16, gy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, lbl, (3, max(16, gy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 255, 255), 1, cv2.LINE_AA)

    # Subtle cyan crosshair marking default camera/avatar center (0.5, 0.5)
    ax, ay = int(round(avatar_center_norm[0] * iw)), int(round(avatar_center_norm[1] * ih))
    cv2.drawMarker(img, (ax, ay), (0, 255, 255), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)

    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Failed to encode coordinate grid overlay JPEG.")
    return enc.tobytes()

