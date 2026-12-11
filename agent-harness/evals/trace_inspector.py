"""
Interactive Visual Trace Inspector for Dual-System Game Agent runs.

Merges:
  1. `*_trace.json` (nested System Two `model.completed`, `tool.*`, System One S1-A `tactical_controller`,
     and S1-B `waypoint_walk_controller` spans & Jev I/O telemetry)
  2. `memory.db` (`sessions` table — recovers before/after screenshot `blobs/*.jpg` & full tool outputs
     even for historical traces captured before per-step S1 frame logging)

Produces a self-contained single-file HTML debugger with:
  - Problem-step filter ("仅看异常/升级/失败步骤" vs "全部步骤")
  - Before / After live screenshots with SVG overlay of tap targets, target_box, popup_close_box, and waypoints
  - Exact System Two thought + tool arguments + tool output
  - Exact System One (Jev) inputs (objective, target_description, completion_criteria, hint, tactical_state, allowed_actions)
    and outputs (action, confidence, goal_completed_prob, target_visible_prob, popup_blocking_prob, boxes, per-step decision trace)
  - S1-B waypoint walk summary (ticks, traveled px, net displacement, wall slides, obstacle blocks)

Usage:
  python -m evals.trace_inspector runs/autonomous_s2/sess_8b7d3cd004_trace.json
  python -m evals.trace_inspector --all runs/autonomous_s2
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrajectoryPoint:
    seq: int
    rel_s: float
    segment_id: int
    controller: str
    step: int
    x: float
    y: float
    dx: float
    dy: float
    disp_px: float
    angle_deg: float | None
    box_dist: float | None
    remaining_px: float | None
    status: str
    action: str
    reason: str
    blocked: bool = False
    popup: bool = False


@dataclass
class TrajectorySegment:
    segment_id: int
    span_id: str
    controller: str
    goal: str
    status: str = "running"
    duration_ms: int = 0
    steps: int = 0
    total_disp_px: float = 0.0
    points: list[TrajectoryPoint] = field(default_factory=list)


SEG_COLORS = [
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#db2777",
    "#0891b2",
    "#4f46e5",
    "#ca8a04",
    "#dc2626",
    "#0d9488",
]


def extract_trajectory(trace_data: dict[str, Any]) -> tuple[list[TrajectorySegment], list[dict[str, Any]]]:
    """
    Parse a trace JSON payload into:
      - segments: list of TrajectorySegment with integrated 2D polyline coordinates `(x, y)`
      - wall_rows: list of System Two / Tool wall-clock summary dicts
    """
    events = trace_data.get("events") or []
    t0 = events[0].get("ts", 0) if events else 0

    segments: list[TrajectorySegment] = []
    seg_by_span: dict[str, TrajectorySegment] = {}
    wall_rows: list[dict[str, Any]] = []

    cur_x = 0.0
    cur_y = 0.0
    seq = 0

    for ev in events:
        et = str(ev.get("type", ""))
        pl = ev.get("payload") or {}
        rel_s = max(0.0, (int(ev.get("ts", t0)) - t0) / 1000.0)
        span_id = str(ev.get("span_id") or "")
        parent_id = str(ev.get("parent_span_id") or "")

        if et == "model.completed":
            thinking_txt = str(pl.get("thinking") or "")
            full_text = str(pl.get("text") if pl.get("text") is not None else pl.get("text_preview") or "")
            tc_details = pl.get("tool_call_details") or []
            wall_rows.append(
                {
                    "rel_s": round(rel_s, 2),
                    "kind": "S2",
                    "step": pl.get("step", "?"),
                    "model": str(pl.get("model") or ""),
                    "label": f"S2 Step {pl.get('step', '?')} ({pl.get('model', '')})",
                    "duration_ms": int(pl.get("duration_ms") or 0),
                    "detail": (
                        f"tools={pl.get('tool_calls', [])} | "
                        f"in={pl.get('input_tokens', 0)} cached={pl.get('cached_input_tokens', 0)} "
                        f"out={pl.get('output_tokens', 0)}"
                        + (f" | stop={pl.get('stop_reason')}" if pl.get("stop_reason") else "")
                    ),
                    "thinking": thinking_txt,
                    "text": full_text,
                    "tool_call_details": tc_details,
                    "ok": True,
                }
            )
        elif et == "tool.started":
            if wall_rows and wall_rows[-1]["kind"] == "S2":
                existing = wall_rows[-1].get("tool_call_details") or []
                if not existing or not any(
                    c.get("name") == pl.get("tool") and c.get("arguments") == pl.get("arguments")
                    for c in existing
                ):
                    if not pl.get("_from_model"):
                        wall_rows[-1].setdefault("_fallback_calls", []).append(
                            {"name": str(pl.get("tool", "")), "arguments": pl.get("arguments") or {}}
                        )
        elif et == "tool.completed":
            wall_rows.append(
                {
                    "rel_s": round(rel_s, 2),
                    "kind": "TOOL",
                    "label": str(pl.get("tool", "tool")),
                    "duration_ms": int(pl.get("duration_ms") or 0),
                    "detail": str(pl.get("status", "")),
                    "ok": str(pl.get("status", "")) == "success",
                }
            )
        elif et.startswith("subloop.") and et.endswith(".started"):
            ctrl = str(pl.get("controller") or et.split(".")[1])
            if ctrl in ("waypoint_walk_controller", "navigation_controller", "tactical_controller"):
                seg_id = len(segments) + 1
                seg = TrajectorySegment(
                    segment_id=seg_id,
                    span_id=span_id,
                    controller=ctrl,
                    goal=str(pl.get("goal") or ""),
                )
                seg.points.append(
                    TrajectoryPoint(
                        seq=seq,
                        rel_s=round(rel_s, 2),
                        segment_id=seg_id,
                        controller=ctrl,
                        step=0,
                        x=round(cur_x, 2),
                        y=round(cur_y, 2),
                        dx=0.0,
                        dy=0.0,
                        disp_px=0.0,
                        angle_deg=None,
                        box_dist=None,
                        remaining_px=None,
                        status="start",
                        action="segment_start",
                        reason=seg.goal[:80],
                    )
                )
                segments.append(seg)
                seg_by_span[span_id] = seg
        elif et == "subloop.step":
            ctrl = str(pl.get("controller") or "")
            seg = seg_by_span.get(parent_id)
            if seg is None and ctrl in ("waypoint_walk_controller", "navigation_controller", "tactical_controller") and segments:
                seg = segments[-1]
            if seg is None:
                continue

            meta = pl.get("metadata") or {}
            angle_deg = meta.get("angle_deg")
            angle_f = float(angle_deg) if angle_deg is not None else None
            box_dist = meta.get("box_dist")
            box_dist_f = float(box_dist) if box_dist is not None else None
            rem_px = meta.get("remaining_px")
            rem_f = float(rem_px) if rem_px is not None else None

            dx = meta.get("dx_px")
            dy = meta.get("dy_px")
            disp = meta.get("disp_px")
            if disp is None:
                disp = meta.get("chunk_disp_px")

            if dx is not None and dy is not None:
                dx_f, dy_f = float(dx), float(dy)
                step_disp = float(disp) if disp is not None else math.hypot(dx_f, dy_f)
            else:
                traveled = meta.get("traveled_px")
                if traveled is not None:
                    prev_traveled = seg.total_disp_px
                    step_disp = max(0.0, float(traveled) - prev_traveled)
                elif disp is not None:
                    step_disp = max(0.0, float(disp))
                else:
                    step_disp = 0.0

                if angle_f is not None and step_disp > 0.0:
                    rad = math.radians(angle_f)
                    dx_f = math.sin(rad) * step_disp
                    dy_f = -math.cos(rad) * step_disp
                else:
                    dx_f, dy_f = 0.0, 0.0

            cur_x += dx_f
            cur_y += dy_f
            seg.total_disp_px += step_disp
            seq += 1

            reason = str(pl.get("reason") or "")
            status = str(pl.get("status") or "continue")
            blocked = bool(meta.get("blocked")) or ("obstacle_blocked" in reason) or ("wall_brake" in reason)
            popup = ("popup" in reason.lower()) or bool(meta.get("popup_reason"))

            seg.points.append(
                TrajectoryPoint(
                    seq=seq,
                    rel_s=round(rel_s, 2),
                    segment_id=seg.segment_id,
                    controller=seg.controller,
                    step=int(pl.get("step") or 0),
                    x=round(cur_x, 2),
                    y=round(cur_y, 2),
                    dx=round(dx_f, 2),
                    dy=round(dy_f, 2),
                    disp_px=round(step_disp, 2),
                    angle_deg=round(angle_f, 1) if angle_f is not None else None,
                    box_dist=round(box_dist_f, 3) if box_dist_f is not None else None,
                    remaining_px=round(rem_f, 1) if rem_f is not None else None,
                    status=status,
                    action=str(pl.get("action") or ""),
                    reason=reason,
                    blocked=blocked,
                    popup=popup,
                )
            )
        elif et.startswith("subloop.") and et.endswith(".completed"):
            seg = seg_by_span.get(span_id)
            if seg is not None:
                seg.status = str(pl.get("status") or "done")
                seg.duration_ms = int(pl.get("duration_ms") or 0)
                seg.steps = int(pl.get("steps") or len(seg.points))

    return segments, wall_rows


def _build_trajectory_svg(segments: list[TrajectorySegment], width: int = 760, height: int = 440) -> str:
    all_pts = [pt for seg in segments for pt in seg.points]
    if not all_pts:
        return (
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            'style="background:#0c0f15;border-radius:10px">'
            '<text x="50%" y="50%" text-anchor="middle" fill="#8f9bb3" font-size="14">'
            "No navigation subloop.step trajectory points recorded in this trace."
            "</text></svg>"
        )

    xs = [p.x for p in all_pts]
    ys = [p.y for p in all_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(60.0, max_x - min_x)
    span_y = max(60.0, max_y - min_y)

    pad = 54.0
    scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
    cx_data = 0.5 * (min_x + max_x)
    cy_data = 0.5 * (min_y + max_y)

    def to_svg(px: float, py: float) -> tuple[float, float]:
        sx = width * 0.5 + (px - cx_data) * scale
        sy = height * 0.5 + (py - cy_data) * scale
        return sx, sy

    grid_lines: list[str] = []
    step_px = 50.0 if max(span_x, span_y) <= 400 else 100.0
    gx = math.floor(min_x / step_px) * step_px
    while gx <= max_x + step_px:
        sx, _ = to_svg(gx, cy_data)
        if 20 <= sx <= width - 20:
            grid_lines.append(f'<line x1="{sx:.1f}" y1="20" x2="{sx:.1f}" y2="{height - 20}" stroke="#1b2230" stroke-width="1"/>')
            grid_lines.append(f'<text x="{sx:.1f}" y="{height - 6}" text-anchor="middle" fill="#64748b" font-size="10">{int(gx)}px</text>')
        gx += step_px

    gy = math.floor(min_y / step_px) * step_px
    while gy <= max_y + step_px:
        _, sy = to_svg(cx_data, gy)
        if 20 <= sy <= height - 20:
            grid_lines.append(f'<line x1="20" y1="{sy:.1f}" x2="{width - 20}" y2="{sy:.1f}" stroke="#1b2230" stroke-width="1"/>')
            grid_lines.append(f'<text x="6" y="{sy + 3:.1f}" fill="#64748b" font-size="10">{int(gy)}px</text>')
        gy += step_px

    paths_svg: list[str] = []
    markers_svg: list[str] = []

    for seg in segments:
        if not seg.points:
            continue
        color = SEG_COLORS[(seg.segment_id - 1) % len(SEG_COLORS)]
        coords = [to_svg(p.x, p.y) for p in seg.points]
        pts_attr = " ".join(f"{sx:.1f},{sy:.1f}" for sx, sy in coords)
        paths_svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" '
            f'stroke-linejoin="round" opacity="0.92" points="{pts_attr}">'
            f"<title>Seg #{seg.segment_id} ({seg.controller}) [{seg.status}] {html.escape(seg.goal)}</title></polyline>"
        )

        mid_sx, mid_sy = coords[len(coords) // 2]
        markers_svg.append(
            f'<g><rect x="{mid_sx - 13:.1f}" y="{mid_sy - 19:.1f}" width="26" height="15" rx="4" fill="{color}"/>'
            f'<text x="{mid_sx:.1f}" y="{mid_sy - 8:.1f}" text-anchor="middle" fill="#fff" font-size="10" font-weight="700">#{seg.segment_id}</text></g>'
        )

        for pt, (sx, sy) in zip(seg.points, coords):
            tip = (
                f"Seg #{seg.segment_id} step {pt.step} (+{pt.rel_s}s) | "
                f"pos=({pt.x:.0f},{pt.y:.0f}) disp={pt.disp_px:.1f}px "
                f"ang={pt.angle_deg} box_dist={pt.box_dist} | {pt.status}: {pt.reason}"
            )
            if pt.blocked:
                markers_svg.append(
                    f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="6" fill="#ef4444" stroke="#fff" stroke-width="1.5">'
                    f"<title>{html.escape(tip)}</title></circle>"
                )
            elif pt.popup:
                markers_svg.append(
                    f'<rect x="{sx - 5:.1f}" y="{sy - 5:.1f}" width="10" height="10" fill="#f59e0b" stroke="#fff" stroke-width="1.5">'
                    f"<title>{html.escape(tip)}</title></rect>"
                )
            elif pt.step > 0:
                markers_svg.append(
                    f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.6" fill="{color}" opacity="0.85">'
                    f"<title>{html.escape(tip)}</title></circle>"
                )

    s0x, s0y = to_svg(all_pts[0].x, all_pts[0].y)
    e0x, e0y = to_svg(all_pts[-1].x, all_pts[-1].y)
    markers_svg.append(
        f'<circle cx="{s0x:.1f}" cy="{s0y:.1f}" r="7" fill="#22c55e" stroke="#fff" stroke-width="2"><title>START (0, 0)</title></circle>'
        f'<text x="{s0x + 10:.1f}" y="{s0y + 4:.1f}" fill="#86efac" font-size="11" font-weight="700">START</text>'
    )
    markers_svg.append(
        f'<circle cx="{e0x:.1f}" cy="{e0y:.1f}" r="7" fill="#38bdf8" stroke="#fff" stroke-width="2"><title>END ({all_pts[-1].x:.0f}, {all_pts[-1].y:.0f})</title></circle>'
        f'<text x="{e0x + 10:.1f}" y="{e0y + 4:.1f}" fill="#7dd3fc" font-size="11" font-weight="700">END</text>'
    )

    compass = (
        f'<g transform="translate({width - 42}, 42)">'
        '<circle r="20" fill="#171c26" stroke="#2a3346" stroke-width="1"/>'
        '<text x="0" y="-9" text-anchor="middle" fill="#94a3b8" font-size="9" font-weight="700">N 0°</text>'
        '<text x="0" y="15" text-anchor="middle" fill="#64748b" font-size="8">S</text>'
        '<text x="12" y="3" text-anchor="middle" fill="#64748b" font-size="8">E</text>'
        '<text x="-12" y="3" text-anchor="middle" fill="#64748b" font-size="8">W</text>'
        "</g>"
    )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        'style="background:#0c0f15;border-radius:10px;display:block;border:1px solid #2a3346">'
        + "".join(grid_lines)
        + "".join(paths_svg)
        + "".join(markers_svg)
        + compass
        + "</svg>"
    )


def _build_sparkline_svg(
    values: list[float | None],
    *,
    label: str,
    unit: str,
    color: str,
    width: int = 360,
    height: int = 110,
) -> str:
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    if not valid:
        return (
            f'<div class="chart-card"><div class="chart-head"><b>{html.escape(label)}</b><span>N/A</span></div>'
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="background:#0c0f15;border-radius:8px">'
            '<text x="50%" y="54%" text-anchor="middle" fill="#64748b" font-size="12">No data recorded</text></svg></div>'
        )
    ys = [v for _, v in valid]
    ymin, ymax = min(0.0, min(ys)), max(ys)
    yrange = max(1e-3, ymax - ymin)
    n = max(1, len(values) - 1)
    pad_x, pad_y = 14.0, 14.0

    coords = []
    for i, v in valid:
        sx = pad_x + (i / n) * (width - 2 * pad_x)
        sy = height - pad_y - ((v - ymin) / yrange) * (height - 2 * pad_y)
        coords.append(f"{sx:.1f},{sy:.1f}")

    avg_v = sum(ys) / len(ys)
    return (
        f'<div class="chart-card"><div class="chart-head"><b>{html.escape(label)}</b>'
        f"<span>avg {avg_v:.2f}{html.escape(unit)} · max {ymax:.2f}{html.escape(unit)}</span></div>"
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="background:#0c0f15;border-radius:8px">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(coords)}"/>'
        "</svg></div>"
    )


def _build_trajectory_summary(trace_data: dict[str, Any]) -> dict[str, Any]:
    segments, wall_rows = extract_trajectory(trace_data)
    step_pts = [p for seg in segments for p in seg.points if p.step > 0]
    has_box = any(p.box_dist is not None for p in step_pts)
    box_vals: list[float | None] = [
        p.box_dist if p.box_dist is not None else p.remaining_px for p in step_pts
    ]

    return {
        "trajectory_svg": _build_trajectory_svg(segments),
        "disp_chart_svg": _build_sparkline_svg(
            [p.disp_px for p in step_pts], label="Step Displacement (disp_px)", unit="px", color="#38bdf8"
        ),
        "angle_chart_svg": _build_sparkline_svg(
            [p.angle_deg for p in step_pts], label="Heading Angle (angle_deg)", unit="°", color="#a78bfa"
        ),
        "dist_chart_svg": _build_sparkline_svg(
            box_vals,
            label="Target Box Distance (box_dist)" if has_box else "Remaining Waypoint Dist (px)",
            unit="" if has_box else "px",
            color="#34d399",
        ),
        "total_segments": len(segments),
        "total_points": len(step_pts),
        "total_disp_px": round(sum(seg.total_disp_px for seg in segments), 1),
        "blocked_count": sum(1 for p in step_pts if p.blocked),
        "popup_count": sum(1 for p in step_pts if p.popup),
        "segments": [
            {
                "segment_id": seg.segment_id,
                "color": SEG_COLORS[(seg.segment_id - 1) % len(SEG_COLORS)],
                "controller": seg.controller,
                "status": seg.status,
                "steps": seg.steps,
                "duration_ms": seg.duration_ms,
                "total_disp_px": round(seg.total_disp_px, 1),
                "goal": seg.goal,
            }
            for seg in segments
        ],
        "wall_rows": [
            {
                "rel_s": row["rel_s"],
                "kind": row["kind"],
                "label": row["label"],
                "duration_ms": row["duration_ms"],
                "detail": row["detail"],
                "ok": row["ok"],
            }
            for row in wall_rows
        ],
        "step_points": [
            {
                "segment_id": p.segment_id,
                "step": p.step,
                "rel_s": p.rel_s,
                "action": p.action,
                "angle_deg": p.angle_deg,
                "dx": p.dx,
                "dy": p.dy,
                "disp_px": p.disp_px,
                "box_dist": p.box_dist,
                "remaining_px": p.remaining_px,
                "x": p.x,
                "y": p.y,
                "reason": p.reason,
            }
            for p in step_pts[:180]
        ],
    }


def _resolve_blob_uri(
    ref: str | None,
    run_dir: Path,
    *,
    external_assets: bool = False,
    out_dir: Path | None = None,
) -> str | None:
    if not ref:
        return None
    p = Path(ref)
    candidates = [
        p if p.is_absolute() else run_dir / ref,
        run_dir / "blobs" / p.name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            if external_assets:
                base = (out_dir or run_dir).resolve()
                try:
                    return cand.resolve().relative_to(base).as_posix()
                except ValueError:
                    return os.path.relpath(cand.resolve(), base).replace("\\", "/")
            raw = cand.read_bytes()
            ext = cand.suffix.lower().lstrip(".")
            mime = "image/png" if ext == "png" else "image/jpeg"
            b64 = base64.b64encode(raw).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return None


def _load_session_from_db(session_id: str, db_path: Path) -> dict[str, Any] | None:
    if not db_path.exists():
        return None
    try:
        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT payload_json FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        conn.close()
        if row and row[0]:
            return json.loads(row[0])
    except Exception:
        return None
    return None


def _extract_tool_results_by_call_id(sess_payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Map tool_call_id -> {text, image_refs, ts} from persisted Session events."""
    out: dict[str, dict[str, Any]] = {}
    if not sess_payload:
        return out
    for ev in sess_payload.get("events", []):
        if ev.get("kind") != "tool_result":
            continue
        msg = ev.get("message") or {}
        tc_id = msg.get("tool_call_id")
        if not tc_id:
            continue
        texts: list[str] = []
        img_refs: list[str] = []
        for part in msg.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and part.get("text"):
                texts.append(str(part["text"]))
            elif part.get("type") == "image_ref" and part.get("image_ref"):
                img_refs.append(str(part["image_ref"]))
        out[str(tc_id)] = {
            "text": "\n".join(texts),
            "image_refs": img_refs,
            "ts": ev.get("ts"),
        }
    return out


_TAP_NORM_RE = re.compile(r"\(([01]\.\d+)\s*,\s*([01]\.\d+)")
_PROB_RE = re.compile(r"(done_prob|prob|c|vis)=([0-9.]+)")
_ACT_RE = re.compile(r"act=([a-zA-Z0-9_]+)")


def _parse_legacy_jev_reason(reason: str) -> dict[str, Any]:
    """Extract structured clues from legacy reason strings when full `jev_trace` is absent."""
    info: dict[str, Any] = {}
    m_xy = _TAP_NORM_RE.search(reason or "")
    if m_xy:
        info["parsed_norm_xy"] = [float(m_xy.group(1)), float(m_xy.group(2))]
    for k, v in _PROB_RE.findall(reason or ""):
        try:
            info[k] = float(v)
        except ValueError:
            pass
    m_act = _ACT_RE.search(reason or "")
    if m_act:
        info["raw_action"] = m_act.group(1)
    return info


def _build_steps_model(
    trace_data: dict[str, Any],
    run_dir: Path,
    db_path: Path,
    *,
    external_assets: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    session_id = str(trace_data.get("session_id") or "unknown")
    events: list[dict[str, Any]] = trace_data.get("events") or []
    sess_payload = _load_session_from_db(session_id, db_path)
    tool_results_map = _extract_tool_results_by_call_id(sess_payload)

    t0 = int(events[0]["ts"]) if events else 0

    # Index tool spans & subloop spans
    tool_started_by_span: dict[str, dict[str, Any]] = {}
    tool_completed_by_call_id: dict[str, dict[str, Any]] = {}
    tactical_by_parent_span: dict[str, dict[str, Any]] = {}
    tactical_steps_by_span: dict[str, list[dict[str, Any]]] = {}
    waypoint_by_parent_span: dict[str, list[dict[str, Any]]] = {}
    waypoint_steps_by_span: dict[str, list[dict[str, Any]]] = {}
    span_by_call_id: dict[str, str] = {}

    for ev in events:
        etype = ev.get("type")
        span_id = str(ev.get("span_id") or "")
        parent_id = str(ev.get("parent_span_id") or "")
        payload = ev.get("payload") or {}

        if etype == "tool.started":
            tool_started_by_span[span_id] = ev
            tc_id = str(payload.get("tool_call_id") or "")
            if tc_id:
                span_by_call_id[tc_id] = span_id
        elif etype == "tool.completed":
            tc_id = str(payload.get("tool_call_id") or "")
            if tc_id:
                tool_completed_by_call_id[tc_id] = ev
        elif etype == "subloop.tactical_controller.started":
            tactical_by_parent_span[parent_id] = {
                "span_id": span_id,
                "started": ev,
                "completed": None,
            }
        elif etype == "subloop.tactical_controller.completed":
            entry = tactical_by_parent_span.get(parent_id)
            if entry and entry["span_id"] == span_id:
                entry["completed"] = ev
        elif etype == "subloop.waypoint_walk_controller.started":
            waypoint_by_parent_span.setdefault(parent_id, []).append(
                {"span_id": span_id, "started": ev, "completed": None}
            )
        elif etype == "subloop.waypoint_walk_controller.completed":
            for wp in waypoint_by_parent_span.get(parent_id, []):
                if wp["span_id"] == span_id:
                    wp["completed"] = ev
        elif etype == "subloop.step":
            ctrl = payload.get("controller")
            if ctrl == "tactical_controller":
                tactical_steps_by_span.setdefault(parent_id, []).append(ev)
            elif ctrl == "waypoint_walk_controller":
                waypoint_steps_by_span.setdefault(parent_id, []).append(ev)

    # Assemble step-by-step System Two timeline
    steps: list[dict[str, Any]] = []
    last_known_img_ref: str | None = None

    for ev in events:
        if ev.get("type") != "model.completed":
            continue
        p = ev.get("payload") or {}
        step_num = int(p.get("step") or len(steps) + 1)
        rel_s = round(max(0, int(ev.get("ts") or t0) - t0) / 1000.0, 2)

        before_img_ref = last_known_img_ref
        after_img_ref: str | None = None
        calls_out: list[dict[str, Any]] = []
        is_problem = False
        problem_tags: list[str] = []

        for tc in p.get("tool_call_details") or []:
            tc_id = str(tc.get("id") or "")
            tc_name = str(tc.get("name") or "")
            tc_args = tc.get("arguments") or {}
            tool_span = span_by_call_id.get(tc_id, "")
            comp_ev = tool_completed_by_call_id.get(tc_id)
            comp_p = (comp_ev.get("payload") or {}) if comp_ev else {}
            res_rec = tool_results_map.get(tc_id) or {}
            res_text = str(res_rec.get("text") or "")
            res_imgs = list(res_rec.get("image_refs") or [])
            if res_imgs:
                after_img_ref = res_imgs[-1]
                last_known_img_ref = after_img_ref

            tool_status = str(comp_p.get("status") or "success")
            if tool_status not in ("ok", "success") or "[FATAL ERROR]" in res_text:
                is_problem = True
                if tool_status not in ("ok", "success"):
                    problem_tags.append(f"tool:{tool_status}")

            # Attach System One tactical subloop details if this was delegate_task
            tactical_block: dict[str, Any] | None = None
            tac_entry = tactical_by_parent_span.get(tool_span)
            if tac_entry:
                tac_span = tac_entry["span_id"]
                tac_comp_p = (tac_entry["completed"].get("payload") or {}) if tac_entry["completed"] else {}
                tac_status = str(tac_comp_p.get("status") or "unknown")
                if tac_status != "success":
                    is_problem = True
                    problem_tags.append(f"s1:{tac_status}")

                # Summarize waypoint subloops owned by this tactical_controller span
                wp_runs = []
                for wp in waypoint_by_parent_span.get(tac_span, []):
                    wp_span = wp["span_id"]
                    wp_comp = (wp["completed"].get("payload") or {}) if wp["completed"] else {}
                    wp_ticks = waypoint_steps_by_span.get(wp_span, [])
                    slides = sum(1 for t in wp_ticks if "wall_slide" in str((t.get("payload") or {}).get("action") or ""))
                    last_tick_p = (wp_ticks[-1].get("payload") or {}) if wp_ticks else {}
                    wp_runs.append(
                        {
                            "status": wp_comp.get("status"),
                            "steps": wp_comp.get("steps") or len(wp_ticks),
                            "duration_ms": wp_comp.get("duration_ms"),
                            "goal": wp_comp.get("goal"),
                            "slides": slides,
                            "final_action": last_tick_p.get("action"),
                            "final_reason": last_tick_p.get("reason"),
                            "final_meta": last_tick_p.get("metadata") or {},
                        }
                    )

                s1_steps_raw = tactical_steps_by_span.get(tac_span, [])
                s1_steps: list[dict[str, Any]] = []
                wp_cursor = 0
                for s_ev in s1_steps_raw:
                    sp = s_ev.get("payload") or {}
                    s_status = str(sp.get("status") or "")
                    s_action = str(sp.get("action") or "")
                    s_reason = str(sp.get("reason") or "")
                    s_meta = sp.get("metadata") or {}
                    if s_status == "escalate" or "no_effect" in s_reason or "blocked" in s_reason or "popup_dismiss_cap" in s_reason:
                        is_problem = True
                        if s_status == "escalate":
                            problem_tags.append(f"s1_escalate:{s_reason[:36]}")
                    if s_action.startswith("initial_polyline") and tc_args.get("mode") == "ui":
                        is_problem = True
                        problem_tags.append("ui_ran_joystick_polyline")

                    # Pair waypoint summary if this step ran S1-B
                    linked_wp = None
                    if (
                        s_action.startswith(("initial_polyline", "walk_polyline", "reroute", "walk_interrupted"))
                        or "obstacle_blocked" in s_reason
                    ) and wp_cursor < len(wp_runs):
                        linked_wp = wp_runs[wp_cursor]
                        wp_cursor += 1

                    # Extract rich Jev I/O if present, else synthesize from task contract + reason
                    jev_data = s_meta.get("jev")
                    dec_data = s_meta.get("decision")
                    frame_ref = s_meta.get("frame_ref")
                    s1_steps.append(
                        {
                            "step": sp.get("step"),
                            "rel_s": round(max(0, int(s_ev.get("ts") or t0) - t0) / 1000.0, 2),
                            "status": s_status,
                            "action": s_action,
                            "reason": s_reason,
                            "timings_ms": sp.get("timings_ms") or {},
                            "metadata": {k: v for k, v in s_meta.items() if k not in ("jev", "decision", "frame_ref")},
                            "decision": dec_data,
                            "jev": jev_data,
                            "legacy_parsed": _parse_legacy_jev_reason(s_reason) if not jev_data else {},
                            "frame_uri": (
                                _resolve_blob_uri(
                                    frame_ref,
                                    run_dir,
                                    external_assets=external_assets,
                                    out_dir=out_dir,
                                )
                                if frame_ref
                                else None
                            ),
                            "waypoint_summary": linked_wp,
                        }
                    )

                tactical_block = {
                    "policy": tac_comp_p.get("policy") or "jev_tactical_policy",
                    "mode": tac_comp_p.get("mode") or tc_args.get("mode"),
                    "status": tac_status,
                    "steps_count": tac_comp_p.get("steps") or len(s1_steps),
                    "duration_ms": tac_comp_p.get("duration_ms"),
                    "jev_contract_input": {
                        "skill": tc_args.get("skill"),
                        "objective": tc_args.get("objective"),
                        "target_description": tc_args.get("target_description"),
                        "completion_checks": tc_args.get("completion_checks"),
                        "completion_mode": tc_args.get("completion_mode"),
                        "completion_criteria": tc_args.get("completion_criteria"),
                        "mode": tc_args.get("mode"),
                        "hint": tc_args.get("hint"),
                        "waypoints": tc_args.get("waypoints"),
                        "dwell_seconds": tc_args.get("dwell_seconds"),
                        "avatar_center_norm": tc_args.get("avatar_center_norm"),
                        "auto_dismiss_popups": tc_args.get("auto_dismiss_popups"),
                        "max_steps": tc_args.get("max_steps"),
                        "timeout_seconds": tc_args.get("timeout_seconds"),
                    },
                    "s1_steps": s1_steps,
                    "has_rich_jev_trace": any(st.get("jev") is not None for st in s1_steps),
                }

            calls_out.append(
                {
                    "id": tc_id,
                    "name": tc_name,
                    "arguments": tc_args,
                    "status": tool_status,
                    "duration_ms": comp_p.get("duration_ms"),
                    "result_text": res_text,
                    "image_refs": res_imgs,
                    "image_items": [
                        {
                            "ref": r,
                            "uri": _resolve_blob_uri(
                                r, run_dir, external_assets=external_assets, out_dir=out_dir
                            ),
                        }
                        for r in res_imgs
                    ],
                    "tactical": tactical_block,
                }
            )

        # Deduplicate problem tags preserving order
        seen_tags: list[str] = []
        for tg in problem_tags:
            if tg not in seen_tags:
                seen_tags.append(tg)

        ctx_snap = p.get("context_snapshot")
        if isinstance(ctx_snap, dict):
            ms_out = []
            for ms in ctx_snap.get("milestones") or []:
                ms_item = dict(ms)
                ms_item["img_uri"] = _resolve_blob_uri(
                    ms.get("screenshot_ref"),
                    run_dir,
                    external_assets=external_assets,
                    out_dir=out_dir,
                )
                ms_out.append(ms_item)
            ctx_snap = {**ctx_snap, "milestones": ms_out}

        steps.append(
            {
                "step": step_num,
                "rel_s": rel_s,
                "model": p.get("model"),
                "duration_ms": p.get("duration_ms"),
                "input_tokens": p.get("input_tokens"),
                "output_tokens": p.get("output_tokens"),
                "cached_input_tokens": p.get("cached_input_tokens"),
                "thinking": p.get("thinking") or "",
                "text": p.get("text") or p.get("text_preview") or "",
                "before_img_ref": before_img_ref,
                "before_img_uri": _resolve_blob_uri(
                    before_img_ref, run_dir, external_assets=external_assets, out_dir=out_dir
                ),
                "after_img_ref": after_img_ref,
                "after_img_uri": _resolve_blob_uri(
                    after_img_ref, run_dir, external_assets=external_assets, out_dir=out_dir
                ),
                "context_snapshot": ctx_snap,
                "calls": calls_out,
                "is_problem": is_problem,
                "problem_tags": seen_tags,
            }
        )

    return {
        "session_id": session_id,
        "task": trace_data.get("task") or "",
        "status": trace_data.get("status") or "",
        "total_steps": len(steps),
        "problem_steps": sum(1 for s in steps if s["is_problem"]),
        "budget": trace_data.get("budget") or {},
        "has_db_screenshots": any(s["after_img_uri"] for s in steps),
        "steps": steps,
        "trajectory": _build_trajectory_summary(trace_data),
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Agent Trace Inspector — __SESSION_ID__</title>
<style>
  :root {
    --bg: #0f1219;
    --panel: #171c26;
    --panel-2: #1e2533;
    --border: #2a3346;
    --text: #e6ecf5;
    --muted: #8f9bb3;
    --accent: #58a6ff;
    --green: #3fb950;
    --yellow: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
    --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .app {
    display: grid;
    grid-template-columns: 330px 1fr;
    height: 100vh;
    overflow: hidden;
  }
  @media (max-width: 900px) {
    .app {
      grid-template-columns: 1fr;
      height: auto;
      overflow: visible;
    }
    .sidebar {
      border-right: none;
      border-bottom: 1px solid var(--border);
      max-height: 45vh;
    }
    .main {
      padding: 14px;
    }
  }
  .sidebar {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .sidebar-header {
    padding: 14px 16px;
    border-bottom: 1px solid var(--border);
  }
  .sidebar-header h1 {
    margin: 0 0 6px 0;
    font-size: 15px;
    font-weight: 700;
    color: #fff;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .meta-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
  }
  .pill {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .pill.red { background: rgba(248,81,73,.14); border-color: rgba(248,81,73,.4); color: #ff8b85; }
  .pill.green { background: rgba(63,185,80,.14); border-color: rgba(63,185,80,.4); color: #6ee787; }
  .pill.blue { background: rgba(88,166,255,.14); border-color: rgba(88,166,255,.4); color: #8cc2ff; }
  .pill.yellow { background: rgba(210,153,34,.14); border-color: rgba(210,153,34,.4); color: #f0c05a; }
  .pill.purple { background: rgba(188,140,255,.14); border-color: rgba(188,140,255,.4); color: #d3b3ff; }

  .filters {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .filter-row {
    display: flex;
    gap: 6px;
  }
  .btn {
    flex: 1;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-size: 12px;
    cursor: pointer;
    transition: all .15s;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.active { background: rgba(88,166,255,.2); border-color: var(--accent); color: #fff; font-weight: 600; }
  .btn.active-red { background: rgba(248,81,73,.22); border-color: var(--red); color: #ffb3ae; font-weight: 600; }
  .search-input {
    width: 100%;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #10141d;
    color: var(--text);
    font-size: 12px;
  }
  .step-list {
    overflow-y: auto;
    flex: 1;
    padding: 8px;
  }
  .step-item {
    padding: 10px 11px;
    margin-bottom: 6px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #131720;
    cursor: pointer;
    transition: all .12s;
  }
  .step-item:hover { border-color: #4b5a78; background: #181e2a; }
  .step-item.selected { border-color: var(--accent); background: #1a2436; box-shadow: 0 0 0 1px rgba(88,166,255,.35); }
  .step-item.problem { border-left: 3px solid var(--red); }
  .step-item-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 600;
  }
  .step-item-sub {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 4px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .step-item-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-top: 6px;
  }

  .main {
    overflow-y: auto;
    padding: 20px 26px 48px 26px;
  }
  .task-banner {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 18px;
    font-size: 13px;
  }
  .task-banner strong { color: var(--accent); }
  .step-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 16px;
    flex-wrap: wrap;
  }
  .step-title { font-size: 20px; font-weight: 700; margin: 0; }
  .nav-btns { display: flex; gap: 8px; }
  .nav-btns .btn { flex: initial; padding: 6px 14px; }

  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 18px;
  }
  @media (max-width: 1180px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .card h2 {
    margin: 0 0 10px 0;
    font-size: 14px;
    font-weight: 700;
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .card h3 {
    margin: 12px 0 6px 0;
    font-size: 12.5px;
    color: var(--cyan);
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }
  .screen-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px;
  }
  .screen-box {
    background: #0c0f15;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    text-align: center;
  }
  .screen-label {
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
  }
  .img-wrap {
    position: relative;
    display: inline-block;
    max-width: 100%;
  }
  .img-wrap img {
    display: block;
    max-height: 460px;
    max-width: 100%;
    border-radius: 6px;
    border: 1px solid #2c3548;
  }
  .img-wrap svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .kv-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  .kv-table th, .kv-table td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid #232b3b;
    vertical-align: top;
  }
  .kv-table th {
    width: 165px;
    color: var(--muted);
    font-weight: 600;
  }
  pre {
    background: #0c0f15;
    border: 1px solid #232b3b;
    border-radius: 6px;
    padding: 10px 12px;
    overflow-x: auto;
    font-size: 12px;
    margin: 6px 0;
    white-space: pre-wrap;
    word-break: break-word;
    color: #d7e3f4;
  }
  .s1-step {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 11px 13px;
    margin-bottom: 10px;
  }
  .s1-step.err {
    border-color: rgba(248,81,73,.55);
    background: rgba(248,81,73,.07);
  }
  .s1-step.ok-done {
    border-color: rgba(63,185,80,.5);
    background: rgba(63,185,80,.06);
  }
  .s1-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 6px;
  }
  .prob-bars {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px;
    margin: 8px 0;
  }
  .prob-item {
    background: #121722;
    border: 1px solid #252e42;
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 11.5px;
  }
  .prob-bar-bg {
    height: 6px;
    background: #232b3b;
    border-radius: 4px;
    margin-top: 4px;
    overflow: hidden;
  }
  .prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: var(--accent);
  }
  details summary {
    cursor: pointer;
    color: var(--accent);
    font-size: 12px;
    margin-top: 6px;
    user-select: none;
  }
  .empty-state {
    color: var(--muted);
    font-size: 12.5px;
    padding: 16px;
    text-align: center;
    background: #11151e;
    border-radius: 8px;
    border: 1px dashed var(--border);
  }
  .notice {
    font-size: 12px;
    color: #f0c05a;
    background: rgba(210,153,34,.1);
    border: 1px solid rgba(210,153,34,.3);
    padding: 8px 11px;
    border-radius: 6px;
    margin-bottom: 10px;
  }
  .view-tabs {
    display: flex;
    gap: 8px;
    margin-bottom: 14px;
  }
  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .kpi b { display: block; font-size: 17px; color: var(--accent); }
  .kpi span { font-size: 11.5px; color: var(--muted); }
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 1100px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .chart-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .chart-head {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    margin-bottom: 6px;
    color: var(--muted);
  }
  .chart-head b { color: var(--text); }
  .scroll-box { max-height: 360px; overflow: auto; }
  .dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
  }
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="sidebar-header">
      <h1>Trace Inspector</h1>
      <div style="font-size:12px;color:var(--muted);word-break:break-all;" id="hdr-session"></div>
      <div class="meta-pills" id="hdr-pills"></div>
    </div>
    <div class="filters">
      <div class="filter-row">
        <button class="btn active" id="tab-steps">步骤回放</button>
        <button class="btn" id="tab-overview">轨迹与墙钟</button>
      </div>
      <div class="filter-row">
        <button class="btn active" id="btn-all">全部步骤</button>
        <button class="btn" id="btn-prob">仅看异常/失败</button>
      </div>
      <input class="search-input" id="search-box" placeholder="搜索工具名 / Jev reason / 场景 / 关键词..." />
    </div>
    <div class="step-list" id="step-list"></div>
  </aside>

  <main class="main" id="main-pane"></main>
</div>

<script>
const TRACE = __TRACE_JSON__;

const _urlParams = new URLSearchParams(window.location.search);
let viewTab = _urlParams.get("view") === "overview" ? "overview" : "steps";
let filterMode = _urlParams.get("filter") === "problem" ? "problem" : "all"; // "all" | "problem"
let searchQuery = _urlParams.get("q") || "";
let selectedStepNum = _urlParams.get("step")
  ? Number(_urlParams.get("step"))
  : (TRACE.steps.length ? TRACE.steps[0].step : null);

// If there are problem steps, allow quick jump; default select first step
const elSession = document.getElementById("hdr-session");
const elPills = document.getElementById("hdr-pills");
const elList = document.getElementById("step-list");
const elMain = document.getElementById("main-pane");
const tabSteps = document.getElementById("tab-steps");
const tabOverview = document.getElementById("tab-overview");
const btnAll = document.getElementById("btn-all");
const btnProb = document.getElementById("btn-prob");
const searchBox = document.getElementById("search-box");

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderHeader() {
  elSession.textContent = TRACE.session_id;
  const b = TRACE.budget || {};
  const dur = b.elapsed_seconds ? `${Number(b.elapsed_seconds).toFixed(1)}s` : "-";
  const tok = b.input_tokens ? `${Math.round(b.input_tokens / 1000)}K in` : "-";
  elPills.innerHTML = `
    <span class="pill blue">Steps: ${TRACE.total_steps}</span>
    <span class="pill ${TRACE.problem_steps ? "red" : "green"}">异常步: ${TRACE.problem_steps}</span>
    <span class="pill">耗时: ${dur}</span>
    <span class="pill">Token: ${tok}</span>
  `;
  btnAll.textContent = `全部步骤 (${TRACE.total_steps})`;
  btnProb.textContent = `仅看异常/失败 (${TRACE.problem_steps})`;
}

function getFilteredSteps() {
  const q = searchQuery.trim().toLowerCase();
  return TRACE.steps.filter(s => {
    if (filterMode === "problem" && !s.is_problem) return false;
    if (!q) return true;
    const hay = JSON.stringify({
      step: s.step,
      text: s.text,
      tags: s.problem_tags,
      calls: s.calls.map(c => ({
        name: c.name,
        args: c.arguments,
        res: c.result_text,
        s1: c.tactical ? c.tactical.s1_steps.map(x => [x.action, x.reason, x.status]) : []
      }))
    }).toLowerCase();
    return hay.includes(q);
  });
}

function renderSidebar() {
  const list = getFilteredSteps();
  if (!list.length) {
    elList.innerHTML = `<div class="empty-state">当前筛选条件下无匹配步骤</div>`;
    return;
  }
  if (!list.some(s => s.step === selectedStepNum)) {
    selectedStepNum = list[0].step;
  }
  elList.innerHTML = list.map(s => {
    const callNames = s.calls.map(c => c.name).join(" + ") || "no_tool";
    const mainCall = s.calls.find(c => c.name === "delegate_task") || s.calls[s.calls.length - 1];
    let sub = "";
    if (mainCall) {
      if (mainCall.name === "delegate_task") {
        sub = `[${mainCall.arguments.skill || mainCall.arguments.mode || "auto"}] ${mainCall.arguments.objective || ""}`;
      } else if (mainCall.name === "atomic_tap" || mainCall.name === "tap_ui") {
        sub = `tap(${mainCall.arguments.x_norm}, ${mainCall.arguments.y_norm}) ${mainCall.arguments.reason || ""}`;
      } else {
        sub = mainCall.arguments.note || mainCall.arguments.reason || mainCall.name;
      }
    }
    const tagsHtml = (s.problem_tags || []).slice(0, 3).map(t => `<span class="pill red">${esc(t)}</span>`).join("");
    const hasTac = s.calls.some(c => c.tactical);
    const tacBadge = hasTac ? `<span class="pill purple">Jev S1</span>` : "";
    return `
      <div class="step-item ${s.is_problem ? "problem" : ""} ${s.step === selectedStepNum ? "selected" : ""}" data-step="${s.step}">
        <div class="step-item-top">
          <span>Step ${String(s.step).padStart(2, "0")} · ${esc(callNames)}</span>
          <span style="color:var(--muted);font-weight:400;">t=${s.rel_s}s</span>
        </div>
        <div class="step-item-sub">${esc(sub)}</div>
        <div class="step-item-tags">
          ${tacBadge}
          ${tagsHtml}
        </div>
      </div>
    `;
  }).join("");

  elList.querySelectorAll(".step-item").forEach(el => {
    el.addEventListener("click", () => {
      selectedStepNum = Number(el.dataset.step);
      viewTab = "steps";
      syncViewTabs();
      renderSidebar();
      renderMain();
    });
  });
}

function syncViewTabs() {
  if (viewTab === "overview") {
    tabOverview.classList.add("active");
    tabSteps.classList.remove("active");
  } else {
    tabSteps.classList.add("active");
    tabOverview.classList.remove("active");
  }
}

function buildSvgOverlay(overlays) {
  if (!overlays || !overlays.length) return "";
  const shapes = overlays.map(o => {
    if (o.type === "box" && o.box) {
      const x = (o.box.left * 100).toFixed(2);
      const y = (o.box.top * 100).toFixed(2);
      const w = ((o.box.right - o.box.left) * 100).toFixed(2);
      const h = ((o.box.bottom - o.box.top) * 100).toFixed(2);
      const col = o.color || "#3fb950";
      return `
        <rect x="${x}%" y="${y}%" width="${w}%" height="${h}%" fill="none" stroke="${col}" stroke-width="1.2" vector-effect="non-scaling-stroke" stroke-dasharray="${o.dashed ? "4,2" : "none"}" />
        <text x="${x}%" y="${Math.max(3, o.box.top * 100 - 1)}%" fill="${col}" font-size="3.2" font-weight="700" stroke="#000" stroke-width="0.9" paint-order="stroke">${esc(o.label || "")}</text>
      `;
    }
    if (o.type === "point" && o.xy) {
      const cx = (o.xy[0] * 100).toFixed(2);
      const cy = (o.xy[1] * 100).toFixed(2);
      const col = o.color || "#ff6b6b";
      return `
        <circle cx="${cx}%" cy="${cy}%" r="2.6" fill="${col}" fill-opacity="0.32" stroke="${col}" stroke-width="0.9" />
        <circle cx="${cx}%" cy="${cy}%" r="0.8" fill="#fff" />
        <text x="${Math.min(72, o.xy[0] * 100 + 2)}%" y="${Math.max(5, o.xy[1] * 100 - 1.5)}%" fill="${col}" font-size="3.2" font-weight="700" stroke="#000" stroke-width="0.9" paint-order="stroke">${esc(o.label || "")}</text>
      `;
    }
    if (o.type === "polyline" && o.points && o.points.length) {
      const pts = o.points.map(p => `${(p[0] * 100).toFixed(1)},${(p[1] * 100).toFixed(1)}`).join(" ");
      const dots = o.points.map((p, i) => `
        <circle cx="${(p[0]*100).toFixed(2)}%" cy="${(p[1]*100).toFixed(2)}%" r="1.8" fill="#58a6ff" stroke="#fff" stroke-width="0.5" />
        <text x="${(p[0]*100 + 1.5).toFixed(2)}%" y="${(p[1]*100 - 1).toFixed(2)}%" fill="#8cc2ff" font-size="3.0" font-weight="700" stroke="#000" stroke-width="0.8" paint-order="stroke">WP${i+1}</text>
      `).join("");
      return `<polyline points="${pts}" fill="none" stroke="#58a6ff" stroke-width="0.9" stroke-dasharray="2,1.5" />${dots}`;
    }
    return "";
  }).join("");
  return `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${shapes}</svg>`;
}

function collectStepOverlays(step) {
  const overlays = [];
  for (const c of step.calls) {
    if ((c.name === "atomic_tap" || c.name === "tap_ui") && c.arguments.x_norm != null) {
      overlays.push({ type: "point", xy: [c.arguments.x_norm, c.arguments.y_norm], color: "#f0c05a", label: c.name });
    }
    if (c.name === "delegate_task") {
      if (Array.isArray(c.arguments.waypoints) && c.arguments.waypoints.length) {
        overlays.push({ type: "polyline", points: c.arguments.waypoints });
      }
      if (c.tactical) {
        c.tactical.s1_steps.forEach(st => {
          const out = st.jev && st.jev.output;
          if (out && out.target_box) {
            overlays.push({ type: "box", box: out.target_box, color: "#3fb950", label: `S1#${st.step} target(${out.target_box.confidence})` });
          }
          if (out && out.popup_close_box) {
            overlays.push({ type: "box", box: out.popup_close_box, color: "#f85149", dashed: true, label: `S1#${st.step} popupX(${out.popup_close_box.confidence})` });
          }
          if (st.decision && st.decision.tap_norm) {
            overlays.push({ type: "point", xy: st.decision.tap_norm, color: "#bc8cff", label: `S1#${st.step} ${st.decision.kind}` });
          } else if (st.legacy_parsed && st.legacy_parsed.parsed_norm_xy) {
            overlays.push({ type: "point", xy: st.legacy_parsed.parsed_norm_xy, color: "#bc8cff", label: `S1#${st.step} ${st.action}` });
          }
        });
      }
    }
  }
  return overlays;
}

function renderProbBar(label, val, color) {
  const pct = Math.max(0, Math.min(100, Math.round((Number(val) || 0) * 100)));
  return `
    <div class="prob-item">
      <div style="display:flex;justify-content:space-between;">
        <span style="color:var(--muted);">${esc(label)}</span>
        <strong>${Number(val).toFixed(2)}</strong>
      </div>
      <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct}%;background:${color};"></div></div>
    </div>
  `;
}

function renderTacticalBlock(tac) {
  const ci = tac.jev_contract_input || {};
  const contractRows = [
    ["skill / mode", `${ci.skill || "(auto)"} / ${ci.mode || "auto"}`],
    ["objective (目标)", ci.objective],
    ["target_description (视觉靶标)", ci.target_description],
    ["completion_checks", (ci.completion_checks && ci.completion_checks.length) ? `${ci.completion_mode || "all"}: ${JSON.stringify(ci.completion_checks)}` : "(未填)"],
    ["completion_criteria (完成判据)", ci.completion_criteria || "(使用 completion_checks)"],
    ["hint (S2战术提示)", ci.hint || "(空)"],
    ["waypoints / dwell", `${JSON.stringify(ci.waypoints || [])} | dwell=${ci.dwell_seconds ?? 0}s | avatar=${JSON.stringify(ci.avatar_center_norm || "default")}`],
    ["auto_dismiss_popups", String(ci.auto_dismiss_popups)],
  ].map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("");

  const legacyNotice = !tac.has_rich_jev_trace
    ? `<div class="notice">提示：该历史 trace 录制于 Jev 全量 I/O 埋点上线之前，因此下面展示的是真实送入 Jev 的任务契约 + 每步动作与解析出的置信度/概率；之后新跑的 trace 会在此基础上直接展示每步 Jev 的完整原始概率分布、Bounding Box 与单步截图。</div>`
    : "";

  const s1Html = (tac.s1_steps || []).map(st => {
    const isErr = st.status === "escalate" || /no_effect|blocked|popup_dismiss_cap/.test(st.reason || "");
    const isDone = st.status === "done";
    const cls = isErr ? "s1-step err" : (isDone ? "s1-step ok-done" : "s1-step");

    let jevDetailHtml = "";
    if (st.jev) {
      const ji = st.jev.input || {};
      const jo = st.jev.output || {};
      const actProbs = Object.entries(jo.action_probabilities || {})
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `<span class="pill ${k === jo.action ? "blue" : ""}">${esc(k)}: ${v}</span>`)
        .join(" ");
      const dirProbs = Object.entries(jo.explore_direction_probabilities || {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4)
        .map(([k, v]) => `<span class="pill">${esc(k)}: ${v}</span>`)
        .join(" ");
      jevDetailHtml = `
        <div class="prob-bars">
          ${renderProbBar("action_conf (" + jo.action + ")", jo.action_confidence, "#58a6ff")}
          ${renderProbBar("goal_completed_prob", jo.goal_completed_prob, "#3fb950")}
          ${renderProbBar("target_visible_prob", jo.target_visible_prob, "#39c5cf")}
          ${renderProbBar("popup_blocking_prob", jo.popup_blocking_prob, "#f85149")}
        </div>
        <div style="margin:6px 0;font-size:12px;"><strong>Choice 分布：</strong> ${actProbs || "-"}</div>
        ${dirProbs ? `<div style="margin:6px 0;font-size:12px;"><strong>Explore 方向：</strong> ${dirProbs}</div>` : ""}
        <div style="margin:6px 0;font-size:12px;color:var(--muted);">
          <strong>输入资产：</strong>
          clean_screen${ji.has_grid_overlay ? "(+grid)" : ""}
          ${ji.has_start_image ? " + start_screen(前后对比)" : ""}
          ${ji.has_compass_image ? " + compass_screen" : ""}
          | <strong>target_box：</strong> ${jo.target_box ? esc(JSON.stringify(jo.target_box)) : "None"}
          | <strong>popup_close_box：</strong> ${jo.popup_close_box ? esc(JSON.stringify(jo.popup_close_box)) : "None"}
        </div>
        <details>
          <summary>查看本步送入 Jev 的完整 tactical_state 与原始输出 JSON</summary>
          <pre>${esc(JSON.stringify(st.jev, null, 2))}</pre>
        </details>
      `;
    } else if (st.legacy_parsed && Object.keys(st.legacy_parsed).length) {
      const lp = st.legacy_parsed;
      const bars = [];
      if (lp.done_prob != null) bars.push(renderProbBar("goal_completed_prob", lp.done_prob, "#3fb950"));
      if (lp.prob != null) bars.push(renderProbBar("popup_blocking_prob", lp.prob, "#f85149"));
      if (lp.c != null) bars.push(renderProbBar("confidence / box_c", lp.c, "#58a6ff"));
      if (lp.vis != null) bars.push(renderProbBar("target_visible_prob", lp.vis, "#39c5cf"));
      if (bars.length) jevDetailHtml += `<div class="prob-bars">${bars.join("")}</div>`;
    }

    const wpHtml = st.waypoint_summary ? `
      <div style="margin-top:8px;padding:8px 10px;border-radius:6px;background:#131926;border:1px solid #263147;font-size:12px;">
        <strong style="color:var(--cyan);">S1-B 摇杆/光流执行详情：</strong>
        status=<code>${esc(st.waypoint_summary.status)}</code> ·
        ticks=<code>${esc(st.waypoint_summary.steps)}</code> ·
        wall_slides=<code>${esc(st.waypoint_summary.slides)}</code> ·
        duration=<code>${esc(st.waypoint_summary.duration_ms)}ms</code>
        <div style="color:var(--muted);margin-top:3px;">final: ${esc(st.waypoint_summary.final_action)} | ${esc(st.waypoint_summary.final_reason)}</div>
      </div>
    ` : "";

    const frameHtml = st.frame_uri ? `
      <details>
        <summary>查看本步送入 Jev 的实时截帧</summary>
        <div style="margin-top:8px;"><img src="${st.frame_uri}" style="max-height:320px;border-radius:6px;border:1px solid var(--border);" /></div>
      </details>
    ` : "";

    const extraMetaHtml = (st.metadata && Object.keys(st.metadata).length)
      ? `<div style="font-size:11.5px;color:var(--muted);margin-top:4px;">meta: <code>${esc(JSON.stringify(st.metadata))}</code></div>`
      : "";

    return `
      <div class="${cls}">
        <div class="s1-head">
          <div>
            <span class="pill ${isErr ? "red" : (isDone ? "green" : "blue")}">S1 Step ${esc(st.step)} · ${esc(st.status)}</span>
            <strong style="margin-left:6px;font-size:13px;">${esc(st.action)}</strong>
          </div>
          <div style="font-size:11.5px;color:var(--muted);">
            t=${st.rel_s}s · decide=${esc(st.timings_ms.decide_ms ?? "-")}ms
          </div>
        </div>
        <div style="font-size:12.5px;color:#dbe7f7;"><strong>决策依据 (reason)：</strong> <code>${esc(st.reason)}</code></div>
        ${jevDetailHtml}
        ${extraMetaHtml}
        ${wpHtml}
        ${frameHtml}
      </div>
    `;
  }).join("");

  return `
    <div style="margin-top:12px;border-top:1px solid var(--border);padding-top:12px;">
      <h3>System One (Jev) 任务输入契约</h3>
      <table class="kv-table">${contractRows}</table>
      <h3>System One (Jev) 逐拍决策轨迹（共 ${tac.steps_count} 步 · status=${esc(tac.status)} · ${esc(tac.duration_ms)}ms）</h3>
      ${legacyNotice}
      ${s1Html || '<div class="empty-state">无 S1 子步骤记录</div>'}
    </div>
  `;
}

function renderOverview() {
  const t = TRACE.trajectory || {};
  const b = TRACE.budget || {};
  const segRows = (t.segments || []).map(seg => `
    <tr>
      <td><span class="dot" style="background:${esc(seg.color)}"></span>#${seg.segment_id}</td>
      <td><code>${esc(seg.controller)}</code></td>
      <td><span class="pill ${seg.status === "success" ? "green" : "yellow"}">${esc(seg.status)}</span></td>
      <td>${seg.steps}</td>
      <td>${seg.duration_ms}ms</td>
      <td>${seg.total_disp_px}px</td>
      <td style="color:var(--muted);">${esc((seg.goal || "").slice(0, 90))}</td>
    </tr>
  `).join("");
  const wallRows = (t.wall_rows || []).map(row => `
    <tr>
      <td>+${Number(row.rel_s || 0).toFixed(2)}s</td>
      <td><span class="pill ${row.kind === "S2" ? "purple" : (row.ok ? "green" : "yellow")}">${esc(row.kind)}</span></td>
      <td>${esc(row.label)}</td>
      <td><strong>${row.duration_ms}ms</strong></td>
      <td style="color:var(--muted);">${esc((row.detail || "").slice(0, 140))}</td>
    </tr>
  `).join("");
  const stepRows = (t.step_points || []).map(p => `
    <tr>
      <td>#${p.segment_id}.${p.step}</td>
      <td>+${Number(p.rel_s || 0).toFixed(2)}s</td>
      <td><code>${esc(p.action)}</code></td>
      <td>${p.angle_deg != null ? p.angle_deg : "-"}</td>
      <td>(${Number(p.dx || 0).toFixed(1)}, ${Number(p.dy || 0).toFixed(1)})</td>
      <td>${Number(p.disp_px || 0).toFixed(1)}px</td>
      <td>${p.box_dist != null ? p.box_dist : (p.remaining_px != null ? Math.round(p.remaining_px) + "px" : "-")}</td>
      <td>(${Math.round(p.x || 0)}, ${Math.round(p.y || 0)})</td>
      <td style="color:var(--muted);">${esc((p.reason || "").slice(0, 70))}</td>
    </tr>
  `).join("");

  elMain.innerHTML = `
    <div class="task-banner"><strong>任务目标：</strong> ${esc(TRACE.task)}</div>
    <div class="kpis">
      <div class="kpi"><b>${esc(TRACE.status || "unknown")}</b><span>最终状态</span></div>
      <div class="kpi"><b>${Number(b.elapsed_seconds || 0).toFixed(2)}s</b><span>总墙钟耗时 (${TRACE.total_steps} 轮 S2)</span></div>
      <div class="kpi"><b>${t.total_segments || 0} 段 / ${t.total_points || 0} 步</b><span>导航折线轨迹点数</span></div>
      <div class="kpi"><b>${t.total_disp_px || 0} px</b><span>视觉里程计累计位移</span></div>
      <div class="kpi"><b>${t.blocked_count || 0} 撞墙 / ${t.popup_count || 0} 弹窗</b><span>底层急停事件</span></div>
    </div>
    <div class="card">
      <h2>二维运动折线轨迹图（2D World-Pixel Polyline · Hover 查看单步遥测）</h2>
      ${t.trajectory_svg || '<div class="empty-state">无轨迹数据</div>'}
    </div>
    <div class="card">
      <h2>单步运动遥测曲线（disp_px / angle_deg / dist）</h2>
      <div class="charts-grid">${t.disp_chart_svg || ""}${t.angle_chart_svg || ""}${t.dist_chart_svg || ""}</div>
    </div>
    <div class="card">
      <h2>导航分段汇总（Segments）</h2>
      <div class="scroll-box"><table class="kv-table">
        <thead><tr><th>分段</th><th>控制器</th><th>状态</th><th>步数</th><th>耗时</th><th>累计位移</th><th>子目标</th></tr></thead>
        <tbody>${segRows || '<tr><td colspan="7" class="empty-state">无导航分段</td></tr>'}</tbody>
      </table></div>
    </div>
    <div class="card">
      <h2>System Two 与工具墙钟时间线（Wall-Clock Breakdown）</h2>
      <div class="scroll-box"><table class="kv-table">
        <thead><tr><th>时间点</th><th>层级</th><th>模块 / 工具</th><th>耗时</th><th>详情</th></tr></thead>
        <tbody>${wallRows || '<tr><td colspan="5" class="empty-state">无墙钟记录</td></tr>'}</tbody>
      </table></div>
    </div>
    <div class="card">
      <h2>细粒度 SubLoop 单步轨迹明细（前 180 步）</h2>
      <div class="scroll-box"><table class="kv-table">
        <thead><tr><th>步号</th><th>时间</th><th>动作</th><th>角度(°)</th><th>(dx, dy)</th><th>位移</th><th>目标距</th><th>积分位置</th><th>原因</th></tr></thead>
        <tbody>${stepRows || '<tr><td colspan="9" class="empty-state">无细粒度 subloop.step 记录</td></tr>'}</tbody>
      </table></div>
    </div>
  `;
}

function renderContextSnapshot(snap) {
  if (!snap) return "";
  const planRows = (snap.plan || []).map(p => `
    <tr>
      <td><code>${esc(p.id)}</code></td>
      <td><span class="pill ${p.status === "completed" ? "green" : (p.status === "in_progress" ? "blue" : "")}">${esc(p.status)}</span></td>
      <td>${esc(p.title)}</td>
      <td style="color:var(--muted);">${esc(p.notes || "")}</td>
    </tr>
  `).join("");
  const msCards = (snap.milestones || []).map(m => `
    <div style="border:1px solid var(--border);border-radius:8px;padding:8px;background:#0c0f15;">
      <div style="font-size:11.5px;margin-bottom:4px;">
        <span class="pill purple">#${m.milestone_id} ${esc(m.trigger)}</span>
        <span class="pill">${esc(m.scene)}</span>
      </div>
      <div style="font-size:11.5px;color:#dbe7f7;margin-bottom:4px;">${esc(m.summary)}</div>
      ${m.s2_observation ? `<div style="font-size:11px;color:var(--cyan);margin-bottom:4px;">S2: ${esc(m.s2_observation)}</div>` : ""}
      ${m.img_uri ? `<img src="${m.img_uri}" style="max-height:160px;max-width:100%;border-radius:4px;border:1px solid #2a3346;" />` : `<div style="font-size:11px;color:var(--muted);">${esc(m.screenshot_ref)}</div>`}
    </div>
  `).join("");
  return `
    <div class="card">
      <h2>
        <span>本轮 S2 输入的 SASH 上下文快照</span>
        <span>
          <span class="pill">scene=${esc(snap.scene)}</span>
          <span class="pill">sawtooth_idx=${esc(snap.active_segment_start_event_idx)}</span>
          <span class="pill purple">Upper=${(snap.milestones || []).length}</span>
          <span class="pill blue">Lower=${(snap.lower_kept_refs || []).length}</span>
        </span>
      </h2>
      ${snap.guardrail_warning ? `<div class="notice">${esc(snap.guardrail_warning)}</div>` : ""}
      ${planRows ? `<h3>Plan Checklist</h3><table class="kv-table"><tbody>${planRows}</tbody></table>` : ""}
      <details>
        <summary>展开本轮喂给 S2 的 ${(snap.milestones || []).length} 张 Upper Sash 里程碑图与文字摘要</summary>
        <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;margin-top:10px;">
          ${msCards || '<div class="empty-state">无 Upper Sash 里程碑</div>'}
        </div>
      </details>
    </div>
  `;
}

function renderMain() {
  if (viewTab === "overview") {
    renderOverview();
    return;
  }
  const step = TRACE.steps.find(s => s.step === selectedStepNum);
  if (!step) {
    elMain.innerHTML = `<div class="empty-state">请选择左侧步骤</div>`;
    return;
  }
  const filtered = getFilteredSteps();
  const curIdx = filtered.findIndex(s => s.step === step.step);
  const prevStep = curIdx > 0 ? filtered[curIdx - 1].step : null;
  const nextStep = curIdx >= 0 && curIdx < filtered.length - 1 ? filtered[curIdx + 1].step : null;

  const overlays = collectStepOverlays(step);
  const beforeBox = step.before_img_uri ? `
    <div class="screen-box">
      <div class="screen-label"><span>执行前画面（送给 S2 / S1 的当前帧）</span><code>${esc(step.before_img_ref || "")}</code></div>
      <div class="img-wrap">
        <img src="${step.before_img_uri}" alt="before" />
        ${buildSvgOverlay(overlays)}
      </div>
    </div>
  ` : `<div class="screen-box"><div class="screen-label"><span>执行前画面</span></div><div class="empty-state">Step 1 尚无前序截帧</div></div>`;

  const afterBox = step.after_img_uri ? `
    <div class="screen-box">
      <div class="screen-label"><span>执行后画面（工具返回帧）</span><code>${esc(step.after_img_ref || "")}</code></div>
      <div class="img-wrap">
        <img src="${step.after_img_uri}" alt="after" />
      </div>
    </div>
  ` : `<div class="screen-box"><div class="screen-label"><span>执行后画面</span></div><div class="empty-state">本步未返回新截帧</div></div>`;

  const callsHtml = step.calls.map(c => {
    const statusCls = (c.status === "ok" || c.status === "success") ? "green" : "red";
    const extraImgs = (c.image_items || []).filter(it => it.uri && it.ref !== step.after_img_ref);
    const extraGallery = extraImgs.length ? `
      <h3>工具附加视觉图（瞬态预览 / SLAM 鸟瞰图 / OccupancyGrid）</h3>
      <div class="ms-strip" style="margin-bottom:8px;">
        ${extraImgs.map((it, idx) => `
          <div class="ms-card" style="width:190px;">
            <img src="${it.uri}" style="height:260px;" alt="aux-${idx}" />
            <div class="ms-cap"><div class="ms-stage">图像 #${idx + 1}</div><code>${esc(it.ref)}</code></div>
          </div>
        `).join("")}
      </div>
    ` : "";
    return `
      <div class="card">
        <h2>
          <span>工具调用：<code>${esc(c.name)}</code></span>
          <span>
            <span class="pill ${statusCls}">${esc(c.status)}</span>
            <span class="pill">${esc(c.duration_ms ?? "-")}ms</span>
          </span>
        </h2>
        <h3>System Two 下发参数</h3>
        <pre>${esc(JSON.stringify(c.arguments, null, 2))}</pre>
        ${c.result_text ? `<h3>工具返回给 System Two 的文本结果</h3><pre>${esc(c.result_text)}</pre>` : ""}
        ${extraGallery}
        ${c.tactical ? renderTacticalBlock(c.tactical) : ""}
      </div>
    `;
  }).join("");

  const problemTagsHtml = (step.problem_tags || []).map(t => `<span class="pill red">${esc(t)}</span>`).join(" ");

  elMain.innerHTML = `
    <div class="task-banner">
      <strong>任务目标：</strong> ${esc(TRACE.task)}
    </div>

    <div class="step-header">
      <div>
        <h2 class="step-title">
          System Two Step ${String(step.step).padStart(2, "0")}
          ${step.is_problem ? '<span class="pill red" style="vertical-align:middle;margin-left:8px;">异常/关注步骤</span>' : '<span class="pill green" style="vertical-align:middle;margin-left:8px;">正常</span>'}
        </h2>
        <div class="meta-pills" style="margin-top:6px;">
          <span class="pill">时间点: t=${step.rel_s}s</span>
          <span class="pill">S2 推理: ${esc(step.duration_ms)}ms</span>
          <span class="pill">Input: ${esc(step.input_tokens)} tok (cache ${esc(step.cached_input_tokens || 0)})</span>
          <span class="pill">Output: ${esc(step.output_tokens)} tok</span>
          ${problemTagsHtml}
        </div>
      </div>
      <div class="nav-btns">
        <button class="btn" id="btn-prev" ${prevStep == null ? "disabled" : ""}>← 上一步</button>
        <button class="btn" id="btn-next" ${nextStep == null ? "disabled" : ""}>下一步 →</button>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>前后画面对比与点击/目标叠加标注</span>
        <span style="font-size:11.5px;color:var(--muted);font-weight:400;">绿框=Jev target_box · 红虚框=popup_close_box · 紫点=S1点击 · 蓝折线=waypoints · 黄点=atomic_tap</span>
      </h2>
      <div class="screen-grid">
        ${beforeBox}
        ${afterBox}
      </div>
    </div>

    ${(step.text || step.thinking) ? `
      <div class="card">
        <h2>System Two 推理与思考</h2>
        ${step.text ? `<pre>${esc(step.text)}</pre>` : ""}
        ${step.thinking ? `<details><summary>展开模型 thinking</summary><pre>${esc(step.thinking)}</pre></details>` : ""}
      </div>
    ` : ""}

    ${renderContextSnapshot(step.context_snapshot)}

    ${callsHtml}
  `;

  const bp = document.getElementById("btn-prev");
  const bn = document.getElementById("btn-next");
  if (bp && prevStep != null) {
    bp.addEventListener("click", () => { selectedStepNum = prevStep; renderSidebar(); renderMain(); });
  }
  if (bn && nextStep != null) {
    bn.addEventListener("click", () => { selectedStepNum = nextStep; renderSidebar(); renderMain(); });
  }
}

tabSteps.addEventListener("click", () => {
  viewTab = "steps";
  syncViewTabs();
  renderMain();
});
tabOverview.addEventListener("click", () => {
  viewTab = "overview";
  syncViewTabs();
  renderMain();
});
btnAll.addEventListener("click", () => {
  filterMode = "all";
  btnAll.classList.add("active");
  btnProb.classList.remove("active-red");
  renderSidebar();
  renderMain();
});
btnProb.addEventListener("click", () => {
  filterMode = "problem";
  btnProb.classList.add("active-red");
  btnAll.classList.remove("active");
  renderSidebar();
  renderMain();
});
searchBox.addEventListener("input", () => {
  searchQuery = searchBox.value;
  renderSidebar();
  renderMain();
});
document.addEventListener("keydown", e => {
  if (document.activeElement === searchBox) return;
  const filtered = getFilteredSteps();
  const idx = filtered.findIndex(s => s.step === selectedStepNum);
  if (e.key === "ArrowDown" || e.key === "ArrowRight") {
    if (idx >= 0 && idx < filtered.length - 1) {
      selectedStepNum = filtered[idx + 1].step;
      renderSidebar();
      renderMain();
    }
  } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
    if (idx > 0) {
      selectedStepNum = filtered[idx - 1].step;
      renderSidebar();
      renderMain();
    }
  }
});

renderHeader();
syncViewTabs();
if (filterMode === "problem") {
  btnProb.classList.add("active-red");
  btnAll.classList.remove("active");
}
if (searchQuery) searchBox.value = searchQuery;
renderSidebar();
renderMain();
</script>
</body>
</html>
"""


def render_trace_inspector_html(
    trace_json_path: Path,
    output_html: Path | None = None,
    *,
    db_path: Path | None = None,
    external_assets: bool = False,
) -> Path:
    """Render an interactive HTML trace inspector for a real autonomous agent trace."""
    trace_json_path = Path(trace_json_path)
    run_dir = trace_json_path.parent
    if db_path is not None:
        db_file = Path(db_path)
    elif (run_dir / "memory.db").exists():
        db_file = run_dir / "memory.db"
    else:
        db_file = run_dir.parent / "memory.db"
    out_path = (
        Path(output_html)
        if output_html is not None
        else trace_json_path.with_name(trace_json_path.stem.replace("_trace", "") + "_inspector.html")
    )
    trace_data = json.loads(trace_json_path.read_text(encoding="utf-8"))
    model = _build_steps_model(
        trace_data,
        run_dir=run_dir,
        db_path=db_file,
        external_assets=external_assets,
        out_dir=out_path.parent,
    )

    safe_json = json.dumps(model, ensure_ascii=False).replace("</", "<\\/")
    page = _HTML_TEMPLATE.replace("__SESSION_ID__", html.escape(model["session_id"])).replace(
        "__TRACE_JSON__", safe_json
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render interactive HTML Trace Inspector for real agent runs.")
    parser.add_argument("target", help="Path to *_trace.json or directory (with --all)")
    parser.add_argument("--all", action="store_true", help="Render all *_trace.json in directory")
    parser.add_argument("--output", default=None, help="Optional output HTML path")
    parser.add_argument("--db", default=None, help="Optional path to memory.db")
    parser.add_argument(
        "--external-assets",
        action="store_true",
        help="Link local blobs/*.jpg via relative URLs instead of base64 embedding (much smaller HTML).",
    )
    args = parser.parse_args()

    target = Path(args.target)
    if args.all and target.is_dir():
        for p in sorted(target.rglob("*_trace.json")):
            out = render_trace_inspector_html(
                p,
                db_path=Path(args.db) if args.db else None,
                external_assets=args.external_assets,
            )
            print(f"[OK] {out}")
    else:
        out = render_trace_inspector_html(
            target,
            output_html=Path(args.output) if args.output else None,
            db_path=Path(args.db) if args.db else None,
            external_assets=args.external_assets,
        )
        print(f"[OK] {out}")


if __name__ == "__main__":
    main()
