"""
Interactive Trajectory & Wall-Clock HTML Visualizer for AIGamer Autonomous Traces.

Reads a `*_trace.json` produced by `run_autonomous_agent.py` (containing `subloop.step`
events with `angle_deg`, `dx_px`, `dy_px`, `disp_px`, `traveled_px`, `box_dist`, etc.),
integrates the full 2D polyline trajectory in world-pixel coordinates, and generates a
self-contained HTML dashboard with:
  1. Interactive SVG 2D Polyline Trajectory Map (color-coded by navigation segment, with
     start/end pins, wall-block red markers, popup-interrupt badges, and step hover tooltips)
  2. Synchronized Time-Series Charts (step displacement `disp_px`, heading `angle_deg`,
     and `box_dist` / remaining distance)
  3. Wall-Clock Breakdown Table (System Two vs System One per step)
  4. Per-Step SubLoop Telemetry Inspector

Usage:
  python evals/trajectory_viewer.py runs/autonomous_s2/sess_cc84fd7959_trace.json
"""

from __future__ import annotations

import argparse
import html
import json
import math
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
            # Backfill tool arguments onto the most recent S2 row when reading legacy traces without tool_call_details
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
                # Anchor start point of this segment at current integrated world position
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

            # Prefer explicit (dx_px, dy_px) from optical flow; fall back to delta traveled_px along angle_deg
            dx = meta.get("dx_px")
            dy = meta.get("dy_px")
            disp = meta.get("disp_px")
            if disp is None:
                disp = meta.get("chunk_disp_px")

            if dx is not None and dy is not None:
                dx_f, dy_f = float(dx), float(dy)
                step_disp = float(disp) if disp is not None else math.hypot(dx_f, dy_f)
            else:
                # Reconstruct incremental displacement from cumulative traveled_px or chunk_disp_px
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


def _build_trajectory_svg(segments: list[TrajectorySegment], width: int = 760, height: int = 480) -> str:
    all_pts = [pt for seg in segments for pt in seg.points]
    if not all_pts:
        return (
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            'style="background:#0f172a;border-radius:10px">'
            '<text x="50%" y="50%" text-anchor="middle" fill="#94a3b8" font-size="15">'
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

    # Background grid
    grid_lines: list[str] = []
    step_px = 50.0 if max(span_x, span_y) <= 400 else 100.0
    gx0 = math.floor(min_x / step_px) * step_px
    gx = gx0
    while gx <= max_x + step_px:
        sx, _ = to_svg(gx, cy_data)
        if 20 <= sx <= width - 20:
            grid_lines.append(f'<line x1="{sx:.1f}" y1="20" x2="{sx:.1f}" y2="{height - 20}" stroke="#1e293b" stroke-width="1"/>')
            grid_lines.append(f'<text x="{sx:.1f}" y="{height - 6}" text-anchor="middle" fill="#64748b" font-size="10">{int(gx)}px</text>')
        gx += step_px

    gy0 = math.floor(min_y / step_px) * step_px
    gy = gy0
    while gy <= max_y + step_px:
        _, sy = to_svg(cx_data, gy)
        if 20 <= sy <= height - 20:
            grid_lines.append(f'<line x1="20" y1="{sy:.1f}" x2="{width - 20}" y2="{sy:.1f}" stroke="#1e293b" stroke-width="1"/>')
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

        # Label segment midpoint
        mid_sx, mid_sy = coords[len(coords) // 2]
        markers_svg.append(
            f'<g><rect x="{mid_sx - 13:.1f}" y="{mid_sy - 19:.1f}" width="26" height="15" rx="4" fill="{color}"/>'
            f'<text x="{mid_sx:.1f}" y="{mid_sy - 8:.1f}" text-anchor="middle" fill="#fff" font-size="10" font-weight="700">#{seg.segment_id}</text></g>'
        )

        # Step dots + special markers for blocked / popup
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

    # Global START & END pins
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

    # Compass rose in top-right corner
    compass = (
        f'<g transform="translate({width - 42}, 42)">'
        '<circle r="20" fill="#1e293b" stroke="#475569" stroke-width="1"/>'
        '<text x="0" y="-9" text-anchor="middle" fill="#94a3b8" font-size="9" font-weight="700">N 0°</text>'
        '<text x="0" y="15" text-anchor="middle" fill="#64748b" font-size="8">S</text>'
        '<text x="12" y="3" text-anchor="middle" fill="#64748b" font-size="8">E</text>'
        '<text x="-12" y="3" text-anchor="middle" fill="#64748b" font-size="8">W</text>'
        "</g>"
    )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        'style="background:#0f172a;border-radius:10px;display:block">'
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
    height: int = 120,
) -> str:
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    if not valid:
        return (
            f'<div class="chart-card"><div class="chart-head"><b>{html.escape(label)}</b><span>N/A</span></div>'
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="background:#0f172a;border-radius:8px">'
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
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="background:#0f172a;border-radius:8px">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(coords)}"/>'
        "</svg></div>"
    )


def render_trajectory_html(trace_json_path: Path | str, output_html: Path | str | None = None) -> Path:
    """Render a standalone interactive Trajectory & Wall-Clock HTML report from a Trace JSON file."""
    src = Path(trace_json_path)
    data = json.loads(src.read_text(encoding="utf-8"))
    out = Path(output_html) if output_html is not None else src.with_name(src.stem + "_trajectory.html")
    out.parent.mkdir(parents=True, exist_ok=True)

    segments, wall_rows = extract_trajectory(data)
    step_pts = [p for seg in segments for p in seg.points if p.step > 0]

    traj_svg = _build_trajectory_svg(segments)
    disp_chart = _build_sparkline_svg(
        [p.disp_px for p in step_pts], label="Step Displacement (disp_px)", unit="px", color="#38bdf8"
    )
    angle_chart = _build_sparkline_svg(
        [p.angle_deg for p in step_pts], label="Heading Angle (angle_deg)", unit="°", color="#a78bfa"
    )
    box_vals: list[float | None] = [
        p.box_dist if p.box_dist is not None else p.remaining_px for p in step_pts
    ]
    has_box = any(p.box_dist is not None for p in step_pts)
    dist_chart = _build_sparkline_svg(
        box_vals,
        label="Target Box Distance (box_dist)" if has_box else "Remaining Waypoint Dist (px)",
        unit="" if has_box else "px",
        color="#34d399",
    )

    budget = data.get("budget") or {}
    total_disp = sum(seg.total_disp_px for seg in segments)
    blocked_cnt = sum(1 for p in step_pts if p.blocked)
    popup_cnt = sum(1 for p in step_pts if p.popup)

    seg_rows_html = []
    for seg in segments:
        color = SEG_COLORS[(seg.segment_id - 1) % len(SEG_COLORS)]
        seg_rows_html.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{color}'></span>#{seg.segment_id}</td>"
            f"<td><code>{html.escape(seg.controller)}</code></td>"
            f"<td><span class='pill {'ok' if seg.status == 'success' else 'warn'}'>{html.escape(seg.status)}</span></td>"
            f"<td>{seg.steps}</td>"
            f"<td>{seg.duration_ms}ms</td>"
            f"<td>{seg.total_disp_px:.1f}px</td>"
            f"<td>{html.escape(seg.goal[:90])}</td>"
            f"</tr>"
        )

    wall_rows_html = []
    s2_cards_html = []
    for row in wall_rows:
        cls = "s2" if row["kind"] == "S2" else ("ok" if row["ok"] else "warn")
        wall_rows_html.append(
            f"<tr>"
            f"<td>+{row['rel_s']:.2f}s</td>"
            f"<td><span class='pill {cls}'>{html.escape(row['kind'])}</span></td>"
            f"<td>{html.escape(row['label'])}</td>"
            f"<td><b>{row['duration_ms']}ms</b></td>"
            f"<td class='muted'>{html.escape(row['detail'][:140])}</td>"
            f"</tr>"
        )
        if row["kind"] == "S2":
            thinking_txt = row.get("thinking") or ""
            full_text = row.get("text") or ""
            tc_list = row.get("tool_call_details") or row.get("_fallback_calls") or []
            blocks: list[str] = []
            if thinking_txt:
                blocks.append(
                    "<div class='s2-sub'><div class='s2-sub-title'>Thinking（原生思考链）</div>"
                    f"<pre class='s2-pre think'>{html.escape(thinking_txt)}</pre></div>"
                )
            if full_text:
                blocks.append(
                    "<div class='s2-sub'><div class='s2-sub-title'>Model Output（模型输出 / 决策理由）</div>"
                    f"<pre class='s2-pre'>{html.escape(full_text)}</pre></div>"
                )
            if tc_list:
                tc_json = json.dumps(tc_list, ensure_ascii=False, indent=2)
                blocks.append(
                    "<div class='s2-sub'><div class='s2-sub-title'>Tool Calls &amp; Arguments（工具调用参数）</div>"
                    f"<pre class='s2-pre code'>{html.escape(tc_json)}</pre></div>"
                )
            if not blocks:
                blocks.append("<div class='muted'>本轮无可见文本或工具调用参数记录。</div>")
            preview_txt = (full_text or thinking_txt).replace("\n", " ")[:90]
            preview_span = f" · <span class='muted'>{html.escape(preview_txt)}</span>" if preview_txt else ""
            s2_cards_html.append(
                f"<details class='s2-card' open>"
                f"<summary><span class='pill s2'>S2 Step {html.escape(str(row.get('step', '?')))}</span> "
                f"<b>+{row['rel_s']:.2f}s</b> · {row['duration_ms']}ms · "
                f"<span class='muted'>{html.escape(row['detail'][:110])}</span>{preview_span}</summary>"
                f"<div class='s2-body'>{''.join(blocks)}</div>"
                f"</details>"
            )

    step_rows_html = []
    for p in step_pts[:180]:
        step_rows_html.append(
            f"<tr>"
            f"<td>#{p.segment_id}.{p.step}</td>"
            f"<td>+{p.rel_s:.2f}s</td>"
            f"<td><code>{html.escape(p.action)}</code></td>"
            f"<td>{p.angle_deg if p.angle_deg is not None else '-'}</td>"
            f"<td>({p.dx:+.1f}, {p.dy:+.1f})</td>"
            f"<td>{p.disp_px:.1f}px</td>"
            f"<td>{p.box_dist if p.box_dist is not None else (f'{p.remaining_px:.0f}px' if p.remaining_px is not None else '-')}</td>"
            f"<td>({p.x:.0f}, {p.y:.0f})</td>"
            f"<td class='muted'>{html.escape(p.reason[:70])}</td>"
            f"</tr>"
        )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AIGamer Trajectory Viewer · {html.escape(str(data.get('session_id', src.stem)))}</title>
<style>
:root{{--bg:#f4f7fb;--card:#fff;--ink:#162334;--muted:#5e6f84;--line:#dbe3ee;--blue:#245b91;--green:#246a4f;--amber:#9a6700;--red:#a83333}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif}}
.wrap{{max-width:1200px;margin:0 auto;padding:24px 20px 60px;display:grid;gap:18px}}
header,section{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 24px}}
h1{{margin:0 0 6px;font-size:21px}}
h2{{margin:0 0 12px;font-size:17px}}
.meta{{font-size:13px;color:var(--muted)}}
.kpis{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin-top:14px}}
.kpi{{background:#f8fafc;border:1px solid var(--line);border-radius:10px;padding:10px 12px}}
.kpi b{{display:block;font-size:18px;color:var(--blue)}}
.kpi span{{font-size:12px;color:var(--muted)}}
.charts{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}
.chart-card{{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:#fafbfd}}
.chart-head{{display:flex;justify-content:space-between;font-size:12px;margin-bottom:6px;color:var(--muted)}}
.chart-head b{{color:var(--ink)}}
.legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-top:10px}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
th{{text-align:left;background:#f1f5f9;color:#41546b;padding:8px 10px;border-bottom:1px solid var(--line)}}
td{{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}}
.muted{{color:var(--muted)}}
.pill{{display:inline-block;padding:1px 7px;border-radius:999px;font:700 11px Consolas,monospace}}
.pill.ok{{background:#e6f4ed;color:var(--green)}}
.pill.warn{{background:#fef3c7;color:var(--amber)}}
.pill.s2{{background:#ede9fe;color:#6d28d9}}
code{{font:12px Consolas,monospace;background:#edf3f9;color:var(--blue);padding:1px 5px;border-radius:4px}}
.scroll{{max-height:360px;overflow:auto}}
.s2-list{{display:grid;gap:10px}}
.s2-card{{border:1px solid var(--line);border-radius:10px;background:#fafbfd;padding:10px 14px}}
.s2-card summary{{cursor:pointer;font-size:13px;line-height:1.5;list-style:none}}
.s2-card summary::-webkit-details-marker{{display:none}}
.s2-body{{margin-top:10px;display:grid;gap:8px}}
.s2-sub-title{{font-size:11.5px;font-weight:700;color:#41546b;margin-bottom:4px}}
.s2-pre{{margin:0;white-space:pre-wrap;word-break:break-word;background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 10px;font:12.5px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif;max-height:260px;overflow:auto}}
.s2-pre.think{{background:#fefce8;border-color:#fde68a;color:#713f12}}
.s2-pre.code{{background:#0f172a;border-color:#1e293b;color:#e2e8f0;font:12px/1.5 Consolas,monospace}}
@media(max-width:900px){{.kpis{{grid-template-columns:repeat(2,1fr)}}.charts{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>AIGamer 轨迹与墙钟可视化报告 · {html.escape(str(data.get('session_id', src.stem)))}</h1>
    <div class="meta">任务：{html.escape(str(data.get('task', '')))}</div>
    <div class="kpis">
      <div class="kpi"><b>{html.escape(str(data.get('status', 'unknown')))}</b><span>最终状态</span></div>
      <div class="kpi"><b>{float(budget.get('elapsed_seconds', 0.0)):.2f}s</b><span>总墙钟耗时 ({data.get('steps', 0)} 轮 S2)</span></div>
      <div class="kpi"><b>{len(segments)} 段 / {len(step_pts)} 步</b><span>导航折线轨迹点数</span></div>
      <div class="kpi"><b>{total_disp:.0f} px</b><span>视觉里程计累计位移</span></div>
      <div class="kpi"><b>{blocked_cnt} 撞墙 / {popup_cnt} 弹窗</b><span>底层急停事件</span></div>
    </div>
  </header>

  <section>
    <h2>1. 二维运动折线轨迹图（2D World-Pixel Polyline · Hover 查看单步遥测）</h2>
    {traj_svg}
    <div class="legend">
      <span><span class="dot" style="background:#22c55e"></span>起点 START</span>
      <span><span class="dot" style="background:#38bdf8"></span>终点 END</span>
      <span><span class="dot" style="background:#ef4444"></span>撞墙急停 (obstacle_blocked / wall_brake)</span>
      <span><span class="dot" style="background:#f59e0b"></span>弹窗急停 (popup)</span>
      <span>不同颜色线段代表不同的导航子任务 Segment（#1, #2, ...）</span>
    </div>
  </section>

  <section>
    <h2>2. 单步运动遥测曲线（disp_px / angle_deg / dist）</h2>
    <div class="charts">{disp_chart}{angle_chart}{dist_chart}</div>
  </section>

  <section>
    <h2>3. 导航分段汇总（Segments）</h2>
    <table>
      <thead><tr><th>分段</th><th>控制器</th><th>状态</th><th>步数</th><th>耗时</th><th>累计位移</th><th>子目标</th></tr></thead>
      <tbody>{''.join(seg_rows_html) or '<tr><td colspan="7" class="muted">无导航分段</td></tr>'}</tbody>
    </table>
  </section>

  <section>
    <h2>4. System Two 完整思考、模型输出与工具参数（Reasoning &amp; Tool Calls）</h2>
    <div class="s2-list">
      {''.join(s2_cards_html) or '<div class="muted">无 System Two 推理记录</div>'}
    </div>
  </section>

  <section>
    <h2>5. System Two 与工具墙钟时间线（Wall-Clock Breakdown）</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>时间点</th><th>层级</th><th>模块 / 工具</th><th>耗时</th><th>详情</th></tr></thead>
        <tbody>{''.join(wall_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>6. 细粒度 SubLoop 单步轨迹明细（前 180 步）</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>步号</th><th>时间</th><th>动作</th><th>角度(°)</th><th>(dx, dy)</th><th>位移</th><th>目标距</th><th>积分位置</th><th>原因</th></tr></thead>
        <tbody>{''.join(step_rows_html) or '<tr><td colspan="9" class="muted">无细粒度 subloop.step 记录</td></tr>'}</tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2D polyline trajectory HTML from an AIGamer trace JSON.")
    parser.add_argument("trace_json", help="Path to *_trace.json")
    parser.add_argument("-o", "--output", default=None, help="Output HTML path (defaults beside trace JSON)")
    args = parser.parse_args()
    out = render_trajectory_html(args.trace_json, args.output)
    print(f"[OK] Rendered trajectory HTML -> {out}")


if __name__ == "__main__":
    main()
