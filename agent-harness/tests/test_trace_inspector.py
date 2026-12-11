from __future__ import annotations

import json
from pathlib import Path

from evals.trace_inspector import extract_trajectory, render_trace_inspector_html


def test_extract_and_render_trajectory_with_dx_dy_and_angle_fallback(tmp_path: Path) -> None:
    trace = {
        "session_id": "sess_test_traj",
        "task": "Collect clinic coins and inspect board",
        "status": "completed",
        "steps": 2,
        "budget": {"elapsed_seconds": 12.5},
        "events": [
            {
                "trace_id": "tr_1",
                "span_id": "sp_root",
                "parent_span_id": None,
                "ts": 1000,
                "type": "task.started",
                "payload": {},
            },
            {
                "trace_id": "tr_1",
                "span_id": "sp_m1",
                "parent_span_id": "sp_root",
                "ts": 3500,
                "type": "model.completed",
                "payload": {
                    "step": 1,
                    "model": "deepseek-v4-flash",
                    "duration_ms": 2500,
                    "input_tokens": 1200,
                    "cached_input_tokens": 900,
                    "output_tokens": 80,
                    "stop_reason": "tool_use",
                    "thinking": "Doorway is to the east at x=0.70.",
                    "text": "先向东走出病房门洞进入主走廊。",
                    "context_snapshot": {
                        "scene": "clinic_indoor",
                        "active_segment_start_event_idx": 0,
                        "plan": [{"id": "step_1", "title": "Collect coins", "status": "in_progress", "notes": ""}],
                        "milestones": [
                            {
                                "milestone_id": 1,
                                "trigger": "initial",
                                "scene": "clinic_indoor",
                                "stage": "initial_observe",
                                "summary": "Initial clinic view",
                                "s2_observation": "Corridor east",
                                "screenshot_ref": "blobs/nonexistent.jpg",
                            }
                        ],
                        "lower_kept_refs": [],
                        "guardrail_warning": "",
                    },
                    "tool_calls": ["run_navigation_controller"],
                    "tool_call_details": [
                        {
                            "id": "tc_1",
                            "name": "run_navigation_controller",
                            "arguments": {"mode": "walk_to_point", "target_x_norm": 0.70, "target_y_norm": 0.50},
                        }
                    ],
                },
            },
            {
                "trace_id": "tr_1",
                "span_id": "sp_wp1",
                "parent_span_id": "sp_root",
                "ts": 3600,
                "type": "subloop.waypoint_walk_controller.started",
                "payload": {"controller": "waypoint_walk_controller", "goal": "Walk East to corridor"},
            },
            {
                "trace_id": "tr_1",
                "span_id": "sp_ev1",
                "parent_span_id": "sp_wp1",
                "ts": 3700,
                "type": "subloop.step",
                "payload": {
                    "controller": "waypoint_walk_controller",
                    "step": 1,
                    "status": "continue",
                    "action": "walk(90deg)",
                    "reason": "rem=60px",
                    "metadata": {
                        "angle_deg": 90.0,
                        "dx_px": 24.0,
                        "dy_px": 2.0,
                        "disp_px": 24.1,
                        "traveled_px": 24.0,
                        "remaining_px": 60.0,
                        "box_dist": None,
                    },
                },
            },
            {
                "trace_id": "tr_1",
                "span_id": "sp_ev2",
                "parent_span_id": "sp_wp1",
                "ts": 3800,
                "type": "subloop.step",
                "payload": {
                    "controller": "waypoint_walk_controller",
                    "step": 2,
                    "status": "done",
                    "action": "waypoint_done",
                    "reason": "waypoint_reached",
                    "metadata": {
                        "angle_deg": 90.0,
                        "dx_px": 30.0,
                        "dy_px": -1.0,
                        "disp_px": 30.0,
                        "traveled_px": 54.0,
                        "box_dist": None,
                    },
                },
            },
            {
                "trace_id": "tr_1",
                "span_id": "sp_wp1",
                "parent_span_id": "sp_root",
                "ts": 3850,
                "type": "subloop.waypoint_walk_controller.completed",
                "payload": {
                    "controller": "waypoint_walk_controller",
                    "status": "success",
                    "steps": 2,
                    "duration_ms": 250,
                },
            },
            # Second segment using semantic NavigationController (with box_dist & angle fallback)
            {
                "trace_id": "tr_1",
                "span_id": "sp_nav2",
                "parent_span_id": "sp_root",
                "ts": 4200,
                "type": "subloop.navigation_controller.started",
                "payload": {"controller": "navigation_controller", "goal": "Approach treasure NPC"},
            },
            {
                "trace_id": "tr_1",
                "span_id": "sp_ev3",
                "parent_span_id": "sp_nav2",
                "ts": 4700,
                "type": "subloop.step",
                "payload": {
                    "controller": "navigation_controller",
                    "step": 1,
                    "status": "continue",
                    "action": "move_S",
                    "reason": "choice(move_S)/cautious",
                    "metadata": {
                        "angle_deg": 180.0,
                        "chunk_disp_px": 35.0,
                        "box_dist": 0.142,
                        "blocked": [],
                    },
                },
            },
            {
                "trace_id": "tr_1",
                "span_id": "sp_nav2",
                "parent_span_id": "sp_root",
                "ts": 4900,
                "type": "subloop.navigation_controller.completed",
                "payload": {
                    "controller": "navigation_controller",
                    "status": "success",
                    "steps": 1,
                    "duration_ms": 700,
                },
            },
        ],
    }

    segments, wall_rows = extract_trajectory(trace)
    assert len(segments) == 2
    assert len(wall_rows) == 1
    # Segment 1 integrated (24+30=54, 2-1=1)
    assert abs(segments[0].points[-1].x - 54.0) < 0.1
    assert abs(segments[0].points[-1].y - 1.0) < 0.1
    # Segment 2 moved South (180 deg) by 35px -> y increases by +35
    assert abs(segments[1].points[-1].x - 54.0) < 0.1
    assert abs(segments[1].points[-1].y - 36.0) < 0.1
    assert segments[1].points[-1].box_dist == 0.142

    src = tmp_path / "sess_test_traj_trace.json"
    src.write_text(json.dumps(trace), encoding="utf-8")
    out = render_trace_inspector_html(src)
    assert out.exists()
    html_text = out.read_text(encoding="utf-8")
    assert "<polyline" in html_text
    assert "START" in html_text and "END" in html_text
    assert "0.142" in html_text
    assert "Doorway is to the east at x=0.70." in html_text
    assert "先向东走出病房门洞进入主走廊。" in html_text
    assert "target_x_norm" in html_text
    assert "Initial clinic view" in html_text
    assert "Collect coins" in html_text


def test_trace_inspector_external_assets_mode_links_relative_blobs(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    img_path = blobs / "frame1.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0fakejpg")

    trace = {
        "session_id": "sess_ext_test",
        "task": "External asset link test",
        "status": "completed",
        "steps": 1,
        "budget": {"elapsed_seconds": 1.0},
        "events": [
            {
                "trace_id": "tr_ext",
                "span_id": "sp_m1",
                "parent_span_id": None,
                "ts": 1000,
                "type": "model.completed",
                "payload": {
                    "step": 1,
                    "model": "test-model",
                    "duration_ms": 100,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "tool_call_details": [
                        {"id": "tc_1", "name": "tap_ui", "arguments": {"x_norm": 0.5, "y_norm": 0.5}}
                    ],
                },
            },
            {
                "trace_id": "tr_ext",
                "span_id": "sp_t1",
                "parent_span_id": None,
                "ts": 1100,
                "type": "tool.completed",
                "payload": {"tool": "tap_ui", "tool_call_id": "tc_1", "status": "success", "duration_ms": 50},
            },
        ],
    }
    import sqlite3

    db_path = tmp_path / "memory.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, domain TEXT, task TEXT, status TEXT, step INTEGER, payload_json TEXT, created_ms INTEGER, updated_ms INTEGER)"
    )
    sess_payload = {
        "events": [
            {
                "kind": "tool_result",
                "ts": 1100,
                "message": {
                    "tool_call_id": "tc_1",
                    "parts": [{"type": "text", "text": "Tapped"}, {"type": "image_ref", "image_ref": "blobs/frame1.jpg"}],
                },
            }
        ]
    }
    conn.execute(
        "INSERT INTO sessions VALUES (?, 'game_live', 't', 'completed', 1, ?, 1, 1)",
        ("sess_ext_test", json.dumps(sess_payload)),
    )
    conn.commit()
    conn.close()

    src = tmp_path / "sess_ext_test_trace.json"
    src.write_text(json.dumps(trace), encoding="utf-8")
    out = render_trace_inspector_html(src, db_path=db_path, external_assets=True)
    html_text = out.read_text(encoding="utf-8")
    assert '"after_img_uri": "blobs/frame1.jpg"' in html_text
    assert "data:image/jpeg;base64," not in html_text
