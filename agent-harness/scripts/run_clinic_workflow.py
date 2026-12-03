r"""
End-to-end Dual-Controller (GUI + Navigation) workflow runner & trace exporter.

Usage:
  # 1. Offline verify Jev GUI grounding on key menu/popup frames from the clinic gameplay video:
  python scripts/run_clinic_workflow.py --mode eval-gui-video --video "D:\ChromeDownload\4 诊所挂机奖励.mp4"

  # 2. Live end-to-end task on connected Android device (clinic collect -> return to town -> re-enter):
  python scripts/run_clinic_workflow.py --mode live-clinic-loop --serial XPL4C19B28007420
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from domains.game.controller.gui_controller import encode_frame_jpeg
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.workflows.orchestrator import (
    GameTaskOrchestrator,
    TaskStage,
    build_clinic_roundtrip_stages,
)


def run_eval_gui_video(video_path: str) -> None:
    """Verify Jev GUI Choice + Noul + Box grounding across menu, list, popup, and return-to-town frames."""
    jev = JevDecisionClient()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    probes = [
        (
            5.0,
            "Click the blue right-arrow button on the '诊所挂机奖励' row in the left shortcut panel",
            "the blue square arrow button to the right of '诊所挂机奖励'",
            "The indoor clinic scene or offline income popup is open",
        ),
        (
            8.0,
            "Claim the offline income reward by clicking the yellow '领取' button",
            "the yellow button labeled '领取' at the bottom of the '离线收入' popup",
            "The '离线收入' popup is closed and the indoor clinic floor is visible",
        ),
        (
            15.2,
            "Dismiss the '恭喜获得' reward overlay by tapping the lower continue area",
            "the '点击屏幕继续' area at the bottom of the reward overlay",
            "The reward overlay is closed and the clinic floor is visible",
        ),
        (
            26.0,
            "Leave the clinic and return to the outdoor town map by tapping '回城'",
            "the bottom-right house icon button labeled '回城'",
            "The outdoor town map is visible",
        ),
    ]

    out_dir = ROOT / "runs" / "jev_gui_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []

    print(f"[INFO] Evaluating Jev GUI Grounding ({jev.model}) on {len(probes)} real clinic frames...\n")
    for t_s, obj, target, done_crit in probes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_s * fps)))
        ok, bgr = cap.read()
        if not ok:
            continue
        jpg = encode_frame_jpeg(bgr, resize_width=480, jpeg_quality=80)
        dec = jev.decide_gui_sync(
            image_bytes=jpg,
            image_format="jpg",
            objective=obj,
            target_description=target,
            completion_criteria=done_crit,
        )
        tbox = dec.target_box
        pbox = dec.popup_close_box
        print(
            f"t={t_s:4.1f}s | {dec.decide_ms:4d}ms | act={dec.action:13s} (c={dec.action_confidence:.2f}) "
            f"| done={dec.goal_completed_prob:.2f} vis={dec.target_visible_prob:.2f} pop={dec.popup_blocking_prob:.2f} "
            f"| tbox={f'({tbox.center[0]:.2f},{tbox.center[1]:.2f}) c={tbox.confidence:.2f}' if tbox else 'None'} "
            f"| pbox={f'({pbox.center[0]:.2f},{pbox.center[1]:.2f}) c={pbox.confidence:.2f}' if pbox else 'None'}"
        )

        vis = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        vh, vw = vis.shape[:2]
        if tbox and tbox.confidence >= 0.30:
            cv2.rectangle(
                vis,
                (int(tbox.left * vw), int(tbox.top * vh)),
                (int(tbox.right * vw), int(tbox.bottom * vh)),
                (80, 255, 80),
                3,
            )
        if pbox and dec.popup_blocking_prob >= 0.60 and pbox.confidence >= 0.30:
            cv2.rectangle(
                vis,
                (int(pbox.left * vw), int(pbox.top * vh)),
                (int(pbox.right * vw), int(pbox.bottom * vh)),
                (0, 220, 255),
                3,
            )
        cv2.rectangle(vis, (0, 0), (vw, 48), (15, 15, 15), -1)
        cv2.putText(
            vis,
            f"t={t_s:.1f}s {dec.action} ({dec.action_confidence:.2f}) {dec.decide_ms}ms",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 255, 120),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"done={dec.goal_completed_prob:.2f} vis={dec.target_visible_prob:.2f} pop={dec.popup_blocking_prob:.2f}",
            (8, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 230, 80),
            1,
            cv2.LINE_AA,
        )
        tiles.append(cv2.resize(vis, (270, 480), interpolation=cv2.INTER_AREA))

    cap.release()
    if tiles:
        out_path = out_dir / "jev_gui_probes.jpg"
        cv2.imwrite(str(out_path), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f"\n[OK] Saved GUI probe sheet -> {out_path}")


async def run_live_clinic_loop(serial: str, collect_steps: int) -> None:
    jev = JevDecisionClient()
    out_dir = ROOT / "runs" / "clinic_e2e"
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshots: list[tuple[str, np.ndarray]] = []

    with ScrcpyClient(serial=serial, max_size=1080, max_fps=30) as scrcpy:
        print(f"[OK] Connected {scrcpy.device_name} ({scrcpy.screen_width}x{scrcpy.screen_height})")
        await asyncio.sleep(0.35)
        f0 = scrcpy.get_latest_frame(copy=True)
        if f0 is not None:
            snapshots.append(("0_initial", f0.bgr))

        orch = GameTaskOrchestrator(scrcpy_client=scrcpy, jev_client=jev)

        # System Two initial scene probe to route cleanly
        probs, probe_ms = await orch.probe_scene(
            {
                "in_clinic": "Is the player character currently inside the indoor clinic with gray stone tiles and patient beds/counters?",
                "in_town": "Is the screen currently showing the outdoor town overworld map with multiple wooden buildings/trees?",
                "has_popup": "Is a modal popup or reward overlay currently covering the screen?",
            }
        )
        print(
            f"[S2 PROBE] {probe_ms}ms | in_clinic={probs['in_clinic']:.2f} "
            f"in_town={probs['in_town']:.2f} has_popup={probs['has_popup']:.2f}"
        )

        stages = build_clinic_roundtrip_stages(collect_steps=collect_steps)
        if probs["in_town"] >= 0.65 and probs["in_clinic"] < 0.50:
            # Already in town: clear any town dialog first (index 0), then enter clinic (index 1)
            stages.insert(
                1,
                TaskStage(
                    name="enter_clinic_from_town",
                    controller="gui",
                    args={
                        "objective": "Enter the clinic building from the outdoor town map by tapping the white house/medical-cross bubble icon on the large central building",
                        "target_description": "the white speech bubble icon showing a house with a medical cross on the central red-roofed building (or the central red-roofed building '教堂')",
                        "completion_criteria": "The indoor clinic scene (gray stone tiles, patient beds, or reception desk) or the '离线收入' offline income popup is visible",
                        "allowed_actions": ["click_target", "dismiss_popup", "wait", "done", "escalate"],
                        "max_steps": 6,
                        "timeout_seconds": 18.0,
                    },
                ),
            )
            # Also clear any offline-income modal right after entering clinic
            stages.insert(
                2,
                TaskStage(
                    name="dismiss_clinic_modal",
                    controller="gui",
                    optional=True,
                    args={
                        "objective": "Dismiss any offline income ('离线收入') or reward popup after entering the clinic",
                        "target_description": "the yellow '领取' claim button, '确定' button, or '点击继续' area",
                        "completion_criteria": "Normal indoor clinic floor is visible with no blocking modal popup",
                        "allowed_actions": ["dismiss_popup", "click_target", "done", "wait"],
                        "max_steps": 3,
                        "timeout_seconds": 10.0,
                    },
                ),
            )

        def _on_stage(outcome: Any) -> None:
            fr = scrcpy.get_latest_frame(copy=True)
            if fr is not None:
                snapshots.append((f"{outcome.stage_name}_{outcome.status}", fr.bgr))
            print(
                f"  [STAGE] {outcome.stage_name:22s} ({outcome.controller:3s}) -> "
                f"ok={str(outcome.ok):5s} status={outcome.status:10s} steps={outcome.steps:2d} "
                f"rec={outcome.recoveries} {outcome.duration_ms:5d}ms | {outcome.reason}"
            )

        report = await orch.run_stages(
            "clinic_collect_and_return_town",
            stages,
            timeout_seconds=75.0,
            on_stage_done=_on_stage,
        )

        print(
            f"\n=== E2E REPORT ===\n"
            f"task={report.task_name} | ok={report.ok} | duration={report.duration_ms}ms | events={report.events_count}"
        )

        # Save JSON trace for post-mortem inspection
        trace_path = out_dir / "clinic_e2e_trace.json"
        trace_path.write_text(
            json.dumps(
                {
                    "task": report.task_name,
                    "ok": report.ok,
                    "duration_ms": report.duration_ms,
                    "stages": [s.__dict__ for s in report.stages],
                    "events": [e.model_dump() for e in orch.tracer.events],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[OK] Saved trace -> {trace_path}")

        if snapshots:
            tiles = []
            for label, img in snapshots:
                small = cv2.resize(img, (240, 522), interpolation=cv2.INTER_AREA)
                cv2.rectangle(small, (0, 0), (240, 28), (15, 15, 15), -1)
                cv2.putText(
                    small, label[:22], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 1, cv2.LINE_AA
                )
                tiles.append(small)
            sheet_path = out_dir / "clinic_e2e_sheet.jpg"
            cv2.imwrite(str(sheet_path), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            print(f"[OK] Saved E2E stage sheet -> {sheet_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-controller (GUI + Navigation) clinic workflow runner")
    parser.add_argument("--mode", choices=["eval-gui-video", "live-clinic-loop"], default="eval-gui-video")
    parser.add_argument("--video", default=r"D:\ChromeDownload\4 诊所挂机奖励.mp4")
    parser.add_argument("--serial", default="XPL4C19B28007420")
    parser.add_argument("--collect-steps", type=int, default=6)
    args = parser.parse_args()

    if args.mode == "eval-gui-video":
        run_eval_gui_video(args.video)
    else:
        asyncio.run(run_live_clinic_loop(args.serial, args.collect_steps))


if __name__ == "__main__":
    main()
