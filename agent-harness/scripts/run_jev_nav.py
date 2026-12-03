r"""
Live Jev System One visual navigation runner & offline video probe.

Usage:
  # 1. Offline benchmark on recorded clinic gameplay frames (measures latency, Choice/Noul/Box accuracy):
  python scripts/run_jev_nav.py --mode eval-video --video "D:\ChromeDownload\4 诊所挂机奖励.mp4"

  # 2. Live autonomous virtual-joystick navigation on connected Android device:
  python scripts/run_jev_nav.py --mode live --serial XPL4C19B28007420 \
      --goal "Walk to the ward unlock tile labeled '病房 220 130'" \
      --target "the square floor tile with a bed icon and text '病房 220 130'"
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.nav_controller import NavigationController, NavigationGoal
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.perception.motion import render_compass_overlay


def run_eval_video(video_path: str) -> None:
    """Test Jev v1.14.0 on key frames from the clinic gameplay video (Choice + Noul + Box)."""
    client = JevDecisionClient()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Key timestamps covering: visible golden gift NPC, approaching, reward popup, hallway to 20/20 board
    probes = [
        (11.0, "Walk to the NPC with the glowing gift box icon above his head", "the NPC with the yellow/red gift box icon above his head", ""),
        (12.2, "Walk to the NPC with the glowing gift box icon above his head", "the NPC with the yellow/red gift box icon above his head", ""),
        (15.2, "Walk to the NPC with the glowing gift box icon above his head", "the NPC with the yellow/red gift box icon above his head", ""),
        (18.0, "Walk south through the corridor toward the lower recruitment board", "the wooden recruitment board showing 20/20", "Walk south down the hallway past the green-leaf counter table"),
        (20.5, "Walk to the wooden recruitment board showing 20/20", "the wooden recruitment board showing 20/20", "Walk south down the hallway"),
        (22.8, "Walk to the wooden recruitment board showing 20/20", "the wooden recruitment board showing 20/20", ""),
    ]

    latencies: list[int] = []
    out_dir = ROOT / "runs" / "jev_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []

    print(f"[INFO] Probing Jev ({client.model}) on {len(probes)} real clinic frames...\n")
    for t_s, goal, target, hint in probes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_s * fps)))
        ok, bgr = cap.read()
        if not ok:
            continue
        jpg = render_compass_overlay(bgr, resize_width=450, jpeg_quality=75)
        dec = client.decide_navigation_sync(
            image_bytes=jpg,
            image_format="jpg",
            goal=goal,
            target_description=target,
            offscreen_hint=hint,
            include_box=True,
        )
        latencies.append(dec.decide_ms)
        box_str = (
            f"({dec.target_box.left:.2f},{dec.target_box.top:.2f})-({dec.target_box.right:.2f},{dec.target_box.bottom:.2f}) c={dec.target_box.confidence:.2f}"
            if dec.target_box
            else "None"
        )
        print(
            f"t={t_s:4.1f}s | {dec.decide_ms:4d}ms | dir={dec.direction:8s} (c={dec.direction_confidence:.2f}) "
            f"| vis={dec.target_visible_prob:.2f} reach={dec.reached_target_prob:.2f} pop={dec.popup_blocking_prob:.2f} "
            f"| box={box_str}"
        )

        # Render visualization tile with Jev Box drawn in cyan
        vis = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        vh, vw = vis.shape[:2]
        if dec.target_box and dec.target_visible_prob >= 0.5:
            x1, y1 = int(dec.target_box.left * vw), int(dec.target_box.top * vh)
            x2, y2 = int(dec.target_box.right * vw), int(dec.target_box.bottom * vh)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 3)
        cv2.rectangle(vis, (0, 0), (vw, 48), (15, 15, 15), -1)
        cv2.putText(
            vis,
            f"t={t_s:.1f}s {dec.direction} ({dec.direction_confidence:.2f}) {dec.decide_ms}ms",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 255, 120),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"vis={dec.target_visible_prob:.2f} reach={dec.reached_target_prob:.2f} pop={dec.popup_blocking_prob:.2f}",
            (8, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 230, 80),
            1,
            cv2.LINE_AA,
        )
        tiles.append(cv2.resize(vis, (270, 480), interpolation=cv2.INTER_AREA))

    cap.release()
    if latencies:
        print(
            f"\n[SUMMARY] calls={len(latencies)} | "
            f"p50={int(statistics.median(latencies))}ms | "
            f"avg={int(sum(latencies)/len(latencies))}ms | "
            f"max={max(latencies)}ms"
        )
    if tiles:
        sheet = np.hstack(tiles)
        out_path = out_dir / "jev_clinic_probes.jpg"
        cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f"[OK] Saved probe visualization -> {out_path}")


async def run_live_navigation(
    *,
    serial: str | None,
    goal: str,
    target: str,
    offscreen_hint: str,
    max_steps: int,
    timeout_s: float,
) -> None:
    jev = JevDecisionClient()
    out_dir = ROOT / "runs" / "jev_live_nav"
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshots: list[tuple[str, np.ndarray]] = []

    with ScrcpyClient(serial=serial, max_size=1080, max_fps=30) as scrcpy:
        print(f"[OK] Connected {scrcpy.device_name} ({scrcpy.screen_width}x{scrcpy.screen_height})")
        await asyncio.sleep(0.35)
        f0 = scrcpy.get_latest_frame(copy=True)
        if f0 is not None:
            snapshots.append(("start", f0.bgr))

        nav_goal = NavigationGoal(
            goal=goal,
            target_description=target,
            offscreen_hint=offscreen_hint,
        )
        controller = NavigationController(
            scrcpy_client=scrcpy,
            jev_client=jev,
            nav_goal=nav_goal,
        )
        tracer = EventTracer()
        cancel = CancellationToken()
        controller.start_background_guard()
        try:
            result = await run_subloop(
                controller,
                tracer=tracer,
                parent_span_id=None,
                cancel=cancel,
                max_steps=max_steps,
                timeout_seconds=timeout_s,
            )
        finally:
            await controller.stop_background_guard()

        f_end = scrcpy.get_latest_frame(copy=True)
        if f_end is not None:
            snapshots.append((f"end_{result.status}", f_end.bgr))

        print(f"\n=== LIVE NAV RESULT ===")
        print(f"status={result.status} | steps={result.steps} | duration={result.duration_ms}ms | reason={result.reason}")
        for t in controller.telemetry:
            ang = f"{t.angle_deg:5.1f}deg" if t.angle_deg is not None else "  None "
            dist = f"{t.box_dist:.3f}" if t.box_dist is not None else " None"
            print(
                f"  step={t.step:2d} | {t.decide_ms:4d}ms | {t.direction:8s} {ang} str={t.strength:.2f} "
                f"| vis={t.target_visible_prob:.2f} reach={t.reached_prob:.2f} pop={t.popup_prob:.2f} "
                f"| dist={dist} moved={str(t.movement_detected):5s} | {t.status} ({t.reason})"
            )

        if snapshots:
            tiles = []
            for label, img in snapshots:
                small = cv2.resize(img, (270, 588), interpolation=cv2.INTER_AREA)
                cv2.rectangle(small, (0, 0), (270, 32), (15, 15, 15), -1)
                cv2.putText(small, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 255, 120), 2, cv2.LINE_AA)
                tiles.append(small)
            sheet_path = out_dir / "live_nav_before_after.jpg"
            cv2.imwrite(str(sheet_path), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            print(f"[OK] Saved before/after visual -> {sheet_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jev System One visual navigation evaluator & live runner")
    parser.add_argument("--mode", choices=["eval-video", "live"], default="eval-video")
    parser.add_argument("--video", default=r"D:\ChromeDownload\4 诊所挂机奖励.mp4")
    parser.add_argument("--serial", default="XPL4C19B28007420")
    parser.add_argument("--goal", default="Walk to the wooden stack of coins on the left floor")
    parser.add_argument("--target", default="the pile of brown coins lying on the clinic floor")
    parser.add_argument("--hint", default="")
    parser.add_argument("--max-steps", type=int, default=14)
    parser.add_argument("--timeout", type=float, default=18.0)
    args = parser.parse_args()

    if args.mode == "eval-video":
        run_eval_video(args.video)
    else:
        asyncio.run(
            run_live_navigation(
                serial=args.serial,
                goal=args.goal,
                target=args.target,
                offscreen_hint=args.hint,
                max_steps=args.max_steps,
                timeout_s=args.timeout,
            )
        )


if __name__ == "__main__":
    main()
