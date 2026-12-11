r"""
Live device verification script for ScrcpyClient + JoystickDriver + MotionStateEstimator.

Usage:
  # 1. Non-intrusive stream & latency benchmark only (touches nothing):
  python scripts/test_device_joystick.py --serial XPL4C19B28007420 --mode benchmark

  # 2. Continuous virtual joystick square-walk calibration (East -> South -> West -> North):
  python scripts/test_device_joystick.py --serial XPL4C19B28007420 --mode square --leg-seconds 1.2

  # 3. Verify MotionStateEstimator & popup interrupt detector on a recorded gameplay video:
  python scripts/test_device_joystick.py --mode replay-video --video path/to/recording.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

from domains.game.env.joystick_driver import JoystickDriver
from domains.game.env.scrcpy_client import ScrcpyClient
from domains.game.perception.motion import MotionStateEstimator, render_compass_overlay


def run_benchmark(serial: str | None) -> None:
    t0 = time.monotonic()
    with ScrcpyClient(serial=serial, max_size=1080, max_fps=30) as client:
        print(
            f"[OK] Connected device={client.device_name!r}, "
            f"stream={client.screen_width}x{client.screen_height}, "
            f"boot={int((time.monotonic() - t0) * 1000)}ms"
        )
        time.sleep(0.4)
        f0 = client.get_latest_frame(copy=False)
        time.sleep(1.0)
        f1 = client.get_latest_frame(copy=False)
        fps = (f1.frame_index - f0.frame_index) if (f0 and f1) else 0
        print(f"[OK] Active decoded stream rate: ~{fps} fps")

        est = MotionStateEstimator()
        read_ms = []
        motion_ms = []
        for _ in range(15):
            ta = time.monotonic()
            fr = client.get_latest_frame(copy=True)
            tb = time.monotonic()
            assert fr is not None
            me, _ = est.update(fr.bgr)
            tc = time.monotonic()
            read_ms.append((tb - ta) * 1000)
            motion_ms.append((tc - tb) * 1000)
            time.sleep(0.05)

        print(
            f"[OK] Frame read avg={sum(read_ms)/len(read_ms):.2f}ms | "
            f"Motion+Popup avg={sum(motion_ms)/len(motion_ms):.2f}ms"
        )


def run_square_walk(serial: str | None, leg_seconds: float, strength: float) -> None:
    legs = [
        ("move_E", 90.0),
        ("move_S", 180.0),
        ("move_W", 270.0),
        ("move_N", 0.0),
    ]
    with ScrcpyClient(serial=serial, max_size=1080, max_fps=30) as client:
        print(
            f"[OK] Connected {client.device_name} ({client.screen_width}x{client.screen_height}). "
            f"Starting continuous joystick square walk ({leg_seconds}s/leg, strength={strength})..."
        )
        joy = JoystickDriver(client, motor_hz=25.0)
        est = MotionStateEstimator()
        joy.start()
        try:
            for name, angle in legs:
                print(f"\n--> Leg {name} ({angle:.0f} deg)")
                leg_end = time.monotonic() + leg_seconds
                while time.monotonic() < leg_end:
                    joy.set_direction(angle, strength=strength, ttl_ms=500)
                    fr = client.get_latest_frame(copy=True)
                    if fr is not None:
                        me, snap = est.update(fr.bgr, active_direction=name, dt_ms=150)
                        print(
                            f"    disp={me.displacement_px:5.2f}px inliers={me.inlier_count:3d} "
                            f"moved={str(me.movement_detected):5s} stuck={snap.consecutive_stuck_count} "
                            f"popup={me.popup_interrupt} {me.popup_reason}"
                        )
                        if me.popup_interrupt:
                            joy.stop()
                            print(f"[INTERRUPT] Modal popup detected ({me.popup_reason}); joystick stopped immediately.")
                            return
                    time.sleep(0.15)

            # Verify TTL watchdog auto-stop by NOT calling joy.stop() and waiting > ttl_ms
            print("\n--> Verifying TTL Watchdog auto-release (waiting 0.7s without refreshing)...")
            time.sleep(0.75)
            print(f"[OK] active={joy.is_active}, watchdog_stops={joy.watchdog_stops}")
        finally:
            joy.shutdown()


def run_replay_video(video_path: str, save_sample_compass: bool = True) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * 0.25)))  # 4 Hz evaluation
    est = MotionStateEstimator()
    idx = 0
    saved = False
    print(f"[INFO] Replaying {video_path} at ~4 Hz (source fps={fps:.1f})")
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t_s = idx / fps
            me, snap = est.update(bgr, active_direction="move_S" if 10.0 <= t_s <= 25.0 else None, dt_ms=250)
            if me.popup_interrupt or (10.0 <= t_s <= 26.0 and int(t_s * 4) % 2 == 0):
                print(
                    f"t={t_s:5.2f}s | disp={me.displacement_px:5.2f}px inliers={me.inlier_count:3d} "
                    f"moved={str(me.movement_detected):5s} luma_ratio={me.brightness_ratio:.2f} "
                    f"popup={me.popup_interrupt} {me.popup_reason}"
                )
            if save_sample_compass and not saved and t_s >= 12.0:
                jpg = render_compass_overlay(bgr, blocked_directions=["move_S"])
                out = ROOT / "runs" / "sample_compass_t12s.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(jpg)
                print(f"[OK] Saved sample 8-dir compass overlay -> {out} ({len(jpg)} bytes)")
                saved = True
        idx += 1
    cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrcpy & Virtual Joystick live verification tool")
    parser.add_argument("--serial", default=None, help="ADB device serial (e.g. XPL4C19B28007420)")
    parser.add_argument(
        "--mode",
        choices=["benchmark", "square", "replay-video"],
        default="benchmark",
    )
    parser.add_argument("--leg-seconds", type=float, default=1.2)
    parser.add_argument("--strength", type=float, default=0.85)
    parser.add_argument("--video", default=None, help="Path to MP4 recording for --mode replay-video")
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark(args.serial)
    elif args.mode == "square":
        run_square_walk(args.serial, args.leg_seconds, args.strength)
    elif args.mode == "replay-video":
        if not args.video:
            parser.error("--video is required when --mode replay-video")
        run_replay_video(args.video)


if __name__ == "__main__":
    main()
