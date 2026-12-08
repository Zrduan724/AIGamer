from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

from domains.game.env.scrcpy_client import ScrcpyClient


class ScrcpyVideoRecorder:
    """
    Lightweight background MP4 recorder tapping directly into ScrcpyClient's decoded
    BGR frames at a constant output FPS (via ffmpeg stdin pipe -> H.264 MP4).
    """

    def __init__(
        self,
        client: ScrcpyClient,
        output_path: str | Path,
        *,
        fps: int = 20,
        ffmpeg_path: str = "ffmpeg",
    ) -> None:
        self.client = client
        self.output_path = Path(output_path)
        self.fps = max(5, min(30, int(fps)))
        self.ffmpeg_path = ffmpeg_path
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self.frames_written: int = 0
        self.started_at: float = 0.0

    def start(self) -> None:
        w = self.client.screen_width
        h = self.client.screen_height
        if w <= 0 or h <= 0:
            raise RuntimeError("ScrcpyClient must be connected with valid frame dimensions before recording.")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg_path,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._stop_event.clear()
        self.frames_written = 0
        self.started_at = time.monotonic()
        self._thread = threading.Thread(
            target=self._record_loop, name="scrcpy-recorder", daemon=True
        )
        self._thread.start()

    def _record_loop(self) -> None:
        period = 1.0 / self.fps
        w, h = self.client.screen_width, self.client.screen_height
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            fr = self.client.get_latest_frame(copy=False)
            if fr is not None and self._proc and self._proc.stdin:
                if fr.width == w and fr.height == h:
                    try:
                        self._proc.stdin.write(fr.bgr.tobytes())
                        self.frames_written += 1
                    except (BrokenPipeError, OSError):
                        break
            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

    def stop(self) -> Path:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=10.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        return self.output_path
