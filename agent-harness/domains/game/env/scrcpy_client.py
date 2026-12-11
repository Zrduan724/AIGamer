from __future__ import annotations

import io
import random
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image

from domains.game.env.capture import FrameCaptureBackend, FrameCaptureResult

# Android MotionEvent action constants
AMOTION_EVENT_ACTION_DOWN = 0
AMOTION_EVENT_ACTION_UP = 1
AMOTION_EVENT_ACTION_MOVE = 2

# scrcpy ControlMessage type constants (v5.0.1)
TYPE_INJECT_TOUCH_EVENT = 2

# scrcpy v5.0.1 Streamer packet flags (upper 3 bits of 64-bit pts_and_flags)
PACKET_FLAG_SESSION = 1 << 63
PACKET_FLAG_CONFIG = 1 << 62
PACKET_FLAG_KEY_FRAME = 1 << 61

DEFAULT_SCRCPY_VERSION = "5.0.1"
DEFAULT_SCRCPY_SERVER_PATH = (
    Path(__file__).resolve().parents[3] / "vendor" / "scrcpy" / f"scrcpy-server-v{DEFAULT_SCRCPY_VERSION}"
)


@dataclass
class ScrcpyFrame:
    """Latest decoded frame held in memory by ScrcpyClient."""

    bgr: np.ndarray
    width: int
    height: int
    timestamp: float
    frame_index: int


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"Socket closed while reading {n} bytes (got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ScrcpyClient:
    """
    Lightweight Python client for official scrcpy-server (v5.0.1).

    Provides:
    - Low-latency continuous H.264 frame decoding (< 15 ms read latency from memory)
    - Persistent single-pointer touch injection (DOWN / MOVE / UP) over scrcpy ControlChannel
    """

    def __init__(
        self,
        *,
        serial: str | None = None,
        adb_path: str = "adb",
        server_jar: Path | str | None = None,
        server_version: str = DEFAULT_SCRCPY_VERSION,
        max_size: int = 1080,
        max_fps: int = 30,
        bit_rate: int = 4_000_000,
    ) -> None:
        self.serial = serial
        self.adb_path = adb_path
        self.server_jar = Path(server_jar) if server_jar else DEFAULT_SCRCPY_SERVER_PATH
        self.server_version = server_version
        self.max_size = max_size
        self.max_fps = max_fps
        self.bit_rate = bit_rate

        self._scid = random.randint(1, 0x7FFF_FFFF)
        self._local_port: int | None = None
        self._server_proc: subprocess.Popen[bytes] | None = None
        self._video_sock: socket.socket | None = None
        self._control_sock: socket.socket | None = None
        self._control_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._video_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_lines: list[str] = []

        self.device_name: str = ""
        self.screen_width: int = 0
        self.screen_height: int = 0
        self._latest_frame: ScrcpyFrame | None = None
        self._frame_history: deque[ScrcpyFrame] = deque(maxlen=90)
        self._frame_count: int = 0
        self._started = False

    def _adb_cmd(self, *args: str) -> list[str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(args)
        return cmd

    def _run_adb_sync(self, *args: str, timeout: float = 15.0) -> str:
        res = subprocess.run(
            self._adb_cmd(*args),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"adb {' '.join(args)} failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        return res.stdout

    def start(self, *, wait_first_frame_s: float = 8.0) -> None:
        if self._started:
            return
        if not self.server_jar.exists():
            raise FileNotFoundError(
                f"scrcpy-server jar not found at {self.server_jar}. "
                "Download official scrcpy-server-v5.0.1 into agent-harness/vendor/scrcpy/."
            )

        self._stop_event.clear()
        self._frame_event.clear()
        self._stderr_lines.clear()

        remote_jar = "/data/local/tmp/scrcpy-server.jar"
        self._run_adb_sync("push", str(self.server_jar), remote_jar)

        self._local_port = _find_free_port()
        socket_name = f"scrcpy_{self._scid:08x}"
        self._run_adb_sync("forward", f"tcp:{self._local_port}", f"localabstract:{socket_name}")

        server_cmd = self._adb_cmd(
            "shell",
            f"CLASSPATH={remote_jar}",
            "app_process",
            "/",
            "com.genymobile.scrcpy.Server",
            self.server_version,
            f"scid={self._scid:08x}",
            "log_level=info",
            "video=true",
            "audio=false",
            "control=true",
            "tunnel_forward=true",
            "video_codec=h264",
            f"max_size={self.max_size}",
            f"max_fps={self.max_fps}",
            f"video_bit_rate={self.bit_rate}",
            "send_device_meta=true",
            "send_stream_meta=true",
            "send_frame_meta=true",
            "send_dummy_byte=true",
            "clipboard_autosync=false",
            "cleanup=true",
        )
        self._server_proc = subprocess.Popen(
            server_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_server_output, name="scrcpy-server-log", daemon=True
        )
        self._stderr_thread.start()

        try:
            self._connect_sockets()
            self._video_thread = threading.Thread(
                target=self._video_loop, name="scrcpy-video-loop", daemon=True
            )
            self._video_thread.start()

            if wait_first_frame_s > 0 and not self._frame_event.wait(timeout=wait_first_frame_s):
                logs = "\n".join(self._stderr_lines[-20:])
                raise TimeoutError(
                    f"Timed out waiting for first scrcpy frame after {wait_first_frame_s}s.\nServer logs:\n{logs}"
                )
            self._started = True
        except Exception:
            self.stop()
            raise

    def _drain_server_output(self) -> None:
        if not self._server_proc or not self._server_proc.stdout:
            return
        try:
            for raw in self._server_proc.stdout:
                line = raw.decode("utf-8", errors="ignore").rstrip()
                if line:
                    self._stderr_lines.append(line)
                    if len(self._stderr_lines) > 100:
                        del self._stderr_lines[:50]
        except Exception:
            pass

    def _connect_sockets(self) -> None:
        assert self._local_port is not None
        deadline = time.monotonic() + 8.0
        video_sock: socket.socket | None = None

        while time.monotonic() < deadline:
            if self._server_proc and self._server_proc.poll() is not None:
                logs = "\n".join(self._stderr_lines[-20:])
                raise RuntimeError(f"scrcpy-server exited early (rc={self._server_proc.returncode}):\n{logs}")
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(2.0)
            try:
                s.connect(("127.0.0.1", self._local_port))
                dummy = s.recv(1)
                if len(dummy) == 1:
                    video_sock = s
                    break
                s.close()
            except OSError:
                s.close()
                time.sleep(0.08)

        if video_sock is None:
            logs = "\n".join(self._stderr_lines[-20:])
            raise TimeoutError(f"Could not connect to scrcpy video socket.\nServer logs:\n{logs}")

        video_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        video_sock.settimeout(5.0)

        control_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        control_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        control_sock.settimeout(5.0)
        control_sock.connect(("127.0.0.1", self._local_port))

        raw_name = _recv_exact(video_sock, 64)
        self.device_name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")

        codec_id = struct.unpack(">I", _recv_exact(video_sock, 4))[0]
        if codec_id in (0, 1):
            raise RuntimeError(f"scrcpy server disabled video stream (code={codec_id})")

        self._video_sock = video_sock
        self._control_sock = control_sock

    def _video_loop(self) -> None:
        assert self._video_sock is not None
        decoder = av.CodecContext.create("h264", "r")
        self._video_sock.settimeout(1.0)
        config_data = b""

        while not self._stop_event.is_set():
            try:
                hdr = _recv_exact(self._video_sock, 12)
            except socket.timeout:
                continue
            except (EOFError, OSError):
                break

            pts_and_flags, word2 = struct.unpack(">QI", hdr)

            if pts_and_flags & PACKET_FLAG_SESSION:
                flags_hi, width, height = struct.unpack(">III", hdr)
                _ = flags_hi
                if width > 0 and height > 0:
                    self.screen_width = width
                    self.screen_height = height
                continue

            packet_size = word2
            if packet_size <= 0 or packet_size > 32 * 1024 * 1024:
                continue

            try:
                payload = _recv_exact(self._video_sock, packet_size)
            except (EOFError, OSError, socket.timeout):
                if self._stop_event.is_set():
                    break
                continue

            if pts_and_flags & PACKET_FLAG_CONFIG:
                config_data = payload
                try:
                    decoder.decode(av.Packet(payload))
                except Exception:
                    pass
                continue

            data = (config_data + payload) if config_data else payload
            config_data = b""

            try:
                frames = decoder.decode(av.Packet(data))
            except Exception:
                continue

            for frame in frames:
                bgr = frame.to_ndarray(format="bgr24")
                h, w = bgr.shape[:2]
                if self.screen_width == 0 or self.screen_height == 0:
                    self.screen_width = w
                    self.screen_height = h
                now = time.monotonic()
                with self._frame_lock:
                    self._frame_count += 1
                    sc_frame = ScrcpyFrame(
                        bgr=bgr,
                        width=w,
                        height=h,
                        timestamp=now,
                        frame_index=self._frame_count,
                    )
                    self._latest_frame = sc_frame
                    self._frame_history.append(sc_frame)
                self._frame_event.set()

    def get_frame_history(self, *, since_timestamp: float = 0.0, limit: int = 90) -> list[ScrcpyFrame]:
        """Return recent decoded 30fps frames since `since_timestamp` without extra polling drops."""
        with self._frame_lock:
            frames = [f for f in self._frame_history if f.timestamp >= since_timestamp]
            if limit > 0 and len(frames) > limit:
                frames = frames[-limit:]
            return list(frames)

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame | None:
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            if not copy:
                return self._latest_frame
            return ScrcpyFrame(
                bgr=self._latest_frame.bgr.copy(),
                width=self._latest_frame.width,
                height=self._latest_frame.height,
                timestamp=self._latest_frame.timestamp,
                frame_index=self._latest_frame.frame_index,
            )

    def inject_touch(
        self,
        action: int,
        x: int,
        y: int,
        *,
        pointer_id: int = 1,
        pressure: float = 1.0,
        screen_width: int | None = None,
        screen_height: int | None = None,
    ) -> None:
        """
        Send TYPE_INJECT_TOUCH_EVENT (32 bytes, big-endian) to scrcpy-server v5.0.1:
          1B type (=2), 1B action, 8B pointer_id, 4B x, 4B y, 2B w, 2B h,
          2B pressure, 4B action_button, 4B buttons.
        """
        if not self._control_sock:
            raise RuntimeError("ScrcpyClient control socket is not connected.")

        w = screen_width or self.screen_width
        h = screen_height or self.screen_height
        if w <= 0 or h <= 0:
            raise RuntimeError("Unknown screen dimensions; wait for first video frame before injecting touch.")

        cx = max(0, min(int(x), w - 1))
        cy = max(0, min(int(y), h - 1))
        p_u16 = 0 if action == AMOTION_EVENT_ACTION_UP else max(0, min(0xFFFF, int(round(pressure * 0xFFFF))))

        packet = struct.pack(
            ">BBqiiHHHII",
            TYPE_INJECT_TOUCH_EVENT,
            action,
            pointer_id,
            cx,
            cy,
            w,
            h,
            p_u16,
            0,
            0,
        )
        with self._control_lock:
            self._control_sock.sendall(packet)

    def tap(self, x: int, y: int, *, hold_ms: int = 40, pointer_id: int = 1) -> None:
        self.inject_touch(AMOTION_EVENT_ACTION_DOWN, x, y, pointer_id=pointer_id, pressure=1.0)
        if hold_ms > 0:
            time.sleep(hold_ms / 1000.0)
        self.inject_touch(AMOTION_EVENT_ACTION_UP, x, y, pointer_id=pointer_id, pressure=0.0)

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 300,
        steps: int = 12,
        pointer_id: int = 1,
    ) -> None:
        steps = max(2, steps)
        self.inject_touch(AMOTION_EVENT_ACTION_DOWN, x1, y1, pointer_id=pointer_id, pressure=1.0)
        dt = max(0.005, (duration_ms / 1000.0) / steps)
        for i in range(1, steps + 1):
            t = i / steps
            x = int(round(x1 + (x2 - x1) * t))
            y = int(round(y1 + (y2 - y1) * t))
            time.sleep(dt)
            self.inject_touch(AMOTION_EVENT_ACTION_MOVE, x, y, pointer_id=pointer_id, pressure=1.0)
        self.inject_touch(AMOTION_EVENT_ACTION_UP, x2, y2, pointer_id=pointer_id, pressure=0.0)

    def press_back(self) -> None:
        """Send Android KEYCODE_BACK via adb as a fallback recovery primitive."""
        self._run_adb_sync("shell", "input", "keyevent", "4", timeout=6.0)

    def get_foreground_package(self) -> str:
        """Return the current Android foreground package name, or '' if unavailable."""
        try:
            out = self._run_adb_sync(
                "shell",
                "dumpsys window | grep -E 'mCurrentFocus|mFocusedApp'",
                timeout=3.0,
            )
        except Exception:
            return ""
        import re

        for m in re.finditer(r"([a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)+)/", out):
            pkg = m.group(1)
            if pkg not in ("com.android.systemui",):
                return pkg
        return ""

    def stop(self) -> None:
        self._stop_event.set()
        self._started = False
        for sock_attr in ("_control_sock", "_video_sock"):
            sock = getattr(self, sock_attr)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
                setattr(self, sock_attr, None)

        if self._video_thread and self._video_thread.is_alive():
            self._video_thread.join(timeout=2.0)

        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._server_proc.kill()
                except Exception:
                    pass
            self._server_proc = None

        if self._local_port is not None:
            try:
                subprocess.run(
                    self._adb_cmd("forward", "--remove", f"tcp:{self._local_port}"),
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
            except Exception:
                pass
            self._local_port = None

    def __enter__(self) -> ScrcpyClient:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()


class LiveScrcpyCaptureBackend(FrameCaptureBackend):
    """FrameCaptureBackend backed directly by a running ScrcpyClient video stream."""

    backend_name = "scrcpy_live"

    def __init__(self, client: ScrcpyClient, *, image_format: str = "PNG") -> None:
        self.client = client
        self.image_format = image_format.upper()

    async def capture(self) -> FrameCaptureResult:
        t0 = time.monotonic()
        frame = self.client.get_latest_frame(copy=True)
        if frame is None:
            raise RuntimeError("No scrcpy video frame available yet.")
        rgb = frame.bgr[:, :, ::-1]
        buf = io.BytesIO()
        if self.image_format == "JPEG":
            Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
        else:
            Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
        capture_ms = max(1, int((time.monotonic() - t0) * 1000))
        return FrameCaptureResult(
            png_bytes=buf.getvalue(),
            resolution=(frame.width, frame.height),
            capture_ms=capture_ms,
            backend=self.backend_name,
            metadata={
                "frame_index": frame.frame_index,
                "frame_age_ms": int((time.monotonic() - frame.timestamp) * 1000),
                "format": self.image_format,
            },
        )
