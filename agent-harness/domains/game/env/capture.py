from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class FrameCaptureResult:
    png_bytes: bytes
    resolution: tuple[int, int]
    capture_ms: int
    backend: str
    metadata: dict[str, object] = field(default_factory=dict)


class FrameCaptureBackend(ABC):
    """Low-latency frame capture abstraction (scrcpy / minicap / emulator / adb / simulator)."""

    backend_name: str = "base"

    @abstractmethod
    async def capture(self) -> FrameCaptureResult:
        ...


class AdbScreencapBackend(FrameCaptureBackend):
    """Fallback ADB screencap (`adb exec-out screencap -p`) with explicit latency measurement."""

    backend_name = "adb_screencap"

    def __init__(self, *, adb_path: str = "adb", serial: str | None = None) -> None:
        self.adb_path = adb_path
        self.serial = serial

    async def capture(self) -> FrameCaptureResult:
        t0 = time.monotonic()
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(["exec-out", "screencap", "-p"])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        capture_ms = max(1, int((time.monotonic() - t0) * 1000))
        if proc.returncode != 0 or not stdout:
            raise RuntimeError(f"adb screencap failed ({proc.returncode}): {stderr.decode(errors='ignore')}")
        # Parse PNG IHDR width/height directly (bytes 16..24)
        width = int.from_bytes(stdout[16:20], "big") if len(stdout) >= 24 else 0
        height = int.from_bytes(stdout[20:24], "big") if len(stdout) >= 24 else 0
        return FrameCaptureResult(
            png_bytes=stdout,
            resolution=(width, height),
            capture_ms=capture_ms,
            backend=self.backend_name,
        )


class ScrcpyStreamCaptureBackend(FrameCaptureBackend):
    """
    Placeholder adapter for low-latency scrcpy / minicap / emulator framebuffer capture.
    Falls back to a pluggable raw-frame provider or AdbScreencapBackend when stream isn't attached.
    """

    backend_name = "scrcpy_stream"

    def __init__(
        self,
        *,
        fallback: FrameCaptureBackend | None = None,
        serial: str | None = None,
    ) -> None:
        self._fallback = fallback or AdbScreencapBackend(serial=serial)
        self._latest_frame: FrameCaptureResult | None = None

    def push_stream_frame(self, png_bytes: bytes, resolution: tuple[int, int], capture_ms: int = 12) -> None:
        self._latest_frame = FrameCaptureResult(
            png_bytes=png_bytes,
            resolution=resolution,
            capture_ms=capture_ms,
            backend=self.backend_name,
        )

    async def capture(self) -> FrameCaptureResult:
        if self._latest_frame is not None:
            return self._latest_frame
        res = await self._fallback.capture()
        res.metadata["fallback_from"] = self.backend_name
        return res
