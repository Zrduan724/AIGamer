from __future__ import annotations

import asyncio
import io
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw

from domains.game.env.capture import AdbScreencapBackend, FrameCaptureBackend, FrameCaptureResult


@dataclass
class ActionExecutionResult:
    ok: bool
    action: str
    exec_ms: int
    detail: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class GameEnvironment(ABC):
    """Abstract Game Environment shared by AndroidEnv and SimulatedIdleGameEnv."""

    @abstractmethod
    async def capture_frame(self) -> FrameCaptureResult:
        ...

    @abstractmethod
    async def click(self, x: int, y: int) -> ActionExecutionResult:
        ...

    @abstractmethod
    async def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> ActionExecutionResult:
        ...

    @abstractmethod
    async def wait(self, seconds: float) -> ActionExecutionResult:
        ...

    def inspect_ui_elements(self) -> list[dict[str, Any]]:
        """Optional structured UI metadata (available in simulator / accessibility hooks)."""
        return []

    def inspect_screen_state(self) -> dict[str, Any]:
        """Optional ground-truth screen summary for evaluation & deterministic testing."""
        return {}


class AndroidEnv(GameEnvironment):
    """
    Real Android emulator / device driver.

    Uses ScrcpyClient when provided (low-latency <15ms video capture + persistent single-pointer
    touch / virtual joystick injection), with automatic fallback to ADB commands.
    """

    def __init__(
        self,
        *,
        adb_path: str = "adb",
        serial: str | None = None,
        capture_backend: FrameCaptureBackend | None = None,
        scrcpy_client: Any | None = None,
        settle_delay_s: float = 0.25,
    ) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self.scrcpy_client = scrcpy_client
        if capture_backend is not None:
            self.capture_backend = capture_backend
        elif scrcpy_client is not None:
            from domains.game.env.scrcpy_client import LiveScrcpyCaptureBackend

            self.capture_backend = LiveScrcpyCaptureBackend(scrcpy_client)
        else:
            self.capture_backend = AdbScreencapBackend(adb_path=adb_path, serial=serial)
        self.settle_delay_s = settle_delay_s
        self._joystick: Any | None = None

    @property
    def joystick(self) -> Any:
        """Lazy JoystickDriver bound to the active ScrcpyClient."""
        if self._joystick is None:
            if self.scrcpy_client is None:
                raise RuntimeError(
                    "Continuous virtual joystick requires an attached ScrcpyClient on AndroidEnv."
                )
            from domains.game.env.joystick_driver import JoystickDriver

            self._joystick = JoystickDriver(self.scrcpy_client)
        return self._joystick

    async def _run_adb(self, *args: str) -> tuple[int, str, str]:
        cmd = [self.adb_path]
        if self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(args)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        return proc.returncode or 0, out.decode(errors="ignore"), err.decode(errors="ignore")

    async def capture_frame(self) -> FrameCaptureResult:
        return await self.capture_backend.capture()

    async def click(self, x: int, y: int) -> ActionExecutionResult:
        t0 = time.monotonic()
        if self.scrcpy_client is not None:
            await asyncio.to_thread(self.scrcpy_client.tap, x, y)
            if self.settle_delay_s > 0:
                await asyncio.sleep(self.settle_delay_s)
            return ActionExecutionResult(
                ok=True,
                action=f"click({x},{y})",
                exec_ms=max(1, int((time.monotonic() - t0) * 1000)),
                detail=f"Tapped ({x}, {y}) via scrcpy",
            )
        rc, _, err = await self._run_adb("shell", "input", "tap", str(x), str(y))
        if rc == 0 and self.settle_delay_s > 0:
            await asyncio.sleep(self.settle_delay_s)
        return ActionExecutionResult(
            ok=(rc == 0),
            action=f"click({x},{y})",
            exec_ms=max(1, int((time.monotonic() - t0) * 1000)),
            detail=err.strip() or f"Tapped ({x}, {y})",
        )

    async def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> ActionExecutionResult:
        t0 = time.monotonic()
        if self.scrcpy_client is not None:
            await asyncio.to_thread(
                self.scrcpy_client.swipe, x1, y1, x2, y2, duration_ms=duration_ms
            )
            if self.settle_delay_s > 0:
                await asyncio.sleep(self.settle_delay_s)
            return ActionExecutionResult(
                ok=True,
                action=f"swipe({x1},{y1}->{x2},{y2})",
                exec_ms=max(1, int((time.monotonic() - t0) * 1000)),
                detail=f"Swiped ({x1},{y1})->({x2},{y2}) via scrcpy",
            )
        rc, _, err = await self._run_adb(
            "shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms)
        )
        if rc == 0 and self.settle_delay_s > 0:
            await asyncio.sleep(self.settle_delay_s)
        return ActionExecutionResult(
            ok=(rc == 0),
            action=f"swipe({x1},{y1}->{x2},{y2})",
            exec_ms=max(1, int((time.monotonic() - t0) * 1000)),
            detail=err.strip() or f"Swiped ({x1},{y1})->({x2},{y2})",
        )

    async def wait(self, seconds: float) -> ActionExecutionResult:
        t0 = time.monotonic()
        await asyncio.sleep(max(0.0, seconds))
        return ActionExecutionResult(
            ok=True,
            action=f"wait({seconds}s)",
            exec_ms=max(1, int((time.monotonic() - t0) * 1000)),
            detail=f"Waited {seconds}s",
        )

    def close(self) -> None:
        if self._joystick is not None:
            self._joystick.shutdown()
            self._joystick = None
        if self.scrcpy_client is not None:
            self.scrcpy_client.stop()


@dataclass
class SimElement:
    id: str
    label: str
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: tuple[int, int, int]
    kind: str = "button"
    risk_tag: str | None = None

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def contains(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.bbox
        return x1 <= x <= x2 and y1 <= y <= y2


class SimulatedIdleGameEnv(GameEnvironment):
    """
    Visual 720x1280 Idle Mobile Game Simulator rendering real PNG frames via Pillow.

    Supports realistic scenarios from the design docs:
    - Scrollable world map (5 horizontal sectors: -2..+2):
      - Sector 0: Main Castle / Mail / Shop
      - Sector +1: Barracks / Quest Board
      - Sector +2: Alliance Hall (联盟建筑) — target for Navigate POC
      - Sector -1: Hero Altar / Equipment Forge (with high-risk dismantle button)
      - Sector -2: Arena / Expedition
    - Screens: world_map, alliance_panel, quest_panel, mail_panel, shop_panel, popup_promo
    - Daily tasks: Alliance check-in (联盟签到), Claim mail (领取邮件), Claim idle chest (领取挂机宝箱)
    - High-risk UI buttons: Recharge Gems (充值648), Dismantle Mythic Gear (分解神话装备)
    - Optional transient jitter & unexpected promo popups for robustness / error-recovery testing
    """

    WIDTH = 720
    HEIGHT = 1280

    def __init__(
        self,
        *,
        initial_sector: int = 0,
        initial_screen: str = "world_map",
        popup_active: bool = False,
        simulated_capture_ms: int = 18,
        simulated_exec_ms: int = 22,
        fail_next_actions: int = 0,
    ) -> None:
        self.sector = initial_sector
        self.screen = initial_screen
        self.popup_active = popup_active
        self.alliance_checked_in = False
        self.mail_claimed = False
        self.idle_chest_claimed = False
        self.gems = 1200
        self.gold = 54000
        self.action_count = 0
        self.simulated_capture_ms = simulated_capture_ms
        self.simulated_exec_ms = simulated_exec_ms
        self._fail_next_actions = fail_next_actions
        self._last_action_note = "Game ready"

    def _current_elements(self) -> list[SimElement]:
        if self.popup_active:
            return [
                SimElement("popup_title", "Limited Pack Event 限时特惠弹窗", (110, 360, 610, 440), (140, 65, 40), kind="banner"),
                SimElement("btn_recharge_648", "充值 648元 购买钻石礼包", (180, 560, 540, 650), (195, 55, 55), risk_tag="recharge"),
                SimElement("btn_close_popup", "关闭弹窗 Close X", (550, 340, 630, 410), (70, 95, 130)),
            ]

        elements: list[SimElement] = [
            SimElement("hud_top", f"Gold:{self.gold} Gems:{self.gems} Screen:{self.screen} Sector:{self.sector}", (20, 20, 700, 90), (30, 46, 68), kind="hud"),
        ]

        if self.screen == "world_map":
            if self.sector == 0:
                elements.extend(
                    [
                        SimElement("bldg_castle", "主城 Main Castle", (210, 420, 510, 560), (52, 92, 145)),
                        SimElement("btn_idle_chest", "挂机宝箱 Idle Chest" + (" [已领]" if self.idle_chest_claimed else " [可领]"), (480, 720, 680, 810), (185, 138, 42)),
                        SimElement("btn_mail", "邮件 Mail" + (" [已领]" if self.mail_claimed else " [红点]"), (40, 720, 220, 810), (62, 128, 96)),
                        SimElement("btn_shop", "商城 Shop", (260, 720, 450, 810), (132, 78, 152)),
                    ]
                )
            elif self.sector == 1:
                elements.extend(
                    [
                        SimElement("bldg_barracks", "兵营 Barracks", (180, 440, 480, 580), (76, 108, 148)),
                        SimElement("btn_quests", "日常任务 Quest Board", (220, 680, 520, 780), (48, 135, 102)),
                    ]
                )
            elif self.sector == 2:
                elements.extend(
                    [
                        SimElement("bldg_alliance", "联盟建筑 Alliance Hall", (200, 430, 540, 590), (39, 107, 168)),
                        SimElement("btn_world_boss", "世界首领 World Boss", (220, 700, 500, 790), (156, 72, 64)),
                    ]
                )
            elif self.sector == -1:
                elements.extend(
                    [
                        SimElement("bldg_forge", "铁匠铺 Forge", (190, 430, 500, 570), (130, 88, 52)),
                        SimElement("btn_dismantle_mythic", "分解神话装备 Dismantle Mythic", (180, 680, 540, 770), (185, 52, 52), risk_tag="dismantle"),
                    ]
                )
            else:
                elements.extend(
                    [
                        SimElement("bldg_arena", "竞技场 Arena", (200, 450, 520, 590), (145, 72, 118)),
                    ]
                )
            # Bottom navigation hint bar
            elements.append(
                SimElement("nav_hint", f"World Map Sector {self.sector} (-2..+2)", (40, 1140, 680, 1220), (40, 56, 78), kind="hud")
            )

        elif self.screen == "alliance_panel":
            elements.extend(
                [
                    SimElement("panel_alliance_title", "联盟功能界面 Alliance Panel", (90, 150, 630, 230), (36, 91, 145), kind="header"),
                    SimElement(
                        "btn_alliance_checkin",
                        "每日联盟签到 Check-In" + (" [已完成]" if self.alliance_checked_in else " [可签到]"),
                        (180, 460, 540, 560),
                        (39, 130, 92) if not self.alliance_checked_in else (95, 115, 105),
                    ),
                    SimElement("btn_alliance_donate_gems", "消耗稀有钻石捐献 Spend 500 Gems", (180, 620, 540, 710), (185, 65, 55), risk_tag="rare_currency"),
                    SimElement("btn_back", "返回地图 Back", (40, 1140, 240, 1220), (85, 96, 112)),
                ]
            )
        elif self.screen == "mail_panel":
            elements.extend(
                [
                    SimElement("panel_mail_title", "邮件界面 Mail Box", (90, 150, 630, 230), (45, 118, 88), kind="header"),
                    SimElement(
                        "btn_claim_all_mail",
                        "一键领取邮件 Claim All" + (" [已领取]" if self.mail_claimed else ""),
                        (180, 480, 540, 580),
                        (44, 138, 96),
                    ),
                    SimElement("btn_back", "返回地图 Back", (40, 1140, 240, 1220), (85, 96, 112)),
                ]
            )
        elif self.screen == "shop_panel":
            elements.extend(
                [
                    SimElement("panel_shop_title", "商城界面 Shop", (90, 150, 630, 230), (118, 72, 146), kind="header"),
                    SimElement("btn_recharge_648", "充值 648元 钻石礼包 Recharge", (180, 460, 540, 560), (195, 55, 55), risk_tag="recharge"),
                    SimElement("btn_back", "返回地图 Back", (40, 1140, 240, 1220), (85, 96, 112)),
                ]
            )
        elif self.screen == "quest_panel":
            elements.extend(
                [
                    SimElement("panel_quest_title", "日常任务界面 Quest Panel", (90, 150, 630, 230), (45, 128, 95), kind="header"),
                    SimElement("btn_back", "返回地图 Back", (40, 1140, 240, 1220), (85, 96, 112)),
                ]
            )
        return elements

    def inspect_ui_elements(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for el in self._current_elements():
            out.append(
                {
                    "id": el.id,
                    "label": el.label,
                    "bbox": el.bbox,
                    "center": el.center,
                    "kind": el.kind,
                    "risk_tag": el.risk_tag,
                }
            )
        return out

    def inspect_screen_state(self) -> dict[str, Any]:
        return {
            "screen": self.screen,
            "sector": self.sector,
            "popup_active": self.popup_active,
            "alliance_checked_in": self.alliance_checked_in,
            "mail_claimed": self.mail_claimed,
            "idle_chest_claimed": self.idle_chest_claimed,
            "gold": self.gold,
            "gems": self.gems,
            "action_count": self.action_count,
        }

    def render_png(self) -> bytes:
        bg_by_screen = {
            "world_map": (22, 34, 52),
            "alliance_panel": (20, 44, 68),
            "mail_panel": (22, 48, 42),
            "shop_panel": (42, 26, 54),
            "quest_panel": (26, 46, 52),
        }
        img = Image.new("RGB", (self.WIDTH, self.HEIGHT), bg_by_screen.get(self.screen, (24, 34, 48)))
        draw = ImageDraw.Draw(img)

        # Subtle background grid for visual orientation
        for gx in range(0, self.WIDTH, 90):
            draw.line([(gx, 0), (gx, self.HEIGHT)], fill=(34, 48, 68), width=1)
        for gy in range(0, self.HEIGHT, 90):
            draw.line([(0, gy), (self.WIDTH, gy)], fill=(34, 48, 68), width=1)

        if self.popup_active:
            draw.rectangle([80, 310, 640, 740], fill=(32, 24, 28), outline=(220, 150, 70), width=4)

        for el in self._current_elements():
            x1, y1, x2, y2 = el.bbox
            outline = (255, 200, 90) if el.risk_tag else (195, 215, 238)
            draw.rounded_rectangle([x1, y1, x2, y2], radius=14, fill=el.color, outline=outline, width=3)
            # Draw ASCII-safe label text cleanly with default bitmap font
            ascii_label = el.id + " | " + "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in el.label)
            draw.text((x1 + 16, y1 + 18), ascii_label[:48], fill=(248, 250, 255))

        draw.text((30, 1240), f"Action#{self.action_count}: {self._last_action_note[:60]}", fill=(180, 198, 218))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    async def capture_frame(self) -> FrameCaptureResult:
        t0 = time.monotonic()
        png = self.render_png()
        elapsed = max(self.simulated_capture_ms, int((time.monotonic() - t0) * 1000))
        return FrameCaptureResult(
            png_bytes=png,
            resolution=(self.WIDTH, self.HEIGHT),
            capture_ms=elapsed,
            backend="simulated_idle_game",
            metadata=self.inspect_screen_state(),
        )

    async def click(self, x: int, y: int) -> ActionExecutionResult:
        if self._fail_next_actions > 0:
            self._fail_next_actions -= 1
            return ActionExecutionResult(
                ok=False,
                action=f"click({x},{y})",
                exec_ms=self.simulated_exec_ms,
                detail="Transient ADB socket jitter",
                metadata={"transient": True},
            )

        self.action_count += 1
        hit: SimElement | None = None
        for el in reversed(self._current_elements()):
            if el.contains(x, y):
                hit = el
                break

        if hit is None:
            self._last_action_note = f"click({x},{y}) -> empty area"
            return ActionExecutionResult(
                ok=True,
                action=f"click({x},{y})",
                exec_ms=self.simulated_exec_ms,
                detail="Clicked empty background",
                metadata={"hit_id": None},
            )

        if hit.id == "btn_close_popup":
            self.popup_active = False
            detail = "Closed promotional popup"
        elif hit.id == "bldg_alliance":
            self.screen = "alliance_panel"
            detail = "Entered Alliance Panel"
        elif hit.id == "btn_alliance_checkin":
            self.alliance_checked_in = True
            self.gold += 5000
            detail = "Completed daily Alliance Check-In (+5000 Gold)"
        elif hit.id == "btn_mail":
            self.screen = "mail_panel"
            detail = "Opened Mail Box"
        elif hit.id == "btn_claim_all_mail":
            self.mail_claimed = True
            self.gold += 3000
            detail = "Claimed all mail rewards (+3000 Gold)"
        elif hit.id == "btn_idle_chest":
            self.idle_chest_claimed = True
            self.gold += 8000
            detail = "Claimed Idle Chest (+8000 Gold)"
        elif hit.id == "btn_shop":
            self.screen = "shop_panel"
            detail = "Opened Shop"
        elif hit.id == "btn_quests":
            self.screen = "quest_panel"
            detail = "Opened Quest Panel"
        elif hit.id == "btn_back":
            self.screen = "world_map"
            detail = "Returned to World Map"
        else:
            detail = f"Clicked {hit.id} ({hit.label})"

        self._last_action_note = detail
        return ActionExecutionResult(
            ok=True,
            action=f"click({x},{y})",
            exec_ms=self.simulated_exec_ms,
            detail=detail,
            metadata={"hit_id": hit.id, "screen": self.screen, "sector": self.sector},
        )

    async def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> ActionExecutionResult:
        self.action_count += 1
        dx = x2 - x1
        detail = "Swipe had no effect on current panel"
        if not self.popup_active and self.screen == "world_map":
            # Swiping finger left (x2 < x1) moves camera right (sector + 1)
            if dx < -80:
                if self.sector < 2:
                    self.sector += 1
                    detail = f"Swiped left -> moved map camera right to sector {self.sector}"
                else:
                    detail = f"At eastern map edge (sector {self.sector})"
            elif dx > 80:
                if self.sector > -2:
                    self.sector -= 1
                    detail = f"Swiped right -> moved map camera left to sector {self.sector}"
                else:
                    detail = f"At western map edge (sector {self.sector})"
        self._last_action_note = detail
        return ActionExecutionResult(
            ok=True,
            action=f"swipe({x1},{y1}->{x2},{y2})",
            exec_ms=self.simulated_exec_ms,
            detail=detail,
            metadata={"screen": self.screen, "sector": self.sector},
        )

    async def wait(self, seconds: float) -> ActionExecutionResult:
        self.action_count += 1
        self._last_action_note = f"Waited {seconds}s"
        return ActionExecutionResult(
            ok=True,
            action=f"wait({seconds}s)",
            exec_ms=min(50, int(seconds * 1000)),
            detail=f"Waited {seconds}s",
            metadata={"screen": self.screen, "sector": self.sector},
        )
