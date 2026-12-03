from __future__ import annotations

from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


ALLOWED_CONTROLLER_ACTIONS = {
    "swipe_left",
    "swipe_right",
    "swipe_up",
    "swipe_down",
    "click_target",
    "wait",
    "done",
    "abort",
}

HARD_MAX_STEPS_CAP = 60
HARD_TIMEOUT_CAP_S = 180.0


class ControllerExecutionConstraints(BaseModel):
    """Engineering-side hard bounds cannot be overridden by dynamic specs."""

    max_steps: int = Field(default=30, ge=1, le=HARD_MAX_STEPS_CAP)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=HARD_TIMEOUT_CAP_S)
    max_no_progress_steps: int = Field(default=5, ge=2, le=15)
    allowed_actions: list[str] = Field(
        default_factory=lambda: [
            "swipe_left",
            "swipe_right",
            "swipe_up",
            "swipe_down",
            "click_target",
            "wait",
            "done",
            "abort",
        ]
    )

    @field_validator("allowed_actions")
    @classmethod
    def _validate_actions(cls, actions: list[str]) -> list[str]:
        unknown = [a for a in actions if a not in ALLOWED_CONTROLLER_ACTIONS]
        if unknown:
            raise ValueError(f"Unsupported controller actions: {unknown}")
        return actions


class ControllerVerificationSpec(BaseModel):
    success: str = Field(description="Natural language description of completion state")
    expected_ocr_keywords: list[str] = Field(
        default_factory=list,
        description="Tier 1 deterministic OCR/label keywords confirming success",
    )
    expected_screen: str | None = Field(
        default=None,
        description="Optional Tier 1 deterministic screen state feature",
    )
    expected_flag: str | None = Field(
        default=None,
        description="Optional Tier 1 state flag key expected to be truthy",
    )
    allow_vlm_fallback: bool = True
    on_failure: Literal["escalate", "abort"] = "escalate"


class ControllerSpecification(BaseModel):
    """Dynamic Controller Specification schema from system_one_game_controller.html Section 04."""

    controller: Literal["navigate", "search", "interact", "repeat_until", "adjust", "recover"] = "navigate"
    name: str = "ephemeral_controller"
    version: int = 1
    objective: str
    target_keywords: list[str] = Field(
        default_factory=list,
        description="Candidate label/id keywords to locate and click when visible",
    )
    instructions: str = ""
    rubrics: dict[str, str] = Field(default_factory=dict)
    execution: ControllerExecutionConstraints = Field(default_factory=ControllerExecutionConstraints)
    verification: ControllerVerificationSpec

    @classmethod
    def from_yaml(cls, text: str) -> ControllerSpecification:
        raw = yaml.safe_load(text) or {}
        return cls.model_validate(raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(), allow_unicode=True, sort_keys=False)


def build_navigate_alliance_spec(*, checkin: bool = False) -> ControllerSpecification:
    """Reference Navigate POC specification matching Section 04 of the design doc."""
    if checkin:
        return ControllerSpecification(
            controller="navigate",
            name="navigate_and_alliance_checkin",
            objective="找到联盟建筑，进入联盟功能界面，并完成每日联盟签到。",
            target_keywords=["联盟建筑", "bldg_alliance", "每日联盟签到", "btn_alliance_checkin"],
            instructions=(
                "根据当前游戏截图和近期操作记录选择下一步动作。"
                "如遇广告弹窗优先关闭；未见联盟建筑则向东（swipe_left）搜索；"
                "进入联盟界面后点击每日联盟签到；确认签到已完成时选择 done。"
            ),
            rubrics={
                "swipe_left": "地图未出现联盟建筑，向左滑动向东搜索。",
                "swipe_right": "到达东边界仍未发现目标，向右回扫。",
                "click_target": "发现广告弹窗关闭按钮、联盟建筑或联盟签到按钮且可点击。",
                "wait": "界面加载中。",
                "done": "已确认进入联盟界面且每日联盟签到已完成。",
                "abort": "遇到无法处理的异常。",
            },
            execution=ControllerExecutionConstraints(
                max_steps=20,
                timeout_seconds=45.0,
                max_no_progress_steps=4,
            ),
            verification=ControllerVerificationSpec(
                success="确认每日联盟签到已完成。",
                expected_ocr_keywords=["已完成"],
                expected_screen="alliance_panel",
                expected_flag="alliance_checked_in",
            ),
        )

    return ControllerSpecification(
        controller="navigate",
        name="navigate_to_alliance",
        objective="找到联盟建筑，并进入联盟功能界面。",
        target_keywords=["联盟建筑", "bldg_alliance", "Alliance Hall"],
        instructions=(
            "根据当前游戏截图和近期操作记录，选择最有利于完成目标的下一项操作。"
            "避免重复无效操作；目标未知时按有界搜索策略探索。"
            "只有确认联盟功能界面已经打开，才选择 done。"
        ),
        rubrics={
            "swipe_left": "需要向左滑动地图以搜索或调整目标位置。",
            "swipe_right": "需要向右滑动地图以搜索或调整目标位置。",
            "swipe_up": "需要向上滑动地图以搜索或调整目标位置。",
            "swipe_down": "需要向下滑动地图以搜索或调整目标位置。",
            "click_target": "联盟建筑清晰可见且存在可靠的点击位置（或需关闭遮挡弹窗）。",
            "wait": "当前正在加载或进行界面切换。",
            "done": "已确认进入联盟功能界面。",
            "abort": "遇到无法处理的异常，或无法继续推进任务。",
        },
        execution=ControllerExecutionConstraints(
            max_steps=20,
            timeout_seconds=45.0,
            max_no_progress_steps=4,
        ),
        verification=ControllerVerificationSpec(
            success="确认联盟功能界面已经打开。",
            expected_ocr_keywords=["联盟功能界面", "Alliance Panel"],
            expected_screen="alliance_panel",
        ),
    )


def build_navigate_mail_spec() -> ControllerSpecification:
    return ControllerSpecification(
        controller="navigate",
        name="claim_daily_mail",
        objective="打开邮件界面并一键领取所有邮件。",
        target_keywords=["btn_mail", "邮件", "btn_claim_all_mail", "一键领取邮件"],
        instructions="若在世界地图且未见邮件按钮则向右滑动回到主城区域；打开邮件后点击一键领取；确认已领取后选择 done。",
        rubrics={
            "swipe_left": "向左滑动探索东侧地图。",
            "swipe_right": "向右滑动回到主城区域寻找邮件按钮。",
            "click_target": "邮件入口、关闭弹窗或一键领取按钮可见。",
            "wait": "等待界面切换。",
            "done": "已确认邮件已领取。",
            "abort": "无法继续。",
        },
        execution=ControllerExecutionConstraints(max_steps=16, timeout_seconds=35.0, max_no_progress_steps=4),
        verification=ControllerVerificationSpec(
            success="确认邮件已全部领取。",
            expected_ocr_keywords=["已领取"],
            expected_screen="mail_panel",
            expected_flag="mail_claimed",
        ),
    )
