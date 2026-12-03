from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from domains.game.env.android import GameEnvironment
from domains.game.perception.grounding import PerceptionPipeline
from tools.errors import ToolTransientError, ToolValidationError
from tools.schema import ToolContext, ToolResult, ToolSpec


class ObserveArgs(BaseModel):
    reason: str = Field(default="inspect current screen", description="Why an observation is needed")


class ClickArgs(BaseModel):
    target_id: str | None = Field(default=None, description="Grounded candidate target ID or label")
    x: int | None = Field(default=None, ge=0, description="Pixel X coordinate")
    y: int | None = Field(default=None, ge=0, description="Pixel Y coordinate")

    @model_validator(mode="after")
    def _check_target_or_coords(self) -> ClickArgs:
        if self.target_id is None and (self.x is None or self.y is None):
            raise ValueError("Provide either `target_id` or both `x` and `y` coordinates.")
        return self


class SwipeArgs(BaseModel):
    direction: str | None = Field(
        default=None,
        description="Optional shorthand: left | right | up | down",
    )
    x1: int | None = Field(default=None, ge=0)
    y1: int | None = Field(default=None, ge=0)
    x2: int | None = Field(default=None, ge=0)
    y2: int | None = Field(default=None, ge=0)
    duration_ms: int = Field(default=300, ge=50, le=3000)

    @model_validator(mode="after")
    def _check_direction_or_coords(self) -> SwipeArgs:
        if self.direction is None and None in (self.x1, self.y1, self.x2, self.y2):
            raise ValueError("Provide either `direction` or (`x1`, `y1`, `x2`, `y2`).")
        return self


class WaitArgs(BaseModel):
    seconds: float = Field(default=1.0, ge=0.05, le=30.0)


def _direction_to_coords(direction: str, width: int, height: int) -> tuple[int, int, int, int]:
    cx, cy = width // 2, height // 2
    dx, dy = width // 3, height // 4
    d = direction.lower().strip()
    if d == "left":
        return (cx + dx, cy, cx - dx, cy)
    if d == "right":
        return (cx - dx, cy, cx + dx, cy)
    if d == "up":
        return (cx, cy + dy, cx, cy - dy)
    if d == "down":
        return (cx, cy - dy, cx, cy + dy)
    raise ToolValidationError(f"Unsupported swipe direction: {direction}")


def build_atomic_game_tools(
    env: GameEnvironment,
    perception: PerceptionPipeline,
) -> list[ToolSpec]:
    """
    Implements Section 05 Key Design A:
    Every action tool (click / swipe / wait) automatically captures and returns
    a fresh post-action Observation + screenshot_ref, saving an extra observe LLM turn.
    """

    async def handle_observe(args: BaseModel, ctx: ToolContext) -> ToolResult:
        obs = await perception.observe()
        ctx.session_state["last_observation"] = obs
        ctx.tracer.emit(
            "observation.captured",
            parent_span_id=ctx.parent_span_id,
            screenshot_ref=obs.screenshot_ref,
            candidates_count=len(obs.candidates),
            timings_ms={"capture": obs.capture_ms, "grounding": obs.grounding_ms},
            screen_summary=obs.screen_summary,
        )
        return ToolResult(
            ok=True,
            output=obs.to_compact_text(),
            data={"observation": obs.model_dump()},
            image_refs=[obs.screenshot_ref],
        )

    async def handle_click(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, ClickArgs)
        x, y = args.x, args.y
        resolved_label = ""
        if args.target_id is not None:
            last_obs = ctx.session_state.get("last_observation")
            if last_obs is None:
                last_obs = await perception.observe()
                ctx.session_state["last_observation"] = last_obs
            cand = last_obs.find_candidate(args.target_id)
            if cand is None:
                raise ToolValidationError(
                    f"Target '{args.target_id}' not found in current observation. "
                    f"Available IDs: {[c.id for c in last_obs.candidates]}"
                )
            x, y = cand.center
            resolved_label = f" ({cand.id}: {cand.label})"

        assert x is not None and y is not None
        exec_res = await env.click(x, y)
        if not exec_res.ok:
            if exec_res.metadata.get("transient"):
                raise ToolTransientError(exec_res.detail)
            return ToolResult(ok=False, output=exec_res.detail, error_kind="fatal", error_message=exec_res.detail)

        obs = await perception.observe()
        ctx.session_state["last_observation"] = obs
        ctx.tracer.emit(
            "game.action",
            parent_span_id=ctx.parent_span_id,
            action=exec_res.action,
            target=args.target_id,
            detail=exec_res.detail,
            screenshot_ref=obs.screenshot_ref,
            timings_ms={
                "exec": exec_res.exec_ms,
                "capture": obs.capture_ms,
                "grounding": obs.grounding_ms,
            },
        )
        return ToolResult(
            ok=True,
            output=f"Executed {exec_res.action}{resolved_label}: {exec_res.detail}\n{obs.to_compact_text()}",
            data={"exec": exec_res.detail, "observation": obs.model_dump()},
            image_refs=[obs.screenshot_ref],
        )

    async def handle_swipe(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, SwipeArgs)
        last_obs = ctx.session_state.get("last_observation")
        w, h = last_obs.resolution if last_obs is not None else (720, 1280)
        if args.direction is not None:
            x1, y1, x2, y2 = _direction_to_coords(args.direction, w, h)
        else:
            assert (
                args.x1 is not None
                and args.y1 is not None
                and args.x2 is not None
                and args.y2 is not None
            )
            x1, y1, x2, y2 = args.x1, args.y1, args.x2, args.y2

        exec_res = await env.swipe(x1, y1, x2, y2, duration_ms=args.duration_ms)
        if not exec_res.ok:
            raise ToolTransientError(exec_res.detail)

        obs = await perception.observe()
        ctx.session_state["last_observation"] = obs
        ctx.tracer.emit(
            "game.action",
            parent_span_id=ctx.parent_span_id,
            action=exec_res.action,
            detail=exec_res.detail,
            screenshot_ref=obs.screenshot_ref,
            timings_ms={
                "exec": exec_res.exec_ms,
                "capture": obs.capture_ms,
                "grounding": obs.grounding_ms,
            },
        )
        return ToolResult(
            ok=True,
            output=f"Executed {exec_res.action}: {exec_res.detail}\n{obs.to_compact_text()}",
            data={"exec": exec_res.detail, "observation": obs.model_dump()},
            image_refs=[obs.screenshot_ref],
        )

    async def handle_wait(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, WaitArgs)
        exec_res = await env.wait(args.seconds)
        obs = await perception.observe()
        ctx.session_state["last_observation"] = obs
        ctx.tracer.emit(
            "game.action",
            parent_span_id=ctx.parent_span_id,
            action=exec_res.action,
            detail=exec_res.detail,
            screenshot_ref=obs.screenshot_ref,
            timings_ms={
                "exec": exec_res.exec_ms,
                "capture": obs.capture_ms,
                "grounding": obs.grounding_ms,
            },
        )
        return ToolResult(
            ok=True,
            output=f"Executed {exec_res.action}: {exec_res.detail}\n{obs.to_compact_text()}",
            data={"exec": exec_res.detail, "observation": obs.model_dump()},
            image_refs=[obs.screenshot_ref],
        )

    return [
        ToolSpec(
            name="observe",
            description="Capture the latest game screenshot and grounded UI candidates.",
            args_model=ObserveArgs,
            handler=handle_observe,
            tags=["game", "atomic"],
        ),
        ToolSpec(
            name="click",
            description="Click a grounded UI target_id or explicit (x, y) pixel coordinate and return the post-action observation.",
            args_model=ClickArgs,
            handler=handle_click,
            risk_level="guarded",
            tags=["game", "atomic"],
        ),
        ToolSpec(
            name="swipe",
            description="Swipe the game screen by direction (left/right/up/down) or coordinates and return the post-action observation.",
            args_model=SwipeArgs,
            handler=handle_swipe,
            tags=["game", "atomic"],
        ),
        ToolSpec(
            name="wait",
            description="Wait for animations or loading and return a fresh observation.",
            args_model=WaitArgs,
            handler=handle_wait,
            tags=["game", "atomic"],
        ),
    ]
