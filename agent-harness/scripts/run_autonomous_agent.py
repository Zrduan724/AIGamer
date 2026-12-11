r"""
Autonomous System Two Game Agent Runner (Gemini 4 Neon + SASH 4-Layer Memory + Jev System One).

Reads credentials from `agent-harness/.env`:
  TYPESAFE_API_KEY=...
  SYSTEM2_API_KEY=...        (or GEMINI_API_KEY / OPENAI_API_KEY)
  SYSTEM2_BASE_URL=...       (OpenAI-compatible endpoint serving Gemini 4 Neon)
  SYSTEM2_MODEL=gemini-4-neon  (default; override via --model or env)

Usage:
  python scripts/run_autonomous_agent.py \
      --serial XPL4C19B28007420 \
      --task "帮我进入诊所收集地上的铜币，如果有弹窗或对话就处理掉，收集完后返回主城"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.budget import Budget, CancellationToken
from core.config import ContextConfig
from core.context import ContextEngine
from core.events import EventTracer
from core.loop import run_agent
from core.session import Session
from domains.game.controller.jev_client import JevDecisionClient, load_env_file
from domains.game.domain import create_live_autonomous_game_domain
from domains.game.env.scrcpy_client import ScrcpyClient
from domains.game.env.screen_recorder import ScrcpyVideoRecorder
from domains.game.memory.sash_memory import SashMemoryManager
from domains.game.memory.topology_memory import EpisodicPlaybookMemory, SemanticTopologyMemory
from domains.game.profile import load_game_profile
from evals.trace_inspector import render_trace_inspector_html
from models.llm.anthropic_adapter import AnthropicMessagesAdapter
from models.llm.openai_adapter import OpenAIModelAdapter
from storage.blob_store import BlobStore
from storage.session_store import SessionStore
from tools.permissions import PermissionPolicy
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime


def _resolve_system2_credentials(model_override: str | None) -> tuple[str, str, str | None]:
    load_env_file(ROOT / ".env")
    model = (
        model_override
        or os.environ.get("SYSTEM2_MODEL")
        or os.environ.get("GEMINI_MODEL")
        or "deepseek-v4-flash"
    )
    api_key = (
        os.environ.get("SYSTEM2_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    base_url = (
        os.environ.get("SYSTEM2_BASE_URL")
        or os.environ.get("GEMINI_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
    )
    if not api_key:
        raise ValueError(
            "Missing System Two API key. Add SYSTEM2_API_KEY (and SYSTEM2_BASE_URL / SYSTEM2_MODEL) "
            f"to {ROOT / '.env'}."
        )
    return model, api_key, base_url


async def run_live_autonomous(
    *,
    serial: str,
    task: str,
    profile_arg: str | None,
    model_override: str | None,
    max_steps: int,
    timeout_s: float,
    min_duration_s: float = 0.0,
    max_tokens: int = 1_000_000,
    record_video: str | None = None,
    record_fps: int = 20,
) -> None:
    model_name, api_key, base_url = _resolve_system2_credentials(model_override)
    active_profile = load_game_profile(profile_arg)
    jev = JevDecisionClient()

    session = Session(domain=active_profile.domain_name, task=task)
    if min_duration_s > 0:
        session.state["min_run_seconds"] = float(min_duration_s)

    base_dir = ROOT / "runs" / "autonomous_s2"
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"{run_stamp}_{session.session_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    db_path = base_dir / "memory.db"

    blob_store = BlobStore(run_dir / "blobs")
    session_store = SessionStore(db_path)
    episodic_mem = EpisodicPlaybookMemory(session_store)
    sash_mgr = SashMemoryManager(max_upper_milestones=6, max_lower_frames=4)
    topo_mem = SemanticTopologyMemory(profile=active_profile)

    with ScrcpyClient(serial=serial, max_size=1080, max_fps=30) as scrcpy:
        print(
            f"[OK] Connected {scrcpy.device_name} ({scrcpy.screen_width}x{scrcpy.screen_height}) | "
            f"Profile={active_profile.game_id} | System2={model_name} | System1={jev.model} | "
            f"RunDir={run_dir}"
        )
        await asyncio.sleep(0.35)

        domain = create_live_autonomous_game_domain(
            scrcpy_client=scrcpy,
            jev_client=jev,
            blob_store=blob_store,
            profile=active_profile,
            sash_manager=sash_mgr,
            topology_memory=topo_mem,
            map_root_dir=ROOT / "runs" / "maps",
            include_atomic_fallbacks=True,
        )

        tracer = EventTracer()
        registry = ToolRegistry()
        for tool in domain.tools:
            registry.register(tool)
        permissions = PermissionPolicy(rules=domain.permission_rules)
        tool_runtime = ToolRuntime(registry, tracer, permissions=permissions)

        # Keep ContextEngine raw window huge so SASH owns stage-level Sawtooth resets
        # without per-step rolling summaries invalidating the prefix cache.
        ctx_engine = ContextEngine(
            system_prompt=domain.instructions,
            static_rules=domain.static_rules,
            config=ContextConfig(
                max_image_frames=16,
                compact_threshold_messages=1000,
                keep_recent_messages=500,
                enable_prompt_cache_layout=True,
            ),
            transforms=domain.context_transforms,
        )

        use_anthropic = bool(base_url and "anthropic" in base_url.lower())
        if use_anthropic:
            adapter = AnthropicMessagesAdapter(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                blob_root=blob_store.root_dir,
            )
        else:
            adapter = OpenAIModelAdapter(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                blob_root=blob_store.root_dir,
            )

        budget = Budget(
            max_steps=max_steps,
            max_wall_seconds=timeout_s,
            max_tokens=max_tokens,
        )
        cancel = CancellationToken()

        recorder: ScrcpyVideoRecorder | None = None
        video_out: Path | None = None
        if record_video:
            video_out = (
                run_dir / f"{session.session_id}.mp4"
                if record_video.lower() == "auto"
                else Path(record_video)
            )
            recorder = ScrcpyVideoRecorder(scrcpy, video_out, fps=record_fps)
            recorder.start()
            print(f"[REC] Recording screen to {video_out} @ {record_fps} fps")

        def _on_step(step_num: int, sess: Session) -> None:
            ws = sash_mgr.get_state(sess.state)
            last_ev = sess.events[-1] if sess.events else None
            preview = last_ev.message.text.splitlines()[0][:100] if last_ev else ""
            elapsed = int(budget.elapsed_seconds)
            timer_tag = f" t={elapsed}s/{int(min_duration_s)}s" if min_duration_s > 0 else f" t={elapsed}s"
            print(
                f"  [S2 STEP {step_num:02d}{timer_tag}] scene={ws.current_scene:14s} "
                f"upper_ms={len(ws.milestones)} | {preview}",
                flush=True,
            )

        try:
            res = await run_agent(
                task,
                session=session,
                model=adapter,
                context_builder=ctx_engine,
                tool_runtime=tool_runtime,
                tracer=tracer,
                budget=budget,
                cancel=cancel,
                memory=episodic_mem,
                checkpoint_hook=session_store,
                on_step=_on_step,
            )
        finally:
            if recorder is not None:
                saved_vid = recorder.stop()
                print(
                    f"[REC] Saved screen recording -> {saved_vid} "
                    f"({recorder.frames_written} frames)"
                )

        print("\n=== AUTONOMOUS SYSTEM TWO REPORT ===")
        print(
            f"status={res.session.status} | s2_steps={res.session.step} | "
            f"budget={res.budget_summary}"
        )
        print(f"final_output:\n{res.session.final_output}")

        trace_out = run_dir / f"{res.session.session_id}_trace.json"
        trace_out.write_text(
            json.dumps(
                {
                    "session_id": res.session.session_id,
                    "task": task,
                    "status": res.session.status,
                    "steps": res.session.step,
                    "final_output": res.session.final_output,
                    "budget": res.budget_summary,
                    "events": [e.model_dump() for e in tracer.events],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[OK] Saved full trace -> {trace_out}")
        insp_html = render_trace_inspector_html(trace_out, db_path=db_path)
        print(f"[OK] Rendered unified trace inspector HTML -> {insp_html}")


def main() -> None:
    parser = argparse.ArgumentParser(description="System Two Autonomous Mobile Game Agent (Pluggable GameProfile + Jev)")
    parser.add_argument("--serial", default="XPL4C19B28007420")
    parser.add_argument(
        "--profile",
        default="last_asylum",
        help="GameProfile name (e.g. last_asylum, generic) or path to a custom YAML file",
    )
    parser.add_argument(
        "--task",
        default="帮我进入诊所收集地上的铜币，如果有弹窗或对话就处理掉，收集完后返回主城",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.0,
        help="Minimum wall-clock seconds to keep playing before allowing System Two to finish",
    )
    parser.add_argument("--max-tokens", type=int, default=10_000_000_000)
    parser.add_argument(
        "--record",
        default=None,
        help="Optional MP4 output path to record live gameplay (or 'auto' for runs/autonomous_s2/<session_id>.mp4)",
    )
    parser.add_argument("--record-fps", type=int, default=20)
    args = parser.parse_args()

    asyncio.run(
        run_live_autonomous(
            serial=args.serial,
            task=args.task,
            profile_arg=args.profile,
            model_override=args.model,
            max_steps=args.max_steps,
            timeout_s=args.timeout,
            min_duration_s=args.min_duration,
            max_tokens=args.max_tokens,
            record_video=args.record,
            record_fps=args.record_fps,
        )
    )


if __name__ == "__main__":
    main()
