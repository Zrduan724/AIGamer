from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from core.budget import Budget
from core.context import ContextEngine
from core.events import EventTracer
from core.loop import run_agent
from core.session import Session
from domains.coding.domain import create_coding_domain
from evals.trace_inspector import render_trace_inspector_html
from models.base import ModelResponse
from models.llm.openai_adapter import OpenAIModelAdapter
from models.llm.scripted import ScriptedModelAdapter, make_tool_call
from scripts.run_autonomous_agent import run_live_autonomous
from storage.session_store import SessionStore, SqliteMemoryProvider
from storage.trace_store import TraceStore
from tools.permissions import PermissionPolicy
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime


async def _cmd_run_game(args: argparse.Namespace) -> int:
    await run_live_autonomous(
        serial=args.serial,
        task=args.task,
        profile_arg=args.profile,
        model_override=args.model,
        max_steps=args.max_steps,
        timeout_s=args.timeout,
        min_duration_s=args.min_duration,
        record_video=args.record,
        record_fps=args.record_fps,
    )
    return 0


async def _cmd_run_coding(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    store = SessionStore(data_dir / "harness.db")
    trace_store = TraceStore(data_dir / "traces")
    workspace = Path(args.workspace)
    domain = create_coding_domain(workspace)

    registry = ToolRegistry()
    domain.register_into(registry)
    permissions = PermissionPolicy(rules=domain.permission_rules)

    tracer = EventTracer()
    tracer.add_sink(trace_store.create_sink(tracer.trace_id))
    runtime = ToolRuntime(registry, tracer, permissions=permissions)
    context_engine = ContextEngine(
        system_prompt=domain.instructions,
        static_rules=domain.static_rules,
    )

    if args.provider == "openai":
        model = OpenAIModelAdapter(model=args.model)
    else:
        model = ScriptedModelAdapter(
            [
                ModelResponse(
                    model_name="scripted-coding-agent",
                    text="Listing workspace files.",
                    tool_calls=[make_tool_call("c1", "list_dir", path=".")],
                ),
                ModelResponse(
                    model_name="scripted-coding-agent",
                    text="Creating greeting helper file.",
                    tool_calls=[
                        make_tool_call(
                            "c2",
                            "write_file",
                            path="hello_harness.txt",
                            content=f"Generated for task: {args.task}\n",
                        )
                    ],
                ),
                ModelResponse(
                    model_name="scripted-coding-agent",
                    text="Workspace inspected and hello_harness.txt created via shared Agent Core.",
                ),
            ]
        )

    result = await run_agent(
        args.task,
        session=Session(domain="coding"),
        model=model,
        context_builder=context_engine,
        tool_runtime=runtime,
        tracer=tracer,
        budget=Budget(max_steps=args.max_steps, max_wall_seconds=60.0),
        memory=SqliteMemoryProvider(store),
        checkpoint_hook=store,
    )
    trace_path = trace_store.path_for(tracer.trace_id)
    print(
        json.dumps(
            {
                "session_id": result.session.session_id,
                "status": result.session.status,
                "final_output": result.session.final_output,
                "trace_jsonl": str(trace_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_view_trace(args: argparse.Namespace) -> int:
    target = Path(args.trace)
    db_path = Path(args.db) if args.db else None
    if args.all and target.is_dir():
        for p in sorted(target.rglob("*_trace.json")):
            out = render_trace_inspector_html(
                p,
                db_path=db_path,
                external_assets=args.external_assets,
            )
            print(f"[OK] {out}")
    else:
        out = render_trace_inspector_html(
            target,
            output_html=Path(args.output) if args.output else None,
            db_path=db_path,
            external_assets=args.external_assets,
        )
        print(f"Rendered HTML trace inspector: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-harness",
        description="Dual-System Autonomous Game & Coding Agent Harness CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_game = sub.add_parser("run-game", help="Run the live autonomous dual-system Game Agent")
    p_game.add_argument("--serial", default="XPL4C19B28007420")
    p_game.add_argument("--profile", default="last_asylum")
    p_game.add_argument(
        "--task",
        default="帮我进入诊所收集地上的铜币，如果有弹窗或对话就处理掉，收集完后返回主城",
    )
    p_game.add_argument("--model", default=None)
    p_game.add_argument("--max-steps", type=int, default=1_000_000)
    p_game.add_argument("--timeout", type=float, default=600.0)
    p_game.add_argument("--min-duration", type=float, default=0.0)
    p_game.add_argument("--record", default=None)
    p_game.add_argument("--record-fps", type=int, default=20)

    p_code = sub.add_parser("run-coding", help="Run the Coding Domain Agent on the shared Core")
    p_code.add_argument("--task", default="Inspect workspace and create hello_harness.txt")
    p_code.add_argument("--workspace", default="runs/coding_sandbox")
    p_code.add_argument("--provider", choices=["scripted", "openai"], default="scripted")
    p_code.add_argument("--model", default="gpt-4o-mini")
    p_code.add_argument("--data-dir", default="runs")
    p_code.add_argument("--max-steps", type=int, default=15)

    p_view = sub.add_parser("view-trace", help="Render *_trace.json into interactive HTML Trace Inspector")
    p_view.add_argument("trace")
    p_view.add_argument("--all", action="store_true", help="Render all *_trace.json under a directory")
    p_view.add_argument("-o", "--output", default=None)
    p_view.add_argument("--db", default=None)
    p_view.add_argument("--external-assets", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-game":
        return asyncio.run(_cmd_run_game(args))
    if args.command == "run-coding":
        return asyncio.run(_cmd_run_coding(args))
    if args.command == "view-trace":
        return _cmd_view_trace(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
