from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
from pathlib import Path

from core.budget import Budget, CancellationToken
from core.config import ContextConfig, HarnessConfig
from core.context import ContextEngine
from core.events import EventTracer
from core.loop import run_agent
from core.session import Session
from domains.coding.domain import create_coding_domain
from domains.game.controller.decision_model import HeuristicFastDecisionModel
from domains.game.domain import create_game_domain
from domains.game.env.android import AndroidEnv, SimulatedIdleGameEnv
from domains.game.knowledge.seed import seed_game_knowledge
from domains.game.perception.grounding import PerceptionPipeline
from evals.offline_frames.dataset import build_offline_frame_dataset, evaluate_offline_frames
from evals.runner import _dual_system_policy, _pure_system_two_policy, run_navigate_poc_benchmark
from evals.trace_viewer import render_trace_html
from models.base import ModelResponse
from models.llm.openai_adapter import OpenAIModelAdapter
from models.llm.scripted import ScriptedModelAdapter, make_tool_call
from storage.blob_store import BlobStore
from storage.session_store import SessionStore, SqliteMemoryProvider
from storage.trace_store import TraceStore
from tools.permissions import PermissionPolicy
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime


async def _cmd_run_game(args: argparse.Namespace) -> int:
    cfg = HarnessConfig()
    data_dir = Path(args.data_dir)
    cfg.storage.data_dir = data_dir

    store = SessionStore(cfg.storage.db_path)
    seed_game_knowledge(store)
    blob_store = BlobStore(cfg.storage.blobs_dir)
    trace_store = TraceStore(cfg.storage.traces_dir)

    if args.env == "adb":
        env = AndroidEnv(serial=args.serial)
    else:
        env = SimulatedIdleGameEnv(
            initial_sector=args.sector,
            popup_active=args.popup,
        )

    perception = PerceptionPipeline(env, blob_store)
    decision_model = HeuristicFastDecisionModel(simulated_latency_ms=15)
    domain = create_game_domain(
        env=env,
        perception=perception,
        decision_model=decision_model,
        session_store=store,
        include_visual_controller=(args.mode == "dual"),
    )

    registry = ToolRegistry()
    domain.register_into(registry)
    permissions = PermissionPolicy(rules=domain.permission_rules)

    session = (
        store.load(args.resume) if args.resume else None
    ) or Session(domain="game")

    tracer = EventTracer()
    tracer.add_sink(trace_store.create_sink(tracer.trace_id))
    runtime = ToolRuntime(registry, tracer, permissions=permissions)
    context_engine = ContextEngine(
        system_prompt=domain.instructions,
        static_rules=domain.static_rules,
        config=ContextConfig(max_image_frames=3),
        transforms=domain.context_transforms,
    )

    if args.provider == "openai":
        model = OpenAIModelAdapter(model=args.model, blob_root=data_dir)
    elif args.mode == "pure":
        model = ScriptedModelAdapter(
            lambda msgs, tools, idx: _pure_system_two_policy(msgs, tools, idx, checkin=True),
            name="scripted-pure-system-two",
            simulated_latency_ms=80,
        )
    else:
        model = ScriptedModelAdapter(
            lambda msgs, tools, idx: _dual_system_policy(msgs, tools, idx, checkin=True),
            name="scripted-dual-system-two",
            simulated_latency_ms=80,
        )

    cancel = CancellationToken()
    try:
        signal.signal(signal.SIGINT, lambda *_: cancel.cancel("sigint"))
    except ValueError:
        pass

    result = await run_agent(
        args.task,
        session=session,
        model=model,
        context_builder=context_engine,
        tool_runtime=runtime,
        tracer=tracer,
        budget=Budget(max_steps=args.max_steps, max_wall_seconds=args.timeout),
        cancel=cancel,
        memory=SqliteMemoryProvider(store),
        checkpoint_hook=store,
    )

    trace_path = trace_store.path_for(tracer.trace_id)
    html_path = render_trace_html(
        trace_path,
        data_dir / "reports" / f"{tracer.trace_id}.html",
        blobs_dir=cfg.storage.blobs_dir,
    )

    output = {
        "session_id": result.session.session_id,
        "status": result.session.status,
        "final_output": result.session.final_output,
        "budget": result.budget_summary,
        "trace_jsonl": str(trace_path),
        "trace_html": str(html_path),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if result.session.status == "completed" else 1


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
    html_path = render_trace_html(trace_path, data_dir / "reports" / f"{tracer.trace_id}.html")
    print(
        json.dumps(
            {
                "session_id": result.session.session_id,
                "status": result.session.status,
                "final_output": result.session.final_output,
                "trace_html": str(html_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


async def _cmd_eval_offline(args: argparse.Namespace) -> int:
    out_dir = Path(args.dir)
    dataset_path = out_dir / "dataset.json"
    if args.rebuild or not dataset_path.exists():
        await build_offline_frame_dataset(out_dir)
    report = await evaluate_offline_frames(
        dataset_path,
        HeuristicFastDecisionModel(simulated_latency_ms=5),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["accuracy"] == 1.0 else 1


async def _cmd_eval_poc(args: argparse.Namespace) -> int:
    report = await run_navigate_poc_benchmark(Path(args.output_dir))
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


def _cmd_view_trace(args: argparse.Namespace) -> int:
    blobs = Path(args.blobs_dir) if args.blobs_dir else None
    out = render_trace_html(Path(args.trace), Path(args.output), blobs_dir=blobs)
    print(f"Rendered HTML trace viewer: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-harness",
        description="Agent Harness Research Project v0.2 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_game = sub.add_parser("run-game", help="Run the Game Agent (pure System Two or dual-system)")
    p_game.add_argument("--task", default="完成每日联盟签到")
    p_game.add_argument("--mode", choices=["dual", "pure"], default="dual")
    p_game.add_argument("--env", choices=["sim", "adb"], default="sim")
    p_game.add_argument("--serial", default=None)
    p_game.add_argument("--sector", type=int, default=0)
    p_game.add_argument("--popup", action="store_true")
    p_game.add_argument("--provider", choices=["scripted", "openai"], default="scripted")
    p_game.add_argument("--model", default="gpt-4o-mini")
    p_game.add_argument("--data-dir", default="runs")
    p_game.add_argument("--resume", default=None)
    p_game.add_argument("--max-steps", type=int, default=20)
    p_game.add_argument("--timeout", type=float, default=60.0)

    p_code = sub.add_parser("run-coding", help="Run the Phase 7 Coding Agent on the same Core")
    p_code.add_argument("--task", default="Inspect workspace and create hello_harness.txt")
    p_code.add_argument("--workspace", default="runs/coding_sandbox")
    p_code.add_argument("--provider", choices=["scripted", "openai"], default="scripted")
    p_code.add_argument("--model", default="gpt-4o-mini")
    p_code.add_argument("--data-dir", default="runs")
    p_code.add_argument("--max-steps", type=int, default=15)

    p_off = sub.add_parser("eval-offline", help="Run Phase 3 24-frame offline single-step regression")
    p_off.add_argument("--dir", default="evals/offline_frames/generated")
    p_off.add_argument("--rebuild", action="store_true")

    p_poc = sub.add_parser("eval-poc", help="Run Navigate POC A/B benchmark (Pure S2 vs Dual System)")
    p_poc.add_argument("--output-dir", default="runs/eval_poc")

    p_view = sub.add_parser("view-trace", help="Render a trace.jsonl into a static HTML timeline")
    p_view.add_argument("trace")
    p_view.add_argument("-o", "--output", default="runs/trace_viewer.html")
    p_view.add_argument("--blobs-dir", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-game":
        return asyncio.run(_cmd_run_game(args))
    if args.command == "run-coding":
        return asyncio.run(_cmd_run_coding(args))
    if args.command == "eval-offline":
        return asyncio.run(_cmd_eval_offline(args))
    if args.command == "eval-poc":
        return asyncio.run(_cmd_eval_poc(args))
    if args.command == "view-trace":
        return _cmd_view_trace(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
