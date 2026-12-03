from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.domain import DomainExtension
from tools.errors import ToolValidationError
from tools.permissions import PermissionDecision
from tools.schema import ToolContext, ToolResult, ToolSpec


DANGEROUS_COMMAND_PATTERNS = (
    "rm -rf",
    "del /f /s /q",
    "format ",
    "shutdown",
    "drop table",
    "git reset --hard",
)

CODING_SYSTEM_PROMPT = """You are a Coding Agent operating inside a sandboxed workspace via structured file and command tools.
1. Inspect files before editing.
2. Keep edits minimal and verify with tests.
3. Never run destructive shell commands without explicit approval.
"""


class ReadFileArgs(BaseModel):
    path: str = Field(description="Workspace-relative file path")


class WriteFileArgs(BaseModel):
    path: str = Field(description="Workspace-relative file path")
    content: str = Field(description="Full file content")


class ListDirArgs(BaseModel):
    path: str = Field(default=".", description="Workspace-relative directory path")


class RunShellArgs(BaseModel):
    command: str = Field(description="Shell command to execute inside the workspace")


def coding_high_risk_permission_rule(
    tool: ToolSpec,
    arguments: dict[str, Any],
    session_state: dict[str, Any],
) -> PermissionDecision | None:
    """Demonstrates how the exact same PermissionPolicy migrates from Game to Coding domain."""
    if tool.name != "run_shell":
        return None
    cmd = str(arguments.get("command", "")).lower()
    for pat in DANGEROUS_COMMAND_PATTERNS:
        if pat in cmd:
            return PermissionDecision(
                decision="deny",
                reason=f"Blocked dangerous shell pattern '{pat}' in command: {cmd}",
                rule_name="coding_dangerous_shell_guard",
            )
    return None


def _safe_resolve(workspace: Path, rel_path: str) -> Path:
    base = workspace.resolve()
    target = (base / rel_path).resolve()
    if base != target and base not in target.parents:
        raise ToolValidationError(f"Path escapes workspace sandbox: {rel_path}")
    return target


def create_coding_domain(workspace: Path) -> DomainExtension:
    """Builds the Coding Domain extension reusing core/loop.py & ToolRuntime unchanged."""
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)

    async def handle_read_file(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, ReadFileArgs)
        target = _safe_resolve(root, args.path)
        if not target.exists():
            raise ToolValidationError(f"File not found: {args.path}")
        text = target.read_text(encoding="utf-8")
        return ToolResult(ok=True, output=text, data={"path": args.path, "bytes": len(text.encode())})

    async def handle_write_file(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, WriteFileArgs)
        target = _safe_resolve(root, args.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        return ToolResult(
            ok=True,
            output=f"Wrote {len(args.content)} chars to {args.path}",
            data={"path": args.path},
        )

    async def handle_list_dir(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, ListDirArgs)
        target = _safe_resolve(root, args.path)
        if not target.exists() or not target.is_dir():
            raise ToolValidationError(f"Directory not found: {args.path}")
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return ToolResult(ok=True, output="\n".join(entries) or "(empty)", data={"entries": entries})

    async def handle_run_shell(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, RunShellArgs)
        proc = await asyncio.create_subprocess_shell(
            args.command,
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        stdout = out.decode(errors="ignore").strip()
        stderr = err.decode(errors="ignore").strip()
        combined = "\n".join(part for part in (stdout, stderr) if part)
        return ToolResult(
            ok=(proc.returncode == 0),
            output=combined or f"(exit {proc.returncode})",
            data={"returncode": proc.returncode},
            error_kind=None if proc.returncode == 0 else "fatal",
            error_message=None if proc.returncode == 0 else f"exit code {proc.returncode}",
        )

    tools = [
        ToolSpec(
            name="read_file",
            description="Read a UTF-8 text file inside the workspace.",
            args_model=ReadFileArgs,
            handler=handle_read_file,
            tags=["coding", "fs"],
        ),
        ToolSpec(
            name="write_file",
            description="Create or replace a UTF-8 text file inside the workspace.",
            args_model=WriteFileArgs,
            handler=handle_write_file,
            risk_level="guarded",
            tags=["coding", "fs"],
        ),
        ToolSpec(
            name="list_dir",
            description="List files and subdirectories inside a workspace directory.",
            args_model=ListDirArgs,
            handler=handle_list_dir,
            tags=["coding", "fs"],
        ),
        ToolSpec(
            name="run_shell",
            description="Run a shell command inside the workspace (protected by permission guardrails).",
            args_model=RunShellArgs,
            handler=handle_run_shell,
            risk_level="high_risk",
            timeout_s=30.0,
            tags=["coding", "shell"],
        ),
    ]

    return DomainExtension(
        name="coding",
        instructions=CODING_SYSTEM_PROMPT,
        static_rules="[Workspace Policy] Stay strictly inside workspace root.",
        tools=tools,
        permission_rules=[coding_high_risk_permission_rule],
        metadata={"workspace": str(root)},
    )
