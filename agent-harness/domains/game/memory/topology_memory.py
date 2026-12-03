from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from core.session import Session
from storage.session_store import SessionStore

DEFAULT_TOPOLOGY_PATH = (
    Path(__file__).resolve().parents[1] / "knowledge" / "clinic_topology.yaml"
)


class SemanticTopologyMemory:
    """
    Layer 3 Semantic & Topological Memory + Visual Reference Registry.

    Dynamically injects scene-specific transitions, indoor spatial hints (`offscreen_hints`),
    and common popup recipes so System Two always has accurate context for the active scene
    without bloating the static prompt with unrelated game areas.
    """

    def __init__(self, topology_path: Path | str | None = None) -> None:
        self.topology_path = Path(topology_path) if topology_path else DEFAULT_TOPOLOGY_PATH
        self._data: dict[str, Any] = {}
        if self.topology_path.exists():
            self._data = yaml.safe_load(self.topology_path.read_text(encoding="utf-8")) or {}

    def lookup_for_scene(self, current_scene: str, task: str = "") -> str:
        scenes = self._data.get("scenes") or {}
        scene_cfg = scenes.get(current_scene)

        lines: list[str] = ["[Layer 3 · Semantic Scene Topology Memory]"]
        if scene_cfg:
            lines.append(f"Current Scene ({current_scene}): {scene_cfg.get('description', '')}")
            for tr in scene_cfg.get("transitions") or []:
                lines.append(f"- Transition -> {tr.get('to')} ({tr.get('via')}): {tr.get('hint')}")
            for sh in scene_cfg.get("spatial_hints") or []:
                lines.append(f"- Spatial Hint [{sh.get('target')}]: {sh.get('hint')}")
            for pit in scene_cfg.get("pitfalls") or []:
                lines.append(f"- Pitfall: {pit}")
        else:
            # Unknown scene: provide compact map overview of all known scenes
            for sname, cfg in scenes.items():
                lines.append(f"- Scene `{sname}`: {cfg.get('description', '')[:120]}")
                for tr in (cfg.get("transitions") or [])[:1]:
                    lines.append(f"    -> {tr.get('to')}: {tr.get('hint', '')[:140]}")

        popups = self._data.get("common_popups") or []
        if popups:
            lines.append("Common Popup Handling:")
            for p in popups[:4]:
                lines.append(f"- {p.get('name')}: {p.get('action')}")

        _ = task
        return "\n".join(lines)


class EpisodicPlaybookMemory:
    """
    Layer 4 Episodic & Procedural Memory backed by SessionStore (SQLite).

    Implements core.loop.MemoryProvider:
    - Retrieves top-K verified playbooks / past run summaries at task start
    - Records verified successful multi-step trajectories when a run completes
    """

    def __init__(self, store: SessionStore) -> None:
        self.store = store

    def retrieve_context(self, task: str, *, domain: str) -> str:
        entries = self.store.search_memory(domain=domain, query=task, limit=4)
        if not entries:
            return ""
        lines = ["[Layer 4 · Verified Past Playbooks & Experience]"]
        for idx, item in enumerate(entries, start=1):
            lines.append(f"{idx}. [{item.get('kind', 'experience')}] {item.get('key', '')}: {item.get('content', '')}")
        return "\n".join(lines)

    def record_experience(self, session: Session, *, summary: str) -> None:
        ws = session.state.get("sash_working_state")
        milestones_brief: list[str] = []
        if ws is not None:
            ms_list = getattr(ws, "milestones", None) or (ws.get("milestones", []) if isinstance(ws, dict) else [])
            for m in ms_list:
                stage = getattr(m, "stage", None) or (m.get("stage", "") if isinstance(m, dict) else "")
                scene = getattr(m, "scene", None) or (m.get("scene", "") if isinstance(m, dict) else "")
                msum = getattr(m, "summary", None) or (m.get("summary", "") if isinstance(m, dict) else "")
                milestones_brief.append(f"{stage}@{scene}: {msum[:80]}")

        content = summary
        if milestones_brief:
            content += "\nMilestones: " + " -> ".join(milestones_brief[-6:])

        self.store.add_memory(
            domain=session.domain,
            kind="playbook",
            key=session.task[:120],
            content=content[:1200],
            metadata={
                "session_id": session.session_id,
                "steps": session.step,
                "status": session.status,
            },
        )
