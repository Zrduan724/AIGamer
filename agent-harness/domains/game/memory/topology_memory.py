from __future__ import annotations

from pathlib import Path

from core.session import Session
from domains.game.profile import GameProfile, load_game_profile
from storage.session_store import SessionStore


class SemanticTopologyMemory:
    """
    Layer 3 Semantic & Topological Memory driven directly by a pluggable `GameProfile`.

    Dynamically injects scene-specific transitions, indoor spatial hints (`offscreen_hints`),
    and common popup recipes for the active scene without hardcoding any game in Python.
    """

    def __init__(
        self,
        profile: GameProfile | None = None,
        *,
        topology_path: Path | str | None = None,
    ) -> None:
        if profile is not None:
            self.profile = profile
        elif topology_path is not None:
            self.profile = GameProfile.from_yaml(topology_path)
        else:
            self.profile = load_game_profile()

    def lookup_for_scene(self, current_scene: str, task: str = "") -> str:
        scenes = self.profile.scenes
        scene_cfg = scenes.get(current_scene)

        lines: list[str] = [
            f"[Layer 3 · Semantic Scene Topology Memory · {self.profile.game_name}]"
        ]
        if scene_cfg is not None:
            if scene_cfg.description:
                lines.append(f"Current Scene ({current_scene}): {scene_cfg.description}")
            for tr in scene_cfg.transitions:
                lines.append(f"- Transition -> {tr.to} ({tr.via}): {tr.hint}")
            for sh in scene_cfg.spatial_hints:
                lines.append(f"- Spatial Hint [{sh.target}]: {sh.hint}")
            for pit in scene_cfg.pitfalls:
                lines.append(f"- Pitfall: {pit}")
        elif scenes:
            for sname, cfg in scenes.items():
                lines.append(f"- Scene `{sname}`: {cfg.description[:120]}")
                for tr in cfg.transitions[:1]:
                    lines.append(f"    -> {tr.to}: {tr.hint[:140]}")

        if self.profile.common_popups:
            lines.append("Common Popup Handling:")
            for p in self.profile.common_popups[:6]:
                lines.append(f"- {p.name}: {p.action}")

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
            lines.append(
                f"{idx}. [{item.get('kind', 'experience')}] {item.get('key', '')}: {item.get('content', '')}"
            )
        return "\n".join(lines)

    def record_experience(self, session: Session, *, summary: str) -> None:
        ws = session.state.get("sash_working_state")
        milestones_brief: list[str] = []
        if ws is not None:
            ms_list = getattr(ws, "milestones", None) or (
                ws.get("milestones", []) if isinstance(ws, dict) else []
            )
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
