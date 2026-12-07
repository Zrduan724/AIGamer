from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


class JoystickProfile(BaseModel):
    """Game-specific virtual joystick geometry & camera defaults."""

    anchor_norm: tuple[float, float] = (0.50, 0.70)
    radius_norm: float = 0.14
    avatar_center_norm: tuple[float, float] = (0.50, 0.50)
    scroll_region_norm: tuple[float, float, float, float] = (0.12, 0.25, 0.55, 0.72)


class PopupBannerProfile(BaseModel):
    """Optional HSV color signature for fast (<2ms) modal reward banner detection."""

    enabled: bool = False
    roi_norm: tuple[float, float, float, float] = (0.12, 0.24, 0.88, 0.42)
    hsv_lower: tuple[int, int, int] = (95, 90, 100)
    hsv_upper: tuple[int, int, int] = (130, 255, 255)
    min_fraction: float = 0.08
    label: str = "reward_banner"


class PerceptionProfile(BaseModel):
    """Game-specific perception & motion/popup detection hints."""

    dark_overlay_ratio: float = 0.78
    dark_overlay_max_luma: float = 56.0
    popup_examples_hint: str = "reward overlays, confirmation dialogs, notices, or story dialogues"
    popup_close_hint: str = (
        "the primary claim/confirm/close button (such as 'Confirm', 'Claim', 'OK', 'X', or tap-to-continue area)"
    )
    popup_banner: PopupBannerProfile = Field(default_factory=PopupBannerProfile)


class SceneTransition(BaseModel):
    to: str
    via: str = "gui"
    hint: str = ""


class SpatialHint(BaseModel):
    target: str
    hint: str


class SceneProfile(BaseModel):
    """Declarative definition of one recognizable game scene."""

    description: str = ""
    probe_question: str = ""
    is_modal: bool = False
    priority: int = 0
    transitions: list[SceneTransition] = Field(default_factory=list)
    spatial_hints: list[SpatialHint] = Field(default_factory=list)
    pitfalls: list[str] = Field(default_factory=list)


class CommonPopupRule(BaseModel):
    name: str
    action: str


class GameProfile(BaseModel):
    """
    Zero-code pluggable Game Profile.

    Encapsulates ALL game-specific knowledge—scene classifier questions, virtual joystick
    geometry, popup heuristics, prompt hints, and Layer 3 semantic topology—so onboarding
    a brand-new mobile game requires adding one YAML file instead of editing Python code.
    """

    game_id: str = "generic_mobile_game"
    game_name: str = "Generic Mobile Game"
    package_name: str = ""
    domain_name: str = "game_live"
    orientation: str = "portrait"  # portrait | landscape
    extra_system_instructions: str = ""
    joystick: JoystickProfile = Field(default_factory=JoystickProfile)
    perception: PerceptionProfile = Field(default_factory=PerceptionProfile)
    scenes: dict[str, SceneProfile] = Field(default_factory=dict)
    common_popups: list[CommonPopupRule] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def generic(cls) -> GameProfile:
        """Zero-prior profile for testing completely unseen mobile games out of the box."""
        return cls(
            game_id="generic",
            game_name="Mobile Game (Zero-Prior Generic Profile)",
            scenes={
                "modal_popup": SceneProfile(
                    description="A modal popup, reward overlay, notice dialog, or character dialogue is covering normal gameplay.",
                    probe_question=(
                        "Is a modal popup, reward overlay, system notice dialog, or story dialogue "
                        "currently covering and blocking normal gameplay?"
                    ),
                    is_modal=True,
                    priority=100,
                ),
                "gameplay": SceneProfile(
                    description="Main interactive gameplay screen (overworld, indoor map, or active stage).",
                    probe_question="Is normal interactive gameplay (map, character, or main screen) visible with no blocking modal?",
                    priority=10,
                ),
            },
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> GameProfile:
        p = Path(path)
        if not p.exists():
            # Allow passing bare profile name like "last_asylum" or "generic"
            candidate = PROFILES_DIR / f"{path}.yaml"
            if candidate.exists():
                p = candidate
            elif str(path).strip().lower() == "generic":
                return cls.generic()
            else:
                raise FileNotFoundError(f"GameProfile YAML not found: {path}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def scene_probe_questions(self) -> dict[str, str]:
        """Build Jev multi-Noul scene classifier questions dynamically from YAML scenes."""
        questions: dict[str, str] = {}
        for name, sc in self.scenes.items():
            q = sc.probe_question.strip()
            if q:
                questions[name] = q
        if not questions:
            questions["modal_popup"] = (
                "Is a modal popup, reward screen, notice dialog, or dialogue currently blocking normal gameplay?"
            )
        return questions

    def classify_scene(self, probs: dict[str, float]) -> str:
        """
        Classify active scene from Jev multi-Noul probabilities:
        1. Modal scenes (`is_modal=True`) take priority when prob >= 0.65.
        2. Otherwise pick highest-probability non-modal scene with prob >= 0.55.
        """
        if not probs:
            return "unknown"

        modal_hits = [
            (sc.priority, probs.get(name, 0.0), name)
            for name, sc in self.scenes.items()
            if sc.is_modal and probs.get(name, 0.0) >= 0.65
        ]
        if modal_hits:
            modal_hits.sort(reverse=True)
            return modal_hits[0][2]

        non_modal_hits = [
            (sc.priority, probs.get(name, 0.0), name)
            for name, sc in self.scenes.items()
            if not sc.is_modal and probs.get(name, 0.0) >= 0.55
        ]
        if non_modal_hits:
            non_modal_hits.sort(reverse=True)
            return non_modal_hits[0][2]

        # Fallback if scenes dict didn't specify entries matching probs keys
        best_name, best_prob = max(probs.items(), key=lambda kv: kv[1])
        return best_name if best_prob >= 0.55 else "unknown"

    def scene_names_summary(self) -> str:
        if not self.scenes:
            return "gameplay, modal_popup"
        return ", ".join(self.scenes.keys())


def load_game_profile(profile: str | Path | GameProfile | None = None) -> GameProfile:
    """Resolve a GameProfile from instance, file path, profile ID, or default Last Asylum profile."""
    if isinstance(profile, GameProfile):
        return profile
    if profile is None:
        default_yaml = PROFILES_DIR / "last_asylum.yaml"
        return GameProfile.from_yaml(default_yaml) if default_yaml.exists() else GameProfile.generic()
    return GameProfile.from_yaml(profile)
