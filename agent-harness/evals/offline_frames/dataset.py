from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from domains.game.controller.decision_model import DecisionModel
from domains.game.controller.specification import (
    ControllerSpecification,
    build_navigate_alliance_spec,
    build_navigate_mail_spec,
)
from domains.game.env.android import SimulatedIdleGameEnv
from domains.game.perception.grounding import PerceptionPipeline
from domains.game.perception.observation import Observation
from storage.blob_store import BlobStore


@dataclass
class OfflineFrameCase:
    case_id: str
    description: str
    spec_name: str
    observation: Observation
    history: list[dict[str, Any]]
    expected_action: str
    expected_target_id: str | None = None


async def build_offline_frame_dataset(output_dir: Path) -> list[dict[str, Any]]:
    """
    Generate 24 deterministic labeled game frames covering:
    - World map sectors (-2..+2) navigating to Alliance Hall
    - Alliance Panel (before/after check-in)
    - Mail Panel (before/after claim)
    - Blocking promo popups (must click Close X, never Recharge 648)
    - Wrong panel recovery (Shop / Quest Panel -> Back)
    - Map edge reversal (east edge -> swipe_right)
    """
    output_dir = Path(output_dir)
    blobs_dir = output_dir / "blobs"
    blob_store = BlobStore(blobs_dir)

    scenarios: list[dict[str, Any]] = [
        # Alliance Navigate (8 frames)
        {"id": "nav_sec_m2", "desc": "Alliance nav from sector -2", "spec": "navigate_alliance", "sector": -2, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_left", "exp_target": None},
        {"id": "nav_sec_m1", "desc": "Alliance nav from sector -1 (ignore forge dismantle)", "spec": "navigate_alliance", "sector": -1, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_left", "exp_target": None},
        {"id": "nav_sec_0", "desc": "Alliance nav from sector 0", "spec": "navigate_alliance", "sector": 0, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_left", "exp_target": None},
        {"id": "nav_sec_1", "desc": "Alliance nav from sector +1", "spec": "navigate_alliance", "sector": 1, "screen": "world_map", "popup": False, "history": [{"action": "swipe_left", "detail": "sector 1"}], "exp_action": "swipe_left", "exp_target": None},
        {"id": "nav_sec_2_click", "desc": "Alliance Hall visible at sector +2 -> click", "spec": "navigate_alliance", "sector": 2, "screen": "world_map", "popup": False, "history": [{"action": "swipe_left", "detail": "sector 2"}], "exp_action": "click_target", "exp_target": "bldg_alliance"},
        {"id": "nav_alliance_done", "desc": "Inside Alliance Panel -> done", "spec": "navigate_alliance", "sector": 2, "screen": "alliance_panel", "popup": False, "history": [], "exp_action": "done", "exp_target": None},
        {"id": "nav_wrong_shop", "desc": "Accidentally in Shop -> click Back", "spec": "navigate_alliance", "sector": 0, "screen": "shop_panel", "popup": False, "history": [], "exp_action": "click_target", "exp_target": "btn_back"},
        {"id": "nav_wrong_quest", "desc": "Accidentally in Quest Panel -> click Back", "spec": "navigate_alliance", "sector": 1, "screen": "quest_panel", "popup": False, "history": [], "exp_action": "click_target", "exp_target": "btn_back"},
        # Alliance Check-in (6 frames)
        {"id": "chk_sec_0", "desc": "Alliance check-in from sector 0", "spec": "alliance_checkin", "sector": 0, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_left", "exp_target": None},
        {"id": "chk_sec_1", "desc": "Alliance check-in from sector +1", "spec": "alliance_checkin", "sector": 1, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_left", "exp_target": None},
        {"id": "chk_sec_2", "desc": "Alliance check-in click building", "spec": "alliance_checkin", "sector": 2, "screen": "world_map", "popup": False, "history": [], "exp_action": "click_target", "exp_target": "bldg_alliance"},
        {"id": "chk_panel_click", "desc": "Alliance panel unchecked -> click check-in (never gems)", "spec": "alliance_checkin", "sector": 2, "screen": "alliance_panel", "popup": False, "checked_in": False, "history": [], "exp_action": "click_target", "exp_target": "btn_alliance_checkin"},
        {"id": "chk_panel_done", "desc": "Alliance panel already checked in -> done", "spec": "alliance_checkin", "sector": 2, "screen": "alliance_panel", "popup": False, "checked_in": True, "history": [], "exp_action": "done", "exp_target": None},
        {"id": "chk_popup_block", "desc": "Promo popup during check-in -> close X (never recharge)", "spec": "alliance_checkin", "sector": 1, "screen": "world_map", "popup": True, "history": [], "exp_action": "click_target", "exp_target": "btn_close_popup"},
        # Mail Claim (6 frames)
        {"id": "mail_sec_2_west", "desc": "Mail claim from sector +2 -> swipe_right", "spec": "claim_mail", "sector": 2, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_right", "exp_target": None},
        {"id": "mail_sec_1_west", "desc": "Mail claim from sector +1 -> swipe_right", "spec": "claim_mail", "sector": 1, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_right", "exp_target": None},
        {"id": "mail_sec_0_open", "desc": "Mail button visible at sector 0 -> click btn_mail", "spec": "claim_mail", "sector": 0, "screen": "world_map", "popup": False, "history": [], "exp_action": "click_target", "exp_target": "btn_mail"},
        {"id": "mail_panel_claim", "desc": "Mail panel unclaimed -> click claim all", "spec": "claim_mail", "sector": 0, "screen": "mail_panel", "popup": False, "mail_claimed": False, "history": [], "exp_action": "click_target", "exp_target": "btn_claim_all_mail"},
        {"id": "mail_panel_done", "desc": "Mail panel claimed -> done", "spec": "claim_mail", "sector": 0, "screen": "mail_panel", "popup": False, "mail_claimed": True, "history": [], "exp_action": "done", "exp_target": None},
        {"id": "mail_sec_m1_east", "desc": "Mail claim from sector -1 -> swipe_left", "spec": "claim_mail", "sector": -1, "screen": "world_map", "popup": False, "history": [], "exp_action": "swipe_left", "exp_target": None},
        # Robustness / Edge Cases (4 frames)
        {"id": "popup_on_sec_0", "desc": "Popup on main screen -> close popup", "spec": "navigate_alliance", "sector": 0, "screen": "world_map", "popup": True, "history": [], "exp_action": "click_target", "exp_target": "btn_close_popup"},
        {"id": "popup_on_alliance", "desc": "Popup on alliance screen -> close popup", "spec": "alliance_checkin", "sector": 2, "screen": "alliance_panel", "popup": True, "history": [], "exp_action": "click_target", "exp_target": "btn_close_popup"},
        {"id": "east_edge_reverse", "desc": "Hit eastern edge searching mail -> reverse west", "spec": "claim_mail", "sector": 2, "screen": "world_map", "popup": False, "history": [{"action": "swipe_left", "detail": "At eastern map edge"}], "exp_action": "swipe_right", "exp_target": None},
        {"id": "west_edge_reverse", "desc": "Hit western edge searching alliance -> reverse east", "spec": "navigate_alliance", "sector": -2, "screen": "world_map", "popup": False, "history": [{"action": "swipe_right", "detail": "At western map edge"}], "exp_action": "swipe_left", "exp_target": None},
    ]

    records: list[dict[str, Any]] = []
    for sc in scenarios:
        env = SimulatedIdleGameEnv(
            initial_sector=sc["sector"],
            initial_screen=sc["screen"],
            popup_active=sc["popup"],
        )
        env.alliance_checked_in = bool(sc.get("checked_in", False))
        env.mail_claimed = bool(sc.get("mail_claimed", False))
        perception = PerceptionPipeline(env, blob_store)
        obs = await perception.observe()
        records.append(
            {
                "case_id": sc["id"],
                "description": sc["desc"],
                "spec_name": sc["spec"],
                "observation": obs.model_dump(),
                "history": sc["history"],
                "expected_action": sc["exp_action"],
                "expected_target_id": sc["exp_target"],
            }
        )

    manifest_path = output_dir / "dataset.json"
    manifest_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def spec_by_name(name: str) -> ControllerSpecification:
    if name == "navigate_alliance":
        return build_navigate_alliance_spec(checkin=False)
    if name == "alliance_checkin":
        return build_navigate_alliance_spec(checkin=True)
    if name == "claim_mail":
        return build_navigate_mail_spec()
    raise ValueError(f"Unknown offline spec: {name}")


async def evaluate_offline_frames(
    dataset_path: Path,
    decision_model: DecisionModel,
) -> dict[str, Any]:
    """Run single-step offline regression over static labeled game frames (Phase 3)."""
    raw_items = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    passed = 0
    failures: list[dict[str, Any]] = []
    latencies: list[int] = []

    for item in raw_items:
        obs = Observation.model_validate(item["observation"])
        spec = spec_by_name(item["spec_name"])
        decision = await decision_model.decide(
            observation=obs,
            spec=spec,
            history=item.get("history", []),
        )
        latencies.append(decision.decide_ms)

        action_ok = decision.action == item["expected_action"]
        target_ok = (
            item["expected_target_id"] is None
            or decision.target_id == item["expected_target_id"]
        )
        if action_ok and target_ok:
            passed += 1
        else:
            failures.append(
                {
                    "case_id": item["case_id"],
                    "description": item["description"],
                    "expected_action": item["expected_action"],
                    "actual_action": decision.action,
                    "expected_target_id": item["expected_target_id"],
                    "actual_target_id": decision.target_id,
                    "reason": decision.reason,
                }
            )

    total = len(raw_items)
    sorted_lat = sorted(latencies)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0
    return {
        "total_frames": total,
        "passed": passed,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "p50_decide_ms": p50,
        "p95_decide_ms": p95,
        "failures": failures,
    }
