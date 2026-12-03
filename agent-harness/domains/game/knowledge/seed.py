from __future__ import annotations

from storage.session_store import SessionStore


DEFAULT_GAME_KNOWLEDGE = [
    (
        "world_map_topology",
        "World map has 5 horizontal sectors (-2..+2). Sector 0 has Mail & Idle Chest; Sector +2 has Alliance Hall (联盟建筑).",
    ),
    (
        "alliance_daily_flow",
        "To complete daily alliance check-in: navigate to Sector +2 -> enter Alliance Hall -> click btn_alliance_checkin.",
    ),
    (
        "popup_recovery",
        "Unexpected promotional popups block world map swipes. Click btn_close_popup (Close X) immediately.",
    ),
]


def seed_game_knowledge(store: SessionStore) -> None:
    existing = store.search_memory("world_map", domain="game", limit=10)
    existing_keys = {e["key"] for e in existing}
    for key, content in DEFAULT_GAME_KNOWLEDGE:
        if key not in existing_keys:
            store.add_memory(domain="game", kind="knowledge", key=key, content=content)
