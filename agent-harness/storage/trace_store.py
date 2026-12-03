from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.events import TraceEvent


class JsonlTraceSink:
    """Append-only JSONL EventSink implementing Section 06 trace layout."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: TraceEvent) -> None:
        line = json.dumps(event.to_flat_dict(), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


class TraceStore:
    """Manages JSONL trace files for reading, querying, and replay."""

    def __init__(self, traces_dir: Path) -> None:
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, trace_id: str) -> Path:
        return self.traces_dir / f"{trace_id}.jsonl"

    def create_sink(self, trace_id: str) -> JsonlTraceSink:
        return JsonlTraceSink(self.path_for(trace_id))

    @staticmethod
    def load_jsonl(path: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        return records

    def list_traces(self) -> list[Path]:
        return sorted(self.traces_dir.glob("*.jsonl"))
