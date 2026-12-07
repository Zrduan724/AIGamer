from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


class BudgetConfig(BaseModel):
    max_steps: int = 1_000_000
    max_wall_seconds: float = 600.0
    max_tokens: int = 10_000_000_000
    max_cost_usd: float = 1_000_000.0


class ContextConfig(BaseModel):
    max_image_frames: int = 3
    max_history_messages: int = 40
    compact_threshold_messages: int = 24
    keep_recent_messages: int = 10
    enable_prompt_cache_layout: bool = True


class StorageConfig(BaseModel):
    data_dir: Path = Field(default_factory=lambda: Path("runs"))
    blobs_dirname: str = "blobs"
    traces_dirname: str = "traces"
    db_filename: str = "harness.db"

    @property
    def blobs_dir(self) -> Path:
        return self.data_dir / self.blobs_dirname

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / self.traces_dirname

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename


class HarnessConfig(BaseModel):
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    default_tool_timeout_s: float = 30.0
    transient_max_retries: int = 2
    transient_backoff_s: float = 0.2
