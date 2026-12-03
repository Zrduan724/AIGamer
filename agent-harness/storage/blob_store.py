from __future__ import annotations

import hashlib
from pathlib import Path


class BlobStore:
    """Content-addressed binary store for screenshots (`blobs/<sha256>.png`)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes, *, ext: str = "png") -> str:
        digest = hashlib.sha256(data).hexdigest()[:16]
        filename = f"{digest}.{ext.lstrip('.')}"
        target = self.root_dir / filename
        if not target.exists():
            target.write_bytes(data)
        return f"blobs/{filename}"

    def resolve(self, ref: str) -> Path:
        clean = ref.replace("\\", "/")
        if clean.startswith("blobs/"):
            return self.root_dir / clean[len("blobs/") :]
        return self.root_dir / clean

    def read_bytes(self, ref: str) -> bytes:
        return self.resolve(ref).read_bytes()

    def exists(self, ref: str) -> bool:
        return self.resolve(ref).exists()
