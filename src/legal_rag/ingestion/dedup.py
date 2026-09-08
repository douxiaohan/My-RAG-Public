"""文件完整性检查与去重（SHA256 指纹 + 持久化 manifest）。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


class FileDeduper:
    """基于 SHA256 的文件完整性检查与去重。

    - 大文件分块（8KB）流式计算哈希，避免整读入内存。
    - 可选持久化 manifest（JSON），跨运行跳过已摄取文件（幂等摄取的第一步）。
    - ``dedupe`` 返回「(路径, 摘要)」列表，仅包含本次新增的未见过文件。
    """

    def __init__(self, manifest_path: str | None = None) -> None:
        self.manifest_path = manifest_path
        self._seen: dict[str, str] = {}  # sha256 -> path
        if manifest_path and os.path.exists(manifest_path):
            with open(manifest_path, encoding="utf-8") as f:
                data = json.load(f)
            self._seen = data.get("files", {})

    @staticmethod
    def hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def hash_file(path: str | Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def is_duplicate(self, digest: str) -> bool:
        return digest in self._seen

    def mark_seen(self, digest: str, path: str) -> None:
        self._seen[digest] = path

    def dedupe(self, paths: list[str]) -> list[tuple[str, str]]:
        """返回本次新增（未见过的）文件的 ``(path, digest)``，并在内存中标记。"""
        out: list[tuple[str, str]] = []
        for p in paths:
            digest = self.hash_file(p)
            if self.is_duplicate(digest):
                continue
            self.mark_seen(digest, p)
            out.append((p, digest))
        return out

    def save(self) -> None:
        """持久化 manifest 到磁盘（若配置了 manifest_path）。"""
        if not self.manifest_path:
            return
        dirname = os.path.dirname(self.manifest_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump({"files": self._seen}, f, ensure_ascii=False, indent=2)
