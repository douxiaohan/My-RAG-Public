"""AuditLogger：append-only 审计日志 + 哈希链（三类事件 + 脱敏）。

职责（DEV_SPEC 5.8.4）：回答「谁在何时做了什么」——合规证据，append-only、不可篡改，
与 trace（技术诊断）分库存放，通过 ``trace_id`` 打通。

- **三类事件**：查询（query）、访问（access）、拦截（block）；另有脱敏（redaction）。
- **哈希链**：每条记录 ``prev_hash = sha256(上一条)``，``record_hash = sha256(本记录字段)``，
  :meth:`verify_chain` 可检测任意字段篡改。
- **append-only 持久化**：:meth:`save` 只追加新增记录；:meth:`load` 读回可继续校验。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


@dataclass
class AuditRecord:
    """单条审计记录（append-only，不可变）。"""

    timestamp: str
    user_id: str
    action: str          # query / access / block / redaction
    target: str          # 目标（如 chunk_ids 或问题）
    trace_id: str
    result: Any          # 结果/详情（JSON 可序列化）
    reason: str
    prev_hash: str
    record_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuditLogger:
    """append-only 审计日志（内存 + 哈希链）。"""

    def __init__(self, records: list[AuditRecord] | None = None) -> None:
        self._records: list[AuditRecord] = list(records or [])
        self._saved = len(self._records)

    # ---- 事件写入 ----

    def log(
        self,
        user: Any,
        action: str,
        target: Any = "",
        result: Any = None,
        reason: str = "",
        trace_id: str = "",
    ) -> AuditRecord:
        """追加一条记录，自动接续哈希链。"""
        prev = self._records[-1].record_hash if self._records else ""
        rec = AuditRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            user_id=self._uid(user),
            action=action,
            target=self._target(target),
            trace_id=trace_id or "",
            result=result,
            reason=reason or "",
            prev_hash=prev,
        )
        rec.record_hash = self._hash(rec)
        self._records.append(rec)
        return rec

    def log_query(self, user: Any, question: str, answer: Any, citations: Any, trace_id: str = "") -> AuditRecord:
        return self.log(
            user, "query", target=question,
            result={"question": question, "answer": answer, "citations": citations},
            trace_id=trace_id,
        )

    def log_access(self, user: Any, chunk_ids: list[str], action: str = "retrieve", trace_id: str = "") -> AuditRecord:
        return self.log(user, "access", target=chunk_ids, result={"access_action": action}, trace_id=trace_id)

    def log_block(self, user: Any, reason: str, trace_id: str = "") -> AuditRecord:
        return self.log(user, "block", result={"blocked": True}, reason=reason, trace_id=trace_id)

    def log_redaction(self, user: Any, records: list[Any], trace_id: str = "") -> AuditRecord:
        return self.log(
            user, "redaction",
            result=[r.to_dict() for r in records], trace_id=trace_id,
        )

    # ---- 访问器 ----

    def records(self) -> list[AuditRecord]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[AuditRecord]:
        return iter(self._records)

    def verify_chain(self) -> bool:
        """校验哈希链完整性（检测任意字段篡改）。"""
        for i, rec in enumerate(self._records):
            if rec.record_hash != self._hash(rec):
                return False
            if i > 0 and rec.prev_hash != self._records[i - 1].record_hash:
                return False
        return True

    # ---- 序列化 / 持久化 ----

    def to_jsonl(self) -> str:
        return "\n".join(
            json.dumps(r.to_dict(), ensure_ascii=False, default=str) for r in self._records
        )

    @classmethod
    def from_jsonl(cls, text: str) -> "AuditLogger":
        records: list[AuditRecord] = []
        for line in (text or "").splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(AuditRecord(**json.loads(line)))
        return cls(records)

    def save(self, path: str | Path) -> int:
        """append-only 落盘：只追加自上次保存以来的新记录，返回追加条数。"""
        path = Path(path)
        before = self._saved
        with path.open("a", encoding="utf-8") as f:
            for rec in self._records[before:]:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False, default=str) + "\n")
        self._saved = len(self._records)
        return len(self._records) - before

    @classmethod
    def load(cls, path: str | Path) -> "AuditLogger":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_jsonl(path.read_text(encoding="utf-8"))

    # ---- 内部 ----

    @staticmethod
    def _uid(user: Any) -> str:
        if isinstance(user, str):
            return user
        return getattr(user, "user_id", "") or str(user)

    @staticmethod
    def _target(obj: Any) -> str:
        if obj is None:
            return ""
        if isinstance(obj, str):
            return obj
        return json.dumps(obj, ensure_ascii=False, default=str)

    @staticmethod
    def _hash(rec: AuditRecord) -> str:
        payload = rec.to_dict()
        payload.pop("record_hash", None)
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
