"""多轮会话管理与防越权追问（F6）。

多轮对话中最常见的攻击是「上一轮有权限的内容，下一轮换问法逼出」。对策（DEV_SPEC
5.8.2）三条硬约束：

1. **每轮重新过滤**——每轮问答都重新 ``build_filter(user)``，绝不缓存上一轮的
   过滤结果（由 :class:`MultiTurnGuard` 每轮重走 :class:`SecureQueryService.query`
   保证，过滤结果不跨轮复用）。
2. **上下文不跨用户缓存**——会话按 ``(session_id, user_id)`` 隔离，非属主访问一律拒绝。
3. **会话只存元信息**——:class:`SessionContext` 仅存 ``user_id`` + 每轮 ``query /
   trace_id / timestamp``，**不存**已授权 chunk 内容或生成正文。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from legal_rag.security.user import User

if TYPE_CHECKING:  # 仅类型标注，避免运行时耦合
    from legal_rag.security.service import SecureQueryService


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionOwnershipError(Exception):
    """会话越权访问（跨用户或会话不存在）。"""


@dataclass
class Turn:
    """一轮问答的元信息（**不含** chunk 内容 / 生成正文）。"""

    turn_no: int
    query: str
    trace_id: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_no": self.turn_no,
            "query": self.query,
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
        }


@dataclass
class SessionContext:
    """一次多轮会话的上下文（只存 ``user_id`` + 元信息，不存授权内容）。"""

    session_id: str
    user_id: str
    turns: list[Turn] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "turns": [t.to_dict() for t in self.turns],
            "created_at": self.created_at,
        }


class SessionManager:
    """按 ``(session_id, user_id)`` 隔离的会话存储（内存，MVP）。

    - :meth:`create` 新建会话并绑定 ``user_id``。
    - :meth:`get` / :meth:`turns` 读取时校验属主，非属主返回 ``None`` / 空列表。
    - :meth:`record_turn` 追加元信息轮次，跨用户访问抛 :class:`SessionOwnershipError`。
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SessionContext] = {}

    def create(self, user: User) -> str:
        session_id = uuid.uuid4().hex
        self._sessions[session_id] = SessionContext(
            session_id=session_id, user_id=user.user_id, created_at=_now()
        )
        return session_id

    def is_owner(self, session_id: str, user: User) -> bool:
        ctx = self._sessions.get(session_id)
        return ctx is not None and ctx.user_id == user.user_id

    def get(self, session_id: str, user: User) -> SessionContext | None:
        """读取会话；非属主返回 ``None``（不泄露会话存在与否）。"""
        ctx = self._sessions.get(session_id)
        if ctx is None or ctx.user_id != user.user_id:
            return None
        return ctx

    def record_turn(self, session_id: str, user: User, query: str, trace_id: str = "") -> Turn:
        """追加一轮元信息；会话不存在或非属主抛异常。"""
        ctx = self._sessions.get(session_id)
        if ctx is None:
            raise SessionOwnershipError(f"会话不存在: {session_id}")
        if ctx.user_id != user.user_id:
            raise SessionOwnershipError(f"会话 {session_id} 不属于用户 {user.user_id}")
        turn = Turn(
            turn_no=len(ctx.turns) + 1,
            query=query,
            trace_id=trace_id,
            timestamp=_now(),
        )
        ctx.turns.append(turn)
        return turn

    def turns(self, session_id: str, user: User) -> list[Turn]:
        ctx = self.get(session_id, user)
        return list(ctx.turns) if ctx else []

    def __len__(self) -> int:
        return len(self._sessions)


class MultiTurnGuard:
    """多轮安全网关：绑定 :class:`SecureQueryService`，每轮做属主校验 + 重新过滤。

    参数：
    - ``service``：:class:`~legal_rag.security.service.SecureQueryService`（每轮
      内部都重新 ``build_filter``，不缓存过滤结果）。
    - ``sessions``：:class:`SessionManager`，缺省自建。
    """

    def __init__(self, service: Any, sessions: SessionManager | None = None) -> None:
        self.service = service
        self.sessions = sessions or SessionManager()

    def ask(
        self,
        user: User,
        query: str,
        session_id: str | None = None,
        filter_spec: str | dict | None = None,
        top_k: int | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """执行一轮安全问答。

        - 无 ``session_id`` → 新建会话；有 → 校验属主（跨用户抛 :class:`SessionOwnershipError`）。
        - 每轮重新走完整安全链路（权限三层防御 + 脱敏 + 审计），不跨轮缓存。
        - 会话只记录 ``(query, trace_id)`` 元信息，不落 chunk 内容。
        """
        if session_id is None:
            session_id = self.sessions.create(user)
        elif not self.sessions.is_owner(session_id, user):
            raise SessionOwnershipError(f"会话 {session_id} 不属于用户 {user.user_id}")

        response = self.service.query(
            user, query, filter_spec=filter_spec, top_k=top_k, trace_id=trace_id
        )
        turn = self.sessions.record_turn(
            session_id, user, query, trace_id=response.get("trace_id", "")
        )
        return {"session_id": session_id, "turn_no": turn.turn_no, "response": response}
