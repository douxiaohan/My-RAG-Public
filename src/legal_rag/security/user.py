"""User 上下文模型：来自应用层认证（私有化对接 SSO/LDAP），注入每次检索/生成调用。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class User:
    """一次问答的请求主体。

    - ``user_id``：唯一标识（工号/账号）。
    - ``roles``：角色列表，如 ``["legal", "contract_manager"]``。
    - ``departments``：所属部门列表（权限过滤按部门命中）。
    - ``clearance_level``：涉密阈值，与 chunk 的 ``sensitive_level`` 对齐（越高可见越多）。
    """

    user_id: str
    roles: list[str] = field(default_factory=list)
    departments: list[str] = field(default_factory=list)
    clearance_level: int = 0

    def validate(self) -> list[str]:
        """返回问题列表（空列表表示合法）。不抛异常，便于上层聚合报告。"""
        issues: list[str] = []
        if not isinstance(self.user_id, str) or not self.user_id.strip():
            issues.append("user_id 不能为空")
        if not isinstance(self.roles, list) or any(not isinstance(r, str) for r in self.roles):
            issues.append("roles 必须是字符串列表")
        if not isinstance(self.departments, list) or any(not isinstance(d, str) for d in self.departments):
            issues.append("departments 必须是字符串列表")
        if (
            isinstance(self.clearance_level, bool)
            or not isinstance(self.clearance_level, int)
            or self.clearance_level < 0
        ):
            issues.append("clearance_level 必须是非负整数")
        return issues

    def is_valid(self) -> bool:
        return not self.validate()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "User":
        """从认证层传入的 dict 构造（容忍缺失字段，赋默认值）。"""
        return cls(
            user_id=str(data.get("user_id", "")),
            roles=list(data.get("roles") or []),
            departments=list(data.get("departments") or []),
            clearance_level=int(data.get("clearance_level", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "roles": list(self.roles),
            "departments": list(self.departments),
            "clearance_level": self.clearance_level,
        }
