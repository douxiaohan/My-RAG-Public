"""权限字段定义与 chunk 元数据权限校验（F1）。

每个 chunk 的 ``metadata`` 携带权限字段（统一元数据，见 C7）：

    department / owner / access_policy / sensitive_level

本模块定义这些字段的契约并校验其合法性。权限过滤（三层纵深防御）见 F2 的
:class:`PermissionFilter`。
"""

from __future__ import annotations

from typing import Any

from legal_rag.security.user import User

# chunk 元数据中的四个权限字段
PERMISSION_FIELDS = ("department", "owner", "access_policy", "sensitive_level")

# 空部门表示「公开/不限定部门」（C7 统一元数据默认值），对所有用户可见
PUBLIC_DEPARTMENT = ""

# 敏感级合法范围：0=公开，1=商业秘密/个人信息，2=内部，3=机密（与 C7 推断一致）
SENSITIVE_LEVEL_MIN = 0
SENSITIVE_LEVEL_MAX = 3

# 权限过滤正确性所依赖的必填字段
REQUIRED_PERMISSION_FIELDS = ("department", "sensitive_level")


def validate_chunk_meta(meta: dict[str, Any] | None) -> list[str]:
    """校验 chunk 元数据中的权限字段，返回问题列表（空列表 = 合法）。

    校验规则（宽松：仅做类型与范围检查，不做枚举强制）：
    - ``department`` 必填且为字符串（允许空串表示「不限部门」）。
    - ``sensitive_level`` 必填且为 ``0~3`` 的整数（bool 视为非法）。
    - ``owner`` / ``access_policy`` 若存在须为字符串。
    """
    issues: list[str] = []
    meta = meta or {}

    for f in REQUIRED_PERMISSION_FIELDS:
        if f not in meta:
            issues.append(f"缺少权限字段: {f}")

    if "department" in meta and not isinstance(meta.get("department"), str):
        issues.append("department 必须是字符串")

    sl = meta.get("sensitive_level")
    if "sensitive_level" in meta and (
        isinstance(sl, bool)
        or not isinstance(sl, int)
        or not (SENSITIVE_LEVEL_MIN <= sl <= SENSITIVE_LEVEL_MAX)
    ):
        issues.append(
            f"sensitive_level 必须是 {SENSITIVE_LEVEL_MIN}~{SENSITIVE_LEVEL_MAX} 的整数"
        )

    if "owner" in meta and not isinstance(meta.get("owner"), str):
        issues.append("owner 必须是字符串")

    if "access_policy" in meta and not isinstance(meta.get("access_policy"), str):
        issues.append("access_policy 必须是字符串")

    return issues


def is_valid_chunk_meta(meta: dict[str, Any] | None) -> bool:
    """权限字段是否全部合法。"""
    return not validate_chunk_meta(meta)


class PermissionFilter:
    """权限过滤（三层纵深防御，见 DEV_SPEC 5.8.2）。

    三个拦截点：
    1. **检索前（pre-filter）**——:meth:`build_filter` 生成向量库 metadata filter，
       源头拦截无权限内容。
    2. **召回后（post-filter）**——:meth:`filter` 用 :meth:`is_allowed` 兜底，
       拦截 BM25 稀疏召回绕过的内容。
    3. **生成前（pre-generation）**——:meth:`is_allowed` 作为 EvidenceAligner 的
       ``permission_check`` 回调，对每条引用做最终校验。

    判定规则（fail-closed，缺字段即拒绝）：
    - ``sensitive_level`` 必须是整数且 ``<= user.clearance_level``。
    - ``department`` 为 ``""``（公开）或命中 ``user.departments``。
    """

    def build_filter(self, user: User) -> dict[str, Any]:
        """① 检索前：生成向量库 metadata filter。"""
        depts = list(user.departments)
        if PUBLIC_DEPARTMENT not in depts:
            depts = depts + [PUBLIC_DEPARTMENT]  # 空部门=公开，始终放行
        return {
            "$and": [
                {"department": {"$in": depts}},
                {"sensitive_level": {"$lte": user.clearance_level}},
            ]
        }

    def is_allowed(self, chunk_meta: dict[str, Any] | None, user: User) -> bool:
        """②③ 判定单个 chunk 是否对 user 可见（post-filter / pre-generation 共用）。"""
        meta = chunk_meta or {}
        dep = meta.get("department")
        sl = meta.get("sensitive_level")
        if isinstance(sl, bool) or not isinstance(sl, int):
            return False  # 缺敏感级/非法 → fail closed
        if sl > user.clearance_level:
            return False
        return dep == PUBLIC_DEPARTMENT or dep in user.departments

    def filter(self, candidates: list[Any], user: User) -> list[Any]:
        """② 召回后：过滤候选列表（``candidates`` 需带 ``metadata`` 属性）。"""
        return [c for c in candidates if self.is_allowed(c.metadata, user)]

