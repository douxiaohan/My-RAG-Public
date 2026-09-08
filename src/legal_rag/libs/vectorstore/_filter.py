"""向量库 metadata 过滤表达式的统一解释器（dense 权限 pre-filter 契约）。

``PermissionFilter.build_filter`` / ``QueryProcessor.parse_filter`` 产出的过滤条件
是 Mongo 风格表达式：顶层 ``$and`` / ``$or`` 组合 + 字段操作符（``$eq`` / ``$ne`` /
``$gt`` / ``$gte`` / ``$lt`` / ``$lte`` / ``$in`` / ``$nin``），或裸标量相等。

三个 dense 后端都必须以同一语义解释该表达式（内存直查类后端逐条 ``match_meta``，
Chroma 类后端把它翻译成后端原生 ``where``）。缺字段一律 fail-closed（与权限三层防御
一致）。契约的端到端覆盖见 ``tests/unit/test_vectorstore_filters.py``。
"""

from __future__ import annotations

from typing import Any

# 字段操作符（出现在 ``{field: {op: target}}`` 内层）
FIELD_OPS = frozenset({"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"})

# 逻辑操作符（只允许出现在顶层，值为子条件列表）
LOGICAL_OPS = frozenset({"$and", "$or"})


def match_meta(meta: dict[str, Any], cond: dict[str, Any]) -> bool:
    """逐条匹配单个条件对象，支持 ``$and``/``$or`` 逻辑与字段比较操作符。

    语义与内存后端一致：字段缺失时按 ``None`` 参与比较（``$in``/``$lte`` 等对
    ``None`` fail-closed）；未知操作符返回 False（fail-closed）。
    """
    for key, value in cond.items():
        if key == "$and":
            if not isinstance(value, list) or not all(match_meta(meta, c) for c in value):
                return False
        elif key == "$or":
            if not isinstance(value, list) or not any(match_meta(meta, c) for c in value):
                return False
        elif not _match_field(meta.get(key), value):
            return False
    return True


def _match_field(field: Any, expected: Any) -> bool:
    """比较单个字段：``{op: target}`` 操作符或简单相等；未知操作符 fail-closed。"""
    if not isinstance(expected, dict):
        return field == expected
    for op, target in expected.items():
        if op == "$eq":
            ok = field == target
        elif op == "$ne":
            ok = field != target
        elif op == "$in":
            ok = field in (target if isinstance(target, (list, tuple, set)) else [])
        elif op == "$lt":
            ok = field is not None and field < target
        elif op == "$lte":
            ok = field is not None and field <= target
        elif op == "$gt":
            ok = field is not None and field > target
        elif op == "$gte":
            ok = field is not None and field >= target
        else:
            return False  # 未知操作符：fail-closed
        if not ok:
            return False
    return True
