"""HuggingFace 本地模型离线保障（内网约束）。

本仓库在**无法出网**的内网运行（模型已缓存到本机，``huggingface.co`` 连接会被
阻塞 → 无限重试超时）。本地模型 provider（``local_bge`` / ``cross_encoder``）构造
模型前应调用 :func:`ensure_hf_offline`，**默认走离线**——模型未缓存时快速报错，
而不是卡在网络重试（5 次 × 超时 ≈ 冻结 UI 数分钟）。

可配置覆盖：对应配置段加 ``offline: false`` 即允许联网下载（如首次在有网机器拉取）。
"""

from __future__ import annotations

import os

_OFFLINE_TRUTHY = ("1", "true", "yes", "y", "on")


def ensure_hf_offline(offline: bool = True) -> None:
    """``offline=True``（默认）时置 ``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE``。

    用 ``setdefault``：尊重进程已显式设置的值（如启动脚本已带 ``HF_HUB_OFFLINE=1``）。
    sentence-transformers / transformers / huggingface_hub 均读取这两个环境变量，
    置位后绝不发起网络请求。
    """
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def offline_from(value: object, default: bool = True) -> bool:
    """把配置值（bool / 字符串 / 缺省）规约为布尔。``None`` 时用 ``default``。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _OFFLINE_TRUTHY
