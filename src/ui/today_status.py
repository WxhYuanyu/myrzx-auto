"""首页「当天委托状态」的存盘：同一天读回来，隔天删掉从 0 开始。

只做读写，不改变任何任务逻辑；读写失败都不影响流程。
"""

from __future__ import annotations

import json
from pathlib import Path

from src import config


def _path() -> Path:
    return Path(config.PROJECT_ROOT) / "data" / "ui_today_status.json"


def load(date_text: str) -> dict[str, str]:
    """读回当天的状态；日期不是今天（或文件坏了）就删掉文件，返回空。"""
    path = _path()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get("date") != date_text:
        clear()
        return {}
    statuses = payload.get("statuses")
    return statuses if isinstance(statuses, dict) else {}


def save(date_text: str, statuses: dict[str, str]) -> None:
    path = _path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"date": date_text, "statuses": statuses}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass      # 存不上就当没存，不影响跑任务


def clear() -> None:
    try:
        _path().unlink()
    except OSError:
        pass
