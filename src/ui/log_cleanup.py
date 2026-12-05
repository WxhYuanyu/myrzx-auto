"""运行日志页的「清理日志」：按类别统计占用并删除。

只处理 data 目录下三类路径，别的一概不碰：
- replay：data/replay 下的每次回放文件夹
- ui_run：data/ui_run.log
- find_live：data/find-*-live 文件夹
"""

from __future__ import annotations

import shutil
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

CATEGORIES = ("replay", "ui_run", "find_live")
DEFAULT_KEEP_RECENT = 3

RUNNING_MESSAGE = "程序正在跑日常，暂时不能删除日志。"


def _replay_dirs(data_dir: Path) -> list[Path]:
    """回放文件夹，按名字（日期-时间）从旧到新。"""
    root = data_dir / "replay"
    if not root.is_dir():
        return []
    return sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.is_symlink()),
        key=lambda p: p.name,
    )


def _find_live_dirs(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        return []
    return sorted(
        p
        for p in data_dir.glob("find-*-live")
        if p.is_dir() and not p.is_symlink()
    )


def _ui_run_log(data_dir: Path) -> Path:
    return data_dir / "ui_run.log"


def _size_of(path: Path) -> int:
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def scan(data_dir: Path | None = None) -> dict:
    """每类的个数和占用字节数。"""
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    replays = _replay_dirs(data_dir)
    finds = _find_live_dirs(data_dir)
    log = _ui_run_log(data_dir)
    return {
        "replay": {
            "count": len(replays),
            "bytes": sum(_size_of(p) for p in replays),
        },
        "ui_run": {
            "count": 1 if log.is_file() else 0,
            "bytes": _size_of(log) if log.is_file() else 0,
        },
        "find_live": {
            "count": len(finds),
            "bytes": sum(_size_of(p) for p in finds),
        },
    }


def _clamp_keep(keep_recent) -> int | None:
    """None 表示全部删除；否则是要保留的最近次数（>=0）。"""
    if keep_recent is None:
        return None
    try:
        n = int(keep_recent)
    except (TypeError, ValueError):
        return DEFAULT_KEEP_RECENT
    return max(0, n)


def _clean_replay(data_dir: Path, keep_recent: int | None) -> int:
    dirs = _replay_dirs(data_dir)
    if keep_recent is None:
        victims = dirs
    elif keep_recent <= 0:
        victims = dirs
    else:
        victims = dirs[: max(0, len(dirs) - keep_recent)]
    removed = 0
    for p in victims:
        shutil.rmtree(p)
        removed += 1
    return removed


def _clean_ui_run(data_dir: Path) -> int:
    """界面运行时日志文件被日志处理器占着，Windows 上不能删除，所以清空内容。"""
    log = _ui_run_log(data_dir)
    if not log.is_file():
        return 0
    with open(log, "w", encoding="utf-8"):
        pass
    return 1


def _clean_find_live(data_dir: Path) -> int:
    removed = 0
    for p in _find_live_dirs(data_dir):
        shutil.rmtree(p)
        removed += 1
    return removed


def clean(
    categories,
    *,
    keep_recent=None,
    running: bool = False,
    data_dir: Path | None = None,
) -> dict:
    """删除所选类别。running 为真时一律拒绝。

    keep_recent 只对 replay 有用：None 全部删除，N 只留最近 N 次。
    """
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    if running:
        return {"ok": False, "error": RUNNING_MESSAGE, "removed": {}, "info": scan(data_dir)}
    chosen = [c for c in CATEGORIES if c in set(categories or [])]
    if not chosen:
        return {"ok": False, "error": "没有选择要删除的类别。", "removed": {}, "info": scan(data_dir)}
    keep = _clamp_keep(keep_recent)
    removed: dict[str, int] = {}
    errors: list[str] = []
    for name in chosen:
        try:
            if name == "replay":
                removed[name] = _clean_replay(data_dir, keep)
            elif name == "ui_run":
                removed[name] = _clean_ui_run(data_dir)
            else:
                removed[name] = _clean_find_live(data_dir)
        except OSError as exc:
            errors.append(f"{name}：{exc}")
    result = {"ok": not errors, "removed": removed, "info": scan(data_dir)}
    if errors:
        result["error"] = "部分删除失败：" + "；".join(errors)
    return result