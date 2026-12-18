"""勾选状态落在项目可写目录的本地 json，不写进 .venv。"""

from __future__ import annotations

import json
from pathlib import Path

from src.ui.catalog import catalog_by_id, default_checked_ids

DEFAULT_SWEEP_2_11_3_COUNT = 10
# 日常「挑战赛」在哪座城打：默认王城莉莉托斯。
DEFAULT_CHALLENGE_CITY = "王城莉莉托斯"
CHALLENGE_CITIES = ("王城莉莉托斯", "莉安湖", "北赛拉姆", "南赛拉姆", "浪人岬")

# 探索队三队各自派哪张图。默认「不派」。
EXPLORE_TEAM_NAMES = ("A", "B", "C")
DEFAULT_EXPLORE_TEAM = "不派"
EXPLORE_TEAM_OPTIONS = (
    "不派",
    "破败仓库",
    "断崖幽谷",
    "神秘森林",
    "幽影雨林",
    "无垠沙漠",
    "禁军岗哨",
)
EXPLORE_MODES = ("general", "custom")
DEFAULT_EXPLORE_MODE = "general"
EXPLORE_CUSTOM_OPTIONS = ("不派", "60 / 6小时", "90 / 9小时")
DEFAULT_EXPLORE_CUSTOM_ROUNDS = 1

from src import config

PREFERENCES_DIR = config.DATA_DIR
PREFERENCES_PATH = PREFERENCES_DIR / "ui_preferences.json"


def _clean_count(value) -> int:
    """扫荡次数必须是 >= 1 的整数，其它一律回退默认 10。"""
    try:
        count = int(value)
    except (TypeError, ValueError):
        return DEFAULT_SWEEP_2_11_3_COUNT
    return count if count >= 1 else DEFAULT_SWEEP_2_11_3_COUNT


def default_preferences() -> dict:
    return {
        "checked": default_checked_ids(),
        "known_ids": list(catalog_by_id()),
        "sweep_2_11_3_count": DEFAULT_SWEEP_2_11_3_COUNT,
        "challenge_city": DEFAULT_CHALLENGE_CITY,
        "explore_teams": {name: DEFAULT_EXPLORE_TEAM for name in EXPLORE_TEAM_NAMES},
        "explore_mode": DEFAULT_EXPLORE_MODE,
        "explore_custom_teams": {
            name: EXPLORE_CUSTOM_OPTIONS[0] for name in EXPLORE_TEAM_NAMES
        },
        "explore_custom_rounds": DEFAULT_EXPLORE_CUSTOM_ROUNDS,
    }


def load_preferences(path: Path | None = None) -> dict:
    """读取勾选。以后新加入清单的任务，如果旧文件还没见过，会默认勾上。"""
    target = path or PREFERENCES_PATH
    if not target.is_file():
        return default_preferences()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_preferences()
    known = catalog_by_id()
    raw_checked = raw.get("checked")
    if not isinstance(raw_checked, list):
        return default_preferences()
    checked = [str(item) for item in raw_checked if str(item) in known]
    seen_raw = raw.get("known_ids")
    seen = {str(item) for item in seen_raw} if isinstance(seen_raw, list) else set(checked)
    for task_id in default_checked_ids():
        if task_id not in seen and task_id not in checked:
            checked.append(task_id)
    return {
        "checked": checked,
        "known_ids": list(known),
        "sweep_2_11_3_count": _clean_count(raw.get("sweep_2_11_3_count")),
        "challenge_city": _clean_city(raw.get("challenge_city")),
        "explore_teams": _clean_explore_teams(raw.get("explore_teams")),
        "explore_mode": _clean_explore_mode(raw.get("explore_mode")),
        "explore_custom_teams": _clean_explore_custom_teams(
            raw.get("explore_custom_teams")
        ),
        "explore_custom_rounds": _clean_explore_custom_rounds(
            raw.get("explore_custom_rounds")
        ),
    }


def _clean_city(value) -> str:
    """挑战赛的城必须是那五个之一，其它一律回退默认城。"""
    text = str(value or "").strip()
    return text if text in CHALLENGE_CITIES else DEFAULT_CHALLENGE_CITY


def _clean_explore_mode(value) -> str:
    text = str(value or "").strip()
    return text if text in EXPLORE_MODES else DEFAULT_EXPLORE_MODE


def _clean_explore_custom_rounds(value) -> int:
    try:
        rounds = int(value)
    except (TypeError, ValueError):
        return DEFAULT_EXPLORE_CUSTOM_ROUNDS
    return rounds if rounds >= 1 else DEFAULT_EXPLORE_CUSTOM_ROUNDS


def _clean_explore_custom_teams(value) -> dict[str, str]:
    raw = value if isinstance(value, dict) else {}
    teams = {}
    for name in EXPLORE_TEAM_NAMES:
        text = str(raw.get(name) or "").strip()
        teams[name] = text if text in EXPLORE_CUSTOM_OPTIONS else EXPLORE_CUSTOM_OPTIONS[0]
    return teams


def _clean_explore_teams(value) -> dict[str, str]:
    """三队各派哪张图：不在可选值里的一律回退「不派」。"""
    raw = value if isinstance(value, dict) else {}
    teams = {}
    for name in EXPLORE_TEAM_NAMES:
        text = str(raw.get(name) or "").strip()
        teams[name] = text if text in EXPLORE_TEAM_OPTIONS else DEFAULT_EXPLORE_TEAM
    return teams


def save_preferences(
    checked: list[str],
    path: Path | None = None,
    sweep_2_11_3_count: int | None = None,
    challenge_city: str | None = None,
    explore_teams: dict[str, str] | None = None,
    explore_mode: str | None = None,
    explore_custom_teams: dict[str, str] | None = None,
    explore_custom_rounds: int | None = None,
) -> Path:
    target = path or PREFERENCES_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    known = list(catalog_by_id())
    old = load_preferences(path)
    if sweep_2_11_3_count is None:
        # 老调用只传 checked：沿用文件里已经存过的次数，别把它冲掉。
        sweep_2_11_3_count = old["sweep_2_11_3_count"]
    if challenge_city is None:
        challenge_city = old.get("challenge_city", DEFAULT_CHALLENGE_CITY)
    if explore_teams is None:
        explore_teams = old.get("explore_teams")
        # 老文件没有这个键：沿用默认三队「不派」。
        if explore_teams is None:
            explore_teams = {name: DEFAULT_EXPLORE_TEAM for name in EXPLORE_TEAM_NAMES}
    if explore_mode is None:
        explore_mode = old.get("explore_mode", DEFAULT_EXPLORE_MODE)
    if explore_custom_teams is None:
        explore_custom_teams = old.get("explore_custom_teams")
        if explore_custom_teams is None:
            explore_custom_teams = {
                name: EXPLORE_CUSTOM_OPTIONS[0] for name in EXPLORE_TEAM_NAMES
            }
    if explore_custom_rounds is None:
        explore_custom_rounds = old.get(
            "explore_custom_rounds", DEFAULT_EXPLORE_CUSTOM_ROUNDS
        )
    payload = {
        "checked": [task_id for task_id in checked if task_id in catalog_by_id()],
        "known_ids": known,
        "sweep_2_11_3_count": _clean_count(sweep_2_11_3_count),
        "challenge_city": _clean_city(challenge_city),
        "explore_teams": _clean_explore_teams(explore_teams),
        "explore_mode": _clean_explore_mode(explore_mode),
        "explore_custom_teams": _clean_explore_custom_teams(explore_custom_teams),
        "explore_custom_rounds": _clean_explore_custom_rounds(explore_custom_rounds),
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target
