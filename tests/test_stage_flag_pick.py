"""任务点选旗纯判定测试（5a）：不跑整图 OCR、不加载引擎、不接任何任务步骤。"""

from __future__ import annotations

import numpy as np

from src import config
from src.tasks.priority_flows import _near_quest_bubble
from src.tasks.stage_flag_pick import (
    CANDIDATE_DEDUP_DIST,
    StageFlagPick,
    collect_flag_candidates,
    make_stage_id_reader,
    pick_stage_flag,
    stage_flag_click_ok,
)
from src.vision.stage_id import reset_cooldown
from src.vision.templates import templates_by_id
from src.vision.types import Box, Match, Scene


def _flag(score: float = 0.9, x: int = 100, y: int = 200, tid: str = "stage_flag_5_5") -> Match:
    return Match(
        template_id=tid, label="5-5", scene=None, role="stage_flag",
        box=Box(x, y, 80, 180), score=score, scale=1.0,
    )


def _bubble(x: int = 200, y: int = 220) -> Match:
    return Match(
        template_id="quest_bubble", label="任务对话圈", scene=None, role="quest_bubble",
        box=Box(x, y, 40, 40), score=0.9, scale=1.0,
    )


def _reader_from_map(table: dict[tuple[int, int], str | None]):
    """按候选 box.x, box.y 查字典返回编号；查不到返回 None。"""

    def _read(_image: np.ndarray, match: Match) -> str | None:
        return table.get((match.box.x, match.box.y))

    return _read


def _image() -> np.ndarray:
    # 留足画布，让手工旗框 (100,200,80,180) 等落在图内，避免裁出空图。
    return np.zeros((300, 300, 3), dtype=np.uint8)


def test_pick_ok_when_id_matches_and_bubble_near():
    """用户点名 1：编号对 + 有气泡 → 返回 StageFlagPick，flag 就是那个候选。"""
    flag = _flag()
    bubble = _bubble()
    picked = pick_stage_flag(
        _image(), [flag], [bubble], "5-5",
        reader=_reader_from_map({(100, 200): "5-5"}),
        is_near=_near_quest_bubble,
    )
    assert isinstance(picked, StageFlagPick)
    assert picked.flag is flag
    assert picked.stage_id == "5-5"
    assert picked.bubbles == (bubble,)


def test_pick_none_when_no_bubble():
    """用户点名 2：编号对但无气泡 → None。"""
    flag = _flag()
    reader = _reader_from_map({(100, 200): "5-5"})
    # 完全气泡为空
    assert pick_stage_flag(
        _image(), [flag], [], "5-5", reader=reader, is_near=_near_quest_bubble
    ) is None
    # 气泡离得太远（_near_quest_bubble 为假）
    far = _bubble(x=1000, y=200)
    assert pick_stage_flag(
        _image(), [flag], [far], "5-5", reader=reader, is_near=_near_quest_bubble
    ) is None


def test_pick_none_when_id_wrong():
    """用户点名 3：编号错（读到 5-A2，目标 5-5）+ 有气泡 → None。"""
    picked = pick_stage_flag(
        _image(), [_flag()], [_bubble()], "5-5",
        reader=_reader_from_map({(100, 200): "5-A2"}),
        is_near=_near_quest_bubble,
    )
    assert picked is None


def test_pick_none_when_id_unreadable():
    """用户点名 4：编号读不到（reader 返回 None）+ 有气泡 → None。"""
    picked = pick_stage_flag(
        _image(), [_flag()], [_bubble()], "5-5",
        reader=_reader_from_map({(100, 200): None}),
        is_near=_near_quest_bubble,
    )
    assert picked is None


def test_pick_low_flag_score_still_clicks():
    """用户点名 5：旗子分数低但编号对 + 有气泡 → 点。"""
    score = 0.31
    assert score < config.MATCH_THRESHOLD
    picked = pick_stage_flag(
        _image(), [_flag(score=score)], [_bubble()], "5-5",
        reader=_reader_from_map({(100, 200): "5-5"}),
        is_near=_near_quest_bubble,
    )
    assert isinstance(picked, StageFlagPick)
    assert picked.stage_id == "5-5"


def test_pick_none_when_reader_is_none():
    """补充 6：reader=None → None。"""
    assert pick_stage_flag(
        _image(), [_flag()], [_bubble()], "5-5",
        reader=None, is_near=_near_quest_bubble,
    ) is None


def test_pick_second_candidate_when_first_id_wrong():
    """补充 7：第一个候选有气泡但编号错，第二个编号对 → 选第二个。"""
    first = _flag(x=100, y=200)
    second = _flag(x=400, y=600, tid="stage_flag_5_9")
    bubbles = [_bubble(x=200, y=220), _bubble(x=500, y=620)]
    picked = pick_stage_flag(
        _image(), [first, second], bubbles, "5-5",
        reader=_reader_from_map({(100, 200): "5-9", (400, 600): "5-5"}),
        is_near=_near_quest_bubble,
    )
    assert isinstance(picked, StageFlagPick)
    assert picked.flag is second


def test_reader_not_called_when_no_bubble():
    """补充 8：候选旁边没有气泡时，reader 不被调用（省 OCR）。"""
    calls = []

    def _counting_reader(_image, match):
        calls.append(match)
        return "5-5"

    result = pick_stage_flag(
        _image(), [_flag()], [], "5-5",
        reader=_counting_reader, is_near=_near_quest_bubble,
    )
    assert result is None
    assert calls == []


def test_stage_flag_click_ok_four_branches():
    """补充 9：stage_flag_click_ok 四分支布尔值。"""
    ok, reason = stage_flag_click_ok("5-5", "5-5", [_bubble()])
    assert ok is True and "5-5" in reason

    ok, reason = stage_flag_click_ok("5-5", "5-5", [])
    assert ok is False and ("气泡" in reason or "对话圈" in reason)

    ok, reason = stage_flag_click_ok("5-5", None, [_bubble()])
    assert ok is False and "读不到" in reason

    ok, reason = stage_flag_click_ok("5-5", "5-A2", [_bubble()])
    assert ok is False and "5-A2" in reason and "5-5" in reason


def test_collect_flag_candidates_on_synthetic_image(templates):
    """补充 10：贴 stage_flag_5_5 模板到深色底图，候选含该位置且已去重。"""
    image = np.full((1920, 1080, 3), 30, dtype=np.uint8)
    spec = templates_by_id(templates)["stage_flag_5_5"]
    tpl = spec.image_bgr
    x, y = 400, 700
    image[y:y + tpl.shape[0], x:x + tpl.shape[1]] = tpl

    candidates = collect_flag_candidates(image, templates_by_id(templates), "stage_flag_5_5")
    assert candidates, "应至少有一个候选"
    assert candidates[0].template_id == "stage_flag_5_5"
    centers = [c.box.center for c in candidates]
    pasted_center = (x + tpl.shape[1] // 2, y + tpl.shape[0] // 2)
    assert any(
        abs(cx - pasted_center[0]) <= 20 and abs(cy - pasted_center[1]) <= 20
        for cx, cy in centers
    ), f"没有候选落在贴图附近：{centers}"
    # 任意两候选中心不得都在 CANDIDATE_DEDUP_DIST 以内
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            assert not (
                abs(centers[i][0] - centers[j][0]) <= CANDIDATE_DEDUP_DIST
                and abs(centers[i][1] - centers[j][1]) <= CANDIDATE_DEDUP_DIST
            )


def test_make_stage_id_reader_with_fake_detector():
    """补充 11：注入假 detector 的 reader 能读到编号 / 空结果返回 None。"""
    reset_cooldown()
    reader = make_stage_id_reader(detector=lambda _crop: [("5-5", 0.95)])
    assert reader(_image(), _flag()) == "5-5"

    reset_cooldown()
    reader_empty = make_stage_id_reader(detector=lambda _crop: [])
    assert reader_empty(_image(), _flag()) is None


def test_match_threshold_guard():
    """补充 12：守卫官方阈值未改。"""
    assert config.MATCH_THRESHOLD == 0.75
