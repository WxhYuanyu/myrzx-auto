"""利特利尔大区高级「受困的同伴」：协会外对话后，找 8-B4 打初步探索。

协会接取后离开，在城里点冒险者头像（不点气泡），再进地区。
编号和旁边的任务对话圈都要对才点。
看不见就从右边缘往左短滑一下，只划一次，还没有就停。不要划到左边缘。
战斗胜利并领取战斗奖励之后再跳过剧情。不点完成、扫荡、底部矿洞。不跑 --live。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.locations import LITRILE
from src.tasks.priority_flows import (
    ADVANCE,
    _B4_SWIPE_SPAN,
    step_city_talk,
    step_enter_8_b4_basic,
    step_find_8_b4,
)
from src.tasks.recipes import CommissionKind, CommissionTier, get_recipe
from src.vision.classify import Classification
from src.vision.image import load_bgr
from src.vision.templates import load_templates
from src.vision.types import Scene

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "assets" / "templates"
FIXTURE = ROOT / "tests" / "fixtures" / "litril_region_8_b4_1080.png"
CITY_FRAME = ROOT / "tests" / "fixtures" / "navigation" / "city_litrile_trapped_0081.png"
DEFAULT_VIEW = ROOT / "tests" / "fixtures" / "litril_region_default_1080.png"

# 与当前 litril_region_8_b4_1080.png 上的匹配框一致（夹具本身没有对话圈，测试再贴上）。
FLAG_BOX = (460, 959, 574, 1153)
C2_BOX = (381, 1466, 495, 1660)
TOWER_BOX = (374, 814, 470, 982)
D5_BOX = (500, 760, 680, 940)
MINE_UI_Y = 1680
BUBBLE_XY = (578, 979)


def _templates():
    return load_templates()


def _read_as(task, stage_id: str):
    task._stage_id_reader = lambda image, match: stage_id
    return task


def _task(templates, step: str = "find_8_b4") -> DailyCommissionTask:
    task = DailyCommissionTask(
        specs=templates,
        recipe=get_recipe("受困的同伴"),
    )
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index(step)
    return task


def _clf(scene: Scene = Scene.STAGE_MAP) -> Classification:
    return Classification(scene=scene, reason="测试受困的同伴")


def _blank(h=1920, w=1080):
    return np.full((h, w, 3), 30, dtype=np.uint8)


def _paste(canvas, image, x, y):
    h, w = image.shape[:2]
    canvas[y : y + h, x : x + w] = image


def _region_with_bubble():
    image = load_bgr(FIXTURE)
    bubble = cv2.imread(str(TEMPLATES / "quest_bubble_8_b4.png"))
    assert bubble is not None
    _paste(image, bubble, BUBBLE_XY[0], BUBBLE_XY[1])
    return image


def _in_box(x, y, box):
    x1, y1, x2, y2 = box
    return x1 <= x < x2 and y1 <= y < y2


def test_trapped_companion_stays_high_and_talks_outside_association():
    recipe = get_recipe("受困的同伴")
    medicine = get_recipe("制作药物")
    assert recipe.location is LITRILE
    assert recipe.tier is CommissionTier.HIGH
    assert recipe.kind is CommissionKind.BATTLE
    assert recipe.quest_id == "trapped_companion"
    assert recipe.stage_flag_template == "stage_flag_8_b4"
    assert recipe.stage_label == "8-B4"
    assert recipe.npc_template == "npc_trapped_companion"
    assert recipe.card_template == "commission_trapped_companion"
    assert recipe.log_template == "commission_trapped_companion"
    assert recipe.awaiting_crops == frozenset()
    assert recipe.steps == (
        "accept_board",
        "leave_association",
        "city_talk",
        "skip_story",
        "explore",
        "find_8_b4",
        "enter_8_b4_basic",
        "battle",
        "skip_story",
        "claim",
    )
    assert "fight_8_b4_basic" not in recipe.steps
    # 制作药物不能被这条改掉：同在利特利尔，也是协会外冒险者，但是交物品、不打关。
    assert medicine.kind is CommissionKind.TURN_IN
    assert medicine.tier is CommissionTier.MEDIUM
    assert medicine.steps == (
        "accept_board",
        "leave_association",
        "city_talk",
        "skip_story",
        "claim",
    )
    assert "find_8_b4" not in medicine.steps
    assert "battle" not in medicine.steps


def test_find_8_b4_clicks_flag_not_tower_bubble_or_neighbors():
    templates = _templates()
    image = _region_with_bubble()
    result = step_find_8_b4(_read_as(_task(templates), "8-B4"), image, _clf())
    assert result is not ADVANCE
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "8-B4"
    x, y = result.action.x, result.action.y
    assert _in_box(x, y, FLAG_BOX)
    assert not _in_box(x, y, TOWER_BOX)
    assert not _in_box(x, y, D5_BOX)
    assert not (BUBBLE_XY[0] <= x < BUBBLE_XY[0] + 56 and BUBBLE_XY[1] <= y < BUBBLE_XY[1] + 68)
    assert y < MINE_UI_Y
    text = (result.action.message or "") + result.message
    assert "瞭望塔" in text
    assert "扫荡" in text
    assert "矿洞" in text


def test_default_view_does_not_click_8_c2_as_8_b4():
    """默认视角左下角是 8-C2，8-B4 还不在画面里，不能把 8-C2 点进去，应短滑去找 8-B4。"""
    templates = _templates()
    image = load_bgr(DEFAULT_VIEW)
    result = step_find_8_b4(_task(templates), image, _clf())
    assert result is not ADVANCE
    assert result.action is not None
    assert result.action.kind != "click"
    assert result.action.label != "8-B4"
    assert result.action.label != "8-C2"
    if result.action.kind == "click":
        assert not _in_box(result.action.x, result.action.y, C2_BOX)
    assert result.action.kind == "swipe"
    assert result.action.label == "从右边缘向左短滑地图"


def test_find_8_b4_swipes_once_from_right_edge_then_stops():
    templates = _templates()
    # 纯色图不像地区图时应当停，不盲划。用一张挡住旗帜的地区图来测只划一次。
    region = _region_with_bubble()
    x1, y1, x2, y2 = FLAG_BOX
    region[y1:y2, x1:x2] = 40
    task = _task(templates)
    first = step_find_8_b4(task, region, _clf())
    assert first.action is not None
    assert first.action.kind == "swipe"
    assert first.action.label == "从右边缘向左短滑地图"
    edge = 1080 - max(8, int(1080 * 0.04))
    span = max(80, int(1080 * _B4_SWIPE_SPAN))
    assert first.action.x == edge
    assert first.action.x2 == edge - span
    assert first.action.x2 < first.action.x
    assert first.action.x2 > max(8, int(1080 * 0.04))
    assert "左边缘" in (first.action.message or "")
    assert "不要划到左边缘" in (first.action.message or "")
    assert first.action.y == 1920 // 2
    assert first.action.y2 == first.action.y
    assert "只划" in (first.action.message or "")
    assert "从左边缘向中间" not in (first.action.message or "")
    assert "从屏幕中间" not in (first.action.message or "")
    # 已经划过一次：即使画面还能动，也不再划，直接停。
    second = step_find_8_b4(task, region, _clf())
    assert second.action is not None
    assert second.action.kind == "halt"
    assert "8-B4" in second.message
    assert "一次" in second.message
    assert second.status == "halt_missing"
    assert "扫荡" in second.message
    third = step_find_8_b4(task, region, _clf())
    assert third.action is not None
    assert third.action.kind == "halt"


def test_find_8_b4_without_tower_still_clicks_when_bubble_confirms():
    """旁边有对话圈时，瞭望塔对不上也不能否决已经对上的 8-B4。"""
    templates = _templates()
    image = _region_with_bubble()
    x1, y1, x2, y2 = TOWER_BOX
    image[y1:y2, x1:x2] = 40
    result = step_find_8_b4(_read_as(_task(templates), "8-B4"), image, _clf())
    assert result is not ADVANCE
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "8-B4"
    assert _in_box(result.action.x, result.action.y, FLAG_BOX)
    assert not _in_box(result.action.x, result.action.y, TOWER_BOX)


def test_find_8_b4_advances_when_already_on_stage():
    templates = _templates()
    canvas = _blank()
    basic = cv2.imread(str(TEMPLATES / "stage_8_b4_basic.png"))
    assert basic is not None
    _paste(canvas, basic, 200, 900)
    result = step_find_8_b4(_task(templates), canvas, _clf())
    assert result is ADVANCE


def test_city_talk_clicks_adventurer_not_bubble():
    templates = _templates()
    canvas = _blank()
    face = cv2.imread(str(TEMPLATES / "npc_trapped_companion.png"))
    assert face is not None
    fx, fy = 80, 1500
    _paste(canvas, face, fx, fy)
    result = step_city_talk(_task(templates, "city_talk"), canvas, _clf(Scene.UNKNOWN))
    assert result is not ADVANCE
    assert result.action.kind == "click"
    assert fx <= result.action.x < fx + face.shape[1]
    assert fy <= result.action.y < fy + face.shape[0]
    assert "气泡" in (result.action.message or "")


def test_enter_8_b4_basic_clicks_star():
    templates = _templates()
    canvas = _blank()
    basic = cv2.imread(str(TEMPLATES / "stage_8_b4_basic.png"))
    assert basic is not None
    bx, by = 200, 900
    _paste(canvas, basic, bx, by)
    result = step_enter_8_b4_basic(_task(templates, "enter_8_b4_basic"), canvas, _clf())
    assert result is not ADVANCE
    assert result.action is not None
    assert result.action.kind == "click"
    assert bx <= result.action.x < bx + basic.shape[1]
    assert by <= result.action.y < by + basic.shape[0]
    assert "扫荡" in (result.action.message or "")
    assert "初步探索" in (result.action.message or "")


def test_enter_8_b4_clicks_enter_when_visible_and_advances_in_battle():
    templates = _templates()
    canvas = _blank()
    enter = cv2.imread(str(TEMPLATES / "stage_enter_gold.png"))
    assert enter is not None
    ex, ey = 700, 1400
    # 金色进入在选关页偏下，但不要落到扫荡那一排（约 y=1750）。
    _paste(canvas, enter, ex, ey)
    result = step_enter_8_b4_basic(_task(templates, "enter_8_b4_basic"), canvas, _clf())
    assert result is not ADVANCE
    assert result.action is not None
    assert result.action.kind == "click"
    assert ex <= result.action.x < ex + enter.shape[1]
    assert ey <= result.action.y < ey + enter.shape[0]
    assert "扫荡" in (result.action.message or "")

    battle = step_enter_8_b4_basic(
        _task(templates, "enter_8_b4_basic"),
        _blank(),
        _clf(Scene.BATTLE),
    )
    assert battle is ADVANCE


def test_avatar_template_matches_real_city_frame_and_clicks_face():
    """2026-12-02 实机回放：新头像在利特利尔城里 ≥0.85，且点脸不点气泡。"""
    from src.vision.match import find_template

    frame = load_bgr(str(CITY_FRAME))
    specs = load_templates()
    by_id = {spec.id: spec for spec in specs}
    found = find_template(frame, by_id["npc_trapped_companion"])
    assert found is not None, "新头像模板在这帧认不出来"
    assert found.score >= 0.85, f"得分只有 {found.score:.3f}"
    assert found.box.center[0] < 300 and found.box.center[1] > 1200, (
        f"应落在左下头像上，实际 {found.box.center}"
    )

    result = step_city_talk(_task(specs, "city_talk"), frame, _clf(Scene.UNKNOWN))
    assert result is not ADVANCE
    assert result.action.kind == "click"
    assert result.action.x < 300 and result.action.y > 1200, "要点头像，不要点气泡或名字牌"
