"""王城莉莉托斯「保证商路畅通」：标题卡、配方、待补图停下、找 1-19 的下滑方向。

不连模拟器，不跑 --live。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.locations import LILITOS
from src.tasks.priority_flows import (
    _TALK_STEPS,
    _pick_stage_by_bubble_then_id,
    step_enter_1_19_basic,
    step_find_1_19,
    step_talk_lilitos_shopkeeper,
)
from src.tasks.recipes import ALL_RECIPES, CommissionTier, get_recipe
from src.ui.catalog import runnable_commissions
from src.vision.classify import Classification
from src.vision.match import find_template
from src.vision.templates import load_templates, templates_by_id
from src.vision.types import Scene

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
BOARD = FIXTURES / "road_safe_lilitos_board_0008.png"
SHOP = FIXTURES / "lilitos_shop_mejita_1080.png"
REGION = FIXTURES / "lilitos_region_1_19_bubble_1080.png"

STEPS = (
    "accept_board",
    "leave_association",
    "enter_shop",
    "talk_lilitos_shopkeeper",
    "skip_story",
    "leave_shop",
    "explore",
    "find_1_19",
    "enter_1_19_basic",
    "battle",
    "claim",
)


def _clf() -> Classification:
    return Classification(scene=Scene.UNKNOWN, reason="测试")


def _task(recipe=None) -> DailyCommissionTask:
    task = DailyCommissionTask(specs=load_templates(), recipe=recipe or get_recipe("保证商路畅通", location="王城莉莉托斯"))
    task.phase = Phase.GO_STAGE
    return task


def _image(path: Path | None = None) -> np.ndarray:
    target = path or BOARD
    image = cv2.imread(str(target))
    assert image is not None, f"缺少夹具 {target}"
    return image


def test_title_card_matches_real_board_frame():
    """step-0008 这帧能认出蓝字「保证商路畅通」，比别的卡更像。"""
    specs = templates_by_id(load_templates())
    spec = specs["commission_road_safe_lilitos"]
    image = _image()

    found = find_template(image, spec)
    assert found is not None
    assert found.score >= 0.85, f"得分只有 {found.score:.3f}"
    assert 200 <= found.box.y <= 1120, f"应落在蓝色标题上，实际 {found.box.center}"
    # 不是喳喳那张
    assert specs["commission_zhazha_bulin"].threshold == 0.85


def test_recipe_is_low_tier_in_lilitos_and_runs():
    recipe = get_recipe("保证商路畅通", location="王城莉莉托斯")
    assert recipe.quest_id == "road_safe_lilitos"
    assert recipe.name == "保证商路畅通"
    assert recipe.tier is CommissionTier.LOW
    assert recipe.location is LILITOS
    assert recipe.card_template == "commission_road_safe_lilitos"
    assert recipe.log_template == "commission_road_safe_lilitos"
    # 老板娘复用南赛拉姆那张梅姬塔；1-19 旗位借 2-11 的旗模板给候选
    assert recipe.npc_template == "npc_mejita"
    assert recipe.stage_flag_template == "stage_flag_2_11"
    assert recipe.stage_label == "1-19"
    assert recipe.stage_node == "basic"
    assert recipe.flow == "lilitos_road_safe"
    assert recipe.awaiting_crops == frozenset(), "不缺裁切了，不再标记待补图"

    assert recipe in ALL_RECIPES
    assert recipe in runnable_commissions()


def test_steps_are_in_the_agreed_order():
    assert get_recipe("保证商路畅通", location="王城莉莉托斯").steps == STEPS


def test_same_name_recipes_stay_separate():
    """同名三条按地点拆开，互不影响。"""
    lilitos = get_recipe("保证商路畅通", location="王城莉莉托斯")
    nan = get_recipe("保证商路畅通", location="南赛拉姆")
    langren = get_recipe("保证商路畅通", location="浪人岬")
    assert lilitos.quest_id == "road_safe_lilitos"
    assert nan.quest_id == "road_safe_nan_seram"
    assert langren.quest_id == "road_safe_langren"
    assert len({lilitos.quest_id, nan.quest_id, langren.quest_id}) == 3
    assert nan.stage_label == "4-21" and langren.stage_label == "5-A2"


def test_shopkeeper_hits_mejita_on_real_shop_frame():
    """王城商店老板娘就是梅姬塔：实机商店帧上 npc_mejita 命中 1.0。"""
    specs = templates_by_id(load_templates())
    found = find_template(_image(SHOP), specs["npc_mejita"])

    assert found is not None
    assert found.score >= 0.85, f"npc_mejita 只有 {found.score:.3f}"
    assert found.box.center[1] > 1200, "应落在左下角老板娘头像上"


def test_talk_step_clicks_shopkeeper_not_buy_or_leave():
    task = _task()

    result = step_talk_lilitos_shopkeeper(task, _image(SHOP), _clf())

    assert result is not None
    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "梅姬塔"
    assert result.action.y > 1200, "点左下老板娘头像"
    assert task.step_armed is True
    message = result.action.message or ""
    assert "购买" in message and "离开" in message
    assert "气泡" in message


def test_find_1_19_picks_flag_by_bubble_and_id_on_real_frame():
    """实机地区图：借 2-11 旗模板给候选，靠气泡 + OCR 编号认出 1-19 并点旗子。"""
    task = _task()
    image = _image(REGION)

    picked = _pick_stage_by_bubble_then_id(task, image, "stage_flag_2_11", "1-19")
    assert picked is not None, "这帧应该能认出 1-19"
    assert picked.stage_id == "1-19"
    assert picked.bubbles, "要带上旁边的任务气泡"
    centre = picked.flag.box.center
    assert 620 <= centre[0] <= 780, f"x={centre[0]} 不在 1-19 那面旗上"
    assert 1400 <= centre[1] <= 1580, f"y={centre[1]} 不在 1-19 那面旗上"

    result = step_find_1_19(task, image, _clf())
    assert result is not None
    assert result.action is not None and result.action.kind == "click"
    assert result.action.x == centre[0] and result.action.y == centre[1]
    assert "1-19" in (result.action.message or "")
    assert "扫荡" in (result.action.message or "")


def test_find_1_19_halts_without_swiping_when_flag_template_missing():
    task = _task()
    task.by_id.pop("stage_flag_2_11", None)

    result = step_find_1_19(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result is not None
    assert result.action is not None and result.action.kind == "halt"
    assert getattr(task, "map_swipes", 0) == 0, "缺模板时不该滑动"


def test_find_1_19_swipes_finger_up_600px():
    """旗模板在、但这帧什么都没认到：手指向上滑，y2 < y1，相差 600。"""
    task = _task()

    result = step_find_1_19(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result is not None
    action = result.action
    assert action is not None and action.kind == "swipe"
    assert action.x == action.x2, "只上下滑，不左右横划"
    assert action.y2 < action.y, "手指要向上（y2 小于 y1）"
    assert action.y - action.y2 == 600
    assert task.map_swipes == 1
    assert "1-19" in (action.message or "")


def test_enter_1_19_clicks_basic_star_not_sweep():
    task = _task()
    specs = templates_by_id(load_templates())
    canvas = np.zeros((1920, 1080, 3), dtype=np.uint8)
    star = specs["stage_node_basic"].image_bgr
    y, x = 900, 300
    canvas[y : y + star.shape[0], x : x + star.shape[1]] = star

    result = step_enter_1_19_basic(task, canvas, _clf())

    assert result is not None
    assert result.action is not None and result.action.kind == "click"
    assert x <= result.action.x < x + star.shape[1]
    assert y <= result.action.y < y + star.shape[0]
    assert "初步探索" in (result.action.message or "")
    assert "扫荡" in (result.action.message or "")
    assert "深入" in (result.action.message or "")


def test_shopkeeper_is_registered_as_talk_step():
    """对话步骤要进 _TALK_STEPS：剧情页能顺到 skip_story，不会卡在对话框。"""
    assert "talk_lilitos_shopkeeper" in _TALK_STEPS
    steps = get_recipe("保证商路畅通", location="王城莉莉托斯").steps
    assert steps[steps.index("talk_lilitos_shopkeeper") + 1] == "skip_story"
