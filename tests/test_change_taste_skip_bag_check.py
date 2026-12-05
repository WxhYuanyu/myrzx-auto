"""「换换口味」接取前不再查背包：认到卡就直接接取。"""

from __future__ import annotations

import numpy as np

from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.priority_flows import step_check_item
from src.tasks.recipes import get_recipe
from src.vision.templates import templates_by_id


def _paste(by_id, ids, *, height=800, width=1400) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x, y = 20, 20
    for tid in ids:
        img = by_id[tid].image_bgr
        canvas[y : y + img.shape[0], x : x + img.shape[1]] = img
        x += img.shape[1] + 24
    return canvas


def test_recipe_skips_pre_accept_item_check():
    recipe = get_recipe("换换口味")
    assert recipe.skip_pre_accept_item_check is True
    assert "check_item" not in recipe.steps
    assert recipe.steps[0] == "accept_board"
    # 字段保留（查背包的函数与模板仍可用），只是这条委托不再在接取前用
    assert recipe.required_item_template == "item_suspicious_juice"
    assert recipe.required_item_name == "可疑的果汁"


def test_accepting_does_not_open_bag(templates):
    """认到「换换口味」卡后直接点卡接取，不进背包。"""
    by_id = templates_by_id(templates)
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))
    frame = _paste(by_id, ("commission_center_title", "commission_change_taste"))

    result = task.plan(frame)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.match is not None
    assert result.action.match.template_id == "commission_change_taste"
    # 绝不该是「背包」这一步
    assert result.action.label != "背包"
    assert task.item_ready is None, "不应再去查背包/置 item_ready"


def test_missing_item_state_does_not_block_accept(templates):
    """即使 item_ready=False（以前表示没果汁），也照常接取。"""
    by_id = templates_by_id(templates)
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))
    task.item_ready = False
    frame = _paste(by_id, ("commission_center_title", "commission_change_taste"))

    result = task.plan(frame)
    assert result.status != "halt_missing"
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label != "没有所需物品"


def test_bag_check_function_still_exists(templates):
    """查背包的函数没被删：直接调用仍能按需工作。"""
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))
    blank = np.zeros((1920, 1080, 3), dtype=np.uint8)
    from src.vision.classify import classify_scene

    result = step_check_item(task, blank, classify_scene(blank, templates))
    assert result is not None
