"""收尾对话跳过之后：标成待领取并正常结束，单条不点「完成」。"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.phase import Phase
from src.tasks.recipes import get_recipe

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
CITY_AFTER_SKIP = FIXTURES / "navigation" / "turandon_city_after_eager_skip_live.png"
STAGE_1_3_DONE = FIXTURES / "walkthrough" / "18_stage_quest_done.png"


def _load(path: Path):
    image = cv2.imread(str(path))
    assert image is not None, f"缺少夹具 {path}"
    return image


def test_hatred_turn_in_finishes_without_claim(templates):
    """仇恨会令我成长：本条已对话、收尾对话已跳过 → 待领取结束，不空等。"""
    image = _load(CITY_AFTER_SKIP)
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("仇恨会令我成长"))
    task.phase = Phase.GO_STAGE
    task.talked_to_own_npc = True
    task.closing_skip_done = True

    result = task.plan(image)
    assert result.status == "done", result.status
    assert result.action is not None
    assert result.action.label == "先不领奖"
    assert "等待冒险者" not in (result.message or "")
    # 不点卷轴、不点「完成」
    assert result.action.kind != "click"
    assert "完成" not in (result.action.label or "")


def test_eager_multi_finishes_without_claim(templates):
    """“热情”的冒险者：打完 3 场并已对话 → 同一张城内帧正常结束，不空等。"""
    image = _load(CITY_AFTER_SKIP)
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("“热情”的冒险者"))
    task.fights_done = task.recipe.fights_required
    task.phase = Phase.GO_STAGE
    task.talked_to_own_npc = True
    task.closing_skip_done = True

    result = task.plan(image)
    assert result.status == "done"
    assert result.action is not None
    assert result.action.label == "先不领奖"
    assert "等待冒险者" not in (result.message or "")
    assert result.action.kind != "click"


def test_zha_zha_stage_done_does_not_click_scroll_or_finish(templates):
    """喳喳布林：1-3 战后带绿勾也不再点卷轴/「完成」，直接待领取结束。"""
    image = _load(STAGE_1_3_DONE)
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("喳喳布林入侵"))
    task.phase = Phase.IN_BATTLE
    task.talked_to_own_npc = True

    result = task.plan(image)
    assert result.status == "done"
    assert result.action is not None
    assert result.action.label == "先不领奖"
    assert result.action.kind != "click"
    assert (result.action.label or "") not in {"卷轴", "完成"}


def test_zha_zha_without_talking_does_not_finish_early(templates):
    """绿勾来自别的委托（本条还没和小孩对话）时，不能提前收尾。"""
    image = _load(STAGE_1_3_DONE)
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("喳喳布林入侵"))
    task.phase = Phase.ACCEPT
    task.talked_to_own_npc = False

    result = task.plan(image)
    assert result.status != "done"
