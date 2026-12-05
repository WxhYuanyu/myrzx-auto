"""看见卷轴绿勾 ≠ 当前这条已经做完：先走本条自己的 NPC，再点卷轴。"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.phase import Phase
from src.tasks.recipes import get_recipe
from src.vision.classify import classify_scene
from src.vision.templates import templates_by_id

NAV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "navigation"
SCROLL_TICK = "turandon_city_scroll_tick_live.png"
QUEST_LOG = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "walkthrough" / "19_quest_log.png"

# 回放里错误点到的卷轴位置
SCROLL_POINT = (850, 210)


def _load(name: str):
    image = cv2.imread(str(NAV / name))
    assert image is not None, f"缺少夹具 {name}"
    return image


def _task(templates, name: str):
    return DailyCommissionTask(specs=templates, recipe=get_recipe(name))


def test_hatred_turn_in_talks_own_npc_before_scroll(templates):
    """仇恨会令我成长：绿勾在也不能点卷轴，要先点本条 npc_adventurer。"""
    image = _load(SCROLL_TICK)
    clf = classify_scene(image, templates)
    task = _task(templates, "仇恨会令我成长")
    task.phase = Phase.GO_STAGE

    result = task._plan_turn_in_city(image, clf)
    assert result.action is not None
    assert result.action.kind == "click", result.action.kind
    assert result.action.match is not None
    assert result.action.match.template_id == "npc_adventurer"
    assert result.action.match.template_id != "quest_scroll_check"
    assert (result.action.x, result.action.y) != SCROLL_POINT


def test_eager_multi_talks_own_npc_before_scroll(templates):
    """“热情”的冒险者：三场打完、绿勾在，也要先点自己的 npc_eager_adventurer。"""
    by_id = templates_by_id(templates)
    image = _load(SCROLL_TICK).copy()
    eager = by_id["npc_eager_adventurer"].image_bgr
    image[1500 : 1500 + eager.shape[0], 60 : 60 + eager.shape[1]] = eager

    clf = classify_scene(image, templates)
    task = _task(templates, "“热情”的冒险者")
    task.fights_done = task.recipe.fights_required
    task.phase = Phase.GO_STAGE

    result = task._plan_multi_city(image, clf)
    assert result.action is not None
    assert result.action.kind == "click", result.action.kind
    assert result.action.match is not None
    assert result.action.match.template_id == "npc_eager_adventurer"
    assert (result.action.x, result.action.y) != SCROLL_POINT


def test_quest_log_without_own_title_is_not_reported_claimed(templates):
    """日志里找不到本条标题时，不能报「已领取完毕」。"""
    image = cv2.imread(str(QUEST_LOG))
    assert image is not None, f"缺少夹具 {QUEST_LOG}"
    clf = classify_scene(image, templates)

    task = _task(templates, "仇恨会令我成长")
    task.phase = Phase.CLAIM  # 即使阶段已是 CLAIM，也不能凭这个报已领取

    result = task._plan_quest_log(image, clf)
    assert result.action is not None
    assert result.action.kind == "wait"
    assert "已领取完毕" not in (result.message or "")
    assert "已领取完毕" not in (result.action.message or "")
    assert task.phase is not Phase.DONE
