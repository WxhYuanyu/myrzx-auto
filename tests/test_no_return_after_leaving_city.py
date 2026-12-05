"""出城后的步骤：画面被低分副标题误判成城内时，通用导航不准点「回程」。

只验证导航与流程步骤的分工，不跑 --live。
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks import navigation
from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.recipes import get_recipe
from src.vision.classify import classify_scene
from src.vision.templates import load_templates

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "navigation"


def _image(name: str):
    path = FIXTURES / name
    image = cv2.imread(str(path))
    assert image is not None, f"缺少夹具 {path}"
    return image


def _task(templates, step: str, phase: Phase = Phase.GO_STAGE) -> DailyCommissionTask:
    recipe = get_recipe("保证商路畅通", location="浪人岬")
    task = DailyCommissionTask(specs=templates, recipe=recipe)
    task.phase = phase
    task.step_index = recipe.steps.index(step)
    return task


def test_after_swipe_frame_is_not_read_as_city_by_the_classifier(templates):
    """这副标题已经收紧：地区图不再被误判成 CITY_LILITOS，但画面仍有「回程」。"""
    from src.vision.match import find_template

    image = _image("langren_region_after_swipe_live.png")
    clf = classify_scene(image, templates)
    assert clf.scene is not navigation.Scene.CITY_LILITOS
    by_id = {s.id: s for s in templates}
    assert find_template(image, by_id["city_capital_subtitle"]) is None, "副标题不该在这帧过线"
    assert find_template(image, by_id["stage_return"]) is not None


def test_navigation_does_not_return_to_city_after_explore(templates):
    """流程已过「探险」、停在 fight_5_a2：导航必须放行，交给流程步骤。"""
    image = _image("langren_region_after_swipe_live.png")
    task = _task(templates, "fight_5_a2")
    clf = classify_scene(image, templates)
    assert navigation.step(task, image, clf) is None


def test_plan_hands_the_frame_to_fight_5_a2_not_return(templates):
    """整条 plan 不点「回程」；由 step_fight_5_a2 自己核对地区图。"""
    image = _image("langren_region_after_swipe_live.png")
    task = _task(templates, "fight_5_a2")
    result = task.plan(image)
    assert result.status == "continue"
    assert result.action is not None
    assert result.action.kind == "swipe"
    assert result.action.label == "整行向左滑动地图"
    assert "5-A2" in (result.action.message or "")
    assert "回程" not in (result.action.label or "")


def test_before_explore_navigation_still_leaves_city(templates):
    """出城前的步骤：真城内仍按原导航点「大地图」出城。"""
    image = _image("city_litrile_live.png")
    task = _task(templates, "leave_shop")
    result = task.plan(image)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "大地图"


def test_claim_phase_navigation_unchanged(templates):
    """领奖阶段不是「出城后去关卡」，导航行为不变。"""
    image = _image("city_litrile_live.png")
    task = _task(templates, "claim", Phase.CLAIM)
    result = task.plan(image)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "大地图"


def test_just_clicked_explore_frame_is_not_sent_back(templates):
    """2026-12-02 实机：刚点完「探险」那一帧（step_armed 已置、索引还没加）不准点「回程」。"""
    image = _image("litrile_region_after_explore_live.png")
    recipe = get_recipe("受困的同伴")
    task = DailyCommissionTask(specs=templates, recipe=recipe)
    task.phase = Phase.GO_STAGE
    task.step_index = recipe.steps.index("explore")
    task.step_armed = True

    clf = classify_scene(image, templates)

    assert navigation._past_explore_in_go_stage(task, image) is True
    assert navigation.step(task, image, clf) is None, "这一帧要交给流程步骤，不能走通用退回"

    result = task.plan(image)
    assert result.action is not None
    assert "回程" not in (result.action.label or ""), "不能点「回程」退回城里"
    # 交给 find_8_b4：8-B4 在右侧屏外，先短滑找旗
    assert result.action.kind == "swipe"
    assert result.action.label == "从右边缘向左短滑地图"
    assert result.status == "continue"
