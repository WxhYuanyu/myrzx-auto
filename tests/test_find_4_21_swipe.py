"""找 4-21：先横划 1000→600，再下滑 600，然后才找旗帜；还看不到就停。

不跑实机。
"""

from __future__ import annotations

import numpy as np

from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.priority_flows import step_find_4_21
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.templates import load_templates
from src.vision.types import Scene

def _image() -> np.ndarray:
    """一张没有 4-21 的假图（纯噪点，任何模板都匹配不上）。"""
    rng = np.random.default_rng(3)
    return rng.integers(0, 255, (1920, 1080, 3), dtype=np.uint8)


def _task() -> DailyCommissionTask:
    task = DailyCommissionTask(
        specs=load_templates(),
        recipe=get_recipe("保证商路畅通", location="南赛拉姆"),
    )
    task.phase = task.phase.GO_STAGE
    task.step_index = task.recipe.steps.index("find_4_21")
    return task


def _clf() -> Classification:
    return Classification(scene=Scene.STAGE_MAP, reason="测试找 4-21 先划两下")


def test_two_swipes_then_halt_when_no_4_21():
    task = _task()
    image = _image()

    first = step_find_4_21(task, image, _clf())
    assert first.action.kind == "swipe"
    assert first.action.label == "向左划地图找 4-21"
    assert (first.action.x, first.action.y, first.action.x2, first.action.y2) == (1000, 960, 600, 960)

    second = step_find_4_21(task, image, _clf())
    assert second.action.kind == "swipe"
    assert second.action.label == "向下划地图找 4-21"
    assert (second.action.x, second.action.y, second.action.x2, second.action.y2) == (540, 1300, 540, 700)

    third = step_find_4_21(task, image, _clf())
    assert third.action.kind == "halt"
    assert "横划 1000→600" in third.action.message
    assert "4-21" in third.action.message
    assert "扫荡" in third.action.message
    assert task._find_4_21_swipes == 2
