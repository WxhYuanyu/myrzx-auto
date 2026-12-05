"""step_claim：停在「获得物品」时先点「触摸继续」，其它画面照旧收工不领奖。

不跑实机。
"""

from __future__ import annotations

import numpy as np

from src.tasks import priority_flows, verbs
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.templates import load_templates
from src.vision.types import Scene


def _task() -> DailyCommissionTask:
    return DailyCommissionTask(
        specs=load_templates(),
        recipe=get_recipe("保证商路畅通", location="南赛拉姆"),
    )


def _clf(scene: Scene) -> Classification:
    return Classification(scene=scene, reason="测试收工前点掉获得物品")


def _image() -> np.ndarray:
    return np.zeros((1920, 1080, 3), dtype=np.uint8)


def test_loot_reward_click_touch_continue_not_done(monkeypatch):
    calls = {}

    def fake_dismiss(task, image, clf, *, finishes_quest=True, message=None):
        calls["finishes_quest"] = finishes_quest
        calls["message"] = message
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=[],
            action=PlannedAction(kind="click", label="触摸继续", x=540, y=1281),
            status="continue",
            message=message or "",
        )

    monkeypatch.setattr(verbs, "dismiss_loot", fake_dismiss)

    result = priority_flows.step_claim(_task(), _image(), _clf(Scene.LOOT_REWARD))

    assert result.status != "done"
    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "触摸继续"
    assert calls["finishes_quest"] is False, "只关掉落页，不要把委托标成已领"
    assert "不点「完成」" in (calls["message"] or "")


def test_stage_map_still_finishes_without_claim():
    result = priority_flows.step_claim(_task(), _image(), _clf(Scene.STAGE_MAP))

    assert result.status == "done"
    assert "完成" in (result.message or "")
