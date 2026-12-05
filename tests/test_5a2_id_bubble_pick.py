"""5-A2：读到编号「5-A2」且旁边有任务气泡就点。用实机第 8 帧（划完以后）。"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.priority_flows import step_fight_5_a2
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.types import Scene

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "navigation"
    / "langren_region_5_a2_after_swipe_live.png"
)


def test_step_fight_5_a2_clicks_5_a2_on_after_swipe_frame(templates):
    image = cv2.imread(str(FIXTURE))
    assert image is not None, f"缺少夹具 {FIXTURE}"
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("保证商路畅通", location="浪人岬"))
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index("fight_5_a2")

    result = step_fight_5_a2(task, image, Classification(scene=Scene.STAGE_MAP, reason="测试"))

    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "5-A2"
    # 5-A2 的旗和编号在画面中部偏下：x≈574~732，y≈948~1128。
    assert 574 <= result.action.x <= 732
    assert 948 <= result.action.y <= 1128