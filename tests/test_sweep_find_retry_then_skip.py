"""扫城找关卡（find_*）halt_missing 连续 5 次才记失败换下一条；前 4 次原样重试。"""

from __future__ import annotations

import numpy as np

from src import config
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.daily_sweep import SweepState
from src.tasks.locations import NAN_SERAM
from src.tasks.recipes import CommissionTier, get_recipe
from src.vision.templates import load_templates
from src.vision.types import Scene


def _halt_missing() -> StepResult:
    return StepResult(
        scene=Scene.STAGE_MAP,
        reason="测试找 4-7 没认到",
        matches=[],
        action=PlannedAction(kind="halt", label="未找到 4-7", message="没读到 4-7"),
        status="halt_missing",
        message="没读到 4-7",
    )


def _sweep_task() -> DailyCommissionTask:
    task = DailyCommissionTask(specs=load_templates(), recipe=get_recipe("地震防范改造"))
    task.auto_sweep = True
    task.sweep = SweepState.start()
    task.sweep.tier = CommissionTier.LOW
    task.sweep.place_id = NAN_SERAM.id
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index("find_4_7")
    return task


def test_first_four_halts_only_retry_same_quest():
    task = _sweep_task()
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)

    for attempt in range(1, config.LIVE_UNKNOWN_RETRY):
        result = task._maybe_skip_failed_sweep_quest(image, _halt_missing())
        assert result.status == "halt_missing", f"第 {attempt} 次不该改状态"
        assert task.recipe.name == "地震防范改造", f"第 {attempt} 次不该换委托"
        assert task.sweep.failed_ids == set()
        assert task.sweep.completed == 0
        assert task._find_retry_count == attempt


def test_fifth_halt_records_failure_and_switches_quest():
    task = _sweep_task()
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)

    for _ in range(config.LIVE_UNKNOWN_RETRY - 1):
        task._maybe_skip_failed_sweep_quest(image, _halt_missing())
    assert task.sweep.failed_ids == set()

    result = task._maybe_skip_failed_sweep_quest(image, _halt_missing())

    assert "quake_proof" in task.sweep.failed_ids
    assert task._find_retry_count == 0, "第 5 次后计数清零"
    assert task.recipe.name != "地震防范改造", "应换到下一条委托"
    assert task.sweep.completed == 0, "失败不占每日次数"
    # 换条后返回的是「退回大地图」的导航结果，消息里带上失败原因与新手委托
    assert "地震防范改造" in (result.message or "")
    assert "失败" in (result.message or "")


def test_success_resets_the_counter():
    task = _sweep_task()
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)

    task._maybe_skip_failed_sweep_quest(image, _halt_missing())
    task._maybe_skip_failed_sweep_quest(image, _halt_missing())
    assert task._find_retry_count == 2

    ok = StepResult(
        scene=Scene.STAGE_MAP,
        reason="认到了",
        matches=[],
        action=PlannedAction(kind="click", label="4-7", x=309, y=1186, message="点 4-7"),
        status="continue",
        message="点 4-7",
    )
    result = task._maybe_skip_failed_sweep_quest(image, ok)

    assert result is ok
    assert task._find_retry_count == 0


def test_other_steps_keep_the_old_skip_behaviour():
    """非 find_* 步骤仍然第一次 halt_missing 就记失败换下一条。"""
    task = _sweep_task()
    task.step_index = task.recipe.steps.index("talk_on_stage")
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)

    task._maybe_skip_failed_sweep_quest(image, _halt_missing())

    assert "quake_proof" in task.sweep.failed_ids
