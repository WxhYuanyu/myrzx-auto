"""战斗胜利之后不要提前切步：先点掉「获得物品」，再看战后剧情 / 回选关页。

复现 2026-12-03 扫城「奇怪的魔物」第 109–114 步的卡死：胜利页把 step_armed 置真，
下一帧直接跳到 leave_stage，把「获得物品」晾着。
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.priority_flows import plan_priority
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.templates import load_templates
from src.vision.types import Scene

ROOT = Path(__file__).resolve().parents[1]
BATTLE = ROOT / "tests" / "fixtures" / "multi_battle"


def _image(name: str):
    image = cv2.imread(str(BATTLE / name))
    assert image is not None, f"缺少夹具 {name}"
    return image


def _task(name: str, step: str) -> DailyCommissionTask:
    recipe = get_recipe(name)
    task = DailyCommissionTask(specs=load_templates(), recipe=recipe)
    task.phase = Phase.GO_STAGE
    task.step_index = recipe.steps.index(step)
    task.step_armed = False
    task.fights_done = 0
    task.victory_counted = False
    task.battle_reward_seen = False
    return task


def _clf(scene: Scene) -> Classification:
    return Classification(scene=scene, reason="测试")


def test_victory_does_not_advance_to_leave_stage():
    """奇怪的魔物：胜利只点「触摸继续」，停在本步，等「获得物品」。"""
    task = _task("奇怪的魔物", "battle")
    battle_at = task.step_index

    result = plan_priority(task, _image("09_victory.png"), _clf(Scene.VICTORY))

    assert result.action is not None and result.action.kind == "click"
    assert "触摸继续" in (result.action.label or "")
    assert task.step_index == battle_at, "胜利页不能提前切步"
    assert task.step_armed is False
    assert task.battle_reward_seen is True
    assert task.fights_done == 1, "只计一次"
    assert task.recipe.steps[battle_at + 1] == "leave_stage"


def test_loot_after_victory_is_clicked_by_battle_step():
    """下一帧「获得物品」仍由 step_battle 点掉，再下一帧才推进到 leave_stage。"""
    task = _task("奇怪的魔物", "battle")
    battle_at = task.step_index

    plan_priority(task, _image("09_victory.png"), _clf(Scene.VICTORY))
    loot = plan_priority(task, _image("10_battle_loot.png"), _clf(Scene.LOOT_REWARD))

    assert loot.action is not None and "触摸继续" in (loot.action.label or "")
    assert task.step_index == battle_at, "点「获得物品」时还没切步"
    assert task.fights_done == 1

    stage = plan_priority(task, _image("05_stage_select.png"), _clf(Scene.STAGE_MAP))

    assert task.step_index == battle_at + 1
    assert task.recipe.steps[task.step_index] == "leave_stage"
    assert stage is not None


def test_victory_then_loot_then_story_advances_to_skip_story():
    """战斗后紧跟 skip_story 的委托：点掉「获得物品」后，看到剧情才推进。"""
    task = _task("保护维修工", "battle")
    battle_at = task.step_index
    assert task.recipe.steps[battle_at + 1] == "skip_story"

    plan_priority(task, _image("09_victory.png"), _clf(Scene.VICTORY))
    assert task.step_index == battle_at

    plan_priority(task, _image("10_battle_loot.png"), _clf(Scene.LOOT_REWARD))
    assert task.step_index == battle_at, "领奖阶段也不能切步"

    # 战后剧情这一帧：画面认不出、但右上角有「跳过剧情」——由 step_battle 自己交下一步
    story = plan_priority(task, _image("12_story.png"), _clf(Scene.UNKNOWN))

    assert story is not None
    assert task.step_index == battle_at + 1
    assert task.recipe.steps[task.step_index] == "skip_story"


def test_story_scene_is_handled_before_battle_step():
    """明确判成 STORY_DIALOG 的帧由 _on_story 先接住：点「跳过剧情」，也不会掉到 leave_stage。"""
    task = _task("保护维修工", "battle")
    battle_at = task.step_index

    plan_priority(task, _image("09_victory.png"), _clf(Scene.VICTORY))
    plan_priority(task, _image("10_battle_loot.png"), _clf(Scene.LOOT_REWARD))
    story = plan_priority(task, _image("12_story.png"), _clf(Scene.STORY_DIALOG))

    assert story.action is None or "离开" not in (story.action.label or "")
    # 剧情页本身不切步；等对话框关掉、回到选关页再由 step_battle 推进
    assert task.step_index == battle_at


def test_victory_then_stage_advances_when_steps_end_after_battle():
    """打完直接回选关页、后面只剩 claim 的委托：回选关页才结束。"""
    task = _task("处理毒桶", "battle")
    battle_at = task.step_index

    plan_priority(task, _image("09_victory.png"), _clf(Scene.VICTORY))
    assert task.step_index == battle_at
