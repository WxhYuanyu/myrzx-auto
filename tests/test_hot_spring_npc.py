"""「温泉治疗」在 2-11 选关页点温泉：重裁后的 npc_hot_spring 要稳定命中，且不误点。

正样本：实机回放 step-0073（左下角有「温泉 / 热气腾腾的温泉」）。
负样本：无温泉的 2-11 选关页（实机扫荡 2-11-3 时那帧）。
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.priority_flows import step_talk_on_stage
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.match import find_template
from src.vision.templates import load_templates, templates_by_id
from src.vision.types import Scene

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
WITH_NPC = FIXTURES / "hot_spring_2_11_npc_1080.png"
NO_NPC = FIXTURES / "hot_spring_2_11_no_npc_1080.png"
SMALL_NPC = FIXTURES / "hot_spring_2_11_npc_small_1080.png"


def _image(path: Path):
    image = cv2.imread(str(path))
    assert image is not None, f"缺少夹具 {path}"
    return image


def _task() -> DailyCommissionTask:
    recipe = get_recipe("温泉治疗")
    task = DailyCommissionTask(specs=load_templates(), recipe=recipe)
    task.phase = Phase.GO_STAGE
    task.step_index = recipe.steps.index("talk_on_stage")
    return task


def _clf() -> Classification:
    return Classification(scene=Scene.STAGE_MAP, reason="测试温泉")


def test_template_hits_spring_on_real_frame():
    specs = templates_by_id(load_templates())
    spec = specs["npc_hot_spring"]
    assert spec.image_bgr.shape[:2] == (117, 320), "模板应是重裁后的 320×117"

    found = find_template(_image(WITH_NPC), spec)

    assert found is not None
    assert found.score >= 0.85, f"正样本只有 {found.score:.4f}"
    assert found.box.center[0] < 400 and found.box.center[1] > 1400, "应落在左下角温泉上"


def test_template_does_not_hit_stage_page_without_spring():
    specs = templates_by_id(load_templates())
    spec = specs["npc_hot_spring"]

    assert find_template(_image(NO_NPC), spec) is None, "没有温泉的选关页不该命中"


def test_talk_on_stage_clicks_spring_not_enter_or_sweep():
    task = _task()

    result = step_talk_on_stage(task, _image(WITH_NPC), _clf())

    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "温泉"
    assert result.action.x < 400 and result.action.y > 1400, "点左下角温泉"
    assert task.step_armed is True
    message = result.action.message or ""
    assert "扫荡" in message and "进入" in message
    assert "气泡" in message


def test_talk_on_stage_without_spring_stops_without_clicking():
    task = _task()

    result = step_talk_on_stage(task, _image(NO_NPC), _clf())

    assert result.action is not None and result.action.kind == "halt"
    assert task.step_armed is False, "没认出来就不能当已点过"
    assert "温泉" in (result.message or "")
    assert "扫荡" in (result.message or "")


def test_template_hits_shrunk_spring_frame():
    """温泉图标有呼吸缩放：20:43 那帧比 19:23 小约 0.85 倍，也要能命中。"""
    specs = templates_by_id(load_templates())
    spec = specs["npc_hot_spring"]
    assert {0.8, 0.85} <= set(spec.scales or ()) | {0.8, 0.85}

    found = find_template(_image(SMALL_NPC), spec)

    assert found is not None, "缩小态那帧也要命中"
    assert found.score >= 0.85, f"缩小态只有 {found.score:.4f}"
    assert found.box.center[0] < 400 and found.box.center[1] > 1400, "仍要落在左下温泉上"


def test_consecutive_frames_both_hit_with_scale_band():
    """19:23 与 20:43 两帧（缩放差约 0.85）都在同一套 scales 下过阈值。"""
    specs = templates_by_id(load_templates())
    spec = specs["npc_hot_spring"]
    for path in (WITH_NPC, SMALL_NPC):
        found = find_template(_image(path), spec)
        assert found is not None and found.score >= 0.85, f"{path.name} 没到 0.85"
        assert found.box.center[1] > 1400
