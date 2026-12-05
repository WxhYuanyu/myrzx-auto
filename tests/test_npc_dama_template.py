"""4-7 选关页的「大妈」头像模板：2026-12-05 实机帧上要能直接命中。

旧模板（表格裁图放大件）在这一帧最高只有 0.682，已按这一帧重裁。
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.recipes import get_recipe
from src.vision.templates import templates_by_id, load_templates

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "tests" / "fixtures" / "quake_proof_stage_0002.png"


def _task() -> DailyCommissionTask:
    task = DailyCommissionTask(specs=load_templates(), recipe=get_recipe("地震防范改造"))
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index("talk_on_stage")
    return task


def _image():
    image = cv2.imread(str(FRAME))
    assert image is not None, f"缺少夹具 {FRAME}"
    return image


def test_npc_dama_template_hits_the_dama_in_this_frame():
    task = _task()
    image = _image()

    match = task._require(image, "npc_dama")

    assert match is not None, "新模板在该帧上必须命中"
    assert match.score >= 0.85, f"只有 {match.score:.3f}"
    # 左下角大妈头像处（这一帧实测中心 (94,1388)）
    assert match.box.center[0] < 300, match.box.center
    assert match.box.center[1] > 1200, match.box.center


def test_talk_on_stage_clicks_the_dama_not_bubble_or_enter():
    from src.tasks.priority_flows import step_talk_on_stage
    from src.vision.classify import Classification
    from src.vision.types import Scene

    task = _task()
    result = step_talk_on_stage(
        task, _image(), Classification(scene=Scene.STAGE_MAP, reason="测试大妈")
    )

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "大妈"
    assert result.action.x < 300 and result.action.y > 1200
    assert task.step_armed is True


def test_template_size_matches_the_manifest():
    spec = templates_by_id(load_templates())["npc_dama"]
    h, w = spec.image_bgr.shape[:2]
    assert (w, h) == (172, 164)
    assert spec.threshold == 0.85
