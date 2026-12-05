"""地震防范改造：用任务气泡 + 编号「4-7」找关，点编号上方的星星底座（不依赖旗模板）。

只用回放 data/replay/20261205-153204-255047/step-0223.png 这一帧。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.priority_flows import _STAGE_ID_STAR_LIFT, step_find_4_7
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.rapid_ocr import CardTitleOcr, RapidOcrProvider
from src.vision.templates import load_templates
from src.vision.types import Scene

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "tests" / "fixtures" / "find_4_7_ocr_0223.png"

# 这一帧上「4-7」编号文字中心约 (309,1266)，星星底座在它上方 80 像素。
NUMBER_CENTRE = (309, 1266)


def _image():
    image = cv2.imread(str(FRAME))
    assert image is not None, f"缺少夹具 {FRAME}"
    return image


def _task(ocr) -> DailyCommissionTask:
    task = DailyCommissionTask(specs=load_templates(), recipe=get_recipe("地震防范改造"), ocr=ocr)
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index("find_4_7")
    return task


def _clf() -> Classification:
    return Classification(scene=Scene.STAGE_MAP, reason="测试 4-7")


def test_find_4_7_clicks_star_above_the_number():
    result = step_find_4_7(_task(RapidOcrProvider()), _image(), _clf())

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "4-7"
    # 点在编号正上方 80 像素的星星底座
    assert abs(result.action.x - NUMBER_CENTRE[0]) <= 40, result.action.x
    assert abs(result.action.y - (NUMBER_CENTRE[1] - _STAGE_ID_STAR_LIFT)) <= 40, result.action.y
    assert result.action.y < NUMBER_CENTRE[1], "必须点在编号上方"
    assert "气泡" in (result.action.message or "")
    assert "4-7" in (result.action.message or "")


def test_find_4_7_works_with_ui_card_title_ocr():
    """UI 挂的 CardTitleOcr 也能认（这一小块借用它的底层引擎）。"""
    result = step_find_4_7(_task(CardTitleOcr()), _image(), _clf())

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "4-7"


def test_find_4_7_halts_without_bubbles():
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)

    result = step_find_4_7(_task(RapidOcrProvider()), image, _clf())

    assert result.action is not None and result.action.kind == "halt"
    assert "4-7" in (result.message or "")
