"""点「接收」后弹出「今日接收委托数已达上限」时停下，不再在详情页打转。

只用回放 data/replay/20261204-223836-372128/step-0187.png 这一帧。
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.rapid_ocr import RapidOcrProvider
from src.vision.templates import load_templates
from src.vision.types import Scene

ROOT = Path(__file__).resolve().parents[1]
LIMIT_FRAME = ROOT / "data" / "replay" / "20261204-223836-372128" / "step-0187.png"


def _image():
    image = cv2.imread(str(LIMIT_FRAME))
    assert image is not None, f"缺少回放帧 {LIMIT_FRAME}"
    return image


def _task(*, ocr, receive_clicks: int) -> DailyCommissionTask:
    task = DailyCommissionTask(specs=load_templates(), recipe=get_recipe("阻碍道路的家伙"), ocr=ocr)
    task.phase = Phase.ACCEPT
    task.step_index = task.recipe.steps.index("accept_board")
    task.receive_clicks = receive_clicks
    return task


def _clf() -> Classification:
    return Classification(scene=Scene.QUEST_DETAIL, reason="测试已达上限")


def test_halts_when_daily_limit_popup_shown():
    task = _task(ocr=RapidOcrProvider(), receive_clicks=3)

    result = task._plan_quest_detail(_image(), _clf())

    assert result.status == "halt_daily_limit"
    assert result.action is not None and result.action.kind == "halt"
    assert result.action.label == "今日接收已满"
    assert "今日接收委托数已达上限" in (result.action.message or "")
    assert result.message == "今日接收委托数已达上限，停止日常。"


def test_first_click_still_presses_receive():
    """还没点过接收（receive_clicks=0）时不触发，照常走点接收。"""
    task = _task(ocr=RapidOcrProvider(), receive_clicks=0)

    result = task._plan_quest_detail(_image(), _clf())

    assert result.status != "halt_daily_limit"
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "接收"


def test_without_ocr_it_does_not_trigger():
    task = _task(ocr=None, receive_clicks=3)

    result = task._plan_quest_detail(_image(), _clf())

    assert result.status != "halt_daily_limit"
    assert result.action is not None and result.action.kind == "wait"
    assert result.action.label == "接收仍可见"
