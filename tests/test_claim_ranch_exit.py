"""领奖从牧场开始、看不到绿勾卷轴时，先点右下「出门」。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tasks.claim_dailies import ClaimDailiesTask
from src.vision.image import load_bgr

_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "navigation" / "ranch_home.png"
_CHU_MEN_BOX = (800, 1832, 980, 1908)
_FORBIDDEN = {"培育室", "管理", "战阵", "扫荡", "兑换", "氪金"}


def test_claim_from_ranch_clicks_chu_men_never_other_buttons():
    result = ClaimDailiesTask().plan(load_bgr(_FIXTURE))
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    assert result.action.label not in _FORBIDDEN
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2 and y1 < result.action.y < y2
    text = f"{result.message} {result.action.message}"
    assert "牧场" in text
    assert "出门" in text


def test_claim_without_chu_men_does_not_click_forbidden():
    image = load_bgr(_FIXTURE).copy()
    x1, y1, x2, y2 = _CHU_MEN_BOX
    image[y1:y2, x1:x2] = 0
    result = ClaimDailiesTask().plan(image)
    assert result.action is not None
    if result.action.kind == "click":
        assert result.action.label != "出门"
        assert result.action.label not in _FORBIDDEN



def test_claim_clicks_chu_men_mid_run():
    """领奖已经领过一部分、中途又停在牧场时，同样点「出门」，不能空等卷轴。"""
    task = ClaimDailiesTask()
    task.claimed = 2
    result = task.plan(load_bgr(_FIXTURE))
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2 and y1 < result.action.y < y2
    assert result.action.label not in _FORBIDDEN
