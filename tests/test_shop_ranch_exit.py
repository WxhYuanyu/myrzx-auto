"""商店流程从牧场开始时，先点右下「出门」，不要点「培育室」「管理」或「战阵」。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tasks.shop_buy import ShopBuyTask
from src.vision.image import load_bgr


_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "navigation"
    / "ranch_home.png"
)

_CHU_MEN_BOX = (800, 1832, 980, 1908)
_PEI_YU_BOX = (88, 1832, 422, 1908)


def _cover(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    out = image.copy()
    out[y1:y2, x1:x2] = 0
    return out


def test_shop_from_ranch_clicks_chu_men_not_other_buttons():
    result = ShopBuyTask().plan(load_bgr(_FIXTURE))
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换", "氪金"}
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2
    assert y1 < result.action.y < y2
    text = f"{result.message} {result.action.message}"
    assert "牧场" in text
    assert "出门" in text
    assert "战阵" in text


def test_shop_ranch_without_chu_men_does_not_click_other_buttons():
    result = ShopBuyTask().plan(_cover(load_bgr(_FIXTURE), _CHU_MEN_BOX))
    assert result.action is not None
    if result.action.kind == "click":
        assert result.action.label not in {"出门", "培育室", "管理", "战阵", "扫荡", "兑换"}
    else:
        assert result.action.kind == "halt"


def test_shop_ranch_without_pei_yu_shi_does_not_click_chu_men():
    result = ShopBuyTask().plan(_cover(load_bgr(_FIXTURE), _PEI_YU_BOX))
    assert result.action is not None
    if result.action.kind == "click":
        assert result.action.label != "出门"
        assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换"}
    else:
        assert result.action.kind == "halt"



def test_shop_clicks_chu_men_mid_run():
    """商店已经翻过清单、中途又停在牧场时，同样点「出门」，不能空等。"""
    task = ShopBuyTask()
    task.swipes = 4
    task._leaving = False
    result = task.plan(load_bgr(_FIXTURE))
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2
    assert y1 < result.action.y < y2
    assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换"}
