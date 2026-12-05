"""从牧场开始日常时，先点右下「出门」，不要点「培育室」「管理」或「战阵」。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tasks.base import PlannedAction, StepResult, TaskBase
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.phase import Phase
from src.tasks.recipes import get_recipe
from src.tasks.shop_buy import ShopBuyTask
from src.vision.image import load_bgr
from src.vision.types import Scene


_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "navigation"
    / "ranch_home.png"
)

# 与模板裁切一致：出门 (800, 1832, 980, 1908)，培育室 (88, 1832, 422, 1908)
_CHU_MEN_BOX = (800, 1832, 980, 1908)
_PEI_YU_BOX = (88, 1832, 422, 1908)


def _cover(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    out = image.copy()
    out[y1:y2, x1:x2] = 0
    return out


def _plan(image: np.ndarray, templates):
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))
    return task.plan(image)


def test_ranch_home_clicks_chu_men_not_other_buttons(templates):
    image = load_bgr(_FIXTURE)
    result = _plan(image, templates)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换", "活动", "大转轮"}
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2
    assert y1 < result.action.y < y2
    text = f"{result.message} {result.action.message}"
    assert "牧场" in text
    assert "出门" in text
    assert "战阵" in text
    assert "培育室" in text


def test_ranch_without_chu_men_does_not_click_pei_yu_or_zhan_zhen(templates):
    image = _cover(load_bgr(_FIXTURE), _CHU_MEN_BOX)
    result = _plan(image, templates)
    assert result.action is not None
    assert result.action.kind != "click" or result.action.label != "出门"
    if result.action.kind == "click":
        assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换"}
    else:
        assert result.action.kind == "halt"


def test_ranch_without_pei_yu_shi_does_not_click_chu_men(templates):
    image = _cover(load_bgr(_FIXTURE), _PEI_YU_BOX)
    result = _plan(image, templates)
    assert result.action is not None
    if result.action.kind == "click":
        assert result.action.label != "出门"
        assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换"}
    else:
        assert result.action.kind == "halt"



def test_ranch_clicks_chu_men_even_after_leaving_accept_phase(templates):
    """已经进过图、阶段不再是接取时，认出牧场「出门」也要出去，不能空等。"""
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))
    task.phase = Phase.IN_BATTLE
    task.saw_continent = True
    result = task.plan(load_bgr(_FIXTURE))
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2
    assert y1 < result.action.y < y2



class _NaiveShopTask(ShopBuyTask):
    """故意不写出门逻辑，用来确认共用导航会在 plan 之前拦住牧场。"""

    def plan(self, image_bgr: np.ndarray) -> StepResult:
        return StepResult(
            scene=Scene.UNKNOWN,
            reason="测试任务自己不处理牧场",
            action=PlannedAction(
                kind="halt",
                label="卡住",
                message="这条任务没有出门逻辑，若点到这里说明共用导航没生效。",
            ),
            status="halt_missing",
            message="这条任务没有出门逻辑，若点到这里说明共用导航没生效。",
        )


def test_shared_nav_leaves_ranch_even_if_task_plan_ignores_it():
    result = _NaiveShopTask().plan(load_bgr(_FIXTURE))
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2
    assert y1 < result.action.y < y2
    assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换"}


def test_shared_nav_skips_when_chu_men_missing():
    result = _NaiveShopTask().plan(_cover(load_bgr(_FIXTURE), _CHU_MEN_BOX))
    assert result.action is not None
    assert result.action.kind == "halt"
    assert result.action.label != "出门"


def _replay_frames() -> list[Path]:
    root = Path(__file__).resolve().parents[1] / "data" / "replay"
    frames = []
    for session in (
        "20261128-112530-896197",
        "20261128-114535-622872",
        "20261128-115943-141199",
    ):
        for name in ("step-0001.png", "step-0005.png"):
            candidate = root / session / name
            if candidate.is_file():
                frames.append(candidate)
    return frames


def test_replay_ranch_frames_click_chu_men_not_halt():
    """11:25 / 11:45 / 11:59 实机回放当时停在牧场却 halt。现在商店、日常、领奖都必须点「出门」。"""
    from src.tasks.claim_dailies import ClaimDailiesTask

    frames = _replay_frames()
    assert frames, "找不到当天三次牧场回放截图"
    for frame in frames:
        image = load_bgr(frame)
        for task in (
            ShopBuyTask(),
            DailyCommissionTask(recipe=get_recipe("换换口味")),
            ClaimDailiesTask(),
        ):
            result = task.plan(image)
            assert result.action is not None, frame
            assert result.action.kind == "click", (frame, type(task).__name__, result.action.kind, result.message)
            assert result.action.label == "出门", (frame, type(task).__name__, result.action.label, result.message)
            assert result.status != "halt_missing"
            x1, y1, x2, y2 = _CHU_MEN_BOX
            assert result.action.x is not None and result.action.y is not None
            assert x1 < result.action.x < x2
            assert y1 < result.action.y < y2
            assert result.action.label not in {"培育室", "管理", "战阵", "扫荡", "兑换"}
