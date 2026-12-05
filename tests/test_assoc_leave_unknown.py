"""协会大厅未知画面也要点「离开」；「接收」点一次不算接上。"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks import verbs
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.phase import Phase
from src.tasks.priority_flows import step_leave_association
from src.tasks.recipes import get_recipe
from src.vision.classify import classify_scene
from src.vision.types import Scene

NAV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "navigation"
LOBBY = "assoc_litrile_lobby_live.png"
DETAIL = "assoc_detail_receive_still.png"


def _load(name: str):
    image = cv2.imread(str(NAV / name))
    assert image is not None, f"缺少夹具 {name}"
    return image


def _task(templates):
    return DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))


def test_unknown_lobby_clicks_leave_not_wait(templates):
    """利特利尔协会大厅没有标题、场景判成 UNKNOWN，也要点「离开」。"""
    image = _load(LOBBY)
    clf = classify_scene(image, templates)
    assert clf.scene is Scene.UNKNOWN, "这就是当时的错误现场：大厅被判成未知"

    result = step_leave_association(_task(templates), image, clf)
    assert result.action is not None
    assert result.action.kind == "click", f"应点击而不是等待，实际 {result.action.kind}"
    assert result.action.label == "离开"
    assert result.action.x is not None and result.action.y is not None
    assert abs(result.action.x - 148) <= 20, result.action.x
    assert abs(result.action.y - 1843) <= 20, result.action.y


def test_receive_still_visible_clicks_again_without_closing(templates):
    """已经点过一次「接收」，按钮还在：再点，不关详情、不提前标成已接取。"""
    image = _load(DETAIL)
    clf = classify_scene(image, templates)
    assert clf.scene is Scene.QUEST_DETAIL

    task = _task(templates)
    task.phase = Phase.ACCEPT
    task.receive_clicks = 1  # 上一帧点过 1 次

    result = task._plan_quest_detail(image, clf)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "接收"
    assert result.action.label != "返回"
    assert task.phase is Phase.ACCEPT, "按钮还在时不能当成已接取"
    assert task.receive_clicks == 2


def test_receive_stops_at_click_limit(templates):
    """到点击上限后不再重复点，也不去关详情，而是等下一帧。"""
    image = _load(DETAIL)
    clf = classify_scene(image, templates)

    task = _task(templates)
    task.phase = Phase.ACCEPT
    task.receive_clicks = verbs.MAX_RECEIVE_CLICKS

    result = task._plan_quest_detail(image, clf)
    assert result.action is not None
    assert result.action.kind == "wait"
    assert result.action.label == "接收仍可见"
    assert task.phase is Phase.ACCEPT


def test_close_detail_only_after_receive_is_gone(templates):
    """「接收」消失后才改阶段并关详情。"""
    image = _load(DETAIL).copy()
    # 盖掉「接收」(770,1229,275,154) 与左下「未接取」(31,1240,301,66)
    image[1220:1395, 760:1055] = 0
    image[1230:1320, 20:345] = 0
    clf = classify_scene(image, templates)
    assert clf.scene is Scene.QUEST_DETAIL

    task = _task(templates)
    task.phase = Phase.ACCEPT
    task.receive_clicks = 1

    result = task._plan_quest_detail(image, clf)
    assert task.phase is Phase.GO_STAGE
    assert task.receive_clicks == 0, "确认接上后计数归零"
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "返回"
