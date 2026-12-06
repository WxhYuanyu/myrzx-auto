"""自助孵蛋流程：城里→农场→培育室→派遣→放蛋→回牧场→出门。"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.tasks import egg_hatch
from src.tasks.egg_hatch import EggHatchTask, egg_cards, is_banned_egg

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "egg_hatch"


def _image(name: str):
    image = cv2.imread(str(FIXTURES / name))
    assert image is not None, f"缺少夹具 {name}"
    return image


@pytest.fixture()
def task():
    return EggHatchTask()


def _label(task, name):
    result = task.plan(_image(name))
    action = result.action
    assert action is not None
    return action, result


def test_city_clicks_farm(task):
    action, _ = _label(task, "01-city.png")
    assert action.kind == "click" and action.label == "农场"


def test_ranch_clicks_nursery_once(task):
    action, _ = _label(task, "02-ranch.png")
    assert action.label == "培育室"
    assert task.entered_nursery is True

    second, _ = _label(task, "02-ranch.png")
    assert second.kind == "wait", "培育室只点一次，之后等页面"


def test_nests_page_clicks_dispatch_once(task):
    task.dispatched = False
    action, _ = _label(task, "03-nests.png")
    assert action.label == "派遣"

    dispatched_again, _ = _label(task, "03-nests.png")
    assert dispatched_again.label != "派遣", "派遣只点一次"


def test_dispatch_popup_clicks_yes(task):
    action, _ = _label(task, "05-dispatch-popup.png")
    assert action.label == "是"
    assert task.dispatched is True


def test_nests_page_after_dispatch_clicks_empty_nest(task):
    task.dispatched = True
    action, _ = _label(task, "03-nests.png")
    assert action.label == "空巢气泡"
    assert task.picking is True


def test_picker_clicks_white_filter_first(task):
    task.picking = True
    action, _ = _label(task, "07-egg-picker.png")
    assert (action.x, action.y) == (554, 470)
    assert task.need_filter is False


def test_white_filter_picks_first_card(task):
    task.picking = True
    task.need_filter = True
    _label(task, "07-egg-picker.png")          # 点白色筛选
    action, _ = _label(task, "08-filter-white.png")
    first = egg_cards(_image("08-filter-white.png"))[0]
    assert action.label == "蛋"
    assert (action.x, action.y) == (first.x + first.w // 2, first.y + first.h // 2)


def test_white_exhausted_switches_to_green_filter(task):
    task.need_filter = False
    task.color = "white"

    action, _ = _label(task, "09-filter-green.png")   # 灰框第一格不存在 → 换绿色筛选

    assert (action.x, action.y) == (627, 470)
    assert task.white_done is True
    assert task.color == "green"


def test_green_filter_picks_first_card(task):
    task.need_filter = False
    task.color = "green"

    action, _ = _label(task, "09-filter-green.png")

    first = egg_cards(_image("09-filter-green.png"))[0]
    assert action.label == "蛋"
    assert (action.x, action.y) == (first.x + first.w // 2, first.y + first.h // 2)


def test_green_banned_eggs_include_the_crab():
    from src.tasks.egg_hatch import EggHatchTask as Task

    t = Task()
    image = _image("09-filter-green.png")
    t._match_cache = {}
    assert [is_banned_egg(t, image, box) for box in egg_cards(image)[:4]] == [
        False, True, True, True
    ]


def test_picker_back_when_no_egg_left(task, monkeypatch):
    task.need_filter = False
    task.color = "green"
    monkeypatch.setattr(egg_hatch, "pick_egg", lambda *a, **k: None)

    action, _ = _label(task, "09-filter-green.png")

    assert action.label == "返回"
    assert task.exiting is True


def test_no_empty_nest_after_swipe_goes_to_farm_button(task, monkeypatch):
    task.dispatched = True
    image = _image("03-nests.png")
    monkeypatch.setattr(egg_hatch, "find_empty_nest", lambda *a, **k: None)

    first = task.plan(image).action
    assert first.kind == "swipe", "第一帧先划屏看后面的巢"
    task.plan(image)                                  # 第二帧：对比发现没动 → 进入收尾
    third = task.plan(image).action
    assert third.label == "农场", "划了不动又没空巢：点右下「农场」回牧场"
    assert task.exiting is True


def test_exit_ranch_clicks_door(task):
    task.exiting = True

    action, _ = _label(task, "02-ranch.png")

    assert action.label == "出门"


def test_exit_city_finishes(task):
    task.exiting = True

    result = task.plan(_image("01-city.png"))

    assert result.status == "done"
    assert "自助孵蛋结束" in (result.message or "")
