"""「自助孵蛋」识别：模板命中、选蛋页卡片边框颜色、禁用蛋跳过。"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.egg_hatch import (
    EGG_CARD_COLS,
    EGG_CARD_ROWS,
    card_frame_color,
    egg_cards,
    find_empty_nest,
    find_hatched_nest,
    is_banned_egg,
    pick_egg,
)
from src.tasks.recipes import get_recipe
from src.vision.templates import load_templates

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "egg_hatch"


def _image(name: str):
    image = cv2.imread(str(FIXTURES / name))
    assert image is not None, f"缺少夹具 {name}"
    return image


@pytest.fixture(scope="module")
def task():
    return DailyCommissionTask(specs=load_templates(), recipe=get_recipe("制作药物"))


def test_city_farm_hits_the_city_screen(task):
    match = task._require(_image("01-city.png"), "city_farm")

    assert match is not None
    assert match.score >= 0.85
    assert match.box.center[1] > 1700, "农场在底部"


def test_ranch_pei_yu_shi_hits_the_ranch_screen(task):
    match = task._require(_image("02-ranch.png"), "ranch_pei_yu_shi")

    assert match is not None
    assert match.score >= 0.9


def test_nests_screen_finds_empty_and_hatched_nest_and_dispatch(task):
    image = _image("03-nests.png")

    empty = find_empty_nest(task, image)
    hatched = find_hatched_nest(task, image)
    dispatch = task._require(image, "egg_dispatch")

    assert empty is not None and empty.score >= 0.9
    assert hatched is not None and hatched.score >= 0.85
    assert dispatch is not None and dispatch.score >= 0.85
    # 破蛋壳在最左的上排，空巢在它下方/右边
    assert hatched.box.center[0] < empty.box.center[0] + 200
    assert dispatch.box.center[1] > 1700


def test_right_most_screen_has_no_hatched_nest(task):
    assert find_hatched_nest(task, _image("04-nests-right-3.png")) is None


def test_dispatch_popup_has_yes_button(task):
    image = _image("05-dispatch-popup.png")

    yes = task._require(image, "shop_yes")

    assert yes is not None and yes.score >= 0.9


def test_dispatch_prompt_title_hits_the_popup_not_the_nest_page(task):
    """「自动派遣」标题：05 弹框上命中，03 巢位页上不能误命中。"""
    popup = task._require(_image("05-dispatch-popup.png"), "egg_dispatch_prompt")
    nests = task._require(_image("03-nests.png"), "egg_dispatch_prompt")

    assert popup is not None and popup.score >= 0.85
    assert nests is None, "巢位页没有这个弹框标题"


def test_egg_picker_has_filters_and_back(task):
    image = _image("07-egg-picker.png")

    white = task._require(image, "egg_filter_white")
    green = task._require(image, "egg_filter_green")
    back = task._require(image, "ui_bag_back")

    assert white is not None and white.score >= 0.9
    assert green is not None and green.score >= 0.9
    assert back is not None and back.score >= 0.9
    assert abs(white.box.center[1] - green.box.center[1]) < 10, "两个筛选钮同一行"
    assert white.box.center[0] < green.box.center[0]


def test_egg_cards_grid_is_16_boxes_in_reading_order():
    boxes = egg_cards(_image("07-egg-picker.png"))

    assert len(boxes) == 16
    assert (boxes[0].x, boxes[0].y) == (EGG_CARD_COLS[0], EGG_CARD_ROWS[0])
    assert boxes[3].x == EGG_CARD_COLS[-1] and boxes[3].y == EGG_CARD_ROWS[0]
    assert boxes[4].y == EGG_CARD_ROWS[1], "第 5 张是第一排之后的新一行"


def test_white_page_picks_the_first_white_card(task):
    image = _image("08-filter-white.png")

    picked = pick_egg(task, image, "white")

    first = egg_cards(image)[0]
    assert picked is not None
    assert (picked.x, picked.y) == (first.x, first.y), "期望第 1 张"
    assert pick_egg(task, image, "green") is None, "白页里没有绿框"


def test_green_page_is_green_and_skips_banned_eggs(task):
    image = _image("09-filter-green.png")
    boxes = egg_cards(image)

    assert [card_frame_color(image, box) for box in boxes[:4]] == ["green"] * 4

    banned = [is_banned_egg(task, image, box) for box in boxes[:4]]
    assert banned == [False, True, True, True], "第 2、3、4 张是 13、158 和螃蟹蛋"

    picked = pick_egg(task, image, "green")
    assert picked is not None
    assert (picked.x, picked.y) == (boxes[0].x, boxes[0].y), "期望第 1 张（跳过 13 / 158 那两张）"
    assert pick_egg(task, image, "white") is None


def test_white_pick_only_looks_at_the_first_card(monkeypatch, task):
    """白蛋只看第一张卡：第一张不是灰框就直接 None，不往后扫。"""
    from src.tasks import egg_hatch

    image = _image("08-filter-white.png")
    calls = []

    def fake_color(img, box):
        calls.append((box.x, box.y))
        return "other" if len(calls) == 1 else "white"

    monkeypatch.setattr(egg_hatch, "card_frame_color", fake_color)

    assert egg_hatch.pick_egg(task, image, "white") is None
    assert len(calls) == 1, "只看第一张卡，不该继续扫"
