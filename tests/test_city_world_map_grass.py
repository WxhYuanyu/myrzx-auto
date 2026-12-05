"""城内「大地图」按钮：草地城帧也要认得出（新模板 + 门槛 0.85）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.navigation import find_city_world_map
from src.tasks.recipes import get_recipe

NAV = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "navigation"

# 利特利尔实机帧里「大地图」三个字的位置（= 新模板的裁切框）
_GRASS_TEXT_BOX = (566, 1366, 762, 1440)


def _load(name: str):
    image = cv2.imread(str(NAV / name))
    if image is None:
        pytest.skip(f"缺少夹具 {name}")
    return image


def _find(templates, name: str):
    image = _load(name)
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))
    return task, find_city_world_map(task, image), image


def test_litrile_live_frame_finds_bigmap_on_the_text(templates):
    """实机草地帧（原来三张模板只到 0.873）现在要过门槛，且点在三个字上。"""
    task, match, image = _find(templates, "city_litrile_live.png")
    assert match is not None, "这帧必须认出「大地图」"
    assert match.score >= 0.85
    x, y = task._click_point(match)
    x1, y1, x2, y2 = _GRASS_TEXT_BOX
    assert x1 <= x <= x2, f"点击 x={x} 不在「大地图」三字范围内"
    assert y1 <= y <= y2, f"点击 y={y} 不在「大地图」三字范围内"


@pytest.mark.parametrize("name", ["city_litrile.png", "city_bei_seram.png"])
def test_known_city_frames_still_find_bigmap(templates, name):
    task, match, _image = _find(templates, name)
    assert match is not None, f"{name} 应认出「大地图」"
    assert match.score >= 0.85
    x, y = task._click_point(match)
    assert match.box.x <= x <= match.box.x + match.box.w
    assert match.box.y <= y <= match.box.y + match.box.h


def test_ranch_home_is_not_bigmap(templates):
    """牧场主页不是城内，不能把别的东西当成「大地图」。"""
    _task, match, _image = _find(templates, "ranch_home.png")
    assert match is None


@pytest.mark.parametrize(
    "name",
    ["city_langrenjia_live.png", "city_nan_seram_live.png", "city_lianhu_live.png"],
)
def test_more_cities_find_bigmap(templates, name):
    """浪人岬 / 南赛拉姆 / 莉安湖城内：都要认得出「大地图」，点击中心落在按钮上。"""
    task, match, _image = _find(templates, name)
    assert match is not None, f"{name} 应认出「大地图」"
    assert match.score >= 0.85
    x, y = task._click_point(match)
    assert match.box.x <= x <= match.box.x + match.box.w
    assert match.box.y <= y <= match.box.y + match.box.h
