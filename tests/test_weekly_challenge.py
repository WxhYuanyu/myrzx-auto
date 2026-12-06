"""周常「挑战赛」离线流程：协会 → 挑战赛页 → 开始匹配 → 结算 → 剩余为 0 时离开。"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.tasks.weekly_challenge import WeeklyChallengeTask, city_by_name
from src.tasks.locations import LANGREN, LILITOS
from src.vision.rapid_ocr import RapidOcrProvider
from src.vision.templates import load_templates

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
ASSOCIATION = FIXTURES / "challenge_01_association.png"
PAGE_8 = FIXTURES / "challenge_02_page.png"
PAGE_7 = FIXTURES / "challenge_07_page_7of8.png"
VICTORY = FIXTURES / "challenge_05_battle_victory.png"
LOOT = FIXTURES / "challenge_06_after_victory.png"


def _image(path: Path):
    image = cv2.imread(str(path))
    assert image is not None, f"缺少夹具 {path}"
    return image


@pytest.fixture(scope="module")
def task():
    return WeeklyChallengeTask(specs=load_templates(), ocr=RapidOcrProvider())


def test_recipe_and_defaults(task):
    assert task.recipe.name == "挑战赛"
    assert task.recipe.location is LILITOS
    assert task.recipe.flow == "" and task.recipe.steps == ()
    assert task.phase.value == "ACCEPT"
    assert city_by_name("浪人岬") is LANGREN
    assert city_by_name("不认识的地方") is LILITOS

    other = WeeklyChallengeTask(specs=load_templates(), ocr=RapidOcrProvider(), city=LANGREN)
    assert other.recipe.location is LANGREN


def test_association_frame_clicks_the_challenge_button(task):
    result = task.plan(_image(ASSOCIATION))

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "挑战赛"
    assert 350 <= result.action.x <= 600 and result.action.y > 1600


def test_challenge_page_clicks_start_match(task):
    result = task.plan(_image(PAGE_8))

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "开始匹配"
    assert task.on_challenge_page is True


def test_reads_remaining_seven(task):
    assert task.read_remaining(_image(PAGE_7)) == 7


def test_seven_of_eight_still_starts_a_match(task):
    task.read_remaining = lambda image: 7  # 固定读数，避免依赖 OCR 细节

    result = task.plan(_image(PAGE_7))

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "开始匹配"


def test_victory_frame_clicks_touch_continue(task):
    result = task.plan(_image(VICTORY))

    assert result.action is not None and result.action.kind == "click"
    assert "触摸继续" in (result.action.label or "")


def test_loot_frame_uses_dismiss_loot(task):
    result = task.plan(_image(LOOT))

    assert result.action is not None and result.action.kind == "click"
    assert "触摸继续" in (result.action.label or "")
    assert "获得物品" in (result.action.message or ""), "这一页要走 dismiss_loot，不当成任务结算"
    assert task.phase.value != "CLAIM"


def test_zero_remaining_clicks_challenge_leave(task):
    task.on_challenge_page = True
    task.read_remaining = lambda image: 0

    result = task.plan(_image(PAGE_8))

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "离开"
    assert task.leaving is True


def test_association_frame_clicks_challenge_twice_until_page_shows():
    """点「挑战赛」没进去时，下一帧还要能再点它（不能提前认为已经进页了）。"""
    fresh = WeeklyChallengeTask(specs=load_templates(), ocr=RapidOcrProvider())
    image = _image(ASSOCIATION)

    first = fresh.plan(image)
    second = fresh.plan(image)

    for result in (first, second):
        assert result.action is not None and result.action.kind == "click"
        assert result.action.label == "挑战赛"
    assert fresh.on_challenge_page is False, "没看到挑战赛标题就不算进页"


def test_unreadable_remaining_waits_instead_of_starting(monkeypatch):
    """读不到剩余次数时只等，不点「开始匹配」（避免 0 次时还去点）。"""
    fresh = WeeklyChallengeTask(specs=load_templates(), ocr=RapidOcrProvider())
    monkeypatch.setattr(fresh, "read_remaining", lambda image: None)

    result = fresh.plan(_image(PAGE_8))

    assert result.action is not None
    assert result.action.kind == "wait"
    assert result.action.label == "等待剩余次数"
    assert result.action.kind != "click"
    assert fresh.matched is False, "没开打就不能记成已匹配"
