"""商店对话跳过剧情测试：底栏认对话 + 右上 OCR 兜底，不点「触摸继续」。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.tasks import verbs
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.phase import Phase
from src.tasks.recipes import ROAD_SAFE_LANGREN
from src.vision import dialog_bar
from src.vision.classify import classify_scene
from src.vision.dialog_bar import is_dialog_frame, read_skip_story_button
from src.vision.types import Box, Match, Scene

REF_SHOP = r"E:\myrzx-auto\ai-handoff\ref\dialog-bottoms\shop_up_1080x1920.png"
LANG = "tests/fixtures/walkthrough"
SCREENS = "tests/fixtures/screens"


def _load(path: str):
    image = cv2.imread(path)
    if image is None:
        pytest.skip(f"夹具缺失：{path}")
    return image


def _shop_frame():
    if not __import__("pathlib").Path(REF_SHOP).is_file():
        pytest.skip("缺少商店对话参考图")
    return _load(REF_SHOP)


def _plan_on_shop_dialog(specs, image):
    """模拟「刚点完梅塔娅」：步骤停在 talk_metaya，phase=GO_STAGE。"""
    task = DailyCommissionTask(specs=specs, recipe=ROAD_SAFE_LANGREN)
    task.phase = Phase.GO_STAGE
    steps = task.recipe.steps
    if "talk_metaya" in steps:
        task.step_index = steps.index("talk_metaya")
    return task, task.plan(image)


def test_shop_dialog_frame_is_recognized_as_dialog(templates):
    """商店对话帧：底栏模板能认成对话（分类器本身是 UNKNOWN）。"""
    image = _shop_frame()
    assert classify_scene(image, templates).scene is Scene.UNKNOWN
    assert is_dialog_frame(image, templates) is True


def test_shop_dialog_clicks_skip_story_not_touch_continue(templates):
    """商店对话帧：动作是点右上「跳过剧情」，不是「触摸继续」，也不是等待/跳过未知页。"""
    image = _shop_frame()
    task, result = _plan_on_shop_dialog(templates, image)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "跳过剧情"
    assert result.status != "skip_unknown"
    assert result.status != "halt_missing"
    # 点的是右上角，不是底部「触摸继续」
    assert result.action.y is not None and result.action.y < 300
    # 步骤推进到 skip_story，后续仍是 leave_shop -> explore
    steps = task.recipe.steps
    assert steps[task.step_index] == "skip_story"
    assert steps[task.step_index + 1] == "leave_shop"


def test_loot_and_victory_are_not_dialog(templates):
    """领奖 / 战斗胜利上的「触摸继续」不能被认成对话底栏。"""
    for path in (f"{LANG}/21_loot.png", f"{LANG}/16_victory.png"):
        image = _load(path)
        assert is_dialog_frame(image, templates) is False, path


def test_normal_story_dialog_still_skips(templates):
    """普通剧情对话仍能跳过。"""
    image = _load(f"{LANG}/14_story_dialog.png")
    task = DailyCommissionTask(specs=templates)
    result = task.plan(image)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "跳过剧情"


class _FakeProvider:
    def __init__(self, matches=None, raises: bool = False):
        self.matches = matches or []
        self.raises = raises
        self.calls = 0
        self.last_text = None

    def find_text(self, image_bgr, text):
        self.calls += 1
        self.last_text = text
        if self.raises:
            raise RuntimeError("引擎炸了")
        return self.matches


def _ocr_match(x=700, y=30, w=120, h=50, score=0.93):
    return Match(
        template_id="ocr:rapid",
        label="跳过剧情",
        scene=None,
        role="ocr_text",
        box=Box(x, y, w, h),
        score=score,
        scale=1.0,
    )


def test_ocr_fallback_reads_skip_button_in_top_right():
    """模板对不上时，右上 ROI 的 OCR 读到「跳过剧情」→ 返回可点击位置（含 ROI 偏移）。"""
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    provider = _FakeProvider([_ocr_match(10, 20, 120, 50, 0.93)])
    match = read_skip_story_button(image, provider=provider)
    assert match is not None
    assert match.label == "跳过剧情"
    assert provider.last_text == "跳过剧情"
    # ROI 左上 (690,0) + 文字偏移 (10,20)
    assert match.box.x == 700 and match.box.y == 20
    assert match.box.center[1] < 300  # 仍在右上区域，不是底部


def test_ocr_low_score_is_not_clicked():
    """OCR 分数太低当没读到，不低分硬点。"""
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    provider = _FakeProvider([_ocr_match(score=0.31)])
    assert read_skip_story_button(image, provider=provider) is None


def test_ocr_empty_and_error_do_not_crash():
    """读不到 / 引擎异常都当没读到，不崩、不点。"""
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    assert read_skip_story_button(image, provider=_FakeProvider([])) is None
    assert read_skip_story_button(image, provider=_FakeProvider(raises=True)) is None


def test_no_engine_falls_back_to_template_only(monkeypatch):
    """未装引擎（提供者为 None）时退回只靠模板，不崩溃、不硬点。"""
    monkeypatch.setattr(dialog_bar, "_default_provider", lambda: None)
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    assert read_skip_story_button(image) is None


def test_skip_story_without_match_and_without_ocr_halts(templates):
    """模板对不上且 OCR 也读不到时：halt_missing，不点击。"""
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    task = DailyCommissionTask(specs=templates)
    clf = classify_scene(image, templates)
    monkeypatch_provider = _FakeProvider([])
    original = dialog_bar._default_provider
    dialog_bar._default_provider = lambda: monkeypatch_provider
    try:
        result = verbs.skip_story(task, image, clf, "点跳过", ocr_fallback=True)
    finally:
        dialog_bar._default_provider = original
    assert result.action is not None
    assert result.action.kind == "halt"
    assert result.status == "halt_missing"


def test_ocr_fallback_end_to_end_clicks_top_right(templates, monkeypatch):
    """端到端：跳过模板被遮住对不上，OCR 读到「跳过剧情」→ 仍点右上，不点底部。"""
    image = _shop_frame().copy()
    # 遮住右上「跳过剧情」，让 skip_story / skip_story_tight 模板都匹配不到
    image[0:170, 660:1080] = 128
    assert verbs.best_of(
        DailyCommissionTask(specs=templates), image, ("skip_story", "skip_story_tight")
    ) is None

    fake = _FakeProvider([_ocr_match(30, 40, 130, 55, 0.95)])
    monkeypatch.setattr(dialog_bar, "_default_provider", lambda: fake)

    task, result = _plan_on_shop_dialog(templates, image)
    assert fake.calls >= 1
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "跳过剧情"
    assert result.action.y is not None and result.action.y < 300
    # OCR ROI 偏移：690+30=720, 0+40=40 → 点击点仍在右上
    assert result.action.x is not None and result.action.x > 600
