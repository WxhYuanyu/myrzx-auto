"""日常「兑换布丁挑战券」：3-B → 兑换 → 前 4 行逐行兑换 → 获得物品 → done。

用真实截图（tmp/pudding_capture）+ 假 OCR/假识别，不连模拟器、不跑 --live。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.tasks import pudding_ticket as pudding_mod
from src.tasks.pudding_ticket import ROW_LIMIT, PuddingTicketTask
from src.ui.catalog import PUDDING_TICKET_TASK_ID, all_catalog_items, catalog_by_id
from src.vision.rapid_ocr import RapidOcrProvider
from src.vision.templates import load_templates
from src.vision.types import Box, Match

_CAPTURE = Path("tmp") / "pudding_capture"
S1 = _CAPTURE / "01_bei_seram_region_3b.png"
S2 = _CAPTURE / "02_3b_inside.png"
S3 = _CAPTURE / "03_exchange_list.png"
S4 = _CAPTURE / "04_exchange_confirm_popup.png"

# 列表行图标与按钮的 y 坐标（截图 03 实测，行距 216）
ROW_Y = (530, 746, 962, 1178)


def _image(path: Path) -> np.ndarray:
    assert path.exists(), f"缺少截图 {path}"
    image = cv2.imread(str(path))
    assert image is not None
    return image


def _match(template_id: str, label: str, box: Box, score: float = 0.99) -> Match:
    return Match(
        template_id=template_id,
        label=label,
        scene=None,
        role="click_only",
        box=box,
        score=score,
        scale=1.0,
    )


class _RecordingOcr:
    def __init__(self, hits: bool = False) -> None:
        self.hits = hits
        self.asked: list[str] = []

    def find_text(self, image_bgr, text):
        self.asked.append(text)
        if self.hits and text == "0/1":
            return [_match("ocr:rapid", "0/1", Box(10, 10, 40, 20))]
        return []


class _CountingOcr:
    """只统计「整屏」OCR 调用次数（行裁切那种小图不算）。"""

    def __init__(self) -> None:
        self.full_screen_calls = 0

    def find_text(self, image_bgr, text):
        if image_bgr.shape[0] >= 900:
            self.full_screen_calls += 1
        return []


class _SkipRowTwo(PuddingTicketTask):
    """把第 2 行当成已 0/1。"""

    def _sold_out(self, image, icon, button) -> bool:  # noqa: ANN001
        return abs(icon.box.y - ROW_Y[1]) < 20


def _task(ocr=None, cls=PuddingTicketTask) -> PuddingTicketTask:
    return cls(ocr=ocr, specs=load_templates())


def test_region_map_clicks_3b_without_swiping():
    task = _task()
    step = task.plan(_image(S1))

    action = step.action
    assert action is not None and action.kind == "click"
    assert action.label == "3-B"
    assert 330 <= action.x <= 475 and 755 <= action.y <= 905
    assert action.x2 is None, "3-B 在默认视角内，不滑动"


def test_stage_3b_clicks_exchange_button():
    task = _task()
    step = task.plan(_image(S2))

    action = step.action
    assert action is not None and action.kind == "click"
    assert action.label == "兑换"
    assert "物品兑换" in (action.message or "")
    assert 835 <= action.x <= 1000 and 1688 <= action.y <= 1868


def test_row_one_click_then_confirm():
    task = _task()

    step = task.plan(_image(S3))
    action = step.action
    assert action is not None and action.kind == "click"
    assert action.label == "兑换"
    assert min(abs(action.y - (y + 85)) for y in ROW_Y) <= 60, "应该点第一行右侧的兑换"
    assert task.pending_row == 0

    step = task.plan(_image(S4))
    action = step.action
    assert action is not None and action.kind == "click"
    assert action.label == "确定"
    assert task.exchanged == 1
    assert task.row_index == 1
    assert task.pending_row is None


def test_loot_reward_dismissed_not_done():
    task = _task()
    task.pending_row = 0

    real_require = task._require

    def fake_require(image, template_id):
        if template_id == "loot_title":
            return _match("loot_title", "获得物品", Box(430, 560, 220, 60))
        if template_id == "loot_touch":
            return _match("loot_touch", "触摸继续", Box(440, 1230, 200, 60))
        return real_require(image, template_id)

    task._require = fake_require  # type: ignore[assignment]
    step = task.plan(np.zeros((1920, 1080, 3), dtype=np.uint8))

    assert step.status != "done"
    assert step.action is not None and step.action.kind == "click"
    assert step.action.label == "触摸继续"
    assert task.pending_row is None


def test_sold_out_row_is_skipped_and_next_row_clicked():
    task = _task(cls=_SkipRowTwo)
    task.row_index = 1

    step = task.plan(_image(S3))
    action = step.action

    assert action is not None and action.kind == "click"
    assert action.y > 900, "第 2 行被跳过，点的是第 3 行"
    assert task.pending_row == 2


def test_sold_out_uses_ocr_0_1():
    ocr = _RecordingOcr(hits=False)
    task = _task(ocr=ocr)

    icon = _match("exchange_ticket_icon", "布丁挑战券", Box(100, ROW_Y[0], 118, 122))
    button = _match("exchange_row_button", "兑换", Box(820, ROW_Y[0] + 10, 175, 140))
    assert task._sold_out(_image(S3), icon, button) is False
    assert "0/1" in ocr.asked

    hit = _RecordingOcr(hits=True)
    task2 = _task(ocr=hit)
    assert task2._sold_out(_image(S3), icon, button) is True


def test_rows_done_closes_exchange_list_with_back_arrow():
    """4 行处理完还在列表页：点右上返回箭头，不是 done。"""
    task = _task()
    task.row_index = ROW_LIMIT

    step = task.plan(_image(S3))
    action = step.action

    assert step.status != "done"
    assert action is not None and action.kind == "click"
    assert action.label == "返回"
    assert action.x > 900 and action.y < 500, "应该是右上角的返回箭头"
    assert task.exiting is True


def test_exiting_on_stage_3b_clicks_leave_not_exchange():
    """退出途中回到 3-B：点左下「离开」，不能又去点「兑换」。"""
    task = _task()
    task.exiting = True

    step = task.plan(_image(S2))
    action = step.action

    assert action is not None and action.kind == "click"
    assert action.label == "离开", f"应点「离开」，实际点了「{action.label}」"
    assert action.x < 300 and action.y > 1700, "应该是左下角「离开」"
    assert step.status != "done"


def test_exiting_back_on_region_map_finishes_without_clicking_3b():
    """已经退回北赛拉姆地区图：直接收工，不再点 3-B。"""
    task = _task()
    task.exiting = True

    step = task.plan(_image(S1))

    assert step.status == "done"
    assert step.action is None
    assert "布丁挑战券" in (step.message or "")


def test_catalog_has_pudding_ticket():
    item = catalog_by_id()[PUDDING_TICKET_TASK_ID]
    assert item.name == "兑换布丁挑战券"
    assert item.implemented is True
    assert "兑换布丁挑战券" in [row.name for row in all_catalog_items()]


def test_other_city_opens_world_map_instead_of_explore():
    """停在王城莉莉托斯时：先回大地图，不能直接点「探险」。"""
    image = _image(Path("tests") / "fixtures" / "walkthrough" / "03_city.png")
    task = _task()

    step = task.plan(image)
    action = step.action

    assert action is not None and action.kind == "click"
    assert action.label == "大地图", f"应先回大地图，实际点了「{action.label}」"
    assert action.label != "探险"


def test_rows_crop_reads_one_of_one_with_real_ocr():
    """真实原图 + RapidOCR：前 4 行的裁切框都要能读出 1/1（证明没切掉次数文字）。"""
    image = _image(S3)
    task = _task(ocr=RapidOcrProvider())

    rows = task._rows(image)
    assert len(rows) == ROW_LIMIT

    for index, (icon, button) in enumerate(rows, start=1):
        assert button is not None
        crop = task._row_crop(image, icon, button)
        assert crop is not None
        hits = task.ocr.find_text(crop, "1/1")
        assert hits, f"第 {index} 行的裁切框里读不出 1/1，说明次数文字被切掉了"
        assert max(hit.score for hit in hits) >= 0.9


def test_plan_never_passes_ocr_to_classify_or_template(monkeypatch):
    """场景分类和常规模板匹配都不许带 OCR：否则每个模板都会跑一次整屏 OCR。"""
    classify_ocrs = []
    template_ocrs = []

    real_classify = pudding_mod.classify_scene
    real_find = pudding_mod.find_template

    def spy_classify(image, specs=None, *, threshold=None, ocr=None):
        classify_ocrs.append(ocr)
        return real_classify(image, specs, threshold=threshold, ocr=ocr)

    def spy_find(image, spec, *, threshold=None, ocr=None):
        template_ocrs.append(ocr)
        return real_find(image, spec, threshold=threshold, ocr=ocr)

    monkeypatch.setattr(pudding_mod, "classify_scene", spy_classify)
    monkeypatch.setattr(pudding_mod, "find_template", spy_find)

    task = _task(ocr=_RecordingOcr())
    for path in (S1, S2, S4):
        task.plan(_image(path))

    assert classify_ocrs, "应当调用过场景分类"
    assert all(item is None for item in classify_ocrs), "classify_scene 不能带 OCR"
    assert template_ocrs, "应当调用过模板匹配"
    assert all(item is None for item in template_ocrs), "find_template 不能带 OCR"


def test_full_screen_ocr_runs_at_most_once_per_frame():
    """带计数的假 OCR：地区图这一帧最多只允许整屏 OCR 一次（其余靠缓存/不调）。"""
    task = _task(ocr=_CountingOcr())
    task.plan(_image(S1))
    assert task.ocr.full_screen_calls <= 1, f"整屏 OCR 调了 {task.ocr.full_screen_calls} 次"


def test_rapid_ocr_infer_cached_for_same_image():
    """同一张图连续 find_text 两次，底层引擎只跑一次。"""
    provider = RapidOcrProvider()
    calls = {"n": 0}

    def fake_engine(image_bgr):
        calls["n"] += 1
        return [([[10, 10], [60, 10], [60, 40], [10, 40]], "每日兑换次数：1/1", 0.99)], 0.01

    provider._engine = fake_engine  # 直接当作已加载的引擎
    image = _image(S3)

    first = provider.find_text(image, "1/1")
    second = provider.find_text(image, "1/1")

    assert first and second
    assert calls["n"] == 1, "同一张图重复 find_text 不应重复推理"


def test_last_row_outcome_closes_list_and_leaves_3b():
    """最后一单如果自己把列表关掉了：停在 3-B 时不能再点「兑换」。"""
    task = _task()
    task.row_index = ROW_LIMIT
    task.exiting = False

    step = task.plan(_image(S2))
    action = step.action

    assert task.exiting is True
    assert action is not None and action.kind == "click"
    assert action.label == "离开", f"应直接点「离开」，实际点了「{action.label}」"
