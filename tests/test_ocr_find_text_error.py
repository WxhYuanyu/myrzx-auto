"""OCR find_text 的异常语义：引擎异常不许静默返回 []。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.vision.dialog_bar import read_skip_story_button
from src.vision.ocr import OcrError, make_ocr_provider
from src.vision.rapid_ocr import RapidOcrProvider
from src.vision.types import Box, Match, Scene

CITY_FIXTURE = "tests/fixtures/ocr_city_bigmap_1080.png"


class _BoomEngine:
    """每次调用都抛异常，用于统计重试次数。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image_bgr):
        self.calls += 1
        raise RuntimeError("模拟引擎崩溃")


def test_engine_error_raises_instead_of_empty_list(monkeypatch):
    """引擎异常必须抛 OcrError，不能静默返回 []（重试一次后仍失败）。"""
    provider = RapidOcrProvider()
    boom = _BoomEngine()
    monkeypatch.setattr(provider, "_load_engine", lambda: boom)

    with pytest.raises(OcrError):
        provider.find_text(np.zeros((64, 64, 3), dtype=np.uint8), "大地图")
    assert boom.calls == 2, "应先重试一次再抛错"


def test_engine_load_error_also_raises(monkeypatch):
    """连引擎都加载不出来时同样抛 OcrError，而不是当成没读到。"""
    provider = RapidOcrProvider()

    def _fail():
        raise OcrError("加载失败")

    monkeypatch.setattr(provider, "_load_engine", _fail)
    with pytest.raises(OcrError):
        provider.find_text(np.zeros((64, 64, 3), dtype=np.uint8), "大地图")


def test_real_image_still_reads_big_text():
    """引擎正常时，实机城内帧仍能读到「大地图」（异常改造没影响正常路径）。"""
    pytest.importorskip("rapidocr_onnxruntime")
    image = cv2.imread(CITY_FIXTURE)
    assert image is not None, f"缺少夹具 {CITY_FIXTURE}"
    hits = make_ocr_provider().find_text(image, "大地图")
    assert hits, "应读到「大地图」"
    assert max(h.score for h in hits) >= 0.5


def test_no_target_text_returns_empty_list():
    """引擎正常、图上确实没这行字时仍返回 []（不误抛）。"""
    pytest.importorskip("rapidocr_onnxruntime")
    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    assert make_ocr_provider().find_text(blank, "大地图") == []


class _RaisingProvider:
    def find_text(self, image_bgr, text):
        raise OcrError("引擎崩了")


def test_dialog_bar_degrades_on_ocr_error():
    """dialog_bar 遇到引擎异常时按「读不到」处理，不崩、不点击。"""
    blank = np.zeros((1920, 1080, 3), dtype=np.uint8)
    assert read_skip_story_button(blank, provider=_RaisingProvider()) is None


class _RaisingOcr:
    def find_text(self, image_bgr, text):
        raise OcrError("引擎崩了")


def test_find_template_keeps_template_result_when_ocr_fails():
    """match 层遇到引擎异常只降级为「OCR 不参与」，模板照样能用。"""
    from src.vision.match import find_template
    from src.vision.templates import TemplateSpec

    rng = np.random.default_rng(7)
    template = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    spec = TemplateSpec(
        id="probe",
        file="probe.png",
        scene=None,
        role="click_only",
        label="大地图",
        image_bgr=template,
    )
    canvas = np.zeros((300, 300, 3), dtype=np.uint8)
    canvas[100:140, 120:160] = template

    match = find_template(canvas, spec, scales=(1.0,), ocr=_RaisingOcr())
    assert isinstance(match, Match)
    assert match.template_id == "probe"
    assert match.score >= 0.75


def test_ocr_text_match_shape_unchanged():
    """正常路径返回的仍是 Match（含 ocr:rapid 标记），供 merge_matches 使用。"""
    pytest.importorskip("rapidocr_onnxruntime")
    image = cv2.imread(CITY_FIXTURE)
    assert image is not None
    hits = make_ocr_provider().find_text(image, "大地图")
    assert hits
    hit = hits[0]
    assert isinstance(hit.box, Box) and isinstance(hit.scene, type(None))
    assert hit.template_id == "ocr:rapid"
    assert hit.scene is None
