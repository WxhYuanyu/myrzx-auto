"""OCR 接口测试：只测可插拔接口与识别能力，不测点击/导航。"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src.vision.ocr import NullOcrProvider, make_ocr_provider, merge_matches
from src.vision.rapid_ocr import OCR_MIN_SCORE, RapidOcrProvider
from src.vision.types import Box, Match, Scene

# 找一张系统自带的中文字体；测试用 Pillow 画很小的合成图，不新增实机截图。
_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
)


def _chinese_font(size: int = 36) -> ImageFont.FreeTypeFont | None:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return None


def _draw_text_image(text: str) -> np.ndarray | None:
    """返回白底黑字的 BGR 小图；无中文字体时返回 None。"""
    font = _chinese_font()
    if font is None:
        return None
    image = Image.new("RGB", (420, 90), (255, 255, 255))
    ImageDraw.Draw(image).text((12, 18), text, fill=(0, 0, 0), font=font)
    return np.array(image)[:, :, ::-1].copy()


def _engine_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.fixture
def ocr_engine():
    if not _engine_available():
        pytest.skip("未安装 rapidocr-onnxruntime，跳过需要引擎的用例")
    return RapidOcrProvider()


def test_null_provider_returns_empty():
    assert NullOcrProvider().find_text(np.zeros((8, 8, 3), dtype=np.uint8), "莉安湖") == []


def test_real_engine_finds_chinese_and_box_covers_text(ocr_engine):
    image = _draw_text_image("莉安湖")
    if image is None:
        pytest.skip("本机没有可用的中文字体，无法画合成图")
    matches = ocr_engine.find_text(image, "莉安湖")
    assert matches, "应识别到「莉安湖」"
    best = matches[0]
    assert best.label == "莉安湖"
    assert best.score >= OCR_MIN_SCORE
    # 文字画在 x≈12 起、y≈18 起的位置，框应大致套住文字。
    assert best.box.x < 40
    assert best.box.y < 40
    assert best.box.w > 40
    assert best.box.h > 15
    assert best.template_id.startswith("ocr:")
    assert best.scene is None


def test_real_engine_finds_digit_with_hyphen(ocr_engine):
    """为第 3 份读「5-5」这类编号做准备：数字与短横线也能读出。"""
    image = _draw_text_image("5-5")
    if image is None:
        pytest.skip("本机没有可用的中文字体，无法画合成图")
    matches = ocr_engine.find_text(image, "5-5")
    assert matches and matches[0].label == "5-5"
    assert matches[0].score >= OCR_MIN_SCORE


def test_real_engine_does_not_return_absent_text(ocr_engine):
    image = _draw_text_image("莉安湖")
    if image is None:
        pytest.skip("本机没有可用的中文字体，无法画合成图")
    assert ocr_engine.find_text(image, "王城") == []


def test_empty_target_returns_empty(ocr_engine):
    image = _draw_text_image("莉安湖")
    if image is None:
        pytest.skip("本机没有可用的中文字体，无法画合成图")
    assert ocr_engine.find_text(image, "   ") == []


def test_low_confidence_is_dropped_not_picked():
    """低于阈值的命中直接丢弃，绝不在低分里硬取一个最高分。"""
    low = 0.2
    assert low < OCR_MIN_SCORE

    class _FakeEngine:
        def __call__(self, _image_bgr):
            points = [[0, 0], [40, 0], [40, 30], [0, 30]]
            return [[points, "莉安湖", low], [points, "莉安湖", low + 0.01]], [0, 0, 0]

    provider = RapidOcrProvider()
    provider._engine = _FakeEngine()
    assert provider.find_text(np.zeros((8, 8, 3), dtype=np.uint8), "莉安湖") == []


def test_factory_falls_back_when_engine_unimportable(monkeypatch):
    """引擎不可导入时工厂回到 NullOcrProvider，且导入模块不加载模型。"""
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    provider = make_ocr_provider()
    assert isinstance(provider, NullOcrProvider)


def test_factory_returns_real_provider_when_available():
    if not _engine_available():
        pytest.skip("未安装 rapidocr-onnxruntime，跳过需要引擎的用例")
    assert isinstance(make_ocr_provider(), RapidOcrProvider)


def test_merge_matches_still_works():
    """原有合并逻辑未受影响。"""
    image = _draw_text_image("莉安湖")
    if image is None:
        pytest.skip("本机没有可用的中文字体，无法画合成图")
    provider = RapidOcrProvider()
    matches = provider.find_text(image, "莉安湖") if _engine_available() else []
    merged = merge_matches([], matches)
    assert merged == matches


# ---- 合并优先级规则（手工 Match，不跑整图 OCR）---------------------------------

def _template(tid: str, score: float, box: Box) -> Match:
    return Match(
        template_id=tid, label=tid, scene=Scene.WORLD_MAP, role="scene_marker",
        box=box, score=score, scale=1.0,
    )


def _ocr(score: float, box: Box) -> Match:
    return Match(
        template_id="ocr:rapid", label="莉安湖", scene=None, role="ocr_text",
        box=box, score=score, scale=1.0,
    )


def test_merge_protects_passing_template_against_nonoverlap_ocr():
    """过线模板 0.98 对更高分不重叠 ocr:rapid 0.99：第一名仍是模板。"""
    tpl = _template("city_association", 0.98, Box(162, 472, 64, 34))
    ocr = _ocr(0.99, Box(300, 300, 60, 40))
    merged = merge_matches([tpl], [ocr])
    assert merged[0].template_id == "city_association"


def test_merge_protects_passing_template_against_overlapping_ocr():
    """过线模板 0.98 对高分重叠 ocr:rapid：模板不被替换。"""
    box = Box(162, 472, 64, 34)
    tpl = _template("city_association", 0.98, box)
    ocr = _ocr(0.99, box)
    merged = merge_matches([tpl], [ocr])
    assert merged[0].template_id == "city_association"
    assert merged[0].score == 0.98
    assert merged[0].box == box


def test_merge_does_not_promote_weak_template():
    """弱模板 0.60 对 ocr:rapid 0.99：不得出现『该弱模板 id 且分数≥0.75』。"""
    tpl = _template("weak_button", 0.60, Box(10, 10, 50, 50))
    ocr = _ocr(0.99, Box(10, 10, 50, 50))
    merged = merge_matches([tpl], [ocr])
    for m in merged:
        assert not (m.template_id == "weak_button" and m.score >= 0.75)


def test_merge_keeps_ocr_without_template():
    """没有模板、只有 ocr:rapid：合并结果仍含该 OCR 命中。"""
    ocr = _ocr(0.99, Box(10, 10, 50, 50))
    merged = merge_matches([], [ocr])
    assert any(m.template_id == "ocr:rapid" for m in merged)
