"""对话底栏识别与右上「跳过剧情」OCR 兜底。

商店对话（梅塔娅 / 梅姬塔）和普通剧情对话共用米色锯齿底栏，用共用模板
`dialog_bottom` 判「这是对话」，避免把对话页当成迷路去空等大地图。
右上「跳过剧情」模板对不上时，在右上 ROI 用 OCR 读「跳过剧情」补一刀；
读不到就不点，绝不低分硬点，也不点底部「触摸继续」。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from src.vision.match import find_template
from src.vision.ocr import OcrError
from src.vision.templates import TemplateSpec, templates_by_id
from src.vision.types import Box, Match, Scene

logger = logging.getLogger("myrzx.vision.dialog_bar")

DIALOG_BOTTOM_ID = "dialog_bottom"
DIALOG_BOTTOM_MIN_SCORE = 0.85

SKIP_TEXT = "跳过剧情"
SKIP_OCR_MIN_SCORE = 0.5
# 1080×1920 画布上右上「跳过剧情」一带（参考 manifest 里 skip_story 的裁切再放宽）。
SKIP_REGION = (690, 0, 1080, 155)

_PROVIDER = None
_PROVIDER_READY = False


def _default_provider():
    """懒加载现成 OCR 提供者；没装引擎时退回 None（只靠模板，不崩）。"""
    global _PROVIDER, _PROVIDER_READY
    if not _PROVIDER_READY:
        _PROVIDER_READY = True
        try:
            from src.vision.ocr import make_ocr_provider

            _PROVIDER = make_ocr_provider()
        except Exception:  # 引擎缺失或导入失败都当没有
            _PROVIDER = None
    return _PROVIDER


def is_dialog_frame(image_bgr: np.ndarray, specs: Sequence[TemplateSpec]) -> bool:
    """画面底部是不是对话底栏（米色锯齿 + 触摸继续一带）。"""
    spec = templates_by_id(specs).get(DIALOG_BOTTOM_ID)
    if spec is None:
        return False
    match = find_template(image_bgr, spec)
    if match is None:
        return False
    threshold = spec.threshold if spec.threshold is not None else DIALOG_BOTTOM_MIN_SCORE
    return match.score >= threshold


def read_skip_story_button(
    image_bgr: np.ndarray,
    *,
    provider=None,
    region: tuple[int, int, int, int] | None = None,
) -> Match | None:
    """在右上 ROI 里用 OCR 读「跳过剧情」；读到才返回可点击的 Match。"""
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = region or SKIP_REGION
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(x1 + 1, min(int(x2), width))
    y2 = max(y1 + 1, min(int(y2), height))
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    prov = provider if provider is not None else _default_provider()
    if prov is None:
        return None
    try:
        matches = prov.find_text(crop, SKIP_TEXT) or []
    except OcrError as exc:
        # 引擎异常 ≠ 图上没这行字：这里按「读不到」处理，但日志说清楚原因。
        logger.warning("读「跳过剧情」时 OCR 引擎异常，按未读到处理：%s", exc)
        return None
    except Exception:  # 其它实现的自定义异常也按读不到处理，不硬点
        logger.warning("读「跳过剧情」时 OCR 出错，按未读到处理", exc_info=True)
        return None

    best = None
    for item in matches:
        score = getattr(item, "score", 0.0) or 0.0
        if score < SKIP_OCR_MIN_SCORE:
            continue
        if best is None or score > best.score:
            best = item
    if best is None:
        return None

    box = Box(
        int(best.box.x) + x1,
        int(best.box.y) + y1,
        int(best.box.w),
        int(best.box.h),
    )
    return Match(
        template_id="ocr:skip_story",
        label=SKIP_TEXT,
        scene=Scene.STORY_DIALOG,
        role="ocr_text",
        box=box,
        score=float(best.score),
        scale=1.0,
    )
