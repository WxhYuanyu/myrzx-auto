"""OCR 可插拔接口。当前不捆绑重型 OCR 引擎，默认空实现。

识别中文标签时，可在此接入 PaddleOCR / Tesseract 等，作为模板匹配的
并列或主路径。视觉层的其余函数只依赖本协议，不直接 import 具体引擎。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from src import config
from src.vision.types import Match


class OcrProvider(Protocol):
    def find_text(self, image_bgr: np.ndarray, text: str) -> list[Match]:
        """在图中查找给定文案，返回与模板匹配相同结构的 Match 列表。"""
        ...


class NullOcrProvider:
    """占位实现：什么都不找。用于测试和尚未安装 OCR 的环境。"""

    def find_text(self, image_bgr: np.ndarray, text: str) -> list[Match]:
        return []


class OcrError(RuntimeError):
    """OCR 引擎加载或推理失败（已重试过一次）。

    与「引擎正常、图上确实没这行字」严格区分：后者返回 []，本异常用于前者。
    调用方要么自己降级处理，要么让它冒到上层，不要再静默当成「没读到」。
    """


def _is_ocr_hit(match: Match) -> bool:
    """识别文字命中：以引擎的稳定标记为准，不只看 scene is None。"""
    return match.template_id == "ocr:rapid" or match.role == "ocr_text"


def merge_matches(
    template_matches: list[Match],
    ocr_matches: list[Match],
    iou_threshold: float = 0.5,
) -> list[Match]:
    """合并模板与 OCR 结果。

    OCR 是文字辅助，不与按钮/旗帜/页面模板竞争 scene：
    - 达到官方阈值 MATCH_THRESHOLD 的模板命中受保护，绝不被 OCR 命中替换，
      且始终排在 OCR 命中之前，find_template 的 merged[0] 仍是原模板；
    - 受保护模板之间、OCR 命中之间各自按分数降序；
    - 弱分模板不靠 OCR 抬分或改 id；没有过线模板时 OCR 命中仍保留，
      供纯文字查找使用。iou_threshold 仅用于重叠判定，不用于绕过优先级。
    """
    templates = list(template_matches)
    has_protected = any(
        (not _is_ocr_hit(m)) and m.score >= config.MATCH_THRESHOLD for m in templates
    )

    merged: list[Match] = list(templates)
    if has_protected:
        # 有过线模板：OCR 只作文字辅助，不替换任何模板命中，也不参与 scene 竞争。
        # 只把不与已有 OCR 重复的命中追加进来（保留文字查找结果）。
        for cand in ocr_matches:
            if not any(
                _is_ocr_hit(existing) and existing.box.iou(cand.box) >= iou_threshold
                for existing in merged
            ):
                merged.append(cand)
    else:
        # 无过线模板：沿用原有合并（重叠保留高分者，不重叠追加）。
        # 这里不会出现「弱模板 id 且分数≥0.75」：重叠时若 OCR 更高会整条换成
        # ocr:rapid（id 是 OCR 的，不是弱模板的），绝不把弱分抬成可点击模板。
        for cand in ocr_matches:
            replaced = False
            for i, existing in enumerate(merged):
                if existing.box.iou(cand.box) >= iou_threshold:
                    if cand.score > existing.score:
                        merged[i] = cand
                    replaced = True
                    break
            if not replaced:
                merged.append(cand)

    # 只有过线模板强制排在任何 OCR 命中之前；其余按分数降序，
    # 保证「只有文字、没有过线模板」时 OCR 仍可排第一返回。
    def _rank(match: Match) -> tuple[int, float]:
        is_protected = (not _is_ocr_hit(match)) and match.score >= config.MATCH_THRESHOLD
        return (0, -match.score) if is_protected else (1, -match.score)

    return sorted(merged, key=_rank)


def make_ocr_provider() -> OcrProvider:
    """工厂：装了 rapidocr-onnxruntime 则用真实引擎，否则用空实现。

    转发到实现模块以避免循环导入；导入本函数不会加载模型。
    """
    from src.vision.rapid_ocr import make_ocr_provider as _make

    return _make()

