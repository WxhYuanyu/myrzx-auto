"""基于 rapidocr-onnxruntime 的中文 OCR 实现（可插拔，缺依赖时自动回退）。

本模块只在实例化 RapidOcrProvider 时才加载模型；导入 src.vision.ocr 不会
触发引擎加载。工厂 make_ocr_provider() 在引擎不可用时退回 NullOcrProvider，
因此没装 OCR 的环境仍能正常导入项目与跑原有测试。
"""

from __future__ import annotations

import logging

import numpy as np

from src.vision.ocr import NullOcrProvider, OcrError
from src.vision.types import Box, Match

logger = logging.getLogger("myrzx.vision.ocr")

# 低于此置信度的识别结果直接丢弃，绝不在低分里硬取一个最高分。
OCR_MIN_SCORE = 0.5
_TEMPLATE_ID = "ocr:rapid"
_ROLE = "ocr_text"
# 同一张截图会被 find_text 反复问（每个模板一次），推理结果按图缓存最近几张。
_CACHE_CAP = 4


class RapidOcrProvider:
    """用 RapidOCR（CPU/ONNX）在图中找文字；按阈值过滤后返回 Match。"""

    def __init__(self) -> None:
        self._engine = None
        # key=id(image)，value=(image, 推理结果)；用 is 校验防止 id 复用撞车。
        self._infer_cache: dict[int, tuple[np.ndarray, object]] = {}

    def _load_engine(self):
        """懒加载引擎；失败重试一次，仍失败抛 OcrError（不吞成「没读到」）。"""
        if self._engine is not None:
            return self._engine
        try:
            self._engine = self._build_engine()
        except Exception as first:
            logger.warning("OCR 引擎加载失败，重试一次：%s", first)
            try:
                self._engine = self._build_engine()
            except Exception as second:
                logger.error("OCR 引擎加载失败（已重试一次）：%s", second)
                raise OcrError("OCR 引擎加载失败（已重试一次）") from second
        return self._engine

    @staticmethod
    def _build_engine():
        from rapidocr_onnxruntime import RapidOCR

        return RapidOCR()

    def _infer(self, image_bgr: np.ndarray):
        """同一张图只推理一次，其余直接吃缓存。"""
        key = id(image_bgr)
        cached = self._infer_cache.get(key)
        if cached is not None and cached[0] is image_bgr:
            return cached[1]
        result = self._infer_uncached(image_bgr)
        if len(self._infer_cache) >= _CACHE_CAP:
            self._infer_cache.clear()
        self._infer_cache[key] = (image_bgr, result)
        return result

    def _infer_uncached(self, image_bgr: np.ndarray):
        """跑一次推理；失败重建引擎重试一次，仍失败抛 OcrError。"""
        engine = self._load_engine()
        try:
            result, _elapse = engine(image_bgr)
            return result
        except Exception as first:
            logger.warning("OCR 推理失败，重试一次：%s", first)
        self._engine = None
        engine = self._load_engine()
        try:
            result, _elapse = engine(image_bgr)
            return result
        except Exception as second:
            logger.error("OCR 推理失败（已重试一次）：%s", second)
            raise OcrError("OCR 引擎推理失败（已重试一次）") from second

    def read_text(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        """读出这一小块里的所有文字，返回 (文本, 置信度)。

        给「模板命中后再核对标题」用：调用方自己决定比什么，不要求预先知道目标串。
        """
        result = self._infer(image_bgr)
        out: list[tuple[str, float]] = []
        for item in result or []:
            try:
                rec_text, score = item[1], float(item[2])
            except (IndexError, TypeError, ValueError):
                continue
            if score < OCR_MIN_SCORE:
                continue
            label = (rec_text or "").strip()
            if label:
                out.append((label, score))
        return out

    def find_text(self, image_bgr: np.ndarray, text: str) -> list[Match]:
        target = (text or "").strip()
        if not target:
            return []
        result = self._infer(image_bgr)

        matches: list[Match] = []
        for item in result or []:
            try:
                points, rec_text, score = item[0], item[1], float(item[2])
            except (IndexError, TypeError, ValueError):
                continue
            if score < OCR_MIN_SCORE:
                continue
            label = (rec_text or "").strip()
            if not label or target not in label:
                continue
            try:
                xs = [float(point[0]) for point in points]
                ys = [float(point[1]) for point in points]
                box = Box(
                    x=int(min(xs)),
                    y=int(min(ys)),
                    w=int(max(xs) - min(xs)),
                    h=int(max(ys) - min(ys)),
                )
            except (IndexError, TypeError, ValueError):
                continue
            matches.append(
                Match(
                    template_id=_TEMPLATE_ID,
                    label=label,
                    scene=None,
                    role=_ROLE,
                    box=box,
                    score=score,
                    scale=1.0,
                )
            )
        return matches


class CardTitleOcr:
    """只读小图的 OCR 包装：read_text 走 RapidOCR，find_text 一律返回空。

    给「模板命中后核对委托卡标题」用。挂到 task.ocr 后，寻路帧不会再整屏 OCR，
    需要读整屏文字的地方照旧走模板。
    """

    def __init__(self, provider: RapidOcrProvider | None = None) -> None:
        self._provider = provider or RapidOcrProvider()

    def read_text(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        return self._provider.read_text(image_bgr)

    def find_text(self, image_bgr: np.ndarray, text: str) -> list[Match]:
        return []


def make_ocr_provider():
    """引擎可导入则返回真实实现，否则返回 NullOcrProvider。

    这里只做可用性探测，不加载模型；模型在首次 find_text 时才加载。
    """
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        logger.info("未安装 rapidocr-onnxruntime，OCR 使用空实现")
        return NullOcrProvider()
    return RapidOcrProvider()
