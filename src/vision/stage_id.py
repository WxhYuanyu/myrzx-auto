"""在已认出的旗子附近用 OCR 读关卡编号（3a 首读 + 3b 重读梯与冷却）。

3a：旗框本身原分辨率首读 + 严格解析成单一合法编号或没读到。
3b：首读落空后，给裁切小图加中位色边、再按 2x/3x 放大重读；重读置信更严；
    同一空框短时冷却，避免接入轮询后 OCR 时间翻倍。

设计依据（对照仓库 1080 夹具）：
- walkthrough/12_stage_map.png：stage_flag_1_3 框 (678,1118,154,120)，裁切读到「1-3」(0.948)。
- multi_battle/04_stage_map.png：stage_flag_9_7 框 (640,948,180,140)，裁切读到「9-7」(0.983)。
默认裁切就是旗框本身（padding=0），原分辨率；加边/放大只用于首读落空后的重读。

只认「一个合理编号或没读到」：正则严格匹配、去首尾空白；半截、多解、
低分都不补全、不取最高低分。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import cv2
import numpy as np

from src.vision.types import Box

# 关卡编号：数字段-数字段、数字段-字母数字段、或三段数字（如 9-7-1）。
_STAGE_ID_RE = re.compile(r"^\d{1,2}-(?:\d{1,2}|[A-Z]\d{1,2})(?:-\d{1,2})?$")
_ID_FRAGMENT_RE = re.compile(r"[0-9A-Za-z-]+")

# 首读置信下限（与 rapid_ocr.OCR_MIN_SCORE 同值，独立定义，不改引擎行为）。
MIN_OCR_SCORE = 0.5

# 默认裁切直接用旗子框本身，不加边。
# 实测：1-3 旗框 pad=0 读「1-3」(0.948)，pad=4 反而读不出；故这里取 0。
CROP_PADDING = 0

# ---- 3b 重读梯参数 -----------------------------------------------------------
REREAD_MIN_SCORE = 0.8          # 重读分数阈值（只约束重读档，首读仍 0.5）
REREAD_SINGLE_DIGIT_MIN_SCORE = 0.9  # 重读里单个数字要达到的分数
BORDER_MIN_PX = 12              # 加边至少 12 像素，或与裁切高度一半取较大者
UPSCALE_FACTORS = (2, 3)        # 加边后依次 2x / 3x 重读（三次插值）
UPSCALE_MAX_SIDE = 2400         # 放大后任一边超过此值则跳过该档
COOLDOWN_SEC = 1.0              # 同一空框的短时冷却，默认 1 秒

# 按 (x, y, w, h) 记录「上一次跑完重读梯的时间戳」，仅抑制同一空框的重复梯。
_COOLDOWN_UNTIL: dict[tuple[int, int, int, int], float] = {}

# 引擎单例（懒加载）：重读一档会多调用 detector，避免每次重新建引擎。
_ENGINE = None


def reset_cooldown() -> None:
    """清空冷却状态（供测试隔离用）。"""
    _COOLDOWN_UNTIL.clear()


@dataclass
class StageIdRead:
    """读编号结果：stage_id 为 None 表示没读到，raw_texts 保留原始识别文本。"""

    stage_id: str | None
    raw_texts: list[str] = field(default_factory=list)


class TextDetector(Protocol):
    def __call__(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        """返回 [(识别文本, 置信度)]，不做目标文本匹配。"""
        ...


class Clock(Protocol):
    def __call__(self) -> float:
        ...


def _default_detector(image_bgr: np.ndarray) -> list[tuple[str, float]]:
    """懒加载 RapidOCR，对整块画面读出所有文本行（原分辨率传入）。"""
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE = RapidOCR()
    result, _elapse = _ENGINE(image_bgr)
    out: list[tuple[str, float]] = []
    for item in result or []:
        if len(item) < 3 or not isinstance(item[1], str):
            continue
        out.append((item[1], float(item[2])))
    return out


def _crop_to_box(image_bgr: np.ndarray, box: Box, padding: int) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    x1 = max(0, int(box.x) - padding)
    y1 = max(0, int(box.y) - padding)
    x2 = min(width, int(box.x) + int(box.w) + padding)
    y2 = min(height, int(box.y) + int(box.h) + padding)
    return image_bgr[y1:y2, x1:x2]


def _parse_stage_id(text: str) -> str | None:
    """去首尾空白后严格解析；不匹配就返回 None，不补全。"""
    cleaned = text.strip()
    return cleaned if _STAGE_ID_RE.fullmatch(cleaned) else None


def _resolve_id(detected: list[tuple[str, float]], min_score: float) -> str | None:
    """按分数阈值过滤后解析；单一合法编号才返回，多解/无解返回 None。"""
    candidates: list[str] = []
    for text, score in detected:
        if score < min_score:
            continue
        parsed = _parse_stage_id(text)
        if parsed is not None:
            candidates.append(parsed)
    unique = set(candidates)
    return candidates[0] if len(unique) == 1 else None


def _append_raw(raw_texts: list[str], detected: list[tuple[str, float]]) -> None:
    """保序去重地累积各档原始识别文本（轻度规范化：去首尾空白）。"""
    for text, _score in detected:
        cleaned = text.strip()
        if cleaned and cleaned not in raw_texts:
            raw_texts.append(cleaned)


# ---- 3b：加边 / 放大 / 严格过滤 / 覆盖保护 ------------------------------------

def _add_median_border(crop: np.ndarray, border: int) -> np.ndarray:
    """给裁切小图四周贴一圈该裁切各通道中位数的常数边，不引入邻旗像素。"""
    median = np.median(crop.reshape(-1, crop.shape[2]), axis=0).astype(crop.dtype)
    return cv2.copyMakeBorder(
        crop, border, border, border, border, cv2.BORDER_CONSTANT, value=median.tolist()
    )


def _reread_variants(crop: np.ndarray) -> list[np.ndarray]:
    """重读梯：加边原尺寸 → 已加边 2x → 已加边 3x（不降采样首图）。"""
    border = max(BORDER_MIN_PX, crop.shape[0] // 2)
    bordered = _add_median_border(crop, border)
    variants = [bordered]
    for factor in UPSCALE_FACTORS:
        height, width = bordered.shape[:2]
        if max(height, width) * factor > UPSCALE_MAX_SIDE:
            continue
        variants.append(
            cv2.resize(
                bordered,
                None,
                fx=factor,
                fy=factor,
                interpolation=cv2.INTER_CUBIC,
            )
        )
    return variants


def _reread_filter(
    detected: list[tuple[str, float]],
    min_score: float = REREAD_MIN_SCORE,
) -> list[tuple[str, float]]:
    """重读档的更严过滤：低分丢；单独 - / X / x 不当命中；单字符另设门槛。"""
    kept: list[tuple[str, float]] = []
    for text, score in detected:
        if score < min_score:
            continue
        cleaned = text.strip()
        if not cleaned or cleaned in ("-", "X", "x"):
            continue
        if len(cleaned) == 1:
            if not cleaned.isdigit():
                continue
            if score < REREAD_SINGLE_DIGIT_MIN_SCORE:
                continue
        kept.append((cleaned, score))
    return kept


def _reread_would_shorten(first_texts: list[str], reread_id: str) -> bool:
    """更短的高分重读不能覆盖已含数字的首读：重读编号比首读含数字片段短即为读丢。

    首读只读到半截（如「8-」）时，重读到更完整的合法编号（如 8-B4）不算读丢。
    """
    for text in first_texts:
        for frag in _ID_FRAGMENT_RE.findall(text):
            if any(ch.isdigit() for ch in frag) and len(reread_id) < len(frag):
                return True
    return False


def read_stage_id(
    image_bgr: np.ndarray,
    flag_box: Box,
    *,
    detector: TextDetector | None = None,
    min_score: float = MIN_OCR_SCORE,
    padding: int = CROP_PADDING,
    now: Clock | None = None,
    cooldown_sec: float = COOLDOWN_SEC,
    reread_min_score: float = REREAD_MIN_SCORE,
    enable_reread: bool = True,
) -> StageIdRead:
    """在 flag_box 局部裁切里读一个关卡编号；读不准就 stage_id=None。

    首读原分辨率、默认 padding=0，读出合法编号即返回、不跑重读。首读落空才进
    加边 → 2x → 3x 重读梯，停在第一个可信且单一的结果。同一空框短时冷却。
    detector / now / cooldown_sec 可注入，便于测试；默认走 RapidOCR 与系统时钟。
    """
    detect = detector or _default_detector
    clock = now or time.monotonic
    crop = _crop_to_box(image_bgr, flag_box, padding)
    key = (int(flag_box.x), int(flag_box.y), int(flag_box.w), int(flag_box.h))

    # ---- 首读（与 3a 相同）----
    first_detected = detect(crop)
    raw_texts: list[str] = []
    _append_raw(raw_texts, first_detected)
    first_texts = [text.strip() for text, _score in first_detected]
    first_id = _resolve_id(first_detected, min_score)
    if first_id is not None:
        _COOLDOWN_UNTIL.pop(key, None)
        return StageIdRead(stage_id=first_id, raw_texts=raw_texts)

    # ---- 首读为空 ----
    if not enable_reread:
        return StageIdRead(stage_id=None, raw_texts=raw_texts)

    # 冷却：只抑制「刚对同一空框跑过完整梯、冷却未结束」的再次重读。
    if clock() < _COOLDOWN_UNTIL.get(key, 0.0):
        return StageIdRead(stage_id=None, raw_texts=raw_texts)

    # ---- 重读梯 ----
    for variant in _reread_variants(crop):
        detected = detect(variant)
        _append_raw(raw_texts, detected)
        kept = _reread_filter(detected, reread_min_score)
        reread_id = _resolve_id(kept, reread_min_score)
        if reread_id is None:
            continue
        # 更短高分重读不覆盖首读已含数字的原文。
        if _reread_would_shorten(first_texts, reread_id):
            continue
        _COOLDOWN_UNTIL[key] = clock() + cooldown_sec
        return StageIdRead(stage_id=reread_id, raw_texts=raw_texts)

    # 全失败：记录冷却，仍返回没读到（不猜、不补全、不选最高低分）。
    _COOLDOWN_UNTIL[key] = clock() + cooldown_sec
    return StageIdRead(stage_id=None, raw_texts=raw_texts)


def read_stage_id_from_match(image_bgr: np.ndarray, match, **kwargs) -> StageIdRead:
    """便捷入口：直接传一个带 .box 的 Match。"""
    return read_stage_id(image_bgr, match.box, **kwargs)
