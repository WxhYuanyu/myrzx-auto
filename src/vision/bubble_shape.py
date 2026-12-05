"""按形状找任务对话气泡：浅米白的圆角气泡，里面有三个深色小点。

只看形状和颜色，不用模板分数。故意放宽：地图上气泡很少，
任何「浅色圆润块 + 里面至少三个深色点」都当成任务气泡。
"""

from __future__ import annotations

import cv2
import numpy as np

from src.vision.types import Box

_MIN_AREA = 500
_MAX_AREA = 12000
_MIN_ASPECT = 0.8
_MAX_ASPECT = 2.4
_MIN_DOTS = 3
_MIN_DOT_AREA = 8
_MAX_DOT_AREA = 700


def find_bubble_shapes(image_bgr: np.ndarray, roi: Box | None = None) -> list[Box]:
    """返回图里（或 roi 里）所有像气泡的框，坐标是整图坐标。"""
    height, width = image_bgr.shape[:2]
    x0 = y0 = 0
    crop = image_bgr
    if roi is not None:
        x0 = max(0, int(roi.x))
        y0 = max(0, int(roi.y))
        x1 = min(width, int(roi.x + roi.w))
        y1 = min(height, int(roi.y + roi.h))
        if x1 <= x0 or y1 <= y0:
            return []
        crop = image_bgr[y0:y1, x0:x1]
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    pale = (r > 205) & (g > 195) & (b > 165) & ((r - b) < 70)
    mask = pale.astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    found: list[Box] = []
    if hierarchy is None:
        return found
    hierarchy = hierarchy[0]
    for index, contour in enumerate(contours):
        if hierarchy[index][3] != -1:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if not (_MIN_AREA <= w * h <= _MAX_AREA * 2):
            continue
        aspect = w / max(1, h)
        if not (_MIN_ASPECT <= aspect <= _MAX_ASPECT):
            continue
        dots = 0
        child = hierarchy[index][2]
        while child != -1:
            if _MIN_DOT_AREA <= cv2.contourArea(contours[child]) <= _MAX_DOT_AREA:
                dots += 1
            child = hierarchy[child][0]
        if dots >= _MIN_DOTS:
            found.append(Box(x0 + x, y0 + y, w, h))
    return found