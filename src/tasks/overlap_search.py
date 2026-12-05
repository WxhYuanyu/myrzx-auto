"""重叠滑动搜索（第八点）：半屏重叠平移，找不到就「还没看到」继续搜。

方向名称沿用 `navigation.py` 的约定 —— 指「要看的方位」：
- east 看向右（手指左移），west 看向左（手指右移）
- north 看向上（手指下移），south 看向下（手指上移）

一次滑动取半屏（横向 540、竖向 960），使前后两屏约有一半重叠，避免目标
卡在接缝处被漏掉，也不会一下滑过头。本模块只产出滑动点与搜索循环，
不点击、不估位移（第七点不做）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

CANVAS_W, CANVAS_H = 1080, 1920
# 半屏重叠：横向 540、竖向 960。
OVERLAP_STEP_X = CANVAS_W // 2
OVERLAP_STEP_Y = CANVAS_H // 2

DIRECTIONS = ("north", "south", "east", "west")

# 每个方向手指的位移（dx, dy）。方向 = 要看的方位。
_FINGER_DELTA = {
    "east": (-OVERLAP_STEP_X, 0),   # 手指左移 -> 露出右侧
    "west": (OVERLAP_STEP_X, 0),    # 手指右移 -> 露出左侧
    "north": (0, OVERLAP_STEP_Y),   # 手指下移 -> 露出上方
    "south": (0, -OVERLAP_STEP_Y),  # 手指上移 -> 露出下方
}


def _scaled(value: int, whole: int, actual: int) -> int:
    if actual == whole:
        return value
    return int(round(value * actual / float(whole)))


def swipe_points(
    direction: str,
    image: np.ndarray | None = None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """返回该方向一次半屏滑动的 (起点, 终点) 像素点；以画面中心为中心对称。"""
    if direction not in _FINGER_DELTA:
        raise ValueError(f"未知方向 {direction!r}，只支持 {DIRECTIONS}")
    dx, dy = _FINGER_DELTA[direction]
    if image is None:
        width, height = CANVAS_W, CANVAS_H
        sdx, sdy = dx, dy
    else:
        height, width = image.shape[:2]
        sdx = _scaled(dx, CANVAS_W, width)
        sdy = _scaled(dy, CANVAS_H, height)
    cx, cy = width // 2, height // 2
    x1, y1 = cx - sdx // 2, cy - sdy // 2
    x2, y2 = cx + sdx // 2, cy + sdy // 2
    # 收进画面内，避免点落在边界外
    x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
    y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
    return (x1, y1), (x2, y2)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def images_nearly_same(
    before: np.ndarray,
    after: np.ndarray,
    threshold: float = 8.0,
) -> bool:
    """两帧平均绝对差小于阈值即视为「画面几乎没动」（风车等小动画仍算没动）。"""
    if before.shape != after.shape:
        return False
    a = _to_gray(before).astype(np.int16)
    b = _to_gray(after).astype(np.int16)
    return float(np.mean(np.abs(a - b))) < threshold


@dataclass
class SearchOutcome:
    found: bool
    reason: str
    moves: int = 0
    stopped_by: str = ""          # found / still / limit
    snapshots: list[str] = field(default_factory=list)


def overlap_search(
    grab: Callable[[], np.ndarray],
    found_check: Callable[[np.ndarray], tuple[bool, str]],
    swipe: Callable[[int, int, int, int], None],
    directions: Sequence[str] = ("north", "east"),
    *,
    max_moves_per_direction: int = 4,
    max_total_moves: int = 12,
    still_threshold: float = 8.0,
    on_snapshot: Callable[[np.ndarray, int], None] | None = None,
) -> SearchOutcome:
    """在当前屏起搜：对上就停；否则按半屏重叠逐屏看，滑不动就换方向。

    found_check 返回 (是否已找到, 说明)；只有它说找到才算找到，本函数绝不点击。
    """
    frame = grab()
    outcome = SearchOutcome(found=False, reason="还没看到")
    if on_snapshot is not None:
        on_snapshot(frame, 0)

    found, why = found_check(frame)
    if found:
        return SearchOutcome(found=True, reason=why, moves=0, stopped_by="found")

    moves = 0
    last_stop = "limit"
    for direction in directions:
        per_direction = 0
        while per_direction < max_moves_per_direction and moves < max_total_moves:
            (x1, y1), (x2, y2) = swipe_points(direction, frame)
            swipe(x1, y1, x2, y2)
            previous = frame
            frame = grab()
            moves += 1
            per_direction += 1
            if on_snapshot is not None:
                on_snapshot(frame, moves)
            found, why = found_check(frame)
            if found:
                return SearchOutcome(
                    found=True, reason=why, moves=moves, stopped_by="found"
                )
            if images_nearly_same(previous, frame, still_threshold):
                last_stop = "still"  # 这个方向滑不动了，换下一个方向
                break

    outcome.moves = moves
    outcome.stopped_by = last_stop
    outcome.reason = (
        "还没看到目标（该方向滑不动或到达次数上限）"
        if last_stop == "still"
        else "还没看到目标（到达次数上限）"
    )
    return outcome
