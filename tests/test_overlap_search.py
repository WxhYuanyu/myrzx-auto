"""重叠滑动搜索的单元测试：只测步长/缩放/循环规则，不碰真机、不点任何东西。"""

from __future__ import annotations

import numpy as np
import pytest

from src.tasks.overlap_search import (
    CANVAS_H,
    CANVAS_W,
    OVERLAP_STEP_X,
    OVERLAP_STEP_Y,
    SearchOutcome,
    images_nearly_same,
    overlap_search,
    swipe_points,
)


def _img(value: int = 0, h: int = CANVAS_H, w: int = CANVAS_W) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_half_screen_steps():
    """半屏步长：横向 540、竖向 960。"""
    assert OVERLAP_STEP_X == 540
    assert OVERLAP_STEP_Y == 960
    assert CANVAS_W == 1080 and CANVAS_H == 1920


def test_swipe_points_directions_match_navigation_convention():
    """方向=要看的方位：east 手指左移、north 手指下移、west 右移、south 上移。"""
    (ex1, ey1), (ex2, ey2) = swipe_points("east")
    assert ex2 - ex1 == -OVERLAP_STEP_X and ey1 == ey2  # 手指向左

    (wx1, _), (wx2, _) = swipe_points("west")
    assert wx2 - wx1 == OVERLAP_STEP_X  # 手指向右

    (_, ny1), (_, ny2) = swipe_points("north")
    assert ny2 - ny1 == OVERLAP_STEP_Y  # 手指向下

    (_, sy1), (_, sy2) = swipe_points("south")
    assert sy2 - sy1 == -OVERLAP_STEP_Y  # 手指向上


def test_swipe_points_centered_on_screen():
    """起终点以画面中心对称，且都在画面内。"""
    (x1, y1), (x2, y2) = swipe_points("east")
    assert (x1 + x2) // 2 == pytest.approx(CANVAS_W // 2, abs=1)
    assert (y1 + y2) // 2 == pytest.approx(CANVAS_H // 2, abs=1)
    for x, y in ((x1, y1), (x2, y2)):
        assert 0 <= x < CANVAS_W and 0 <= y < CANVAS_H


def test_swipe_points_scale_with_image():
    """非 1080×1920 画面按比例缩放（540×960 时步长减半）。"""
    half = _img(h=960, w=540)
    (x1, y1), (x2, y2) = swipe_points("east", half)
    assert x2 - x1 == -270
    (_, ny1), (_, ny2) = swipe_points("north", half)
    assert ny2 - ny1 == 480


def test_unknown_direction_raises():
    with pytest.raises(ValueError):
        swipe_points("up-left")


def test_images_nearly_same_detects_shift():
    a = _img(0)
    b = _img(0)
    b[:, 200:] = 255  # 明显变化
    assert images_nearly_same(a, b) is False
    assert images_nearly_same(_img(30), _img(31)) is True


def test_found_on_first_frame_no_swipe():
    """当前屏已对上：记已找到、不滑、不点。"""
    calls = []
    out = overlap_search(
        grab=lambda: _img(0),
        found_check=lambda img: (True, "编号 3-20 和气泡都对上"),
        swipe=lambda *a: calls.append(a),
    )
    assert out.found is True and out.moves == 0
    assert out.stopped_by == "found"
    assert calls == []


def test_found_after_one_move_stops():
    """第一屏没有、滑一次后对上：只滑一次。"""
    frames = [_img(0), _img(120)]
    idx = {"i": 0}

    def grab():
        value = frames[min(idx["i"], len(frames) - 1)]
        idx["i"] += 1
        return value

    swipes = []
    out = overlap_search(
        grab=grab,
        found_check=lambda img: (int(img[0, 0, 0]) == 120, "编号 3-20 和气泡都对上"),
        swipe=lambda *a: swipes.append(a),
        directions=("north",),
    )
    assert out.found is True and out.moves == 1
    assert len(swipes) == 1


def test_never_found_respects_limits():
    """一直没对上：按次数上限停下，且从不点任何东西。"""
    swipes = []
    out = overlap_search(
        grab=lambda: _img(0),
        found_check=lambda img: (False, "还没看到"),
        swipe=lambda *a: swipes.append(a),
        directions=("north", "east"),
        max_moves_per_direction=2,
        max_total_moves=3,
        still_threshold=-1.0,  # 负阈值 = 关闭「滑不动」判定，只测次数上限
    )
    assert out.found is False
    assert out.moves == 3
    assert out.stopped_by == "limit"
    assert len(swipes) == 3


def test_still_screen_switches_direction():
    """画面不再动就换方向，不在同一方向无限滑。"""
    swipes = []
    out = overlap_search(
        grab=lambda: _img(0),  # 每次都是同一张，滑动等于没动
        found_check=lambda img: (False, "还没看到"),
        swipe=lambda *a: swipes.append(a),
        directions=("north", "east"),
        max_moves_per_direction=5,
        max_total_moves=20,
    )
    assert out.found is False
    assert out.stopped_by == "still"
    # 每个方向只滑 1 次就因「没动」跳出，共 2 次
    assert out.moves == 2


def test_outcome_defaults():
    o = SearchOutcome(found=False, reason="还没看到")
    assert o.moves == 0 and o.snapshots == []
