"""共用网格滑动接口测试：只检查 PlannedAction 字段，不发真实输入、不跑游戏。"""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.tasks.grid import (
    GRID_CELL,
    GRID_COLS,
    GRID_ROWS,
    cell_at,
    cell_center,
    grid_click,
    grid_swipe,
)
from src.tasks.priority_flows import _B4_SWIPE_SPAN, _TASTE_SWIPE_SPAN  # 只读断言


def test_cell_center_convention():
    """核心约定 1：（行, 列）=（y, x），从 0 起算，取格子中心。"""
    assert GRID_CELL == 100
    assert cell_center(0, 0) == (50, 50)
    assert cell_center(0, 1) == (150, 50)
    assert cell_center(1, 0) == (50, 150)


def test_cell_center_middle_cell():
    """核心约定 2：非边缘完整格。"""
    assert cell_center(3, 8) == (850, 350)


def test_cell_center_partial_edge_cells():
    """核心约定 3：最右列（宽 80）、最下行（高 20）的部分格取剩余区域中点。"""
    assert cell_center(0, 10) == (1040, 50)
    assert cell_center(19, 0) == (50, 1910)
    assert cell_center(19, 10) == (1040, 1910)


@pytest.mark.parametrize("row,col", [(-1, 0), (0, -1), (20, 0), (0, 11), (100, 100), (-5, -5)])
def test_cell_center_out_of_range_raises(row, col):
    """核心约定 4：越界抛 ValueError，不夹紧。"""
    with pytest.raises(ValueError):
        cell_center(row, col)


@pytest.mark.parametrize("cell", [(-1, 0), (0, -1), (20, 0), (0, 11), (50, 50)])
def test_grid_swipe_out_of_range_raises(cell):
    with pytest.raises(ValueError):
        grid_swipe(cell, (0, 0))
    with pytest.raises(ValueError):
        grid_swipe((0, 0), cell)


@pytest.mark.parametrize("cell", [(-1, 0), (0, -1), (20, 0), (0, 11), (50, 50)])
def test_grid_click_out_of_range_raises(cell):
    with pytest.raises(ValueError):
        grid_click(cell)


def test_grid_swipe_core_call():
    """核心场景：从哪一格滑到哪一格，原样对上接口；起终点取格子中心。"""
    action = grid_swipe((2, 3), (7, 8))
    assert action.kind == "swipe"
    assert (action.x, action.y) == (350, 250)
    assert (action.x2, action.y2) == (850, 750)
    assert "(2, 3)" in action.label and "(7, 8)" in action.label
    assert action.brief() == "滑动「从格子 (2, 3) 滑到 (7, 8)」(350, 250) → (850, 750)"


def test_grid_swipe_directions_all_use_centers():
    """核心场景：斜向、纯水平、纯垂直，起终点都是对应格子的中心而非边角。"""
    horizontal = grid_swipe((5, 1), (5, 6))
    assert (horizontal.x, horizontal.y) == (150, 550)
    assert (horizontal.x2, horizontal.y2) == (650, 550)

    vertical = grid_swipe((4, 4), (8, 4))
    assert (vertical.x, vertical.y) == (450, 450)
    assert (vertical.x2, vertical.y2) == (450, 850)

    diagonal = grid_swipe((1, 1), (3, 7))
    assert (diagonal.x, diagonal.y) == (150, 150)
    assert (diagonal.x2, diagonal.y2) == (750, 350)


def test_grid_swipe_same_cell_raises():
    """核心场景：起终点相同不是滑动，抛 ValueError 并提示 grid_click。"""
    with pytest.raises(ValueError, match="grid_click"):
        grid_swipe((4, 4), (4, 4))


def test_grid_click_uses_center_and_click_kind():
    """核心场景：单击取格子中心，写成 click 而非 swipe。"""
    action = grid_click((2, 3))
    assert action.kind == "click"
    assert (action.x, action.y) == (350, 250)
    assert action.x2 is None and action.y2 is None
    assert "(2, 3)" in action.label


def test_custom_label_wins():
    """传入自定义 label 时以传入值为准。"""
    swipe = grid_swipe((0, 0), (1, 1), label="自定义滑动")
    assert swipe.label == "自定义滑动"
    click = grid_click((0, 0), label="自定义点击")
    assert click.label == "自定义点击"


def test_grid_swipe_scales_to_image():
    """非 1080×1920 画面按比例缩放（int(round)），格子编号不随尺寸变。"""
    half = np.zeros((960, 540, 3), dtype=np.uint8)
    action = grid_swipe((0, 0), (0, 1), image=half)
    assert (action.x, action.y) == (25, 25)
    assert (action.x2, action.y2) == (75, 25)
    # 不传 image 时仍是 1080×1920 画布上的中心
    plain = grid_swipe((0, 0), (0, 1))
    assert (plain.x, plain.y) == (50, 50)
    assert (plain.x2, plain.y2) == (150, 50)


def test_grid_click_scales_to_image():
    half = np.zeros((960, 540, 3), dtype=np.uint8)
    action = grid_click((3, 8), image=half)
    assert (action.x, action.y) == (425, 175)


def test_cell_at_roundtrip():
    """像素还原为（行, 列），与 cell_center 互逆。"""
    assert cell_at(50, 50) == (0, 0)
    assert cell_at(850, 350) == (3, 8)
    assert cell_at(1040, 1910) == (19, 10)
    # 边界：正好落在线上归入右侧/下侧格
    assert cell_at(100, 100) == (1, 1)
    assert cell_at(0, 0) == (0, 0)


@pytest.mark.parametrize("x,y", [(-1, 0), (0, -1), (1080, 0), (0, 1920), (2000, 2000)])
def test_cell_at_out_of_range_raises(x, y):
    with pytest.raises(ValueError):
        cell_at(x, y)


def test_guards_unchanged_constants():
    """守卫：官方阈值与既有滑动常量未改。"""
    assert config.MATCH_THRESHOLD == 0.75
    assert _TASTE_SWIPE_SPAN == 0.18
    assert _B4_SWIPE_SPAN == 0.4
    assert GRID_ROWS == 20 and GRID_COLS == 11
