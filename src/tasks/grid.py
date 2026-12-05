"""共用网格滑动接口：用（行, 列）描述起点和终点格子，取格子中心。

格子编号固定相对 1080×1920 标定画布，100 像素见方；（行, 列）=（y, x），
从 0 起算。本模块只生成 PlannedAction，不执行滑动、不读模板、不估位移。
"""

from __future__ import annotations

from src.tasks.base import PlannedAction

GRID_CELL = 100
GRID_WIDTH = 1080
GRID_HEIGHT = 1920
GRID_ROWS = 20    # 行 0…19
GRID_COLS = 11    # 列 0…10


def _check_cell(row: int, col: int) -> None:
    if not (0 <= row < GRID_ROWS) or not (0 <= col < GRID_COLS):
        raise ValueError(
            f"格子 ({row}, {col}) 越界：行须在 0…{GRID_ROWS - 1}，"
            f"列须在 0…{GRID_COLS - 1}（（行, 列）=（y, x），从 0 起算）"
        )


def cell_center(row: int, col: int) -> tuple[int, int]:
    """返回格子中心在 1080×1920 画布上的像素 (x, y)；越界抛 ValueError。"""
    _check_cell(row, col)
    # 完整列 0…9：col*100+50；最右列 10 只有 80 像素宽，中心取 [1000,1080) 的中点 1040。
    if col == GRID_COLS - 1:
        x = (GRID_WIDTH + (GRID_COLS - 1) * GRID_CELL) // 2
    else:
        x = col * GRID_CELL + GRID_CELL // 2
    # 完整行 0…18：row*100+50；最下行 19 只有 20 像素高，中心取 [1900,1920) 的中点 1910。
    if row == GRID_ROWS - 1:
        y = (GRID_HEIGHT + (GRID_ROWS - 1) * GRID_CELL) // 2
    else:
        y = row * GRID_CELL + GRID_CELL // 2
    return int(x), int(y)


def cell_at(x: int, y: int) -> tuple[int, int]:
    """把 1080×1920 画布上的像素还原成（行, 列）；越界抛 ValueError。"""
    if not (0 <= x < GRID_WIDTH) or not (0 <= y < GRID_HEIGHT):
        raise ValueError(
            f"像素 ({x}, {y}) 越界：x 须在 0…{GRID_WIDTH - 1}，"
            f"y 须在 0…{GRID_HEIGHT - 1}"
        )
    return int(y) // GRID_CELL, int(x) // GRID_CELL


def _scale_to_image(point: tuple[int, int], image) -> tuple[int, int]:
    if image is None:
        return point
    height, width = image.shape[:2]
    sx = width / float(GRID_WIDTH)
    sy = height / float(GRID_HEIGHT)
    return int(round(point[0] * sx)), int(round(point[1] * sy))


def grid_swipe(
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    image=None,
    label: str | None = None,
) -> PlannedAction:
    """从起点格滑到终点格（各为（行, 列）），返回 kind="swipe" 的 PlannedAction。

    起点/终点都取格子中心；起终点相同不是滑动，抛 ValueError 并提示 grid_click。
    """
    if tuple(start) == tuple(end):
        raise ValueError("起点格与终点格相同，不是滑动；要点这一格请用 grid_click")
    x, y = _scale_to_image(cell_center(*start), image)
    x2, y2 = _scale_to_image(cell_center(*end), image)
    text = label if label is not None else f"从格子 {tuple(start)} 滑到 {tuple(end)}"
    return PlannedAction(kind="swipe", label=text, x=x, y=y, x2=x2, y2=y2)


def grid_click(
    cell: tuple[int, int],
    *,
    image=None,
    label: str | None = None,
) -> PlannedAction:
    """在格子中心单击（cell 为（行, 列）），返回 kind="click" 的 PlannedAction。"""
    x, y = _scale_to_image(cell_center(*cell), image)
    text = label if label is not None else f"点击格子 {tuple(cell)}"
    return PlannedAction(kind="click", label=text, x=x, y=y)
