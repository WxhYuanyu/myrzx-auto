"""周常「结晶矿洞」：层名、7 层停、每层个数、奇偶顺序、开采/驱赶、地区图长按入口、界面调度。

不连模拟器、不跑 --live：直接喂 CastleView 和假 OCR。
"""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest

from src.tasks.base import PlannedAction
from src.tasks.weekly_castle import (
    ENTER_HOLD_MS,
    CastleView,
    WeeklyCastleTask,
    _Step,
)
from src.tasks.weekly_crystal_mine import WeeklyCrystalMineTask
from src.vision.templates import TemplateSpec
from src.vision.types import Box, Match, Scene


def _match(label: str, x: int, y: int, w: int = 100, h: int = 40) -> Match:
    return Match(
        template_id=f"ocr:{label}",
        label=label,
        scene=None,
        role="click_only",
        box=Box(x, y, w, h),
        score=0.95,
        scale=1.0,
    )


def _image() -> np.ndarray:
    return np.zeros((1920, 1080, 3), dtype=np.uint8)


class FloorOcr:
    """只回层名字段；其它词一律空。"""

    def __init__(self, labels, word: str = "矿坑") -> None:
        self.labels = labels
        self.word = word

    def find_text(self, image, text):
        return list(self.labels) if text == self.word else []


def _task(**kwargs) -> WeeklyCrystalMineTask:
    return WeeklyCrystalMineTask(ocr=kwargs.pop("ocr", FloorOcr([])), specs=kwargs.pop("specs", []), **kwargs)


def _step(task, view: CastleView) -> _Step:
    return task.decide(view)


def test_floor_span_reads_mine_labels():
    """「矿坑N层」才认：下沿是本层标签下沿，上沿是 N+1 层标签上沿。"""
    task = _task(ocr=FloorOcr([_match("矿坑3层", 20, 500), _match("矿坑4层", 20, 1100)]))
    task.layer_n = 3
    below, layer, above = task._floor_span(_image())
    assert (layer, below, above) == (3, 540, 1100)


def test_mine_ignores_di_floor_labels():
    """古堡的「地下N层」不算矿洞的层名。"""
    task = _task(ocr=FloorOcr([_match("地下3层", 20, 500), _match("地下4层", 20, 1100)]))
    task.layer_n = 3
    assert task._floor_span(_image()) == (None, None, None)
    assert task._floor_info(_image()) == (None, None)


def test_seven_layers_then_leave_and_region():
    """第 7 层打够 1 个就点「离开」回地区图，不再往下划。"""
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 7
    task.layer_fights = 1
    step = _step(task, CastleView(layer=7, leave_text=_match("离开", 120, 1840)))
    assert (step.action.kind, step.action.label) == ("click", "离开")
    assert step.status != "done"
    assert task.phase == "leave_confirm"

    step = _step(task, CastleView(leave_text=_match("离开", 120, 1840)))
    assert step.action.kind == "wait"

    step = _step(task, CastleView(region=True))
    assert step.status == "done"
    assert "结晶矿洞" in step.action.message
    assert "林中古堡" not in step.action.message


def test_layer_counts():
    """每层个数：{1:1,2:2,3:1,4:2,5:1,6:2,7:1}，矿物算一个。"""
    assert WeeklyCrystalMineTask.LAYER_COUNT == {1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 2, 7: 1}
    task = _task()
    task.layer_n = 6
    task.layer_fights = 1
    assert task._table_full() is False
    task.layer_fights = 2
    assert task._table_full() is True


def test_odd_layer_right_to_left_even_layer_left_to_right():
    """矿石和怪混排：奇数层从右往左，偶数层从左往右。"""
    left = Box(200, 1200, 80, 80)
    right = Box(800, 1200, 80, 80)

    odd = _task()
    odd.layer_n = 3
    kind, box = odd._next_candidate(CastleView(layer=3, monsters=(left,), chests=(right,)))
    assert (kind, box) == ("chest", right), "3 层（奇数）先从右往左"

    even = _task()
    even.layer_n = 4
    kind, box = even._next_candidate(CastleView(layer=4, monsters=(right,), chests=(left,)))
    assert (kind, box) == ("chest", left), "4 层（偶数）先从左往右"


def test_ore_click_then_mining():
    """矿物当箱子点，弹「开采」就点开采，算本层一只怪。"""
    ore = Box(300, 1200, 120, 80)
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 4
    step = _step(task, CastleView(layer=4, chests=(ore,)))
    assert (step.action.kind, step.action.label) == ("click", "宝箱")
    assert (step.action.x, step.action.y) == ore.center
    assert step.phase == "chest_popup"

    mining = _match("开采", 300, 1100, 120, 60)
    task2 = _task()
    task2.phase = "chest_popup"
    task2.layer_n = 4
    task2.last_tap = ore.center
    step2 = _step(task2, CastleView(layer=4, mining=mining))
    assert (step2.action.kind, step2.action.label) == ("click", "开采")
    assert task2.in_chest_fight is True
    assert step2.phase == "wait_battle"


def test_monster_click_then_expel_word():
    """小怪点开找「驱赶」。"""
    calls: list[str] = []

    class ExpelOcr:
        def find_text(self, image, text):
            calls.append(text)
            if text == "驱赶":
                return [_match("驱赶", 420, 1100, 80, 40)]
            return []

    task = _task(ocr=ExpelOcr())
    task.phase = "after_tap"
    task.layer_n = 3
    task.last_tap = (500, 1250)
    view = task.perceive(_image())      # 「驱赶」由 perceive 去认
    step = task.decide(view)
    assert "驱赶" in calls
    assert (step.action.kind, step.action.label) == ("click", "驱赶")
    assert step.phase == "wait_battle"


def _cave_spec() -> tuple[TemplateSpec, np.ndarray]:
    patch = np.full((80, 120, 3), 220, dtype=np.uint8)
    patch[10:40, 20:80] = 60
    patch[45:70, 30:90] = 150
    rng = np.random.default_rng(7)
    image = rng.integers(0, 60, (1920, 1080, 3), dtype=np.uint8)
    image[1150:1230, 380:500] = patch
    spec = TemplateSpec(
        id="mine_entrance",
        file="mine_entrance.png",
        scene=None,
        role="status",
        label="结晶矿洞",
        image_bgr=patch,
        threshold=0.8,
        scales=(1.0,),
    )
    return spec, image


def test_region_long_press_cave_without_swiping():
    """地区图上不划屏：直接认「结晶矿洞」入口，稍微长按进去，下一步是确认。"""
    spec, image = _cave_spec()
    task = _task()
    task.by_id["mine_entrance"] = spec
    task._frame = image
    task.phase = "to_region"
    step = _decide_region(task, CastleView(region=True, scene=Scene.STAGE_MAP))
    assert (step.action.kind, step.action.label) == ("click", "结晶矿洞")
    assert step.action.hold_ms == ENTER_HOLD_MS
    assert step.phase == "confirm_castle"
    assert 380 <= step.action.x <= 500 and 1150 <= step.action.y <= 1230


def test_region_without_cave_stops():
    task = _task()
    task._frame = _image()
    task.phase = "to_region"
    step = _decide_region(task, CastleView(region=True, scene=Scene.STAGE_MAP))
    assert step.action.kind == "halt"
    assert "未找到结晶矿洞" in step.action.label


def _decide_region(task, view):
    return task._decide_to_region(view)


def test_weeklies_dispatch_to_crystal_mine():
    """界面勾了结晶矿洞，编排里按 weekly_crystal_mine 这一类去跑。"""
    from src.ui.catalog import WEEKLY_CRYSTAL_MINE
    from src.ui.session import UiSession

    prefs = pathlib.Path(tempfile.mkdtemp()) / "prefs.json"
    session = UiSession(preferences_path=prefs)
    session.checked = {WEEKLY_CRYSTAL_MINE}
    calls: list[str] = []

    def fake_run_one(task_id, name, kind):
        calls.append((task_id, kind))
        return True

    session._run_one = fake_run_one
    session._run_sequence_body()
    assert calls == [(WEEKLY_CRYSTAL_MINE, "weekly_crystal_mine")]
