"""周常「林中古堡」：按简报的 1-8 步验证流程与安全停止。

不跑 --live，不连模拟器：直接给状态机喂 CastleView。
"""

from __future__ import annotations

import pathlib
from dataclasses import replace

import numpy as np
import pytest

from src.tasks.weekly_castle import (
    DESCEND_SWIPE_FROM,
    DESCEND_SWIPE_TO,
    ENTER_HOLD_MS,
    REGION_DOWN_FROM,
    REGION_DOWN_TO,
    REGION_SWIPE_FROM,
    REGION_SWIPE_TO,
    CastleView,
    WeeklyCastleTask,
)
from src.tasks.base import PlannedAction, StepResult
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


def _texts(*labels: str) -> dict[str, Match]:
    return {label: _match(label, 300, 800 + index * 80) for index, label in enumerate(labels)}


def _task() -> WeeklyCastleTask:
    return WeeklyCastleTask(specs=[], monster_finder=lambda _image: [])


def _step(task: WeeklyCastleTask, view: CastleView):
    return task.decide(view)


def test_full_flow_in_region_to_done():
    """1-8 步：大地图→浪人岬→地区→横向两次→长按古堡→点怪→驱赶→战斗→领奖→下划→离开。"""
    task = _task()

    # 1. 城内先点「大地图」
    step = _step(task, CastleView(city=True, world_map_button=_match("大地图", 664, 1403)))
    assert (step.action.kind, step.action.label) == ("click", "大地图")
    assert task.phase == "to_region"

    # 1. 大地图上有「浪人岬」，稍微按住进入
    step = _step(task, CastleView(world=True, langren=_match("浪人岬", 649, 1435)))
    assert (step.action.kind, step.action.label) == ("click", "浪人岬")
    assert step.action.hold_ms == ENTER_HOLD_MS

    # 1. 回到浪人岬城内：这次点「探险」进地区图，不再出去
    step = _step(
        task,
        CastleView(city=True, explore_button=_match("探险", 880, 1856), world_map_button=_match("大地图", 664, 1403)),
    )
    assert (step.action.kind, step.action.label) == ("click", "探险")
    assert step.action.hold_ms == ENTER_HOLD_MS

    # 1/2. 进地区图后连划两次 x=1000 → x=100
    first = _step(task, CastleView(region=True))
    assert first.action.kind == "swipe"
    assert (first.action.x, first.action.y) == REGION_SWIPE_FROM
    assert (first.action.x2, first.action.y2) == REGION_SWIPE_TO
    second = _step(task, CastleView(region=True))
    assert second.action.kind == "swipe"
    assert (second.action.x, second.action.y) == REGION_SWIPE_FROM
    assert task.region_swipes == 2

    # 2. 横划两次后，再下划一次，约 6 格（100px/格）
    from src.tasks import grid

    down = _step(task, CastleView(region=True))
    assert down.action.kind == "swipe"
    assert (down.action.x, down.action.y) == grid.cell_center(*REGION_DOWN_FROM)
    assert (down.action.x2, down.action.y2) == grid.cell_center(*REGION_DOWN_TO)
    assert down.action.y - down.action.y2 == 6 * grid.GRID_CELL, "下划距离应是 6 格"
    assert down.action.x == down.action.x2, "下划要保持同一列，不要斜着划"
    # 三次划屏连发，划完才转去识别古堡
    assert task.phase == "region_sequence"

    # 3. 下划后「林中古堡」模板命中 → 长按进入（不再多划）
    castle = _match("林中古堡", 700, 1300, 300, 330)
    step = _step(task, CastleView(region=True, castle=castle))
    assert (step.action.kind, step.action.label) == ("click", "林中古堡")
    assert step.action.hold_ms == ENTER_HOLD_MS
    assert task.phase == "confirm_castle"

    # 3. 长按后画面晚一帧：还是地区图，不能当空层下划
    step = _step(task, CastleView(region=True, monsters=()))
    assert step.action.kind == "wait"
    assert task.phase == "confirm_castle"

    # 4. 看到地牢层左下「离开」→ 先划到底
    leave = _match("离开", 60, 1790)
    step = _step(task, CastleView(leave_text=leave))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")
    assert task.phase == "to_bottom"

    # 划一次之后就读（画面还在动也读）→ 这帧已经认到层名 1，直接点怪
    monster = Box(420, 900, 90, 160)
    step = _step(task, CastleView(moved=False, monsters=(monster,), layer=1))
    assert (step.action.kind, step.action.label) == ("click", "疑似怪的小人")
    assert (step.action.x, step.action.y) == monster.center
    assert task.phase == "after_tap"

    # 4. 局部认到「驱赶」→ 点驱赶；之后等进入战斗
    step = _step(task, CastleView(texts=("驱赶",), text_matches=_texts("驱赶")))
    assert (step.action.kind, step.action.label) == ("click", "驱赶")
    assert task.phase == "wait_battle"

    # 5/6. 还没进战斗：只等，不点别的候选
    step = _step(task, CastleView(monsters=(Box(100, 900, 90, 160),)))
    assert step.action.kind == "wait"
    assert task.phase == "wait_battle"

    # 6. 战斗中 → 等
    step = _step(task, CastleView(battle=True))
    assert step.action.kind == "wait"
    assert step.status == "waiting_battle"

    # 6. 获得物品：用通用流程给出的点击（verbs.dismiss_loot）
    fight = StepResult(
        scene=Scene.LOOT_REWARD,
        reason="t",
        action=PlannedAction(kind="click", label="触摸继续", x=540, y=1212),
    )
    step = _step(task, CastleView(battle=True, fight=fight))
    assert (step.action.kind, step.action.label) == ("click", "触摸继续")
    assert task.phase == "wait_battle"

    # 3. 第 1 层打赢 1 场，表里就是 1 场 → 直接划到底去下一层
    nxt = Box(700, 950, 90, 160)
    step = _step(task, CastleView(monsters=(nxt,), layer=1, back_on_layer=True))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")
    assert task.phase == "to_bottom"

    # 4. 划不动、层名变成 2 → 新的一层，记录清空，点怪
    step = _step(task, CastleView(moved=False, monsters=(nxt,), layer=2))
    assert (step.action.kind, step.action.label) == ("click", "疑似怪的小人")
    assert task.layer_n == 2 and task.layer_fights == 0
    assert task.phase == "after_tap"


def test_leave_then_confirm_region():
    """8. 点「离开」，回到地区图才算完成。"""
    task = _task()
    task.phase = "leave"
    step = _step(task, CastleView(leave_text=_match("离开", 120, 1840)))
    assert (step.action.kind, step.action.label) == ("click", "离开")
    assert step.status != "done"
    assert task.phase == "leave_confirm"
    step = _step(task, CastleView(leave_text=_match("离开", 120, 1840)))
    assert step.action.kind == "wait"
    step = _step(task, CastleView(region=True))
    assert step.status == "done"


def test_layer_label_is_the_lowest_by_position_not_by_score():
    """屏幕里有两个层名时取最下面那个（按位置），分数高低不管。"""

    class TwoLabels:
        def find_text(self, image, text):
            return [
                Match("ocr:rapid", "地下1层", None, "ocr_text", Box(24, 969, 97, 31), 0.99, 1.0),
                Match("ocr:rapid", "地下2层", None, "ocr_text", Box(23, 1583, 99, 31), 0.80, 1.0),
                Match("ocr:rapid", "地下室变成了无限循环的回廊。", None, "ocr_text", Box(41, 355, 450, 33), 1.0, 1.0),
            ]

    task = WeeklyCastleTask(ocr=TwoLabels(), specs=[])
    below, layer = task._floor_info(np.zeros((1920, 1080, 3), dtype=np.uint8))
    assert (below, layer) == (1614, 2)


def test_click_order_even_left_to_right_odd_right_to_left():
    """2. 偶数层从左往右点，奇数层从右往左点。"""
    boxes = (Box(500, 900, 80, 120), Box(100, 900, 80, 120), Box(900, 900, 80, 120))

    def order(layer):
        task = _task()
        task.phase = "clear_layer"
        task.layer_n = layer
        view = CastleView(monsters=boxes, layer=layer)
        out = []
        for _ in boxes:
            task.phase = "clear_layer"
            out.append(_step(task, view).action.x)
        return out

    assert order(2) == [140, 540, 940]
    assert order(1) == [940, 540, 140]
    assert order(3) == [940, 540, 140]


def test_layer_done_when_fight_count_reached_then_swipe_to_bottom():
    """3. 本层打赢的场数到了表里的数就划到底；第 2 层要 2 场，第 1 场后还接着点。"""
    task = _task()
    task.phase = "wait_battle"
    task.layer_n = 2
    task.battle_seen = True
    task.reward_seen = True
    one = Box(300, 1300, 80, 120)
    step = _step(task, CastleView(monsters=(one,), layer=2, back_on_layer=True))
    assert task.layer_fights == 1
    assert step.action.label == "疑似怪的小人"
    task.phase = "wait_battle"
    task.battle_seen = True
    task.reward_seen = True
    step = _step(task, CastleView(monsters=(Box(700, 1300, 80, 120),), layer=2, back_on_layer=True))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")
    assert task.phase == "to_bottom"
    assert task.layer_n == 3, "打够 2 场就该换成 3 层"
    assert task.layer_fights == 0, "换层后计数清零"


def test_after_swipe_screen_unchanged_retries_candidates_but_keeps_counts():
    """4. 划到底后画面没变：清空 tried 在本层重新找，但本层计数不清（换了层才清）。"""
    task = _task()
    box = Box(300, 1300, 80, 120)
    task.phase = "clear_layer"
    task.layer_n = 8
    task.tried.add((box.x, box.y, box.w, box.h))
    task.layer_fights = 1
    step = _step(task, CastleView(monsters=(box,), layer=8))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")
    # 划完那一次就算到底：tried 清空，同一只怪重新点；本层计数保留
    task.bottom_swipes = 1
    step = _step(task, CastleView(monsters=(box,), layer=8))
    assert task.layer_fights == 1
    assert (step.action.kind, step.action.label) == ("click", "疑似怪的小人")
    assert (step.action.x, step.action.y) == box.center


def test_layer_not_in_table_done_when_a_pass_has_no_expel():
    """3. 表里没有的层：候选全点过一遍且一个驱赶都没出来，就算打完，划到底。"""
    task = _task()
    box = Box(300, 1300, 80, 120)
    task.phase = "clear_layer"
    task.layer_n = 13
    task.tried.add((box.x, box.y, box.w, box.h))
    task.layer_expels = 0
    step = _step(task, CastleView(monsters=(box,), layer=13))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")

    # 这一遍出过驱赶：不算打完，清空后再来一遍
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 13
    task.tried.add((box.x, box.y, box.w, box.h))
    task.layer_expels = 1
    step = _step(task, CastleView(monsters=(box,), layer=13))
    assert (step.action.kind, step.action.label) == ("click", "疑似怪的小人")
    assert task.layer_expels == 0


def test_perceive_to_bottom_reads_right_after_swipe():
    class CountingOcr:
        calls = 0

        def find_text(self, image, text):
            CountingOcr.calls += 1
            return []

    task = WeeklyCastleTask(ocr=CountingOcr(), specs=[])
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    image = _load("layer2_two_monsters.png")
    task._frame_moved(np.zeros_like(image))  # 上一帧和这一帧不同 → 在动
    view = task.perceive(image)
    assert view.moved is True and CountingOcr.calls >= 1, "划完一次就该读，不等画面停"
    before = CountingOcr.calls
    view = task.perceive(image)
    assert view.moved is False and CountingOcr.calls > before


def test_real_frame_layer2_lowest_label_and_both_monsters_are_candidates():
    """真实帧：地下1层、地下2层同屏。最下面是 2 层；两只怪（粉发小恶魔、绿手傀儡）都在候选里，且都在层名下面。"""
    from src.vision.rapid_ocr import RapidOcrProvider

    task = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=[])
    task.layer_n = 2
    view = CastleView()
    task._read_monsters(view, _load("layer2_two_monsters.png"))
    assert view.layer == 2
    below, _ = task._floor_info(_load("layer2_two_monsters.png"))
    assert below is not None and 1070 <= below <= 1110
    centers = [box.center for box in view.monsters]
    assert all(cy > below for _cx, cy in centers), centers
    devil = (300, 1300, 460, 1500)
    golem = (600, 1230, 780, 1480)
    for x0, y0, x1, y1 in (devil, golem):
        assert any(x0 <= cx <= x1 and y0 <= cy <= y1 for cx, cy in centers), (centers, (x0, y0, x1, y1))


def test_no_stamina_stops_immediately():
    """5. 点驱赶后提示没体力 → 直接停止。"""
    task = _task()
    task.phase = "wait_battle"
    step = _step(task, CastleView(texts=("没有体力",), text_matches=_texts("没有体力")))
    assert step.action.kind == "halt"
    assert "体力" in step.action.message
    assert task.phase == "done"


def test_castle_text_missing_halts():
    """3. 横向划到底也没认到「林中古堡」→ 停，不点别的。"""
    task = _task()
    task.phase = "enter_castle"
    task.region_swipes = 2
    step = _step(task, CastleView(castle=None))
    assert step.action.kind == "halt"
    assert step.status == "halt_missing"
    assert "林中古堡" in step.action.message


def test_clicked_non_monster_tries_next_one():
    """4. 点了小人却没出现「驱赶」→ 换下一个，不重复点同一只。"""
    task = _task()
    task.phase = "clear_layer"
    first = _match("小人A", 400, 900, 80, 140).box
    second = _match("小人B", 700, 950, 80, 140).box
    step = _step(task, CastleView(texts=(), monsters=(first,)))
    assert step.action.label == "疑似怪的小人"
    assert (step.action.x, step.action.y) == first.center
    assert task.phase == "after_tap"
    # 没认到「驱赶」→ 换下一个；已点过的 first 不再点，直接点 second
    step = _step(task, CastleView(texts=(), monsters=(first, second)))
    assert (step.action.x, step.action.y) == second.center


def test_leave_missing_halts_instead_of_clicking_something_else():
    """8. 该离开却没认到「离开」→ 停，不乱点。"""
    task = _task()
    task.phase = "leave"
    step = _step(task, CastleView(texts=(), leave_text=None))
    assert step.action.kind == "halt"
    assert step.status == "halt_missing"
    assert step.action.kind != "click"


def test_plan_wraps_view_into_step_result(monkeypatch):
    """plan() 用 perceive 的判定，不改变流程本身。"""
    task = _task()
    task.phase = "enter_castle"
    monkeypatch.setattr(
        task,
        "perceive",
        lambda _image: CastleView(region=True, castle=_match("林中古堡", 500, 900)),
    )
    result = task.plan(np.zeros((1920, 1080, 3), dtype=np.uint8))
    assert result.action is not None
    assert result.action.label == "林中古堡"
    assert result.status == "continue"


FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "weekly_castle"


def _load(name: str):
    import cv2

    image = cv2.imread(str(FIXTURES / name))
    assert image is not None, name
    return image


def test_find_monsters_real_frames_monster_is_a_candidate():
    """真实帧（地下 1 层，三种画面位置）：不设阈值取前几个候选，小怪要在里面，且排第一。"""
    from src.tasks.weekly_castle import find_monsters

    # 每张帧里小怪的范围（人工标注），候选中心落在里面就算找到
    truth = {
        "layer1_a.png": (390, 1200, 560, 1420),
        "layer1_b.png": (390, 1290, 560, 1510),
        "layer1_c.png": (390, 1290, 560, 1510),
    }
    floor_y = {
        "layer1_a.png": 1000,  # 「地下1层」下沿 969+31
        "layer1_b.png": 1092,  # 「地下1层」下沿 1061+31
        "layer1_c.png": 1092,
    }
    for name, (x0, y0, x1, y1) in truth.items():
        boxes = find_monsters(_load(name), below_y=floor_y[name])
        assert boxes, name
        cx, cy = boxes[0].center
        assert x0 <= cx <= x1 and y0 <= cy <= y1, (name, boxes[0].center)
        assert all(box.center[1] > floor_y[name] for box in boxes), (name, [b.center for b in boxes])


def test_find_monsters_never_on_buttons():
    """候选不落在「离开」「打造」「兑换」「战阵」和顶部栏上。"""
    from src.tasks.weekly_castle import find_monsters

    for name in ("layer1_a.png", "layer1_b.png", "layer1_c.png", "layer1_expel.png"):
        for box in find_monsters(_load(name)):
            cx, cy = box.center
            assert cy > 430 and cy < 1680, (name, box.center)
            assert not (cx > 860 and 1380 < cy < 1680), (name, box.center)


def test_floor_label_and_local_expel_ocr():
    """真实帧：OCR 认的是「地下N层」不是顶部「地下室…」；点附近局部能认到「驱赶」。"""
    from src.tasks.weekly_castle import WeeklyCastleTask, find_monsters
    from src.vision.rapid_ocr import RapidOcrProvider

    ocr = RapidOcrProvider()
    task = WeeklyCastleTask(ocr=ocr, specs=[])
    below = task._floor_below_y(_load("layer1_b.png"))
    assert below is not None
    assert 1060 <= below <= 1100
    boxes = find_monsters(_load("layer1_b.png"), below_y=below)
    assert boxes
    assert 390 <= boxes[0].center[0] <= 560
    assert 1290 <= boxes[0].center[1] <= 1510
    assert all(box.center[1] > below for box in boxes)

    task.last_tap = (453, 1454)
    found = task._find_expel(_load("layer1_expel.png"))
    assert found is not None
    assert "驱赶" in found.label
    cx, cy = found.box.center
    assert 650 <= cx <= 730
    assert 1170 <= cy <= 1260


def test_forest_castle_template_found_at_both_real_offsets():
    """真实帧：地区图横向位置会差几十像素，模板两处都要找到，且点击落在文字上。"""
    task = WeeklyCastleTask()
    for name, text_center in (("region_castle_a.png", (817, 1456)), ("region_castle_b.png", (897, 1456))):
        match = task._match(_load(name), "forest_castle")
        assert match is not None, name
        x, y = task._click_point(match)
        assert abs(x - text_center[0]) <= 8 and abs(y - text_center[1]) <= 8, (name, (x, y))
    assert task._match(_load("layer1_b.png"), "forest_castle") is None


def test_perceive_reads_only_what_the_phase_needs():
    """地区图阶段不跑 OCR；获得物品用通用 dismiss_loot 给出点击。"""

    class CountingOcr:
        calls = 0

        def find_text(self, image, text):
            CountingOcr.calls += 1
            return []

    task = WeeklyCastleTask(ocr=CountingOcr())
    task.phase = "enter_castle"
    view = task.perceive(_load("region_castle_a.png"))
    assert view.castle is not None
    assert CountingOcr.calls == 0

    task.phase = "wait_battle"
    view = task.perceive(_load("loot_touch.png"))
    assert view.scene is Scene.LOOT_REWARD
    assert view.fight is not None and view.fight.action.kind == "click"
    assert view.fight.action.label == "触摸继续"
    assert CountingOcr.calls == 0


def test_floor_label_is_read_once_per_layer_until_next_scroll_to_bottom():
    """层名一层只认一次：划到底读一次，之后清层/点完/战后找怪都复用，下次划到底才重认。"""

    class FloorOcr:
        floor_calls = 0

        def find_text(self, image, text):
            if text == "地下":
                FloorOcr.floor_calls += 1
                return [_match("地下2层", 100, 1061, 200, 31)]
            if text == "离开":
                return [_match("离开", 7, 1757, 208, 102)]
            return []

    image = _load("layer2_two_monsters.png")
    task = WeeklyCastleTask(ocr=FloorOcr(), specs=[])
    task.layer_n = 2
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    task._frame_moved(np.zeros_like(image))
    view = task.perceive(image)  # 划完就读一次
    assert FloorOcr.floor_calls >= 1 and view.layer == 2 and view.monsters
    cache_before = task._floor_cache
    task.phase = "clear_layer"  # 清层阶段复用缓存，不重读本层范围
    task.perceive(image)
    assert task._floor_cache == cache_before

    task.phase = "clear_layer"
    assert task.perceive(image).monsters
    task.phase = "after_tap"
    task.last_tap = (500, 1400)
    assert task.perceive(image).monsters
    task.phase = "wait_battle"
    task.battle_seen = True
    task.reward_seen = True  # 胜利/领奖后回到本层：认「离开」，不再认层名
    assert task.perceive(image).monsters
    assert task._floor_cache == cache_before, "本层范围内一直复用，不重读"

    task._begin_to_bottom(CastleView())  # 下一次划到底：清缓存重认
    assert task._floor_cache is None
    task.bottom_swipes = 1
    task._frame_moved(np.zeros_like(image))
    task.perceive(image)
    assert task._floor_cache is not None, "划到底之后要重认本层范围"


def test_replay_frame_left_edge_and_torch_junk_filtered_monster_first():
    """回放帧（20261129-113017 step-0007）：左边墙/火把那 6 个误点被筛掉，(374,1407) 的怪还在，点击顺序里第一个就落在这只怪身上。"""
    from src.vision.rapid_ocr import RapidOcrProvider

    task = WeeklyCastleTask(ocr=RapidOcrProvider())
    task.layer_n = 2
    image = _load("layer2_replay_s7.png")
    view = CastleView()
    task._read_monsters(view, image, fresh=True)
    centers = [box.center for box in view.monsters]
    junk = [(10, 1106), (18, 1322), (99, 1273), (99, 1106), (135, 1395), (180, 1159)]
    for jx, jy in junk:
        assert not any(abs(cx - jx) <= 40 and abs(cy - jy) <= 40 for cx, cy in centers), ((jx, jy), centers)
    assert any(abs(cx - 374) <= 30 and abs(cy - 1407) <= 30 for cx, cy in centers), centers
    task.layer_n = view.layer
    first = task._next_monster(view)
    assert first is not None
    fx, fy = first.center
    assert 270 <= fx <= 480 and 1300 <= fy <= 1560, first.center  # 小恶魔身上


def test_torch_boxes_found_on_real_frames_and_none_without_torch():
    """火把模板（从真实帧裁的）在带火把的帧上能认到，没火把的帧上认不到；候选不落在火把框里。"""
    from src.tasks.weekly_castle import find_monsters

    task = WeeklyCastleTask(specs=None)
    image = _load("layer2_replay_s7.png")
    torches = task._torch_boxes(image)
    assert torches
    for box in find_monsters(image, below_y=1100, torches=torches):
        cx, cy = box.center
        assert not any(t.x <= cx <= t.x + t.w and t.y <= cy <= t.y + t.h for t in torches), box.center
    assert task._torch_boxes(_load("region_map.png")) == []




def test_battle_unknown_frames_keep_waiting_and_do_not_count():
    """进战斗后认不出的画面（UNKNOWN）继续等，不计数；没见过胜利/领奖，认到本层也不计数。"""
    task = _task()
    task.phase = "wait_battle"
    task.layer_n = 2
    task.battle_seen = True
    step = _step(task, CastleView())
    assert (step.action.kind, step.status) == ("wait", "waiting_battle")
    assert task.layer_fights == 0 and task.phase == "wait_battle" and task.battle_seen
    step = _step(task, CastleView(back_on_layer=True))
    assert step.action.kind == "wait" and task.layer_fights == 0


def test_victory_frame_clicks_touch_continue():
    """胜利画面（真实帧）：点「触摸继续」，记下已见到胜利，不计数。"""
    task = WeeklyCastleTask()
    task.phase = "wait_battle"
    task.battle_seen = True
    image = _load_walkthrough("16_victory.png")
    view = task.perceive(image)
    assert view.scene is Scene.VICTORY and view.battle
    step = _step(task, view)
    assert (step.action.kind, step.action.label) == ("click", "触摸继续")
    assert task.reward_seen and task.layer_fights == 0


def test_loot_frame_calls_dismiss_loot_without_finishing_quest(monkeypatch):
    """获得物品（真实帧）：调 verbs.dismiss_loot(finishes_quest=False)。"""
    from src.tasks import weekly_castle as wc

    calls = []

    def fake_dismiss_loot(task, image, clf, **kwargs):
        calls.append(kwargs)
        return StepResult(
            scene=Scene.LOOT_REWARD,
            reason="t",
            action=PlannedAction(kind="click", label="触摸继续", x=540, y=1212),
        )

    monkeypatch.setattr(wc.verbs, "dismiss_loot", fake_dismiss_loot)
    task = WeeklyCastleTask()
    task.phase = "wait_battle"
    task.battle_seen = True
    view = task.perceive(_load_walkthrough("21_loot.png"))
    assert view.scene is Scene.LOOT_REWARD
    step = _step(task, view)
    assert step.action.label == "触摸继续"
    assert len(calls) == 1 and calls[0].get("finishes_quest") is False
    assert task.reward_seen and task.layer_fights == 0


def test_fight_counts_only_after_reward_and_back_on_layer():
    """胜利/领奖后还没回到本层不计数，回到本层（认到「离开」或「地下N层」）才 layer_fights+1。"""

    class LeaveOcr:
        has_leave = False

        def find_text(self, image, text):
            if text == "离开" and LeaveOcr.has_leave:
                return [_match("离开", 7, 1757, 208, 102)]
            return []

    image = _load("layer2_two_monsters.png")
    task = WeeklyCastleTask(ocr=LeaveOcr(), specs=[], monster_finder=lambda _image: [Box(300, 1300, 80, 120)])
    task.phase = "wait_battle"
    task.layer_n = 2
    task.battle_seen = True
    task.reward_seen = True
    view = task.perceive(image)
    assert view.back_on_layer is False
    step = _step(task, view)
    assert step.action.kind == "wait" and task.layer_fights == 0
    LeaveOcr.has_leave = True
    view = task.perceive(image)
    assert view.back_on_layer is True
    step = _step(task, view)
    assert task.layer_fights == 1 and task.phase != "wait_battle"
    assert not task.battle_seen and not task.reward_seen


def test_battle_wait_times_out_like_plan_battle():
    """和日常 _plan_battle 一样：等战斗超过 config.BATTLE_TIMEOUT_SEC 就 halt。"""
    import time

    from src import config

    task = _task()
    task.phase = "wait_battle"
    task.battle_seen = True
    task.battle_started_at = time.monotonic() - config.BATTLE_TIMEOUT_SEC - 1
    step = _step(task, CastleView())
    assert (step.action.kind, step.status) == ("halt", "halt_missing")
    assert "战斗已等待" in step.action.message


def test_layer3_has_two_monsters_and_real_frame_both_present_no_bottom_row():
    """第 3 层要打 2 场；真实帧（地下3层）两只怪（灰发小鼠、宝箱怪）都在候选里，底栏切边那排（y≥1600）没有候选。"""
    from src.tasks.weekly_castle import LAYER_MONSTER_COUNT
    from src.vision.rapid_ocr import RapidOcrProvider

    assert LAYER_MONSTER_COUNT[3] == 2
    task = WeeklyCastleTask(ocr=RapidOcrProvider())
    task.layer_n = 3
    image = _load("layer3_two_monsters.png")
    view = CastleView()
    task._read_monsters(view, image, fresh=True)
    assert view.layer == 3
    centers = [box.center for box in view.monsters]
    mouse = (200, 1330, 360, 1520)
    chest = (470, 1300, 690, 1530)
    for x0, y0, x1, y1 in (mouse, chest):
        assert any(x0 <= cx <= x1 and y0 <= cy <= y1 for cx, cy in centers), (centers, (x0, y0, x1, y1))
    assert all(cy < 1600 for _cx, cy in centers), centers


def _load_walkthrough(name: str):
    import cv2

    image = cv2.imread(str(pathlib.Path(__file__).parent / "fixtures" / "walkthrough" / name))
    assert image is not None, name
    return image


# ---------------- fix7：箱子（不是怪，要领） ----------------

CHEST_DIR = pathlib.Path(__file__).resolve().parent / "fixtures" / "weekly_castle"


def _chest_image(name: str):
    import cv2

    image = cv2.imread(str(CHEST_DIR / name))
    assert image is not None, f"缺少夹具 {name}"
    return image


def test_chest_template_finds_both_chests():
    """箱子模板在 6/7 层那张图上应认出两个箱子，且不误认地板。"""
    from src.vision.match import match_template
    from src.vision.templates import load_templates, templates_by_id

    by_id = templates_by_id(load_templates())
    spec = by_id["castle_chest"]
    image = _chest_image("chest_two_chests.png")
    found = match_template(
        image, spec.image_bgr, threshold=spec.threshold, scales=spec.scales, max_results=6
    )
    boxes = [box for box, _score, _scale in found]
    assert len(boxes) == 2, boxes
    ys = sorted(box.y for box in boxes)
    assert ys[0] < 1000 < ys[1]


def test_chest_not_a_monster_candidate():
    """和箱子重叠的小人不重复算；箱子本身当怪点。"""
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 4
    chest = Box(300, 830, 120, 60)
    step = _step(task, CastleView(layer=4, chests=(chest,), monsters=(Box(310, 840, 80, 60),)))
    assert (step.action.kind, step.action.label) == ("click", "宝箱")
    assert step.phase == "chest_popup"


def test_chest_battle_counts_as_layer_fight():
    """箱子「开采」引出的战斗打赢后，算本层一只怪。"""
    task = _task()
    task.phase = "wait_battle"
    task.battle_seen = True
    task.reward_seen = True
    task.in_chest_fight = True
    task.layer_fights = 2
    task.layer_n = 5
    step = _step(task, CastleView(layer=5, back_on_layer=True, leave_text=_match("离开", 60, 1840)))
    assert step.phase in {"clear_layer", "to_bottom"}
    assert task.layer_n == 6, "5 层打够 3 场就该换 6 层"
    assert task.layer_fights == 0, "换层后计数清零"
    assert task.in_chest_fight is False


def test_chest_popup_clicks_mining_and_goes_to_wait_battle():
    """弹「开采」框：点开采进战斗，并标记这战斗不算怪。"""
    task = _task()
    task.phase = "chest_popup"
    mining = _match("开采", 524, 1290, 160, 90)
    step = _step(task, CastleView(mining=mining, leave_text=_match("离开", 60, 1840)))
    assert (step.action.kind, step.action.label) == ("click", "开采")
    assert (step.action.x, step.action.y) == mining.box.center
    assert step.phase == "wait_battle"
    assert task.in_chest_fight is True


def test_chest_loot_page_uses_dismiss_loot():
    """直接弹「获得物品」：走 verbs.dismiss_loot（只关这一页）。"""
    from src.vision.classify import Classification
    from src.vision.templates import load_templates
    from src.vision.types import Scene

    task = WeeklyCastleTask(ocr=None, specs=load_templates(), monster_finder=lambda _i: [])
    clf = Classification(scene=Scene.LOOT_REWARD, reason="获得物品", matches=[])
    result = task._fight_step(_chest_image("chest_loot_page1.png"), clf)
    assert result is not None
    assert result.scene is Scene.LOOT_REWARD
    assert result.action is not None
    assert result.action.label == "触摸继续"
    assert "获得物品" in (result.action.message or "")


def test_layer6_has_no_monsters_only_chest_then_bottom():
    """6 层怪数是 1（箱子也算怪）：打够 1 只就划到底。"""
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 6
    task.layer_fights = 1
    step = _step(task, CastleView(layer=6, monsters=(Box(400, 1200, 80, 120),)))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")


def test_chests_only_current_layer():
    """只认当前层名下面的箱子：7 层时 6 层那个箱子不认。"""
    from src.vision.templates import load_templates

    task = WeeklyCastleTask(ocr=None, specs=load_templates(), monster_finder=lambda _i: [])
    image = _chest_image("chest_two_chests.png")

    both = task._chests(image)              # 没有层名过滤时两个都在
    assert len(both) == 2, both

    task._floor_cache = (1010, 7)           # 当前层是 7 层：层名下沿在 y≈1010
    current = task._chests(image)
    assert len(current) == 1, current
    assert current[0].center[1] >= 1010
    assert current[0].center[1] > min(box.center[1] for box in both)


def test_counters_reset_only_when_layer_becomes_full():
    """计数只在「本层打够、层号 +1」时清零；同层划屏、重复点候选都不清。"""
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 4
    task.layer_fights = 1
    task.layer_expels = 1
    task.chest_done = True

    # 4 层表里就是 1 只 → 已经打够 → 换 5 层并清零
    step = _step(task, CastleView(layer=4, moved=False, chests=()))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")
    assert task.layer_n == 5
    assert task.layer_fights == 0, "打够换层才清零"
    assert task.layer_expels == 0
    assert task.chest_done is False

    # 没打够的层：划一次回来，计数不清
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 8
    task.layer_fights = 1
    task.tried.add((1, 2, 3, 4))
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    task.layer_fights = 1
    _step(task, CastleView(layer=8, moved=False))
    assert task.layer_n == 8 and task.layer_fights == 1, "同一层不该清零"


def test_blue_chest_template_found_on_floor8():
    """8 层蓝箱模板：run2-pre 上认出那只蓝箱，且只认当前层下面的。"""
    from src.vision.templates import load_templates

    task = WeeklyCastleTask(ocr=None, specs=load_templates(), monster_finder=lambda _i: [])
    image = _chest_image("chest_blue_floor8.png")

    task._floor_cache = None
    all_chests = task._chests(image)
    assert any(box.center[0] > 700 for box in all_chests), all_chests

    task._floor_cache = (1054, 8)          # 当前层 8 层：层名下沿 y≈1054
    current = task._chests(image)
    assert len(current) == 1, current
    assert current[0].center[0] > 700
    assert current[0].center[1] > 1054


def test_unknown_layer_chest_joins_candidates():
    """表外层（8 层）：箱子和小怪一起当候选；点箱子进 chest_popup，且不算 layer_fights。"""
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 8
    chest = Box(760, 1200, 80, 60)
    monster = Box(300, 1200, 80, 120)

    # 8 层偶数：从左往右，先点到小怪
    step = _step(task, CastleView(layer=8, chests=(chest,), monsters=(monster,)))
    assert (step.action.kind, step.action.label) == ("click", "疑似怪的小人")

    # 小怪点过之后，下一个候选就是箱子
    task.tried.add((monster.x, monster.y, monster.w, monster.h))
    task.phase = "clear_layer"
    step = _step(task, CastleView(layer=8, chests=(chest,), monsters=(monster,)))
    assert (step.action.kind, step.action.label) == ("click", "宝箱")
    assert (step.action.x, step.action.y) == chest.center
    assert step.phase == "chest_popup"
    assert (chest.x, chest.y, chest.w, chest.h) in task.opened_chests

    # 箱子引出的战斗打赢后，算一只怪
    task.phase = "wait_battle"
    task.battle_seen = True
    task.reward_seen = True
    task.in_chest_fight = True
    task.layer_fights = 1
    _step(task, CastleView(layer=8, back_on_layer=True, leave_text=_match("离开", 60, 1840)))
    assert task.layer_n == 9, "8 层 2 只打够就换 9 层"
    assert task.layer_fights == 0


def test_floor_info_reads_floor8_on_bottom_fixture():
    """8 层到底那张图，_floor_info 要读出 8（不是 None）。"""
    from src.vision.rapid_ocr import RapidOcrProvider

    task = WeeklyCastleTask(ocr=RapidOcrProvider(), monster_finder=lambda _i: [])
    below_y, layer = task._floor_info(_chest_image("floor8_bottom.png"))
    assert layer == 8
    assert below_y is not None and below_y > 1000


def test_to_bottom_settles_to_chest_instead_of_swiping_again():
    """到底画面不动时，下一步点当前层的蓝箱（进 chest_popup），不是再划。"""
    task = _task()
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    task.layer_n = 8
    blue = Box(760, 1200, 80, 60)
    step = _step(task, CastleView(layer=8, moved=False, chests=(blue,)))
    assert (step.action.kind, step.action.label) == ("click", "宝箱")
    assert (step.action.x, step.action.y) == blue.center
    assert step.phase == "chest_popup"


def test_to_bottom_swipes_back_when_layer_label_missing():
    """划过头（屏幕上没有「地下N层」）就往回拉，直到看见层名；看见就进清层。"""
    task = _task()
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    task.layer_n = 8
    step = _step(task, CastleView(layer=None, moved=False, chests=()))
    assert (step.action.kind, step.action.label) == ("swipe", "往回划")
    assert (step.action.x, step.action.y, step.action.x2, step.action.y2) == (540, 700, 540, 1000)
    assert task.phase == "to_bottom"

    step = _step(task, CastleView(layer=8, moved=False, chests=()))
    assert step.action.label != "往回划", "看到层名就不该再往回划"

    # 第一次下划只发一次，不会连划
    task2 = _task()
    task2.phase = "to_bottom"
    task2.bottom_swipes = 0
    first = _step(task2, CastleView(layer=None, moved=False))
    assert (first.action.kind, first.action.label) == ("swipe", "下划换层")
    again = _step(task2, CastleView(layer=None, moved=False))
    assert (again.action.kind, again.action.label) == ("swipe", "往回划")


def test_floor8_ignores_city_misread_and_clicks_blue_chest():
    """run4 那帧被 classify_scene 误判成 CITY：perceive 仍要认到 8 层和蓝箱，下一步点箱子。"""
    from src.vision.classify import classify_scene
    from src.vision.rapid_ocr import RapidOcrProvider
    from src.vision.templates import load_templates

    image = _chest_image("floor8_bottom_run4.png")
    # 先确认这帧确实会被判成城里（复现前提）
    assert classify_scene(image, load_templates()).scene is Scene.CITY_LILITOS

    task = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=load_templates())
    task.layer_n = 8
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    task._frame_moved(image)          # 先喂一帧，第二次才算“画面没动”
    view = task.perceive(image)
    assert view.moved is False
    assert view.layer == 8
    assert view.chests, "蓝箱要被读到"

    # 候选里既有小人也有箱子：按 fix9 的单双顺序先点小人候选，但不能再划屏
    step = task.decide(view)
    assert step.action.kind == "click"
    assert step.action.label in {"疑似怪的小人", "宝箱"}

    # 小屋/笼子等小人候选都点完之后，剩下的候选就是蓝箱 → 点箱子进 chest_popup（不能再划屏）
    fresh = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=load_templates())
    fresh.layer_n = 8
    fresh.phase = "to_bottom"
    fresh.bottom_swipes = 1
    fresh._frame_moved(image)
    second = fresh.perceive(image)
    second.monsters = ()
    step = fresh.decide(second)
    assert (step.action.kind, step.action.label) == ("click", "宝箱")
    assert step.phase == "chest_popup"


def test_floor8_after_tap_no_expel_goes_to_chest_not_swipe():
    """run5：8 层点了装饰没出驱赶，回来要点蓝箱，不能去划屏再重点同一个装饰。"""
    from src.vision.rapid_ocr import RapidOcrProvider
    from src.vision.templates import load_templates

    image = _chest_image("floor8_bottom_run4.png")
    task = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=load_templates())
    task.layer_n = 8
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    task._frame_moved(image)
    labels = []
    for _ in range(30):
        result = task.plan(image)
        labels.append(result.action.label)
        if result.action.label == "宝箱":
            break
    assert "下划换层" not in labels, labels
    assert labels[-1] == "宝箱", labels
    assert task.phase == "chest_popup"


def test_floor11_12_bottom_does_floor11_first_then_red_chest_on_floor12():
    """11 和 12 特殊：11 时的最底层就是 12。run8 到底那帧上半是 11 层魅魔、下半是 12 层红箱。

    先按 11 层（1 只）只在两块层名之间找；11 层打够后再划，按 12 层去下半屏点红箱。
    """
    from src.vision.rapid_ocr import RapidOcrProvider
    from src.vision.templates import load_templates

    image = _chest_image("floor11_12_bottom.png")
    task = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=load_templates())
    labels = task._floor_labels(image)
    label11 = next(m for m in labels if "11" in m.label)
    label12 = next(m for m in labels if "12" in m.label)

    # 10 层打完后层号已经 +1 成 11 层：这一帧按 11 层读
    task.layer_n = 11
    task.layer_fights = 0
    task.phase = "to_bottom"
    task.bottom_swipes = 1
    task._frame_moved(image)
    view = task.perceive(image)
    assert view.layer == 11
    assert view.monsters
    assert all(label11.box.y2 < box.center[1] < label12.box.y for box in view.monsters)
    assert any(350 <= box.center[0] <= 590 and 590 <= box.center[1] <= 910 for box in view.monsters), "魅魔要在候选里"
    assert view.chests == (), "12 层的红箱不算 11 层的候选"
    step = task.decide(view)
    assert task.layer_n == 11 and task.layer_fights == 0
    assert (step.action.kind, step.action.label) == ("click", "疑似怪的小人")
    assert label11.box.y2 < step.action.y < label12.box.y

    # 11 层打够 1 只：层号 +1 成 12，清零，往下划一次
    task.phase = "clear_layer"
    task.layer_fights = 1
    step = task.decide(CastleView(layer=11, moved=False))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")
    assert task.layer_n == 12 and task.layer_fights == 0

    # 划完这一下：这次按 12 层，下半屏只有红箱算箱子
    task.bottom_swipes = 1
    task._frame_moved(image)
    view = task.perceive(image)
    assert view.layer == 12
    assert len(view.chests) == 1
    red = view.chests[0]
    assert 480 <= red.center[0] <= 680 and 1300 <= red.center[1] <= 1460
    assert all(box.center[1] > label12.box.y2 for box in view.monsters)
    view.monsters = ()
    step = task.decide(view)
    assert task.layer_n == 12 and task.layer_fights == 0
    assert (step.action.kind, step.action.label) == ("click", "宝箱")
    assert (step.action.x, step.action.y) == red.center
    assert step.phase == "chest_popup"


def test_floor12_done_after_one_then_leave_not_swipe():
    """12 层打够 1 个（红箱）后点「离开」回地区图，不再往下划。"""
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 12
    task.layer_fights = 1
    step = _step(task, CastleView(layer=12, moved=False, leave_text=_match("离开", 120, 1840)))
    assert (step.action.kind, step.action.label) == ("click", "离开")
    assert step.action.kind != "swipe"
    assert step.status != "done"
    assert task.phase == "leave_confirm"

    # 点了「离开」还没回到地区图：等
    step = _step(task, CastleView(leave_text=_match("离开", 120, 1840)))
    assert step.action.kind == "wait"
    assert step.status != "done"

    # 回到地区图：done，文案用古堡名
    step = _step(task, CastleView(region=True))
    assert step.status == "done"
    assert "林中古堡" in step.action.message


def test_run9_floor11_to_12_counts_restart_from_zero():
    """run9：11 层打赢 1 场后，换到 12 层时 12 层计数从 0 开始，不能直接报 12 层打完。"""
    task = _task()
    task.phase = "clear_layer"
    task.layer_n = 11
    task.layer_fights = 1
    red = Box(495, 1318, 150, 115)
    step = _step(task, CastleView(layer=11, moved=False))
    assert (step.action.kind, step.action.label) == ("swipe", "下划换层")
    assert task.layer_n == 12 and task.layer_fights == 0

    # 划完这一下：12 层，点红箱，不能直接报「12 层打完」
    task.bottom_swipes = 1
    step = _step(task, CastleView(layer=12, moved=False, chests=(red,)))
    assert step.status != "done"
    assert (step.action.kind, step.action.label) == ("click", "宝箱")


def test_run9_tap_enters_battle_waits_then_floor12_red_chest():
    """run9：11 层点完候选就进了战斗（过场/战斗画面认不出本层），要按等战斗流程走，不能划屏；
    胜利回本层只算 11 层一场，然后往下划；到 12 层计数从 0，点红箱。"""
    from src.vision.rapid_ocr import RapidOcrProvider
    from src.vision.templates import load_templates

    task = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=load_templates())
    # run9 第 7 步之后的状态：11 层、层名范围是 11 层的、刚点完 (751, 779)
    task.phase = "after_tap"
    task.layer_n = 11
    task._floor_cache = (476, 11)
    task._above_y = 1059
    task._floor_read = True
    task.last_tap = (751, 779)
    task.succubus_box = Box(355, 595, 250, 150)   # 第 7 步点之前那一帧认到的魅魔框

    labels = []
    for name in ("run9_s08_loading.png", "run9_s09_battle.png", "run9_s11_victory.png", "run9_s12_loot.png"):
        result = task.plan(_chest_image(name))
        labels.append(result.action.label)
        assert result.action.kind != "swipe", (name, labels)
    assert task.phase == "wait_battle"
    assert task.layer_fights == 0

    # 回到 11 层：这一场算 11 层，打够了往下划
    result = task.plan(_chest_image("run9_s14_floor11.png"))
    if result.action.kind != "swipe":
        result = task.plan(_chest_image("run9_s14_floor11.png"))
    assert task.layer_n == 12 and task.layer_fights == 0, "11 层打够就换 12 层"
    assert (result.action.kind, result.action.label) == ("swipe", "下划换层"), labels
    assert task.phase == "to_bottom"

    # 划完这一下：读成 12 层，计数从 0，点红箱
    image = _chest_image("run9_floor12_red.png")
    task.bottom_swipes = 1
    task._frame_moved(image)
    result = task.plan(image)
    labels.append(result.action.label)
    assert task.layer_n == 12
    assert task.layer_fights == 0
    assert result.status != "done"
    for _ in range(20):
        if result.action.label == "宝箱":
            break
        result = task.plan(image)
        labels.append(result.action.label)
        assert result.action.kind != "swipe", labels
    assert result.action.label == "宝箱", labels
    assert 480 <= result.action.x <= 680 and 1300 <= result.action.y <= 1460


def test_run9_floor11_expel_below_tap_found_and_clicked():
    """run9 第 7 帧：11 层点 (578,701) 后驱赶在 (670,782,143,86)。
    11 层在点小怪那一帧认一次魅魔 (355,595,250,150)，点完后用它的右下角 (605,745) 为锚找驱赶，要能认到并点它。"""
    from src.vision.templates import load_templates
    from src.vision.rapid_ocr import RapidOcrProvider

    image = _chest_image("run9_s07_expel_floor11.png")
    task = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=load_templates(), monster_finder=lambda _i: [])
    task.layer_n = 11
    task._frame = image                       # 点小怪那一帧（魅魔在同一位置）
    task._tap_monster(Box(498, 581, 160, 240))  # run9 第 6 步点的候选，中心 (578,701)
    assert task.last_tap == (578, 701)
    assert (task.succubus_box.x, task.succubus_box.y, task.succubus_box.w, task.succubus_box.h) == (355, 595, 250, 150)
    task.phase = "after_tap"
    view = task.perceive(image)
    assert "驱赶" in view.text_matches
    step = task.decide(view)
    assert (step.action.kind, step.action.label) == ("click", "驱赶")
    assert 670 <= step.action.x <= 813 and 782 <= step.action.y <= 868
    assert step.phase == "wait_battle"


def test_run9_expel_below_tap_not_found_on_other_layers():
    """同一帧、同一点击位置，非 11 层仍按往下 100 找，认不到（只改了 11 层）。"""
    from src.vision.rapid_ocr import RapidOcrProvider

    image = _chest_image("run9_s07_expel_floor11.png")
    task = WeeklyCastleTask(ocr=RapidOcrProvider(), specs=[], monster_finder=lambda _i: [])
    task.layer_n = 10
    task.last_tap = (578, 701)
    assert task._find_expel(image) is None



def _layer_shot(name: str):
    return _load(name)


@pytest.mark.parametrize(
    "name, layer_n",
    [
        ("castle_layer5_1130.png", 5),
        ("castle_layer9_1130.png", 9),
        ("castle_layer10_1130.png", 10),
    ],
)
def test_floor_span_follows_layer_n_on_real_shots(name, layer_n):
    """实机整屏：按程序记的层号 N 认本层，范围是「地下N层」下沿到「地下N+1层」上沿。"""
    from src.vision.rapid_ocr import RapidOcrProvider

    image = _layer_shot(name)
    task = WeeklyCastleTask(ocr=RapidOcrProvider())
    task.layer_n = layer_n

    below, layer, above = task._floor_span(image)
    assert layer == layer_n
    assert below is not None and below > 500
    assert above is not None and above > below


def test_layer5_monsters_only_inside_own_layer_range():
    """castle-L5：N=5 时只在 y 612~1225 之间找怪，不能把 6 层的怪算进来。"""
    from src.vision.rapid_ocr import RapidOcrProvider

    image = _layer_shot("castle_layer5_1130.png")
    task = WeeklyCastleTask(ocr=RapidOcrProvider())
    task.layer_n = 5

    below, layer, above = task._floor_span(image)
    assert (layer, below, above) == (5, below, above)
    assert 600 <= below <= 660, below          # 「地下5层」标签下沿（实测 643）
    assert 1200 <= above <= 1260, above        # 「地下6层」标签上沿（实测 1225）

    boxes = task._monsters(image, fresh=True)
    assert boxes, "5 层至少要认到灰角恶魔"
    for box in boxes:
        assert box.center[1] >= below, f"怪跑到上一层了：{box.center}"
        assert box.center[1] <= above, f"怪跑到下一层了：{box.center}"
