"""「冒险小队寻求支援」前半段：找 5-A7（只看编号）、选完全探索、连打三次。

不跑 --live。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.tasks import navigation
from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.locations import LANGREN, NAR
from src.tasks.priority_flows import (
    ADVANCE,
    _pick_stage_by_id_only,
    step_battle,
    step_enter_5_a7_full,
    step_find_5_a7,
    step_travel_home,
    step_travel_langren,
)
from src.tasks.recipes import get_recipe
from src.vision.classify import Classification
from src.vision.templates import templates_by_id
from src.vision.types import Scene

STEPS = (
    "accept_board",
    "leave_association",
    "travel_langren",
    "explore",
    "find_5_a7",
    "enter_5_a7_full",
    "battle",
    "leave_stage",
    "travel_home",
    "city_talk",
    "skip_story",
    "claim",
)


def _task(step: str):
    task = DailyCommissionTask(specs=templates_by_id_cache(), recipe=get_recipe("冒险小队寻求支援"))
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index(step)
    task.fights_done = 0
    task.victory_counted = False
    task.battle_reward_seen = False
    return task


_SPECS = None


def templates_by_id_cache():
    global _SPECS
    if _SPECS is None:
        from src.vision.templates import load_templates

        _SPECS = templates_by_id(load_templates())
    return list(_SPECS.values())


def _clf(scene: Scene = Scene.STAGE_MAP) -> Classification:
    return Classification(scene=scene, reason="测试冒险小队")


def _paste(canvas, image, x, y):
    h, w = image.shape[:2]
    canvas[y : y + h, x : x + w] = image


def test_recipe_matches_the_brief():
    recipe = get_recipe("冒险小队寻求支援")
    assert recipe.quest_id == "adventure_squad"
    assert recipe.card_template == recipe.log_template == "commission_adventure_squad"
    assert recipe.npc_template == "npc_adventure_squad"
    assert recipe.stage_flag_template == "stage_flag_5_a2"
    assert recipe.stage_node == "full"
    assert recipe.stage_label == "5-A7-3"
    assert recipe.fights_required == 3
    assert recipe.flow == "narben_type1"
    assert recipe.awaiting_crops == frozenset()
    assert recipe.steps == STEPS


class _FakeOcr:
    """只认一条文字的假 OCR：给什么返回什么（找不到返回空）。"""

    def __init__(self, text: str | None, *, centre=(528, 800), size=(96, 34), score=0.97) -> None:
        self.text = text
        self.centre = centre
        self.size = size
        self.score = score
        self.calls: list[str] = []

    def find_text(self, image_bgr, text):
        self.calls.append(text)
        if self.text is None or text != self.text:
            return []
        from src.vision.types import Box, Match

        return [
            Match(
                template_id="ocr:test",
                label=self.text,
                scene=None,
                role="text",
                box=Box(
                    x=self.centre[0] - self.size[0] // 2,
                    y=self.centre[1] - self.size[1] // 2,
                    w=self.size[0],
                    h=self.size[1],
                ),
                score=self.score,
                scale=1.0,
            )
        ]


def test_find_5_a7_clicks_above_the_id_text():
    """OCR 读到「5-A7」就点它正上方约 80 像素的星星底座，不看旗子也不看气泡。"""
    task = _task("find_5_a7")
    task.ocr = _FakeOcr("5-A7")

    result = step_find_5_a7(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "5-A7"
    assert result.action.x == 528
    assert abs(result.action.y - (800 - 80)) <= 4, f"应点编号上方约 80px，实际 y={result.action.y}"
    assert task.step_armed is True
    assert "80" in (result.action.message or "")


def test_find_5_a7_ignores_other_numbers():
    """OCR 只认到别的编号（这里一个都没有）就停，不猜、不点别的关卡。"""
    task = _task("find_5_a7")
    task.ocr = _FakeOcr(None)

    result = step_find_5_a7(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result.action is not None and result.action.kind == "halt"
    assert "5-A7" in (result.message or "")
    assert task.step_armed is False
    assert getattr(task, "map_swipes", 0) == 0, "这条不滑动"


def test_find_5_a7_ignores_low_score_hits():
    """分数太低的「5-A7」当误读，不点。"""
    task = _task("find_5_a7")
    task.ocr = _FakeOcr("5-A7", score=0.3)

    result = step_find_5_a7(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result.action is not None and result.action.kind == "halt"


def test_pick_by_id_only_returns_pick_without_bubbles():
    """只按编号挑：命中时 bubbles 必须是空的（这条没有任务气泡）。"""
    task = _task("find_5_a7")
    task.ocr = _FakeOcr("5-A7")

    picked = _pick_stage_by_id_only(task, np.zeros((1920, 1080, 3), dtype=np.uint8), "5-A7")

    assert picked is not None
    assert picked.stage_id == "5-A7"
    assert picked.bubbles == ()
    assert "气泡" in picked.reason


def _full_page(*, arrow_above_full: bool):
    """拼一张选关页：完全探索节点 + 「进入」；箭头要么压在完全探索上，要么压在左边。"""
    from src.tasks.sweep_2_11_3 import _FULL_NODE_SCALES

    specs = {spec.id: spec for spec in _SPECS.values()}
    image = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    full = specs["stage_node_full"].image_bgr
    # 模板按 2.0~2.4 倍找：放大 2.2 倍贴上去最稳。
    scale = 2.2
    node = cv2.resize(full, (int(full.shape[1] * scale), int(full.shape[0] * scale)))
    _paste(image, node, 400, 900)
    _paste(image, specs["stage_enter_gold"].image_bgr, 700, 1500)
    if arrow_above_full:
        arrow_x = 400 + node.shape[1] // 2
    else:
        arrow_x = 400 + node.shape[1] // 2 - 400      # 明显偏左，超出 dx 容差
    arrow = specs["stage_node_selected_arrow"].image_bgr
    _paste(image, arrow, max(0, arrow_x), 800)
    assert _FULL_NODE_SCALES
    return image


def test_enter_5_a7_full_clicks_star_when_arrow_is_elsewhere():
    """箭头不在完全探索上时：点星星（文字上方），**不能**点「进入」。"""
    image = _full_page(arrow_above_full=False)
    task = _task("enter_5_a7_full")

    result = step_enter_5_a7_full(task, image, _clf())

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "完全探索"
    assert "进入" not in (result.action.label or "")
    assert task.node_selected is True


def test_enter_5_a7_full_clicks_enter_only_when_arrow_above_full():
    image = _full_page(arrow_above_full=True)
    task = _task("enter_5_a7_full")

    result = step_enter_5_a7_full(task, image, _clf())

    assert result.action is not None and result.action.kind == "click"
    assert "进入" in (result.action.label or "")
    assert "扫荡" in (result.action.message or "")


def test_battle_reenters_while_fights_remain():
    """打 1/3 次后回到关卡页、箭头还在完全探索上：直接再点「进入」。"""
    image = _full_page(arrow_above_full=True)
    task = _task("battle")
    task.fights_done = 1
    task.victory_counted = True

    result = step_battle(task, image, _clf())

    assert result.action is not None and result.action.kind == "click"
    assert "进入" in (result.action.label or "")
    assert "1/3" in (result.action.message or "")
    assert task.phase is Phase.IN_BATTLE
    assert task.victory_counted is False, "下一场胜利要能再计一次"


def test_battle_advances_when_three_fights_done():
    specs = {spec.id: spec for spec in _SPECS.values()}
    image = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    _paste(image, specs["stage_enter_gold"].image_bgr, 700, 1500)
    task = _task("battle")
    task.fights_done = 3
    task.victory_counted = True

    assert step_battle(task, image, _clf()) is ADVANCE


def test_battle_event_popup_confirms_without_counting():
    specs = {spec.id: spec for spec in _SPECS.values()}
    image = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    _paste(image, specs["stage_event_ok"].image_bgr, 450, 1350)
    task = _task("battle")
    task.fights_done = 1

    result = step_battle(task, image, _clf(Scene.STAGE_EVENT))

    assert result.action is not None and result.action.kind == "click"
    assert task.fights_done == 1, "事件不算打完一次"


def test_single_fight_recipe_keeps_old_behaviour():
    """required == 1 的老流程：回到关卡页且打够了就按原样结束/推进。"""
    specs = {spec.id: spec for spec in _SPECS.values()}
    image = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    _paste(image, specs["stage_enter_gold"].image_bgr, 700, 1500)

    task = DailyCommissionTask(specs=templates_by_id_cache(), recipe=get_recipe("处理毒桶"))
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index("battle")
    task.fights_done = 1
    task.victory_counted = True

    result = step_battle(task, image, _clf())

    assert result.action is None or result.action.kind != "click", "不该再点进入"


# ---------- 往返换目标城 ----------


def test_travel_place_overrides_recipe_location(monkeypatch):
    task = _task("travel_langren")
    assert navigation._target(task) is NAR
    assert task._place() is NAR

    task.travel_place = LANGREN
    assert navigation._target(task) is LANGREN
    assert task._place() is LANGREN

    # refresh_view_place 仍然优先
    task.refresh_view_place = NAR
    assert navigation._target(task) is NAR
    assert task._place() is NAR


def test_reset_quest_state_clears_travel_place():
    task = _task("travel_langren")
    task.travel_place = LANGREN
    task.step_index = 4
    task._reset_quest_state()
    assert task.travel_place is None
    assert task.step_index == 0


def test_travel_langren_sets_target_and_advances_when_arrived(monkeypatch):
    task = _task("travel_langren")
    monkeypatch.setattr(navigation, "in_city", lambda task, image: True)
    monkeypatch.setattr(navigation, "city_is_target", lambda task, image, clf: True)

    result = step_travel_langren(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result is ADVANCE
    assert task.travel_place is LANGREN


def test_travel_langren_waits_while_still_on_the_road(monkeypatch):
    task = _task("travel_langren")
    monkeypatch.setattr(navigation, "in_city", lambda task, image: False)
    monkeypatch.setattr(navigation, "city_is_target", lambda task, image, clf: False)

    result = step_travel_langren(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result.status == "skip_unknown"
    assert task.travel_place is LANGREN
    assert "浪人岬" in (result.message or "")


def test_travel_home_clears_target_and_advances_when_back(monkeypatch):
    task = _task("travel_home")
    task.travel_place = LANGREN
    monkeypatch.setattr(navigation, "in_city", lambda task, image: True)
    monkeypatch.setattr(navigation, "city_is_target", lambda task, image, clf: True)

    result = step_travel_home(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert result is ADVANCE
    assert task.travel_place is None
    assert task._place() is NAR


def test_travel_home_switches_phase_back_to_go_stage(monkeypatch):
    """连打后 phase 停在 IN_BATTLE，回程这一步要拨回 GO_STAGE，否则导航直接返回 None。"""
    task = _task("travel_home")
    task.travel_place = LANGREN
    task.phase = Phase.IN_BATTLE
    monkeypatch.setattr(navigation, "in_city", lambda task, image: False)
    monkeypatch.setattr(navigation, "city_is_target", lambda task, image, clf: False)

    step_travel_home(task, np.zeros((1920, 1080, 3), dtype=np.uint8), _clf())

    assert task.phase is Phase.GO_STAGE
    assert task.travel_place is None


def test_past_explore_lets_travel_home_through():
    """当前步是 travel_home 时不拦，让公共寻路点「回程」出图。"""
    task = _task("travel_home")
    task.phase = Phase.GO_STAGE
    assert navigation._past_explore_in_go_stage(task) is False

    # 别的已过 explore 的步骤仍然照老规矩拦着
    task.step_index = task.recipe.steps.index("find_5_a7")
    assert navigation._past_explore_in_go_stage(task) is True

    # explore 之前的步骤不拦
    task.step_index = task.recipe.steps.index("leave_association")
    assert navigation._past_explore_in_go_stage(task) is False


def test_travel_home_is_not_blocked_by_prep_scenes(monkeypatch):
    """打完在浪人岬地区图（STAGE_MAP）上，travel_home 要能让导航去点「回程」。"""
    from src.tasks.recipes import get_recipe as _get
    from src.vision.classify import classify_scene
    from src.vision.templates import load_templates

    task = DailyCommissionTask(specs=templates_by_id_cache(), recipe=_get("冒险小队寻求支援"))
    task.phase = Phase.GO_STAGE
    task.step_index = task.recipe.steps.index("travel_home")

    image = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    specs = {spec.id: spec for spec in _SPECS.values()}
    _paste(image, specs["stage_return"].image_bgr, 40, 1800)
    clf = Classification(scene=Scene.STAGE_MAP, reason="测试地区图")

    result = navigation.step(task, image, clf)

    assert result is not None, "travel_home 不该被 STAGE_MAP 那道挡住"
    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "回程"

    # 换个步骤（比如刚打完还在 find_5_a7）仍然照原样交给流程
    task.step_index = task.recipe.steps.index("find_5_a7")
    assert navigation.step(task, image, clf) is None


def test_city_talk_clicks_narben_adventurer():
    """回纳尔本城里点「冒险者」那张脸交任务。"""
    from src.tasks.priority_flows import step_city_talk

    specs = {spec.id: spec for spec in _SPECS.values()}
    image = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    face = specs["npc_adventure_squad"].image_bgr
    _paste(image, face, 0, 1290)
    task = _task("city_talk")

    result = step_city_talk(task, image, _clf())

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "冒险者"
    assert result.action.y > 1200
    assert task.step_armed is True


def test_battle_reenter_clicks_full_star_when_arrow_reset():
    """打完一次选中被重置回初步探索：再进入前先点完全探索的星星，不能直接点「进入」。"""
    image = _full_page(arrow_above_full=False)
    task = _task("battle")
    task.fights_done = 1
    task.victory_counted = True

    result = step_battle(task, image, _clf())

    assert result.action is not None and result.action.kind == "click"
    assert result.action.label == "完全探索"
    assert "进入" not in (result.action.label or "")
    assert "1/3" in (result.action.message or "")
    assert task.phase is not Phase.IN_BATTLE, "这一帧只是在切选中，还没进战斗"
    assert task.victory_counted is True, "没开打就不能重置计数"


def test_battle_reenter_clicks_enter_when_arrow_above_full():
    image = _full_page(arrow_above_full=True)
    task = _task("battle")
    task.fights_done = 2
    task.victory_counted = True

    result = step_battle(task, image, _clf())

    assert result.action is not None and result.action.kind == "click"
    assert "进入" in (result.action.label or "")
    assert "2/3" in (result.action.message or "")
    assert task.phase is Phase.IN_BATTLE
    assert task.victory_counted is False


def test_battle_reenter_keeps_old_path_for_non_full_stages():
    """不是 full 节点的多打委托：老逻辑直接点进入，不看箭头。"""
    from dataclasses import replace as _replace

    specs = {spec.id: spec for spec in _SPECS.values()}
    image = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    _paste(image, specs["stage_enter_gold"].image_bgr, 700, 1500)
    task = _task("battle")
    task.recipe = _replace(task.recipe, stage_node="basic")
    task.fights_done = 1
    task.victory_counted = True

    result = step_battle(task, image, _clf())

    assert result.action is not None and result.action.kind == "click"
    assert "进入" in (result.action.label or "")
