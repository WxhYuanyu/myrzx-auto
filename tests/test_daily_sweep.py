"""高 / 中 / 低扫城，以及「换换口味」接取前查背包里的「可疑的果汁」。"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.daily_sweep import (
    SweepState,
    places_for_tier,
    recipes_in_sweep_order,
    sweep_plan_text,
)
from src.tasks.locations import LANGREN, LIANHU, LILITOS, NAN_SERAM, NAR
from src.tasks.recipes import CommissionTier, get_recipe
from src.vision.templates import templates_by_id
from src.vision.types import Scene


def _paste(by_id, template_ids: tuple[str, ...], *, height: int = 800, width: int = 1400):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = 20
    y = 20
    for template_id in template_ids:
        image = by_id[template_id].image_bgr
        canvas[y : y + image.shape[0], x : x + image.shape[1]] = image
        x += image.shape[1] + 24
    return canvas


def test_manifest_keeps_shop_bag_and_new_quest_templates(templates):
    by_id = templates_by_id(templates)
    for template_id in (
        "city_explore_label",
        "commission_change_taste",
        "item_suspicious_juice",
        "npc_strange_bat",
        "quest_log_change_taste",
        "stage_3_23_deep",
        "stage_flag_3_20",
        "stage_flag_3_23",
        "stage_flag_5_5",
        "ui_bag_back",
        "ui_bag_icon",
        "ui_bag_tab_items",
        "ui_bag_title",
        "city_shop",
        "shop_buy",
        "shop_item_juice",
        "shop_item_magic_iron",
        "shop_name_magic_iron",
        "shop_item_jade_dream",
        "shop_name_jade_dream",
        "commission_road_safe_langren",
        "npc_metaya",
        "stage_flag_5_a2",
        "stage_5_a2_basic",
        "commission_road_blocker",
        "npc_road_blocker",
        "stage_flag_7_5",
        "stage_7_5_basic",
        "commission_quake_proof",
        "nan_seram_crystal_cave",
        "stage_flag_4_7",
        "stage_flag_4_6",
        "npc_dama",
        "commission_make_medicine",
        "npc_make_medicine",
        "commission_collect_repair",
        "nan_seram_underground_ruins",
        "stage_flag_4_2",
        "stage_flag_4_1",
        "stage_flag_4_3",
        "npc_repair_worker",
        "commission_slime_invasion",
        "npc_slime_youth",
        "stage_flag_1_2",
        "stage_flag_1_4",
    ):
        assert template_id in by_id
    assert by_id["city_shop"].scales == (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1)
    for template_id, label in (
        ("shop_item_magic_iron", "魔铁矿"),
        ("shop_name_magic_iron", "魔铁矿"),
        ("shop_item_jade_dream", "翡翠之梦"),
        ("shop_name_jade_dream", "翡翠之梦"),
    ):
        spec = by_id[template_id]
        assert spec.label == label
        assert spec.role == "status"
        assert spec.scene is None
        assert spec.is_click_target is False
    # 清单里这两张标成通用 CITY。它们是 click_only，不参与页面判断。
    assert by_id["city_explore_label"].scene is None
    assert by_id["ui_bag_icon"].scene is None
    assert by_id["ui_bag_title"].scene is Scene.BAG


def test_shop_buy_targets_and_one_row_swipe():
    from src.tasks.shop_buy import SHOP_ITEMS, SHOP_SWIPE_MAX, ShopBuyTask
    from src.vision.classify import Classification

    task = ShopBuyTask()
    assert task.results == {
        "juice": "pending",
        "jade_dream": "pending",
        "magic_iron": "pending",
    }
    by_item = {item.item_id: item for item in SHOP_ITEMS}
    assert by_item["juice"].name == "可疑的果汁"
    assert by_item["juice"].confirm_id == "shop_confirm_juice"
    assert by_item["jade_dream"].name == "翡翠之梦"
    assert by_item["jade_dream"].name_id == "shop_name_jade_dream"
    assert by_item["jade_dream"].confirm_id == ""
    assert by_item["magic_iron"].name == "魔铁矿"
    assert by_item["magic_iron"].name_id == "shop_name_magic_iron"
    assert by_item["magic_iron"].confirm_id == ""
    assert SHOP_SWIPE_MAX == 48

    task._require = lambda image, template_id: None
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    result = task._plan_gold_list(
        image,
        Classification(scene=Scene.UNKNOWN, reason="测试金币清单"),
    )
    assert result.action is not None
    assert result.action.kind == "swipe"
    assert result.action.y == int(1920 * 0.70)
    assert result.action.y2 == int(1920 * 0.70) - 160
    assert "扫荡" not in (result.action.label + result.action.message)
    assert "购买全部" not in result.action.message


def test_sweep_visits_high_then_medium_then_low_by_map_number():
    high = [recipe.name for recipe in recipes_in_sweep_order(CommissionTier.HIGH)]
    assert high[:5] == ["喳喳布林入侵", "处理毒桶", "温泉治疗", "讨伐食人花", "奇怪的魔物"]
    assert high.index("奇怪的魔物") < high.index("阻碍道路的家伙")
    assert "受困的同伴" in high
    assert high.index("阻碍道路的家伙") < high.index("受困的同伴")
    medium = [recipe.name for recipe in recipes_in_sweep_order(CommissionTier.MEDIUM)]
    assert medium == ["换换口味", "冒险小队寻求支援", "制作药物"]
    low = [
        (recipe.location.name, recipe.name)
        for recipe in recipes_in_sweep_order(CommissionTier.LOW)
    ]
    assert low == [
        ("王城莉莉托斯", "史莱姆入侵"),
        ("王城莉莉托斯", "保证商路畅通"),
        ("南赛拉姆", "地震防范改造"),
        ("南赛拉姆", "收集维修材料"),
        ("南赛拉姆", "保护维修工"),
        ("南赛拉姆", "保证商路畅通"),
        ("浪人岬", "保证商路畅通"),
    ]
    text = sweep_plan_text()
    assert text.index("【高级】") < text.index("【中级】") < text.index("【低级】")
    assert "换换口味" in text
    assert "奇怪的魔物" in text
    with pytest.raises(KeyError, match="不止一条"):
        get_recipe("保证商路畅通")
    assert get_recipe("保证商路畅通", location="浪人岬").stage_label == "5-A2"
    assert get_recipe("仇恨令我成长").name == "仇恨会令我成长"


def test_change_taste_accepts_without_bag_check(templates):
    """接取前不再查背包：认到卡直接点卡接取（字段与查背包函数仍保留）。"""
    recipe = get_recipe("换换口味")
    assert recipe.steps[0] == "accept_board"
    assert "check_item" not in recipe.steps
    assert recipe.skip_pre_accept_item_check is True
    assert recipe.kind.value == "turn_in"
    assert recipe.tier is CommissionTier.MEDIUM
    assert recipe.location is LANGREN
    # 物品字段保留（别的路径/测试还会用），只是不再在接取前检查
    assert recipe.required_item_name == "可疑的果汁"
    assert recipe.required_item_template == "item_suspicious_juice"
    assert "不再打开背包" in recipe.summary

    by_id = templates_by_id(templates)
    task = DailyCommissionTask(specs=templates, recipe=recipe)
    task.item_ready = False  # 即使没查过背包，也直接接取
    frame = _paste(
        by_id,
        ("commission_center_title", "commission_change_taste"),
        height=800,
        width=1400,
    )
    result = task.plan(frame)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.match is not None
    assert result.action.match.template_id == "commission_change_taste"
    assert result.action.label != "背包"


def test_change_taste_no_longer_halts_on_missing_juice(templates):
    """取消接取前查背包后，item_ready=False 也不会以「没有所需物品」停下。"""
    by_id = templates_by_id(templates)
    board = _paste(
        by_id,
        ("commission_center_title", "commission_change_taste"),
        height=800,
        width=1400,
    )
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("换换口味"))
    task.item_ready = False
    result = task.plan(board)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label != "没有所需物品"
    assert result.status != "halt_missing"


def test_missing_card_leaves_for_next_region_during_sweep(templates):
    """扫城时列表里没有当前这条，关列表去下一站；单独 --quest 仍停止。"""
    by_id = templates_by_id(templates)
    board = _paste(by_id, ("commission_center_title",), height=800, width=1400)

    single = DailyCommissionTask(specs=templates, recipe=get_recipe("喳喳布林入侵"))
    halted = single.plan(board)
    assert halted.status == "halt_missing"
    assert halted.action is not None
    assert halted.action.kind == "halt"
    assert "没有找到「喳喳布林入侵」" in halted.message
    assert "不会改点其他委托" in halted.message

    sweep_task = DailyCommissionTask(specs=templates, recipe=get_recipe("喳喳布林入侵"))
    sweep_task.auto_sweep = True
    sweep_task.sweep = SweepState.start()
    assert sweep_task.sweep.place_id == LILITOS.id
    closed = sweep_task.plan(board)
    assert closed.status == "continue"
    assert closed.action is not None
    assert closed.action.kind == "click"
    assert closed.action.label == "返回"
    assert "换下一站" in (closed.action.message or "")
    assert sweep_task.sweep_move_next is True
    assert sweep_task.sweep.completed == 0
    assert "zhazha_bulin" in sweep_task.sweep.finished_ids

    # 列表关掉后，在协会/城里才会换下一张图。空白页足够触发这一步。
    advanced = sweep_task.plan(np.zeros((400, 400, 3), dtype=np.uint8))
    assert sweep_task.sweep.place_id == LIANHU.id
    assert sweep_task.recipe.name == "处理毒桶"
    assert sweep_task.phase is Phase.ACCEPT
    assert advanced.status in {"continue", "halt_missing"}


def test_sweep_skips_missing_crops_and_picks_other_card_here(templates):
    """莉安湖扫城：板上没有「温泉治疗」时，应跳过并点本城已有的「讨伐食人花」。缺裁切的跳过改由「冒险小队寻求支援」覆盖。"""
    by_id = templates_by_id(templates)
    board = _paste(
        by_id,
        ("commission_center_title", "commission_man_eater"),
        height=800,
        width=1400,
    )
    sweep_task = DailyCommissionTask(specs=templates, recipe=get_recipe("处理毒桶"))
    sweep_task.auto_sweep = True
    sweep_task.sweep = SweepState.start()
    sweep_task.sweep.place_id = LIANHU.id
    sweep_task.recipe = sweep_task.sweep.travel_recipe()
    picked = sweep_task.plan(board)
    assert picked.status == "continue"
    assert picked.action is not None
    assert picked.action.kind == "click"
    assert "讨伐食人花" in (picked.action.message or picked.message or "")
    assert picked.action.label != "返回"
    assert sweep_task.sweep.completed == 0
    assert sweep_task.recipe.name == "讨伐食人花"


def test_sweep_leaves_when_only_uncropped_quests_remain(templates):
    """本城只剩下缺裁切的委托时，关列表去下一站，单独 --quest 仍停止。

    借「冒险小队寻求支援」的配方，临时把它的卡当成还没裁（不动真实配方）。
    """
    by_id = templates_by_id(templates)
    board = _paste(by_id, ("commission_center_title",), height=800, width=1400)
    uncropped = dataclasses.replace(
        get_recipe("冒险小队寻求支援"),
        awaiting_crops=frozenset({"commission_adventure_squad"}),
    )

    single = DailyCommissionTask(specs=templates, recipe=uncropped)
    halted = single.plan(board)
    assert halted.status == "halt_missing"
    assert "裁切" in halted.message

    sweep_task = DailyCommissionTask(specs=templates, recipe=get_recipe("制作药物"))
    sweep_task.auto_sweep = True
    sweep_task.sweep = SweepState.start()
    sweep_task.sweep.tier = CommissionTier.MEDIUM
    sweep_task.sweep.place_id = NAR.id
    sweep_task.recipe = uncropped
    closed = sweep_task.plan(board)
    assert closed.status == "continue"
    assert closed.action is not None
    assert closed.action.kind == "click"
    assert closed.action.label == "返回"
    assert "换下一站" in (closed.action.message or "")
    assert "adventure_squad" in sweep_task.sweep.finished_ids
    assert sweep_task.sweep.completed == 0
    assert sweep_task.sweep_move_next is True


def test_sweep_leaves_association_after_missing_card(templates):
    """关列表后若还在协会里，要点「离开」去下一站，不能再把「委托」点开。"""
    by_id = templates_by_id(templates)
    board = _paste(by_id, ("commission_center_title",), height=800, width=1400)
    room = _paste(
        by_id,
        ("association_commission", "association_leave"),
        height=800,
        width=1400,
    )
    sweep_task = DailyCommissionTask(specs=templates, recipe=get_recipe("喳喳布林入侵"))
    sweep_task.auto_sweep = True
    sweep_task.sweep = SweepState.start()
    closed = sweep_task.plan(board)
    assert closed.action is not None
    assert closed.action.label == "返回"
    assert sweep_task.sweep_move_next is True

    left = sweep_task.plan(room)
    assert left.status == "continue"
    assert left.action is not None
    assert left.action.kind == "click"
    assert left.action.label == "离开"
    assert "委托" not in (left.action.label or "")
    assert "再去" in (left.action.message or "")
    assert sweep_task.sweep.place_id == LIANHU.id
    assert sweep_task.recipe.name == "处理毒桶"
    assert sweep_task.phase is Phase.ACCEPT


def test_mid_battle_unknown_keeps_waiting_for_victory(templates):
    """开场「战斗即将开始」消失后，未识别帧要继续等胜利，不能去找大地图。"""
    import time

    from src.tasks import navigation
    from src.vision.classify import classify_scene

    recipe = get_recipe("“热情”的冒险者")
    task = DailyCommissionTask(specs=templates, recipe=recipe)
    task.phase = Phase.IN_BATTLE
    task.saw_continent = True
    task.battle_started_at = time.monotonic()

    blank = np.zeros((1920, 1080, 3), dtype=np.uint8)
    clf = classify_scene(blank, templates)
    assert clf.scene is Scene.UNKNOWN
    assert navigation.step(task, blank, clf) is None

    result = task.plan(blank)
    assert result.status == "waiting_battle"
    assert result.action is not None
    assert result.action.kind == "wait"
    assert "大地图" not in (result.message or "")
    assert "阿格莱恩" not in (result.message or "")
    assert "战斗胜利" in (result.message or "")


def test_flow_recipe_mid_battle_unknown_also_waits(templates):
    """有分步流程的委托（如「处理毒桶」）在战斗中认不出画面时，同样继续等胜利。"""
    import time

    from src.tasks import navigation
    from src.vision.classify import classify_scene

    recipe = get_recipe("处理毒桶")
    task = DailyCommissionTask(specs=templates, recipe=recipe)
    task.phase = Phase.IN_BATTLE
    task.saw_continent = True
    task.battle_started_at = time.monotonic()
    if recipe.steps and "battle" in recipe.steps:
        task.step_index = recipe.steps.index("battle")

    blank = np.zeros((1920, 1080, 3), dtype=np.uint8)
    clf = classify_scene(blank, templates)
    assert clf.scene is Scene.UNKNOWN
    assert navigation.step(task, blank, clf) is None

    result = task.plan(blank)
    assert result.status == "waiting_battle"
    assert result.action is not None
    assert result.action.kind == "wait"
    assert "大地图" not in (result.message or "")
    assert "战斗胜利" in (result.message or "")


def test_fail_records_without_counting_and_never_selected_again():
    """失败不占次数、不进 done_ids，也不会再被选中。"""
    from src.tasks.daily_sweep import SweepState
    from src.tasks.recipes import get_recipe

    hot = get_recipe("温泉治疗", location="莉安湖")
    state = SweepState(
        tier=hot.tier,
        place_id="lianhu",
        allowed_ids=frozenset({"hot_spring", "poison_barrel", "man_eater"}),
    )

    state.fail(hot)

    assert "hot_spring" in state.finished_ids
    assert "hot_spring" in state.failed_ids
    assert "hot_spring" not in state.done_ids
    assert state.completed == 0, "失败不占每日次数"
    assert all(item.quest_id != "hot_spring" for item in state.candidates_here())
    assert state.travel_recipe().quest_id != "hot_spring"


# ---------- 委托板跨档记忆 ----------


def _state_at(tier, place_id, **kwargs):
    st = SweepState(tier=tier, place_id=place_id, allowed_ids=None)
    for key, value in kwargs.items():
        setattr(st, key, value)
    return st


def test_board_memory_skips_place_with_lower_stock_until_its_tier():
    """高档看过图1且板上有低/中级 → 中档跳过图1，低档直接回图1。"""
    st = _state_at(CommissionTier.HIGH, "lilitos")
    st.record_board_scan("lilitos", ["slime_invasion", "road_safe_lilitos"])

    # 高档：从图1切下一城，正常往下走
    assert st.advance_place_or_tier() is True
    assert st.place_id == "lianhu"

    # 把其余城也记为「看过、无货」，切到中档时应跳过图1
    st2 = _state_at(CommissionTier.HIGH, "lilitos")
    for pid in ("lilitos", "lianhu", "bei_seram", "nan_seram", "langren"):
        st2.record_board_scan(pid, [] if pid != "lilitos" else ["slime_invasion"])
    st2.tier = CommissionTier.MEDIUM
    st2.place_id = "lilitos"          # 中档从图1起头时
    assert st2.place_worth_visiting(CommissionTier.MEDIUM, "lilitos") is False

    # 低档：图1 记过有货 → 值得去
    assert st2.place_worth_visiting(CommissionTier.LOW, "lilitos") is True


def test_board_memory_skips_place_without_any_lower_stock():
    """图1 板上没有中/低档 → 中档、低档都跳过图1。"""
    st = _state_at(CommissionTier.HIGH, "lilitos")
    st.record_board_scan("lilitos", [])

    assert st.place_worth_visiting(CommissionTier.MEDIUM, "lilitos") is False
    assert st.place_worth_visiting(CommissionTier.LOW, "lilitos") is False
    assert "lilitos" in st.inspected_places
    assert st.spotted_by_place["lilitos"] == set()


def test_uninspected_place_is_still_visited():
    """没看过的城（高档没收录）→ 中/低档照常前往。"""
    st = _state_at(CommissionTier.HIGH, "lilitos")
    st.record_board_scan("lilitos", [])

    assert "nar" not in st.inspected_places
    assert st.place_worth_visiting(CommissionTier.MEDIUM, "nar") is True
    assert st.place_worth_visiting(CommissionTier.LOW, "nar") is True


def test_board_memory_respects_allowed_ids():
    """未勾选的低档委托不算数：不记录，也不会因此回头。"""
    st = SweepState(
        tier=CommissionTier.HIGH,
        place_id="lilitos",
        allowed_ids=frozenset({"zhazha_bulin"}),  # 只勾了高级那条
    )
    assert st.lower_tier_recipes_here() == ()

    st.record_board_scan("lilitos", [])
    assert st.place_worth_visiting(CommissionTier.LOW, "lilitos") is False


def test_advance_jumps_over_empty_place_into_next_tier():
    """本档剩下的城都没货：切档时也要跳过，直接落到记过有货那档的城。"""
    st = _state_at(CommissionTier.HIGH, "langren")   # 高档最后一城
    seen = {p.id for _, p in places_for_tier(CommissionTier.HIGH)}
    seen |= {p.id for _, p in places_for_tier(CommissionTier.MEDIUM)}
    for pid in sorted(seen):
        # 只有图1 板上有低级货，其余全是空板
        st.record_board_scan(pid, ["slime_invasion"] if pid == "lilitos" else [])

    assert st.advance_place_or_tier() is True
    assert st.tier is CommissionTier.LOW
    assert st.place_id == "lilitos"
