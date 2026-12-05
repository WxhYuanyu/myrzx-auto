"""每日委托状态机：接取、进 1-3、小孩对话、等待战斗、领奖。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src import config
from src.tasks import verbs
from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_sweep import SweepState
from src.tasks.recipes import get_recipe
from src.vision.types import Box, Match, Scene
from tests.conftest import WALKTHROUGH_ORDER


def test_full_known_path_through_bubble(screens, templates):
    task = DailyCommissionTask(specs=templates)

    world = task.plan(screens["world"])
    assert world.scene is Scene.WORLD_MAP
    assert world.status == "continue"
    assert world.action is not None
    assert world.action.kind == "click"
    assert world.action.label == "王城莉莉托斯"

    city = task.plan(screens["city_explore"])
    assert city.scene is Scene.CITY_LILITOS
    assert city.status == "continue"
    assert city.action is not None
    assert city.action.label == "协会"

    association = task.plan(screens["association"])
    assert association.scene is Scene.ASSOCIATION
    assert association.action is not None
    assert association.action.kind == "halt"
    assert association.action.label == "已到协会"
    assert association.action.label != "离开"
    assert association.action.label != "接收"
    assert association.action.x is None

    listing = task.plan(screens["commission"])
    assert listing.scene is Scene.COMMISSION_LIST
    assert listing.status == "continue"
    assert listing.action is not None
    assert listing.action.label == "喳喳布林入侵"
    assert listing.action.kind == "click"
    assert task.phase is Phase.ACCEPT

    detail = task.plan(screens["quest_detail"])
    assert detail.scene is Scene.QUEST_DETAIL
    assert detail.status == "continue"
    assert detail.action is not None
    assert detail.action.label == "接收"
    assert task.phase is Phase.GO_STAGE

    city_after = task.plan(screens["city_explore"])
    assert city_after.scene is Scene.CITY_LILITOS
    assert city_after.status == "continue"
    assert city_after.action is not None
    assert city_after.action.label == "探险"

    stage_map = task.plan(screens["stage_map"])
    assert stage_map.scene is Scene.STAGE_MAP
    assert stage_map.status == "continue"
    assert stage_map.action is not None
    assert stage_map.action.label == "1-3"

    no_bubble = task.plan(screens["stage_1_3"])
    assert no_bubble.scene is Scene.STAGE_1_3
    assert no_bubble.status == "halt_need_next_screen"
    assert no_bubble.action is not None
    assert no_bubble.action.kind == "halt"
    assert "气泡" in no_bubble.message or "小孩" in no_bubble.message
    assert "初步探索" in no_bubble.message
    assert "进入" in no_bubble.message
    assert not task.awaiting_enter

    bubble = screens["explore_bubble"]
    title = task.by_id["stage_1_3_title"].image_bgr
    titled = np.zeros(
        (
            bubble.shape[0] + title.shape[0] + 24,
            max(bubble.shape[1], title.shape[1]) + 16,
            3,
        ),
        dtype=np.uint8,
    )
    titled[8 : 8 + title.shape[0], 8 : 8 + title.shape[1]] = title
    y = title.shape[0] + 16
    titled[y : y + bubble.shape[0], 8 : 8 + bubble.shape[1]] = bubble
    with_bubble = task.plan(titled)
    assert with_bubble.scene is Scene.STAGE_1_3
    assert with_bubble.action is not None
    assert with_bubble.action.kind == "click"
    assert with_bubble.action.label == "初步探索"
    assert task.awaiting_enter
    assert with_bubble.status == "halt_need_next_screen"
    assert "进入" in with_bubble.message


def test_after_node_click_plans_enter_then_waits_for_battle(screens, templates):
    task = DailyCommissionTask(specs=templates)
    task.phase = Phase.GO_STAGE
    task.awaiting_enter = True
    result = task.plan(screens["stage_1_3"])
    assert result.scene is Scene.STAGE_1_3
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "进入"
    assert result.status == "continue"
    assert task.phase is Phase.IN_BATTLE
    assert result.action.message is not None
    assert "扫荡" in result.action.message
    assert "战斗" in result.action.message or "进入" in result.action.message


def test_unknown_image_halts_before_accept(templates):
    task = DailyCommissionTask(specs=templates)
    blank = np.zeros((400, 400, 3), dtype=np.uint8)
    result = task.plan(blank)
    assert result.scene is Scene.UNKNOWN
    assert result.status == "halt_missing"
    assert result.action is not None
    assert result.action.kind == "halt"
    assert result.action.x is None
    assert "回程" in result.message
    assert "扫荡" in result.message


def test_unknown_image_is_skipped_after_accept(templates):
    task = DailyCommissionTask(specs=templates)
    task.phase = Phase.GO_STAGE
    blank = np.zeros((400, 400, 3), dtype=np.uint8)
    result = task.plan(blank)
    assert result.scene is Scene.UNKNOWN
    assert result.status == "skip_unknown"
    assert result.action is not None
    assert result.action.kind != "click"


def test_south_world_map_plans_swipe(walkthrough, templates):
    task = DailyCommissionTask(specs=templates)
    result = task.plan(walkthrough["wt_world_south"])
    assert result.scene is Scene.WORLD_MAP
    assert result.action is not None
    assert result.action.kind == "swipe"
    assert result.action.x2 == result.action.x
    assert result.action.y2 is not None and result.action.y is not None
    assert result.action.y2 > result.action.y
    assert result.status == "continue"


def test_battle_plans_wait_without_click(walkthrough, templates):
    task = DailyCommissionTask(specs=templates)
    task.phase = Phase.IN_BATTLE
    result = task.plan(walkthrough["wt_battle"])
    assert result.scene is Scene.BATTLE
    assert result.status == "waiting_battle"
    assert result.action is not None
    assert result.action.kind == "wait"
    assert result.action.kind != "click"


def test_walkthrough_full_path(walkthrough, templates):
    """按实走 22 帧走完整条「喳喳布林入侵」路径，不臆造点击。"""
    task = DailyCommissionTask(specs=templates)
    results = []
    phases = {}
    for name in WALKTHROUGH_ORDER:
        results.append((name, task.plan(walkthrough[name])))
        phases[name] = task.phase

    by_name = {name: result for name, result in results}

    south = by_name["wt_world_south"]
    assert south.action is not None and south.action.kind == "swipe"

    lilitos = by_name["wt_world_lilitos"]
    assert lilitos.action is not None
    assert lilitos.action.kind == "click"
    assert lilitos.action.label == "王城莉莉托斯"

    assert by_name["wt_city"].action is not None
    assert by_name["wt_city"].action.label == "协会"
    arrived = by_name["wt_association"]
    assert arrived.action is not None
    assert arrived.action.kind == "halt"
    assert arrived.action.label == "已到协会"
    assert arrived.action.label != "离开"
    assert arrived.action.label != "接收"
    assert arrived.action.x is None
    assert by_name["wt_commission_list"].action.label == "喳喳布林入侵"

    accept = by_name["wt_quest_detail"]
    assert accept.action is not None
    assert accept.action.label == "接收"
    assert task.phase is not Phase.ACCEPT

    for key in ("wt_after_accept_toast", "wt_after_accept", "wt_list_after_accept"):
        action = by_name[key].action
        assert action is not None
        assert action.kind == "click"
        assert action.label == "返回"
        assert action.delay_sec is not None and action.delay_sec > 0

    leave = by_name["wt_association_leave"]
    assert leave.action is not None
    assert leave.action.label == "离开"
    assert leave.action.delay_sec is not None

    assert by_name["wt_city_explore"].action.label == "探险"
    assert by_name["wt_stage_map"].action.label == "1-3"

    npc = by_name["wt_stage_1_3_npc"]
    assert npc.action is not None
    assert npc.action.kind == "click"
    assert npc.action.label == "小孩"
    assert npc.action.x is not None and npc.action.x < 200
    assert npc.action.y is not None and 1380 < npc.action.y < 1540
    assert phases["wt_stage_1_3_npc"] in {Phase.IN_BATTLE, Phase.CLAIM}

    skip = by_name["wt_story_dialog"]
    assert skip.action is not None
    assert skip.action.label == "跳过剧情"
    assert skip.action.y is not None and skip.action.y < 150

    battle = by_name["wt_battle"]
    assert battle.status == "waiting_battle"
    assert battle.action is not None
    assert battle.action.kind == "wait"

    victory = by_name["wt_victory"]
    assert victory.action is not None
    assert victory.action.kind == "click"
    assert victory.action.label == "触摸继续"
    # 中部或「触摸继续」本身，不应点到屏幕底部技能栏。
    assert victory.action.y is not None and 900 < victory.action.y < 1500

    post = by_name["wt_post_story"]
    assert post.action is not None
    assert post.action.label == "跳过剧情"

    scroll = by_name["wt_stage_quest_done"]
    assert scroll.action is not None
    assert scroll.action.kind == "click"
    assert "卷轴" in scroll.action.label or "勾" in scroll.action.label
    assert scroll.action.x is not None and 780 < scroll.action.x < 930
    assert scroll.action.y is not None and 170 < scroll.action.y < 260

    row = by_name["wt_quest_log"]
    assert row.action is not None
    assert row.action.label == "喳喳布林入侵"
    # 点标题行，不要点右侧印章。
    assert row.action.x is not None and row.action.x < 600

    finish = by_name["wt_quest_finish"]
    assert finish.action is not None
    assert finish.action.label == "完成"
    assert finish.action.y is not None
    assert 1200 < finish.action.y < 1400
    assert finish.action.y < 1600

    loot = by_name["wt_loot"]
    assert loot.action is not None
    assert loot.action.kind == "click"
    assert loot.action.label == "触摸继续"

    done = by_name["wt_quest_log_done"]
    assert done.status == "done"
    assert done.action is not None
    assert done.action.kind == "halt"
    assert task.phase is Phase.DONE

    # 全程不应点「扫荡」，也不应在战斗帧里点击。
    for name, result in results:
        if result.action is not None:
            assert "扫荡" not in (result.action.label or "")
        if name == "wt_battle":
            assert result.action is None or result.action.kind != "click"


# ---------- 委托卡标题核对（防把别的委托当成本条） ----------


class _CardOcr:
    """假的 OCR：只实现核对标题用的 read_text，并记录裁到了多大一块。"""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.crops: list[tuple[int, int]] = []

    def read_text(self, image_bgr):
        self.crops.append(image_bgr.shape[:2])
        return [(text, 0.98) for text in self.lines]

    def find_text(self, image_bgr, text):
        # 寻路帧可能问地名，这里只记录不推理（等价于「没读到」）
        return []


def _stub_task(ocr, card_id="commission_zhazha_bulin", label="喳喳布林入侵", score=0.782):
    match = Match(card_id, label, None, "click_only", Box(60, 700, 300, 60), score, 2.2)
    return SimpleNamespace(
        ocr=ocr,
        by_id={card_id: SimpleNamespace(label=label)},
        recipe=SimpleNamespace(card_template=card_id, name=label),
        _require=lambda image, template_id: match,
    )


def test_card_title_guard_blocks_other_commission():
    """step-0008 那种：喳喳卡 0.782 命中，但同位置实际是「保证商路畅通」→ 不点。"""
    ocr = _CardOcr(["保证商路畅通"])
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)

    assert verbs.match_commission_card(_stub_task(ocr), image, "commission_zhazha_bulin") is None
    # 只裁这一张卡的小框，不做整屏 OCR
    assert len(ocr.crops) == 1
    height, width = ocr.crops[0]
    assert height < 200 and width < 400


def test_card_title_guard_allows_truncated_eager_title():
    """热情那张：OCR 只读出截断且没有引号的「热情的冒险」→ 放行。"""
    assert verbs.card_title_matches("“热情”的冒险者", "热情的冒险") is True
    assert verbs.card_title_matches("喳喳布林入侵", "保证商路畅通") is False

    ocr = _CardOcr(["热情的冒险"])
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    task = _stub_task(ocr, card_id="commission_eager_adventurer", label="“热情”的冒险者", score=0.9)
    assert verbs.match_commission_card(task, image, "commission_eager_adventurer") is not None


def test_card_title_guard_without_ocr_keeps_template_hit():
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    task = _stub_task(None)
    assert verbs.match_commission_card(task, image, "commission_zhazha_bulin") is not None


def test_zhazha_card_threshold_is_085():
    manifest = json.loads(Path(config.TEMPLATE_MANIFEST).read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in manifest["templates"]}
    assert rows["commission_zhazha_bulin"].get("threshold") == 0.85
    # 别的卡阈值不动
    assert rows["commission_eager_adventurer"].get("threshold") == 0.82


def test_normal_frames_do_not_run_ocr(screens, templates):
    """城区等普通帧：不许跑 OCR（只靠模板）。"""
    ocr = _CardOcr(["不该被读到"])
    task = DailyCommissionTask(specs=templates, ocr=ocr)

    task.plan(screens["city_explore"])

    assert ocr.crops == [], "普通帧不该裁图跑 OCR"


# ---------- 扫城：单条失败 → 记失败 → 换下一条继续 ----------


def _sweep_task(quest: str = "hot_spring", allowed: set[str] | None = None):
    recipe = get_recipe("温泉治疗", location="莉安湖")
    task = DailyCommissionTask(specs=[], recipe=recipe)
    task.sweep = SweepState(
        tier=recipe.tier,
        place_id="lianhu",
        allowed_ids=frozenset(allowed or {"hot_spring", "poison_barrel", "man_eater"}),
    )
    return task


def _halt(scene=Scene.UNKNOWN) -> StepResult:
    return StepResult(
        scene=scene,
        reason="测试失败",
        matches=[],
        action=PlannedAction(kind="halt", label="未找到小孩", message="找不到小孩"),
        status="halt_missing",
        message="找不到小孩",
    )


def test_sweep_halt_mid_quest_marks_failed_and_switches_to_next(templates):
    """地区图上失败：记失败、换同城下一条，交给现有导航点「回程」退回。"""
    import cv2
    from pathlib import Path

    task = DailyCommissionTask(
        specs=templates, recipe=get_recipe("温泉治疗", location="莉安湖")
    )
    task.sweep = SweepState(
        tier=task.recipe.tier,
        place_id="lianhu",
        allowed_ids=frozenset({"hot_spring", "poison_barrel", "man_eater"}),
    )
    task.phase = Phase.GO_STAGE
    image = cv2.imread(str(Path("tests/fixtures/lianhu_region_1080.png")))
    assert image is not None

    step = task._maybe_skip_failed_sweep_quest(image, _halt())

    assert "hot_spring" in task.sweep.failed_ids
    assert "hot_spring" in task.sweep.finished_ids
    assert task.sweep.completed == 0, "失败不占次数"
    assert task.recipe.quest_id != "hot_spring", "应换到下一条"
    assert task.phase is Phase.ACCEPT
    assert step.status != "halt_missing", "不能整轮停下"
    assert step.action is not None and step.action.kind == "click"
    assert "失败" in (step.message or "")


def test_sweep_recover_from_stuck_switches_to_next():
    task = _sweep_task()
    task.phase = Phase.GO_STAGE

    assert task.recover_from_stuck() is True
    assert "hot_spring" in task.sweep.failed_ids
    assert task.recipe.quest_id != "hot_spring"
    assert task.phase is Phase.ACCEPT


def test_sweep_halt_during_accept_still_stops():
    """接取/寻路阶段自己 halt：整轮停住，不能跳过。"""
    task = _sweep_task()
    task.phase = Phase.ACCEPT

    step = task._maybe_skip_failed_sweep_quest(np.zeros((1920, 1080, 3), dtype=np.uint8), _halt())

    assert step.status == "halt_missing"
    assert task.sweep.failed_ids == set()
    assert task.recipe.quest_id == "hot_spring"


def test_sweep_halt_in_battle_still_stops():
    """战斗里卡住没有安全撤出按钮：整轮停住。"""
    task = _sweep_task()
    task.phase = Phase.IN_BATTLE

    step = task._maybe_skip_failed_sweep_quest(np.zeros((1920, 1080, 3), dtype=np.uint8), _halt())

    assert step.status == "halt_missing"
    assert task.sweep.failed_ids == set()
    assert task.recover_from_stuck() is False


def test_non_sweep_halt_behaves_as_before():
    task = DailyCommissionTask(specs=[], recipe=get_recipe("温泉治疗", location="莉安湖"))
    task.phase = Phase.GO_STAGE

    step = task._maybe_skip_failed_sweep_quest(np.zeros((1920, 1080, 3), dtype=np.uint8), _halt())

    assert step.status == "halt_missing"


def _need_next_screen() -> StepResult:
    return StepResult(
        scene=Scene.UNKNOWN,
        reason="还没看到带气泡的小孩",
        matches=[],
        action=PlannedAction(kind="halt", label="等下一屏", message="还没看到带任务气泡的小孩"),
        status="halt_need_next_screen",
        message="还没看到带任务气泡的小孩",
    )


def test_sweep_halt_need_next_screen_marks_failed_and_continues(templates):
    """halt_need_next_screen（缺小孩/气泡）也要算单条失败并换下一条。"""
    import cv2
    from pathlib import Path

    task = DailyCommissionTask(
        specs=templates, recipe=get_recipe("温泉治疗", location="莉安湖")
    )
    task.sweep = SweepState(
        tier=task.recipe.tier,
        place_id="lianhu",
        allowed_ids=frozenset({"hot_spring", "poison_barrel", "man_eater"}),
    )
    task.phase = Phase.GO_STAGE
    image = cv2.imread(str(Path("tests/fixtures/lianhu_region_1080.png")))
    assert image is not None

    step = task._maybe_skip_failed_sweep_quest(image, _need_next_screen())

    assert "hot_spring" in task.sweep.failed_ids
    assert "hot_spring" in task.sweep.finished_ids
    assert task.sweep.completed == 0
    assert task.recipe.quest_id != "hot_spring"
    assert task.sweep.place_id == "lianhu", "本城还有候选，应该留在本城"
    assert task.phase is Phase.ACCEPT
    assert step.status != "halt_need_next_screen"
    assert step.action is not None and step.action.kind == "click"


def test_sweep_fail_without_local_candidates_advances_place(templates):
    """本城没有别的候选：切到下一城继续，不要整轮停下。"""
    import cv2
    from pathlib import Path

    task = DailyCommissionTask(
        specs=templates, recipe=get_recipe("喳喳布林入侵", location="王城莉莉托斯")
    )
    task.sweep = SweepState(
        tier=task.recipe.tier,
        place_id="lilitos",
        allowed_ids=frozenset({"zhazha_bulin", "hot_spring", "poison_barrel", "man_eater"}),
    )
    task.phase = Phase.GO_STAGE
    image = cv2.imread(str(Path("tests/fixtures/lianhu_region_1080.png")))
    assert image is not None

    step = task._maybe_skip_failed_sweep_quest(image, _need_next_screen())

    assert "zhazha_bulin" in task.sweep.failed_ids
    assert task.sweep.place_id != "lilitos", "本城没候选，应切下一城"
    assert task.recipe.quest_id in {"hot_spring", "poison_barrel", "man_eater"} or (
        task.recipe.location is not None and task.recipe.location.id == task.sweep.place_id
    )
    assert task.phase is Phase.ACCEPT
    assert step.status != "halt_need_next_screen"


def test_reset_quest_state_clears_only_this_quest():
    """切下一条时清掉本条运行状态，别动扫城/刷新视角的字段。"""
    task = _sweep_task()
    task.phase = Phase.GO_STAGE
    task.step_index = 5
    task.step_armed = True
    task.node_selected = True
    task.fights_done = 2
    task.battle_started_at = 123.0
    task.victory_counted = True
    task.loot_claimed = True
    task.loot_kind = "battle"
    task.talked_to_own_npc = True
    task.closing_skip_done = True
    task.awaiting_enter = True
    task.receive_clicks = 3
    task._find_4_21_swipes = 2
    # 跨条字段
    task.auto_sweep = True
    task.refresh_view_place = task.recipe.location
    task.refresh_view_explored = True

    task._reset_quest_state()

    assert task.step_index == 0 and task.step_armed is False and task.node_selected is False
    assert task.fights_done == 0
    assert task.battle_started_at is None
    assert task.victory_counted is False
    assert task.loot_claimed is False
    assert task.loot_kind is None
    assert task.talked_to_own_npc is False
    assert task.closing_skip_done is False
    assert task.awaiting_enter is False
    assert task.receive_clicks == 0
    assert task._find_4_21_swipes == 0

    assert task.auto_sweep is True
    assert task.sweep is not None
    assert task.refresh_view_place is task.recipe.location
    assert task.refresh_view_explored is True


def test_sweep_switch_recipe_resets_battle_progress():
    """切下一条后不会带着上一条的战斗进度（fights_done 等）。"""
    task = _sweep_task()
    task.phase = Phase.GO_STAGE
    task.fights_done = 2
    task.victory_counted = True
    task.loot_claimed = True

    assert task._record_sweep_failure() is True

    assert task.recipe.quest_id != "hot_spring"
    assert task.fights_done == 0
    assert task.victory_counted is False
    assert task.loot_claimed is False
