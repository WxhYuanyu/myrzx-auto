"""桌面 UI 的业务逻辑：清单、勾选过滤、暂停、状态过渡。不连模拟器。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

import numpy as np

from src.interaction import DryRunClicker
from src.live import run_live
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_sweep import SweepState, first_recipe_for_sweep, recipes_in_sweep_order
from src.tasks.locations import LANGREN, LILITOS, NAN_SERAM
from src.tasks.recipes import ALL_RECIPES, CommissionTier, get_recipe
from src.ui.catalog import (
    PUDDING_TICKET_TASK_ID,
    all_catalog_items,
    SHOP_TASK_ID,
    WEEKLY_CRYSTAL_MINE,
    WEEKLY_FOREST_CASTLE,
    commission_groups,
    display_place,
    pending_commission_names,
    runnable_commissions,
    shop_item,
)
from src.ui.preferences import load_preferences, save_preferences
from src.ui.game_status import (
    OFFLINE_HINT,
    GameStatus,
    online_status_for_tests,
    probe_emulator_online,
)
from src.ui.session import (
    WEEKLY_NOT_READY,
    SHANGHAI,
    StepOutcome,
    TaskExecutor,
    TaskStatus,
    UiSession,
    sweep_outcome_from_live,
)
from src.vision.types import Scene


class FakeExecutor(TaskExecutor):
    def __init__(self) -> None:
        self.shop_calls = 0
        self.sweep_calls: list[frozenset[str]] = []
        self.claim_calls = 0
        self.weekly_castle_calls = 0
        self.weekly_castle_outcome = StepOutcome(status="done", message="林中古堡已打完。")
        self.crystal_mine_calls = 0
        self.crystal_mine_outcome = StepOutcome(status="done", message="矿坑 7 层打完。")
        self.challenge_calls: list[str] = []
        self.challenge_outcome = StepOutcome(status="done", message="挑战赛打完。")
        self.egg_hatch_calls = 0
        self.pudding_calls = 0
        self.pudding_outcome = StepOutcome(status="done", message="布丁挑战券前 4 行已处理。")
        self.sweep_2_11_3_calls: list[int] = []
        self.sweep_2_11_3_outcome = StepOutcome(status="done", message="已扫荡 2-11-3 10/10 次。")
        self.shop_outcome = StepOutcome(status="done", message="金币商店购买完成。")
        self.sweep_outcome = StepOutcome(status="done", message="扫城结束。")
        self.claim_outcome = StepOutcome(status="done", message="已经领到奖励。")
        self.stop_during: str | None = None

    def run_shop(self, should_stop):
        self.shop_calls += 1
        if self.stop_during == "shop" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.shop_outcome

    def run_sweep(self, allowed_ids, should_stop):
        self.sweep_calls.append(frozenset(allowed_ids))
        if self.stop_during == "sweep" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.sweep_outcome

    def run_claim(self, should_stop):
        self.claim_calls += 1
        if self.stop_during == "claim" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.claim_outcome

    def run_weekly_castle(self, should_stop):
        self.weekly_castle_calls += 1
        if self.stop_during == "weekly_castle" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.weekly_castle_outcome

    def run_weekly_crystal_mine(self, should_stop):
        self.crystal_mine_calls += 1
        if self.stop_during == "weekly_crystal_mine" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.crystal_mine_outcome

    def run_weekly_challenge(self, city, should_stop):
        self.challenge_calls.append(city)
        if self.stop_during == "weekly_challenge" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.challenge_outcome

    def run_egg_hatch(self, should_stop):
        self.egg_hatch_calls += 1
        if self.stop_during == "egg_hatch" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return StepOutcome(status="done", message="自助孵蛋结束。")

    def run_pudding_ticket(self, should_stop):
        self.pudding_calls += 1
        if self.stop_during == "pudding" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.pudding_outcome

    def run_sweep_2_11_3(self, count, should_stop):
        self.sweep_2_11_3_calls.append(count)
        if self.stop_during == "sweep_2_11_3" or should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return self.sweep_2_11_3_outcome


def _online_probe() -> GameStatus:
    return online_status_for_tests(online=True)


def _offline_probe() -> GameStatus:
    return online_status_for_tests(online=False)


def _session(
    tmp_path: Path,
    executor: FakeExecutor | None = None,
    *,
    status_probe=None,
) -> UiSession:
    return UiSession(
        preferences_path=tmp_path / "ui_preferences.json",
        executor=executor or FakeExecutor(),
        clock=lambda: datetime(2026, 11, 20, 17, 0, tzinfo=SHANGHAI),
        status_probe=status_probe or _online_probe,
    )


def test_catalog_groups_and_same_name_split():
    groups = {label: items for label, items in commission_groups()}
    assert list(groups) == ["高级", "中级", "低级"]
    high_names = [item.name for item in groups["高级"]]
    mid_names = [item.name for item in groups["中级"]]
    low_names = [item.name for item in groups["低级"]]
    assert "喳喳布林入侵" in high_names
    assert "受困的同伴" in high_names
    assert "换换口味" in mid_names
    assert "制作药物" in mid_names
    road = [item for item in groups["低级"] if item.name == "保证商路畅通"]
    assert len(road) == 3, "三条同名委托按地点拆开"
    places = [item.place for item in road]
    assert places == ["王城莉莉托斯", "南赛拉姆", "浪人岬"]
    # 同档内按图号：王城（图1）先于南赛拉姆（图4），再先于浪人岬（图5）
    low_place_order = [item.place for item in groups["低级"]]
    assert low_place_order.index("王城莉莉托斯") < low_place_order.index("南赛拉姆")
    assert low_place_order.index("南赛拉姆") < low_place_order.index("浪人岬")
    assert {item.task_id for item in road} == {
        "road_safe_lilitos",
        "road_safe_nan_seram",
        "road_safe_langren",
    }


def test_adventure_squad_is_listed_now_that_cards_exist():
    """标题卡补齐、流程前半段接上后，这条不再是待办。"""
    names = {item.name for item in runnable_commissions()}
    assert "冒险小队寻求支援" in names
    assert "冒险小队寻求支援" not in pending_commission_names()
    assert any(recipe.flow == "narben_type1" and recipe.name == "冒险小队寻求支援" for recipe in ALL_RECIPES)


def test_place_name_is_langren_cape():
    langren = get_recipe("保证商路畅通", location="浪人岬")
    taste = get_recipe("换换口味")
    assert langren.location is LANGREN
    assert LANGREN.name == "浪人岬"
    assert display_place(langren) == "浪人岬"
    assert display_place(taste) == "浪人岬"
    lilitos = get_recipe("喳喳布林入侵")
    assert lilitos.location is LILITOS
    assert display_place(lilitos) == "王城莉莉托斯"
    nan = get_recipe("保证商路畅通", location="南赛拉姆")
    assert nan.location is NAN_SERAM


def test_shop_lists_existing_gold_items_only():
    shop = shop_item()
    assert shop.goods == ("可疑的果汁", "翡翠之梦", "魔铁矿")
    assert "氪金" in shop.note
    assert "氛金" not in shop.note


def test_allow_list_filters_candidates(tmp_path: Path):
    allowed = frozenset({"zhazha_bulin", "road_safe_langren"})
    high = recipes_in_sweep_order(CommissionTier.HIGH, allowed_ids=allowed)
    mid = recipes_in_sweep_order(CommissionTier.MEDIUM, allowed_ids=allowed)
    low = recipes_in_sweep_order(CommissionTier.LOW, allowed_ids=allowed)
    assert [recipe.quest_id for recipe in high] == ["zhazha_bulin"]
    assert mid == ()
    assert [recipe.quest_id for recipe in low] == ["road_safe_langren"]

    state = SweepState.start(allowed_ids=allowed)
    assert state.allowed_ids == allowed
    assert state.place_id == LILITOS.id
    here = state.candidates_here()
    assert [recipe.quest_id for recipe in here] == ["zhazha_bulin"]
    # 没勾的高级委托即使同城也不在候选里，协会板上出现也不会接。
    assert all(recipe.quest_id == "zhazha_bulin" for recipe in here)

    # 勾了但今天没刷出来：跳过这一站，不算失败，不占次数。
    assert state.advance_place_or_tier() is True
    assert state.completed == 0
    # 下一站应直接去浪人岬那条，不必把没勾选的城都走一遍。
    while state.place_id != LANGREN.id:
        assert state.advance_place_or_tier()
    assert [recipe.quest_id for recipe in state.candidates_here()] == ["road_safe_langren"]


def test_cli_live_sweep_ignores_ui_checkboxes(tmp_path: Path):
    """命令行 --live 不经 UI，必须仍扫全部已收录委托。"""
    session = _session(tmp_path)
    # 界面上只勾一条，也不能影响 SweepState.start() 的默认行为。
    for item in runnable_commissions():
        session.set_checked(item.quest_id, item.quest_id == "zhazha_bulin")
    session.set_checked(SHOP_TASK_ID, False)

    cli = SweepState.start()
    assert cli.allowed_ids is None
    all_high = recipes_in_sweep_order(CommissionTier.HIGH)
    assert len(all_high) >= 2
    assert {recipe.quest_id for recipe in cli.candidates_here()} == {
        recipe.quest_id for recipe in all_high if recipe.location and recipe.location.id == cli.place_id
    }
    # first_recipe 不带过滤时仍是高级第一条。
    assert first_recipe_for_sweep().quest_id == all_high[0].quest_id


def test_pause_hook_stops_before_next_click():
    from tests.test_live import ScriptedTask

    clicks = [
        StepResult(
            scene=Scene.ASSOCIATION,
            reason="",
            action=PlannedAction(kind="click", label="委托", x=100, y=200),
            status="continue",
        )
        for _ in range(5)
    ]
    task = ScriptedTask(clicks)
    clicker = DryRunClicker()
    seen = {"steps": 0}

    def should_stop() -> bool:
        # 点过一次之后立刻暂停，不要把后面的点击做完。
        return len(clicker.history) >= 1

    result = run_live(
        task,
        lambda: np.zeros((8, 8, 3), dtype=np.uint8),
        clicker,
        sleep=lambda _s: None,
        timeout_sec=5,
        should_stop=should_stop,
    )
    assert result.status == "paused"
    assert result.message == "已暂停。"
    assert clicker.history == [(100, 200)]


def test_pause_hook_stops_during_battle_wait_without_clicking():
    from tests.test_live import StickyTask

    task = StickyTask(
        StepResult(
            scene=Scene.BATTLE,
            reason="",
            action=PlannedAction(kind="wait", label="等待战斗"),
            status="waiting_battle",
            message="战斗中，继续等待战斗胜利。",
        )
    )
    clicker = DryRunClicker()
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    result = run_live(
        task,
        lambda: np.zeros((8, 8, 3), dtype=np.uint8),
        clicker,
        sleep=lambda _s: None,
        timeout_sec=5,
        should_stop=should_stop,
    )
    assert result.status == "paused"
    assert clicker.history == []


def test_work_done_is_claim_then_claim_success_is_done(tmp_path: Path):
    session = _session(tmp_path)
    session.mark_work_done("zhazha_bulin")
    assert session.task_status["zhazha_bulin"] is TaskStatus.CLAIM
    assert session.task_status["zhazha_bulin"].label == "待领取"
    assert session.commissions_done_count() == 1
    snapshot = session.snapshot()
    assert snapshot["commission_done"] == 1
    session.mark_claimed(["zhazha_bulin"])
    assert session.task_status["zhazha_bulin"] is TaskStatus.DONE
    assert session.task_status["zhazha_bulin"].label == "已完成"

    # 购买商品没有领奖步骤，做完就是已完成。
    session.mark_work_done(SHOP_TASK_ID)
    assert session.task_status[SHOP_TASK_ID] is TaskStatus.DONE


def test_start_claims_after_sweep_when_pending(tmp_path: Path):
    executor = FakeExecutor()
    executor.sweep_outcome = StepOutcome(
        status="done",
        message="已做完 1 条。",
        completed_ids=("zhazha_bulin",),
        absent_ids=("hot_spring",),
    )
    session = _session(tmp_path, executor)
    for recipe in runnable_commissions():
        session.set_checked(recipe.quest_id, recipe.quest_id in {"zhazha_bulin", "hot_spring"})
    session.set_checked(SHOP_TASK_ID, False)
    session.set_checked(WEEKLY_CRYSTAL_MINE, False)
    session.set_checked(WEEKLY_FOREST_CASTLE, False)
    session.start(background=False)
    assert executor.shop_calls == 0
    assert executor.sweep_calls and "zhazha_bulin" in executor.sweep_calls[0]
    assert "hot_spring" in executor.sweep_calls[0]
    assert executor.claim_calls == 1
    assert session.task_status["zhazha_bulin"] is TaskStatus.DONE
    # 今日未出现不用失败红。
    assert session.task_status["hot_spring"] is TaskStatus.ABSENT
    assert session.task_status["hot_spring"].label == "今日未出现"


def test_unchecked_not_in_sweep_allow_list(tmp_path: Path):
    executor = FakeExecutor()
    session = _session(tmp_path, executor)
    session.set_checked("zhazha_bulin", True)
    session.set_checked("poison_barrel", False)
    session.set_checked(SHOP_TASK_ID, False)
    session.set_checked(WEEKLY_CRYSTAL_MINE, False)
    session.set_checked(WEEKLY_FOREST_CASTLE, False)
    for recipe in runnable_commissions():
        if recipe.quest_id not in {"zhazha_bulin"}:
            session.set_checked(recipe.quest_id, False)
    session.start(background=False)
    assert executor.sweep_calls
    allowed = executor.sweep_calls[0]
    assert allowed == frozenset({"zhazha_bulin"})


def test_weekly_castle_runs_and_unimplemented_weekly_still_skipped(tmp_path: Path):
    executor = FakeExecutor()
    session = _session(tmp_path, executor)
    for recipe in runnable_commissions():
        session.set_checked(recipe.quest_id, False)
    session.set_checked(SHOP_TASK_ID, True)
    session.set_checked(WEEKLY_CRYSTAL_MINE, True)
    session.set_checked(WEEKLY_FOREST_CASTLE, True)
    session.start(background=False)
    assert executor.shop_calls == 1
    # 两条周常都已接入：勾了就真跑。
    assert executor.weekly_castle_calls == 1
    assert executor.crystal_mine_calls == 1
    assert executor.sweep_calls == []
    # 周常没有领奖步骤：干完直接「已完成」，不受本轮有没有勾委托影响
    assert session.task_status[WEEKLY_CRYSTAL_MINE] is TaskStatus.DONE
    assert session.task_status[WEEKLY_FOREST_CASTLE] is TaskStatus.DONE
    assert session.task_status[SHOP_TASK_ID] is TaskStatus.DONE


def test_shop_failure_skips_and_continues(tmp_path: Path):
    executor = FakeExecutor()
    executor.shop_outcome = StepOutcome(status="failed", message="商店失败。")
    executor.sweep_outcome = StepOutcome(
        status="done",
        completed_ids=("zhazha_bulin",),
    )
    session = _session(tmp_path, executor)
    for recipe in runnable_commissions():
        session.set_checked(recipe.quest_id, recipe.quest_id == "zhazha_bulin")
    session.set_checked(SHOP_TASK_ID, True)
    session.set_checked(WEEKLY_CRYSTAL_MINE, False)
    session.set_checked(WEEKLY_FOREST_CASTLE, False)
    session.start(background=False)
    assert session.task_status[SHOP_TASK_ID] is TaskStatus.FAILED
    assert executor.sweep_calls
    assert session.task_status["zhazha_bulin"] is TaskStatus.DONE


def test_preferences_roundtrip(tmp_path: Path):
    path = tmp_path / "ui_preferences.json"
    session = UiSession(
        preferences_path=path,
        executor=FakeExecutor(),
        status_probe=_online_probe,
    )
    session.set_checked("zhazha_bulin", False)
    saved = load_preferences(path)
    assert "zhazha_bulin" not in saved["checked"]
    assert SHOP_TASK_ID in saved["checked"]
    again = UiSession(
        preferences_path=path,
        executor=FakeExecutor(),
        status_probe=_online_probe,
    )
    assert again.is_checked("zhazha_bulin") is False
    assert again.is_checked(SHOP_TASK_ID) is True
    assert path.is_file()
    assert ".venv" not in str(path)


def test_snapshot_date_and_hint(tmp_path: Path):
    session = _session(tmp_path)
    snap = session.snapshot()
    assert snap["date"] == "2026年11月20日 星期五"
    assert snap["hint"] == "只执行已勾选的任务"
    assert snap["run_status_label"] == "待机"
    assert "冒险小队寻求支援" in str(snap), "标题卡补齐后这条已经上架"
    # 三条同名委托都在，按地点拆开。
    low = next(group for group in snap["groups"] if group["tier"] == "低级")
    road = [item for item in low["items"] if item["name"] == "保证商路畅通"]
    assert [item["place"] for item in road] == ["王城莉莉托斯", "南赛拉姆", "浪人岬"]


def test_sample_logs_are_marked(tmp_path: Path):
    session = _session(tmp_path)
    session.add_log("购买商品", "已完成", "这不是真实运行结果。", sample=True)
    rows = session.snapshot()["logs"]
    assert rows[0]["sample"] is True
    assert rows[0]["result"].startswith("【示例】")


def test_main_ui_flag_does_not_change_live_defaults():
    import main as app

    parser = app._build_parser()
    ui = parser.parse_args(["--ui"])
    assert ui.ui is True
    live = parser.parse_args(["--live"])
    assert live.ui is False
    assert live.live is True
    assert live.shop is False
    # 默认 --live 仍不带允许清单。
    source = Path(app.__file__).read_text(encoding="utf-8")
    assert "task.sweep = SweepState.start()" in source
    assert "SweepState.start(allowed" not in source


def test_ui_sources_use_correct_place_and_shop_words():
    root = Path(__file__).resolve().parents[1]
    paths = list((root / "src" / "ui").rglob("*.py"))
    paths += list((root / "assets" / "ui").glob("*.html"))
    paths += list((root / "assets" / "ui").glob("*.css"))
    paths += list((root / "assets" / "ui").glob("*.js"))
    for name in ("打开界面.vbs", "打开界面.bat", "启动与在线检查.md"):
        candidate = root / name
        if candidate.is_file():
            paths.append(candidate)
    banned = ("浪人屿", "浪人岑", "浪人岒", "氛金")
    for path in paths:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        text = None
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = raw.decode("utf-8", errors="replace")
        for word in banned:
            assert word not in text, f"{path} 含有错误用词「{word}」"
    # 浪人岬必须出现在清单测试和展示里。
    assert "浪人岬" in (root / "src" / "ui" / "catalog.py").read_text(encoding="utf-8")


def test_shanghai_tz_is_utc_plus_eight():
    now = datetime(2026, 11, 20, 17, 0, tzinfo=SHANGHAI)
    assert now.utcoffset() == timedelta(hours=8)


def test_shanghai_tz_fallback_without_tzdata(monkeypatch):
    from zoneinfo import ZoneInfo
    from src.ui import session as session_mod

    def boom(key):
        raise ZoneInfoNotFoundError(key)

    monkeypatch.setattr(session_mod, "ZoneInfo", boom)
    tz = session_mod._shanghai_tz()
    assert tz.utcoffset(datetime(2026, 11, 20, 17, 0)) == timedelta(hours=8)


def test_start_offline_does_not_run_tasks(tmp_path: Path):
    executor = FakeExecutor()
    session = _session(tmp_path, executor, status_probe=_offline_probe)
    for recipe in runnable_commissions():
        session.set_checked(recipe.quest_id, recipe.quest_id == "zhazha_bulin")
    session.set_checked(SHOP_TASK_ID, True)
    session.set_checked(WEEKLY_CRYSTAL_MINE, False)
    session.set_checked(WEEKLY_FOREST_CASTLE, False)
    session.start(background=False)
    assert executor.shop_calls == 0
    assert executor.sweep_calls == []
    assert executor.claim_calls == 0
    from src.ui.session import RunStatus

    assert session.run_status is RunStatus.IDLE
    texts = [entry.result for entry in session.logs]
    assert any("MuMu" in text or OFFLINE_HINT in text or "未连接" in text for text in texts)
    assert any(entry.status == "待机" for entry in session.logs)


def test_start_online_still_runs_checked_tasks(tmp_path: Path):
    executor = FakeExecutor()
    session = _session(tmp_path, executor, status_probe=_online_probe)
    for recipe in runnable_commissions():
        session.set_checked(recipe.quest_id, False)
    session.set_checked(SHOP_TASK_ID, True)
    session.set_checked(WEEKLY_CRYSTAL_MINE, False)
    session.set_checked(WEEKLY_FOREST_CASTLE, False)
    session.start(background=False)
    assert executor.shop_calls == 1
    assert session.task_status[SHOP_TASK_ID] is TaskStatus.DONE


def test_snapshot_includes_game_status(tmp_path: Path):
    session = _session(tmp_path, status_probe=_online_probe)
    # 同步刷新一次，避免后台线程未写完
    session.refresh_game_status()
    snap = session.snapshot()
    assert "game" in snap
    assert snap["game"]["online"] is True
    assert snap["game"]["label"] == "模拟器在线"
    assert "detail" in snap["game"] and snap["game"]["detail"]


def test_probe_emulator_online_with_injected_adb():
    status = probe_emulator_online(
        find_adb=lambda: "/fake/adb",
        list_devices=lambda _path: {"127.0.0.1:16384": "device"},
        try_connect=lambda _adb, _serial: None,
    )
    assert status.online is True
    assert status.label == "模拟器在线"
    assert status.serial == "127.0.0.1:16384"

    offline = probe_emulator_online(
        find_adb=lambda: "/fake/adb",
        list_devices=lambda _path: {},
        try_connect=lambda _adb, _serial: None,
    )
    assert offline.online is False
    assert offline.label == "模拟器未连接"
    assert "MuMu" in offline.detail

    missing = probe_emulator_online(
        find_adb=lambda: (_ for _ in ()).throw(RuntimeError("no adb")),
        list_devices=lambda _path: {},
        try_connect=lambda _adb, _serial: None,
    )
    assert missing.online is False
    assert "找不到 adb" in missing.detail


def test_probe_tries_connect_then_sees_device():
    calls = {"connect": 0}

    def list_devices(_path: str):
        if calls["connect"] == 0:
            return {}
        return {"127.0.0.1:16384": "device"}

    def try_connect(_adb: str, serial: str):
        assert serial == "127.0.0.1:16384"
        calls["connect"] += 1

    status = probe_emulator_online(
        find_adb=lambda: "/fake/adb",
        list_devices=list_devices,
        try_connect=try_connect,
    )
    assert calls["connect"] == 1
    assert status.online is True


def _read_launch_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def test_launch_script_exists_and_points_to_ui():
    """只剩 vbs 启动（损坏的「打开界面.bat」已按用户要求删除）。"""
    root = Path(__file__).resolve().parents[1]
    vbs = root / "打开界面.vbs"
    assert vbs.is_file()
    assert not (root / "打开界面.bat").is_file(), "坏的 bat 已经删掉，不该再加回来"
    vbs_text = _read_launch_text(vbs)
    assert "pythonw.exe" in vbs_text
    assert "main.py --ui" in vbs_text
    assert "CurrentDirectory" in vbs_text or "GetParentFolderName" in vbs_text


def test_main_ui_logging_writes_to_data_ui_run_log(tmp_path: Path, monkeypatch):
    import main as app

    # 把项目根临时指到 tmp，避免污染真实 data/
    monkeypatch.setattr(app, "_ROOT", tmp_path)
    app._configure_logging(verbose=False, ui=True)
    import logging

    logging.getLogger("myrzx.test").info("ui-log-probe")
    for handler in logging.getLogger().handlers:
        handler.flush()
    log_file = tmp_path / "data" / "ui_run.log"
    assert log_file.is_file()
    assert "ui-log-probe" in log_file.read_text(encoding="utf-8")


def test_commission_select_all_toggles_only_commissions(tmp_path: Path):
    session = _session(tmp_path)
    # 默认全勾：先拿委托清单和「非委托」清单
    commission_ids = {recipe.quest_id for recipe in runnable_commissions()}
    others = {
        SHOP_TASK_ID,
        PUDDING_TICKET_TASK_ID,
        WEEKLY_CRYSTAL_MINE,
        WEEKLY_FOREST_CASTLE,
    }
    # 新会话从空偏好开始：先把「非委托」勾上，再把委托全选
    for task_id in others:
        session.set_checked(task_id, True)
    session.set_all_commissions_checked(True)
    assert commission_ids <= session.checked, "全部选择后委托要全勾上"

    session.set_all_commissions_checked(False)

    assert session.checked & commission_ids == set(), "全部取消后不该剩委托"
    assert others <= session.checked, "购买商品 / 布丁 / 周常不能被动"

    saved = set(load_preferences(tmp_path / "ui_preferences.json")["checked"])
    assert not (saved & commission_ids), "偏好文件里不该还有委托"
    assert others <= saved

    session.set_all_commissions_checked(True)

    assert commission_ids <= session.checked, "全部选择后委托要全回来"
    assert others <= session.checked
    saved_again = set(load_preferences(tmp_path / "ui_preferences.json")["checked"])
    assert commission_ids <= saved_again


def test_daily_page_has_commission_title_and_toggle():
    assets = Path(__file__).resolve().parents[1] / "assets" / "ui"
    html = (assets / "index.html").read_text(encoding="utf-8")
    js = (assets / "app.js").read_text(encoding="utf-8")
    css = (assets / "style.css").read_text(encoding="utf-8")

    # 位置：两张日常卡片之后、委托列表之前
    pudding_at = html.index('id="pudding-card"')
    bulk_at = html.index('class="bulk-row"')
    scroll_at = html.index('id="daily-scroll"')
    assert pudding_at < bulk_at < scroll_at, "全选按钮应紧挨委托列表、在两张卡片下方"

    bulk_block = html[bulk_at : html.index("</div>", bulk_at)]
    assert "bulk-title" in bulk_block and "每日委托" in bulk_block, "委托区要有小标题"
    assert 'id="btn-commission-toggle"' in bulk_block
    assert "全选" in bulk_block
    # 两个旧按钮已经并成一个切换按钮
    assert 'id="btn-commission-all"' not in html
    assert 'id="btn-commission-none"' not in html
    assert "bulk-label" not in html and "bulk-label" not in css

    # 前端切换逻辑：按 groups 里所有委托的 checked 判断，点击取反
    assert "commissionsAllChecked" in js
    assert "取消全选" in js
    assert 'call("set_all_commissions_checked", !state.commissionsAllChecked)' in js
    assert 'qs("#btn-commission-toggle")' in js

    assert ".bulk-title" in css
    assert ".bulk-row" in css


def test_ui_uses_game_theme_and_logo():
    """界面换成牧羊人之心风格：logo.png 就位、html 引用它、css 是新色板。"""
    assets = Path(__file__).resolve().parents[1] / "assets" / "ui"
    html = (assets / "index.html").read_text(encoding="utf-8")
    css = (assets / "style.css").read_text(encoding="utf-8")

    logo = assets / "logo.png"
    assert logo.is_file() and logo.stat().st_size > 5000, "assets/ui/logo.png 缺失或过小"
    assert 'class="logo"' in html and 'src="logo.png"' in html
    assert "<svg width=\"20\"" not in html.split('class="logo"')[1][:200], "左上角不该还是旧爱心 SVG"

    assert "--outline: #4a3520" in css
    assert "--bg: #f6efdc" in css
    assert "--active: #5e9c3b" in css
    for old in ("#6b4fd8", "#efeaf8", "#efe9ff", "#f1ecf8", "#efeaf8"):
        assert old not in css, f"还残留旧冷紫色 {old}"
    # 游戏质感的关键件
    assert ".main::after" in css, "主区底部要有草边"
    assert "box-shadow: 0 4px 0 var(--outline)" in css


def test_sidebar_uses_hand_drawn_icons():
    """侧栏 5 个导航项换成手绘 PNG 图标。"""
    assets = Path(__file__).resolve().parents[1] / "assets" / "ui"
    html = (assets / "index.html").read_text(encoding="utf-8")
    css = (assets / "style.css").read_text(encoding="utf-8")

    nav_icons = ("home", "daily", "weekly", "egg", "settings", "logs")
    for name in nav_icons:
        icon = assets / "icons" / f"nav-{name}.png"
        assert icon.is_file() and icon.stat().st_size > 3000, f"缺少图标 {icon}"
        assert f'src="icons/nav-{name}.png"' in html, f"index.html 没引用 nav-{name}.png"

    # 每个按钮里的旧 <svg> 都换掉了
    nav_block = html[html.index("<nav>") : html.index("</nav>")]
    assert "<svg" not in nav_block, "侧栏还残留旧 SVG 图标"
    assert nav_block.count('class="nav-icon"') == 6

    assert ".nav-item .nav-icon" in css
    assert "object-fit: contain" in css


def test_only_weekly_checked_does_not_claim_pending(tmp_path: Path):
    """只勾周常（没勾任何每日委托）时，即使有「待领取」也不触发领奖。"""
    executor = FakeExecutor()
    session = _session(tmp_path, executor)
    for recipe in runnable_commissions():
        session.set_checked(recipe.quest_id, False)
    session.set_checked(SHOP_TASK_ID, False)
    session.set_checked(PUDDING_TICKET_TASK_ID, False)
    session.set_checked(WEEKLY_CRYSTAL_MINE, True)
    session.set_checked(WEEKLY_FOREST_CASTLE, True)
    # 手动造一条待领取
    session.task_status["zhazha_bulin"] = TaskStatus.CLAIM
    assert session.has_pending_claim() is True

    session.start(background=False)

    assert executor.claim_calls == 0, "没勾每日委托就不该去领奖"
    assert executor.sweep_calls == []
    assert session.task_status["zhazha_bulin"] is TaskStatus.CLAIM, "待领取保持原样"


def test_home_cards_jump_to_daily_and_weekly():
    """首页「日常」「周常」两张卡片点了跳对应页面；「运行状态」不跳。"""
    assets = Path(__file__).resolve().parents[1] / "assets" / "ui"
    html = (assets / "index.html").read_text(encoding="utf-8")
    js = (assets / "app.js").read_text(encoding="utf-8")
    css = (assets / "style.css").read_text(encoding="utf-8")

    assert 'id="home-card-daily"' in html
    assert 'id="home-card-weekly"' in html

    assert 'qs("#home-card-daily").addEventListener("click", () => showPage("daily"))' in js
    assert 'qs("#home-card-weekly").addEventListener("click", () => showPage("weekly"))' in js
    # 走现有 showPage，不自建切页函数
    assert js.count("function showPage(") == 1

    # 手型光标和悬停只给这两张
    assert ".card.card-nav" in css
    assert "cursor: pointer" in css
    assert ".card.card-nav:hover" in css

    # 「运行状态」卡片没有被绑定、也没有 card-nav
    run_card = html[html.index('运行状态') : html.index('运行状态') + 600]
    assert "card-nav" not in run_card
    assert "home-card-run" not in html


def test_start_button_shows_running_spinner():
    """「一键开始」运行中变「运行中…」+ 转圈，非运行时恢复。"""
    assets = Path(__file__).resolve().parents[1] / "assets" / "ui"
    html = (assets / "index.html").read_text(encoding="utf-8")
    js = (assets / "app.js").read_text(encoding="utf-8")
    css = (assets / "style.css").read_text(encoding="utf-8")

    assert '<button class="btn primary" id="btn-start" type="button">一键开始</button>' in html

    # 运行中：加 is-running、改文字、保持 disabled
    assert 'start.classList.toggle("is-running", running)' in js
    assert 'start.textContent = running ? "运行中…" : "一键开始";' in js
    assert "start.disabled = running;" in js
    # 非运行（idle / paused）都走同一个三元回落
    assert '"一键开始"' in js and '"运行中…"' in js
    # 只动 #btn-start，别处不跟着变
    assert 'qs("#btn-pause")' in js and "pause.textContent" not in js

    # 样式：转圈 + disabled 不淡化
    assert "@keyframes btn-spin" in css
    assert "#btn-start.is-running::before" in css
    assert "animation: btn-spin" in css
    assert "#btn-start.is-running:disabled { opacity: 1;" in css


# ---------- 扫城中途停下：没跑到的城不能标「今日未出现」 ----------


def test_sweep_outcome_maps_halted_to_failed_without_absent():
    for live_status in ("halted", "stuck", "timeout", "refused"):
        outcome = sweep_outcome_from_live(
            live_status,
            "卡住了",
            done_ids=("zhazha_bulin",),
            finished_ids=("zhazha_bulin", "hot_spring"),
            allowed_ids=frozenset({"zhazha_bulin", "hot_spring", "road_safe_nan_seram"}),
            current_quest_id="road_safe_nan_seram",
        )
        assert outcome.status == "failed", live_status
        assert outcome.completed_ids == ("zhazha_bulin",)
        assert outcome.skipped_ids == ("hot_spring",)
        assert outcome.failed_ids == ("road_safe_nan_seram",)
        assert outcome.absent_ids == (), "中途停下不能把没跑到的城标成今日未出现"


def test_sweep_outcome_done_still_reports_absent():
    outcome = sweep_outcome_from_live(
        "done",
        "扫城结束",
        done_ids=("zhazha_bulin",),
        finished_ids=("zhazha_bulin", "hot_spring"),
        allowed_ids=frozenset({"zhazha_bulin", "hot_spring", "road_safe_nan_seram"}),
        current_quest_id=None,
    )
    assert outcome.status == "done"
    assert outcome.absent_ids == ("road_safe_nan_seram",)
    assert outcome.failed_ids == ()


def test_sweep_outcome_paused_has_no_absent_and_no_failed():
    outcome = sweep_outcome_from_live(
        "paused",
        "已暂停",
        done_ids=("zhazha_bulin",),
        finished_ids=("zhazha_bulin",),
        allowed_ids=frozenset({"zhazha_bulin", "hot_spring"}),
        current_quest_id="hot_spring",
    )
    assert outcome.status == "paused"
    assert outcome.absent_ids == ()
    assert outcome.failed_ids == ()


def _sweep_session(tmp_path: Path, executor: FakeExecutor, checked: set[str]):
    session = _session(tmp_path, executor)
    for recipe in runnable_commissions():
        session.set_checked(recipe.quest_id, recipe.quest_id in checked)
    session.set_checked(SHOP_TASK_ID, False)
    session.set_checked(PUDDING_TICKET_TASK_ID, False)
    session.set_checked(WEEKLY_CRYSTAL_MINE, False)
    session.set_checked(WEEKLY_FOREST_CASTLE, False)
    return session


def test_sweep_halt_marks_current_failed_and_leaves_rest_todo(tmp_path: Path):
    executor = FakeExecutor()
    executor.sweep_outcome = sweep_outcome_from_live(
        "halted",
        "1-3 卡住了",
        done_ids=("zhazha_bulin",),
        finished_ids=("zhazha_bulin", "hot_spring"),
        allowed_ids=frozenset({"zhazha_bulin", "hot_spring", "road_safe_nan_seram", "protect_repairman"}),
        current_quest_id="road_safe_nan_seram",
    )
    session = _sweep_session(
        tmp_path, executor, {"zhazha_bulin", "hot_spring", "road_safe_nan_seram", "protect_repairman"}
    )

    session.start(background=False)

    assert session.task_status["road_safe_nan_seram"] is TaskStatus.FAILED
    assert session.task_status["hot_spring"] is TaskStatus.SKIPPED
    assert session.task_status["zhazha_bulin"] in {TaskStatus.CLAIM, TaskStatus.DONE}
    # 还没跑到的城：待执行，绝不能是「今日未出现」
    assert session.task_status["protect_repairman"] is TaskStatus.TODO
    for quest_id in ("zhazha_bulin", "hot_spring", "road_safe_nan_seram", "protect_repairman"):
        assert session.task_status[quest_id] is not TaskStatus.ABSENT


def test_sweep_paused_leaves_unreached_todo(tmp_path: Path):
    executor = FakeExecutor()
    executor.sweep_outcome = StepOutcome(
        status="paused",
        message="已暂停。",
        completed_ids=("zhazha_bulin",),
        skipped_ids=("hot_spring",),
    )
    session = _sweep_session(
        tmp_path, executor, {"zhazha_bulin", "hot_spring", "road_safe_nan_seram"}
    )

    session.start(background=False)

    assert session.task_status["hot_spring"] is TaskStatus.SKIPPED
    assert session.task_status["road_safe_nan_seram"] is TaskStatus.TODO
    assert session.task_status["road_safe_nan_seram"] is not TaskStatus.ABSENT
    assert session.task_status.get("road_safe_nan_seram") is not TaskStatus.FAILED


def test_sweep_outcome_keeps_failed_entries_failed_even_when_done():
    """整轮正常跑完，但中途失败过的条目仍是「失败」，不进跳过/未出现。"""
    outcome = sweep_outcome_from_live(
        "done",
        "扫城结束",
        done_ids=("zhazha_bulin",),
        finished_ids=("zhazha_bulin", "hot_spring", "road_safe_nan_seram"),
        allowed_ids=frozenset({"zhazha_bulin", "hot_spring", "road_safe_nan_seram", "protect_repairman"}),
        current_quest_id=None,
        failed_sweep_ids=("hot_spring",),
    )

    assert outcome.status == "done"
    assert outcome.completed_ids == ("zhazha_bulin",)
    assert outcome.failed_ids == ("hot_spring",)
    assert "hot_spring" not in outcome.skipped_ids
    assert outcome.skipped_ids == ("road_safe_nan_seram",)
    assert outcome.absent_ids == ("protect_repairman",)


def test_sweep_ui_writes_failed_after_continue_then_done(tmp_path: Path):
    """扫城一路跑完（done）时，失败过的条目在界面上是「失败」。"""
    executor = FakeExecutor()
    executor.sweep_outcome = sweep_outcome_from_live(
        "done",
        "扫城结束",
        done_ids=("zhazha_bulin",),
        finished_ids=("zhazha_bulin", "hot_spring"),
        allowed_ids=frozenset({"zhazha_bulin", "hot_spring"}),
        current_quest_id=None,
        failed_sweep_ids=("hot_spring",),
    )
    session = _sweep_session(tmp_path, executor, {"zhazha_bulin", "hot_spring"})

    session.start(background=False)

    assert session.task_status["hot_spring"] is TaskStatus.FAILED
    assert session.task_status["zhazha_bulin"] in {TaskStatus.CLAIM, TaskStatus.DONE}


# ---------- 扫城：总超时 3600 秒 + 失败日志措辞 ----------


def test_run_sweep_live_timeout_is_one_hour():
    """扫城这次 run_live 显式传 timeout_sec=3600（不是默认 900）。"""
    from pathlib import Path as _Path

    source = (_Path(__file__).resolve().parents[1] / "src" / "ui" / "session.py").read_text(
        encoding="utf-8"
    )
    live_part = source.split("class LiveTaskExecutor", 1)[1]
    sweep_part = live_part.split("def run_sweep(", 1)[1].split("def run_weekly_castle(", 1)[0]
    assert "timeout_sec=3600" in sweep_part
    assert "timeout_sec=900" not in sweep_part


def _sweep_outcome(status, *, stop_reason="", stopped="", failed=(), completed=(), skipped=()):
    return StepOutcome(
        status=status,
        message="测试",
        completed_ids=completed,
        failed_ids=failed,
        skipped_ids=skipped,
        stop_reason=stop_reason,
        stopped_quest_id=stopped,
    )


def test_sweep_failed_log_words_for_timeout_and_stop(tmp_path: Path):
    executor = FakeExecutor()
    executor.sweep_outcome = _sweep_outcome(
        "failed",
        stop_reason="timeout",
        stopped="road_safe_nan_seram",
        failed=("road_safe_nan_seram",),
        completed=("zhazha_bulin",),
    )
    session = _sweep_session(tmp_path, executor, {"zhazha_bulin", "road_safe_nan_seram"})

    session.start(background=False)

    texts = [entry.result for entry in session.logs]
    assert any("扫城总超时停止" in text for text in texts), texts
    assert not any("已跳过并继续下一项" in text for text in texts)


def test_sweep_failed_log_words_for_midway_stop(tmp_path: Path):
    executor = FakeExecutor()
    executor.sweep_outcome = _sweep_outcome(
        "failed",
        stop_reason="halted",
        stopped="road_safe_nan_seram",
        failed=("road_safe_nan_seram",),
    )
    session = _sweep_session(tmp_path, executor, {"road_safe_nan_seram"})

    session.start(background=False)

    texts = [entry.result for entry in session.logs]
    assert any("扫城中途停止，本条未完成" in text for text in texts), texts
    assert not any("扫城总超时停止" in text for text in texts)


def test_sweep_failed_log_keeps_old_words_when_round_finished(tmp_path: Path):
    """整轮 done：先前 sweep.fail() 过的条目仍用「本条失败，已跳过并继续下一项」。"""
    executor = FakeExecutor()
    executor.sweep_outcome = _sweep_outcome(
        "done",
        stop_reason="done",
        failed=("hot_spring",),
        completed=("zhazha_bulin",),
    )
    session = _sweep_session(tmp_path, executor, {"zhazha_bulin", "hot_spring"})

    session.start(background=False)

    texts = [entry.result for entry in session.logs]
    assert any("本条失败，已跳过并继续下一项" in text for text in texts), texts
    assert not any("扫城中途停止" in text for text in texts)
    assert not any("扫城总超时停止" in text for text in texts)


# ---------- 扫荡 2-11-3 接入界面 ----------


def test_catalog_includes_sweep_2_11_3_and_defaults_checked(tmp_path: Path):
    from src.ui.catalog import SWEEP_2_11_3_TASK_ID, all_catalog_items, sweep_2_11_3_item

    item = sweep_2_11_3_item()
    assert item.task_id == SWEEP_2_11_3_TASK_ID == "sweep_2_11_3"
    assert item.name == "扫荡 2-11-3"
    assert item.kind == "sweep_2_11_3"
    assert item.place == "图2 莉安湖 2-11-3"
    assert item.implemented is True

    ids = [entry.task_id for entry in all_catalog_items()]
    assert "sweep_2_11_3" in ids
    assert ids.index("sweep_2_11_3") == ids.index("pudding_ticket") + 1, "紧跟布丁券之后"

    session = _session(tmp_path)
    snap = session.snapshot()
    assert snap["sweep_2_11_3"]["checked"] is True
    assert "扫荡 2-11-3" in snap["hero_desc"]


def test_preferences_default_count_and_persist(tmp_path: Path):
    from src.ui.preferences import (
        DEFAULT_SWEEP_2_11_3_COUNT,
        default_preferences,
        load_preferences,
        save_preferences,
    )

    assert DEFAULT_SWEEP_2_11_3_COUNT == 10
    assert default_preferences()["sweep_2_11_3_count"] == 10

    path = tmp_path / "prefs.json"
    save_preferences([], path=path, sweep_2_11_3_count=7)
    assert load_preferences(path)["sweep_2_11_3_count"] == 7

    # 老写法只传 checked：不能把次数冲掉
    save_preferences([], path=path)
    assert load_preferences(path)["sweep_2_11_3_count"] == 7

    # 非法值回退 10
    save_preferences([], path=path, sweep_2_11_3_count=0)
    assert load_preferences(path)["sweep_2_11_3_count"] == 10
    path.write_text('{"checked": [], "sweep_2_11_3_count": "abc"}', encoding="utf-8")
    assert load_preferences(path)["sweep_2_11_3_count"] == 10


def test_set_sweep_count_validates_and_persists(tmp_path: Path):
    session = _session(tmp_path)
    path = tmp_path / "ui_preferences.json"

    snap = session.set_sweep_2_11_3_count(3)
    assert snap["sweep_2_11_3_count"] == 3
    assert snap["sweep_2_11_3"]["count"] == 3
    assert json.loads(path.read_text(encoding="utf-8"))["sweep_2_11_3_count"] == 3

    # 0 / 负数 / 非数字都不改
    for bad in (0, -2, "abc"):
        assert session.set_sweep_2_11_3_count(bad)["sweep_2_11_3_count"] == 3
    assert session.sweep_2_11_3_count == 3

    # 切换勾选不会冲掉次数
    session.set_checked("sweep_2_11_3", False)
    assert json.loads(path.read_text(encoding="utf-8"))["sweep_2_11_3_count"] == 3
    session.set_all_commissions_checked(True)
    assert json.loads(path.read_text(encoding="utf-8"))["sweep_2_11_3_count"] == 3


def test_run_loop_passes_configured_count_to_executor(tmp_path: Path):
    executor = FakeExecutor()
    session = _session(tmp_path, executor)
    session.set_sweep_2_11_3_count(4)
    for item in all_catalog_items():
        session.set_checked(item.task_id, item.task_id == "sweep_2_11_3")
    session.set_checked("sweep_2_11_3", True)

    session.start(background=False)

    assert executor.sweep_2_11_3_calls == [4]
    # 扫荡没有领奖步骤：跑完直接「已完成」，也不能挂成待领取
    assert session.task_status["sweep_2_11_3"] is TaskStatus.DONE
    assert session.has_pending_claim() is False
