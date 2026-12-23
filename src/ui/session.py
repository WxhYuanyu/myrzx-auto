"""桌面会话：勾选、运行状态、日志，以及一键开始的编排。

可离窗口单测。真正连模拟器的执行器由外部注入，默认实现不会在构造时连接。
"""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src import config
from src.diagnostics.replay import ReplayRecorder
from src.tasks.daily_sweep import SweepState, first_recipe_for_sweep
from src.ui.catalog import (
    PUDDING_TICKET_TASK_ID,
    SERAM_STAR_COIN_TASK_ID,
    SHOP_TASK_ID,
    EGG_HATCH_PUDDING_TASK_ID,
    EGG_HATCH_TASK_ID,
    EVENT_DOUBLE_MINE,
    EVENT_DOUBLE_SLIME,
    WEEKLY_CHALLENGE,
    WEEKLY_CRYSTAL_MINE,
    WEEKLY_FOREST_CASTLE,
    CatalogItem,
    all_catalog_items,
    catalog_by_id,
    commission_groups,
    egg_hatch_pudding_item,
    event_items,
    pudding_item,
    seram_star_coin_item,
    sweep_2_11_3_item,
    SWEEP_2_11_3_TASK_ID,
    runnable_commissions,
    shop_item,
    weekly_items,
)
from src.ui.game_status import (
    OFFLINE_HINT,
    GameStatus,
    probe_emulator_auto,
    probe_emulator_online,
)
from src.ui import today_status
from src.ui.preferences import (
    CHALLENGE_CITIES,
    DEFAULT_CHALLENGE_CITY,
    DEFAULT_EXPLORE_CUSTOM_ROUNDS,
    DEFAULT_EXPLORE_MODE,
    DEFAULT_EXPLORE_TEAM,
    DEFAULT_SWEEP_2_11_3_COUNT,
    EXPLORE_CUSTOM_OPTIONS,
    EXPLORE_MODES,
    EXPLORE_TEAM_NAMES,
    EXPLORE_TEAM_OPTIONS,
    load_preferences,
    save_preferences,
)

def _shanghai_tz():
    """Windows 的 Python 默认不带时区数据，缺 tzdata 时用固定 UTC+8。"""
    try:
        return ZoneInfo("Asia/Shanghai")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=8), name="Asia/Shanghai")


SHANGHAI = _shanghai_tz()
WEEKLY_NOT_READY = "周常副本流程还没接入"
# 界面每 500ms poll 一次；ADB 检查限频，避免每次 get_state 都打 adb。
GAME_CHECK_INTERVAL_SEC = 3.0


class RunStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"

    @property
    def label(self) -> str:
        return {
            RunStatus.IDLE: "待机",
            RunStatus.RUNNING: "运行中",
            RunStatus.PAUSED: "已暂停",
        }[self]


class TaskStatus(str, Enum):
    TODO = "todo"
    RUNNING = "running"
    CLAIM = "claim"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"
    ABSENT = "absent"
    PAUSED = "paused"
    UNAVAILABLE = "unavailable"

    @property
    def label(self) -> str:
        return {
            TaskStatus.TODO: "待执行",
            TaskStatus.RUNNING: "正在执行",
            TaskStatus.CLAIM: "待领取",
            TaskStatus.DONE: "已完成",
            TaskStatus.FAILED: "失败",
            TaskStatus.SKIPPED: "已跳过",
            TaskStatus.ABSENT: "今日未出现",
            TaskStatus.PAUSED: "已暂停",
            TaskStatus.UNAVAILABLE: "尚未接入",
        }[self]


@dataclass
class LogEntry:
    time: str
    task: str
    status: str
    result: str
    sample: bool = False

    def to_dict(self) -> dict:
        payload = {
            "time": self.time,
            "task": self.task,
            "status": self.status,
            "result": self.result,
        }
        if self.sample:
            payload["sample"] = True
            payload["result"] = f"【示例】{self.result}"
        return payload


@dataclass
class StepOutcome:
    """一次注入执行器的返回，便于单测。"""

    status: str  # done / failed / paused / skipped / absent
    message: str = ""
    completed_ids: tuple[str, ...] = ()
    failed_ids: tuple[str, ...] = ()
    skipped_ids: tuple[str, ...] = ()
    absent_ids: tuple[str, ...] = ()
    # 探索队：哪几队没派成、各自原因（键是队名 "A"/"B"/"C"）。
    failed_reasons: dict[str, str] = field(default_factory=dict)
    # 整轮是怎么停的（live 的 done / paused / halted / stuck / timeout ...），只用于日志措辞。
    stop_reason: str = ""
    # 整轮停下时卡住、还没做完的那一条（用于区分「跳过继续」和「整轮停止」）。
    stopped_quest_id: str = ""


def sweep_outcome_from_live(
    result_status: str,
    message: str,
    *,
    done_ids: tuple[str, ...],
    finished_ids: tuple[str, ...],
    allowed_ids: frozenset[str],
    current_quest_id: str | None,
    failed_sweep_ids: tuple[str, ...] = (),
    last_step_status: str = "",
) -> StepOutcome:
    """把 live 的结束状态翻译成扫城的 StepOutcome。

    只有真正跑完（done）才谈「今日未出现」；中途停下（halted / stuck / timeout /
    refused 等）把当前卡着的那条记失败，还没跑到的城一律不标，保持待执行。
    """
    completed_ids = tuple(done_ids)
    failed = set(failed_sweep_ids)
    if (
        result_status not in {"done", "paused"}
        and current_quest_id
        and current_quest_id in allowed_ids
        and current_quest_id not in finished_ids
        and last_step_status != "halt_daily_limit"
    ):
        # 整轮中途停住时卡着的那条，也算失败（还没做过也没跳过）；
        # 但「接收已达上限」是根本没接上，不算失败。
        failed.add(current_quest_id)
    skipped_ids = tuple(
        qid for qid in finished_ids if qid not in completed_ids and qid not in failed
    )
    failed_ids = tuple(qid for qid in failed if qid not in completed_ids)
    if result_status == "done":
        # 正常跑完：没做过的算「今日未出现」，失败过的不算。
        absent_ids = tuple(
            qid for qid in allowed_ids if qid not in finished_ids and qid not in failed
        )
        return StepOutcome(
            status="done",
            message=message,
            completed_ids=completed_ids,
            failed_ids=failed_ids,
            skipped_ids=skipped_ids,
            absent_ids=absent_ids,
            stop_reason=result_status,
        )
    if result_status == "paused":
        return StepOutcome(
            status="paused",
            message=message,
            completed_ids=completed_ids,
            failed_ids=failed_ids,
            skipped_ids=skipped_ids,
            stop_reason=result_status,
            stopped_quest_id=current_quest_id or "",
        )
    return StepOutcome(
        status="failed",
        message=message,
        completed_ids=completed_ids,
        failed_ids=failed_ids,
        skipped_ids=skipped_ids,
        stop_reason=result_status,
        stopped_quest_id=(
            current_quest_id
            if current_quest_id and current_quest_id not in finished_ids
            else ""
        ),
    )


class TaskExecutor:
    """真正跑游戏的步骤。测试里换成假实现，默认实现构造时不连模拟器。"""

    def run_shop(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_sweep(
        self,
        allowed_ids: frozenset[str],
        should_stop: Callable[[], bool],
        on_progress: Callable[[str | None, tuple[str, ...], tuple[str, ...]], None] | None = None,
    ) -> StepOutcome:
        raise NotImplementedError

    def run_claim(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def discard_paused_sweep(self) -> None:
        """丢掉暂停时留下的扫城进度（默认没有，测试里的假执行器不用实现）。"""
        return None

    def run_sweep_2_11_3(self, count: int, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_weekly_castle(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_weekly_crystal_mine(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_weekly_challenge(self, city: str, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_egg_hatch(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_egg_hatch_pudding(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_event_double_mine(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_event_double_slime(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_pudding_ticket(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_seram_star_coin(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

    def run_explore_team(
        self,
        teams: dict[str, str],
        should_stop: Callable[[], bool],
        custom: bool = False,
    ) -> StepOutcome:
        raise NotImplementedError


class UiSession:
    def __init__(
        self,
        *,
        preferences_path: Path | None = None,
        executor: TaskExecutor | None = None,
        clock: Callable[[], datetime] | None = None,
        status_probe: Callable[[], GameStatus] | None = None,
    ) -> None:
        self._preferences_path = preferences_path
        self._executor = executor
        self._clock = clock or (lambda: datetime.now(SHANGHAI))
        # 运行计时：只统计「一键开始」这条。用单调时钟，测试可替换成假时钟。
        self._timer_clock = time.monotonic
        self._elapsed_base = 0.0          # 之前各段累计的秒数
        self._run_started_at: float | None = None   # 本段开始的时刻，None 表示没在跑
        self._ever_ran = False            # 跑过至少一次才显示「本次用时」
        self._status_probe = status_probe or probe_emulator_auto
        prefs = load_preferences(preferences_path)
        self.checked: set[str] = set(prefs["checked"])
        self.checked.discard(EGG_HATCH_TASK_ID)
        self.checked.discard(EGG_HATCH_PUDDING_TASK_ID)
        self.sweep_2_11_3_count = int(
            prefs.get("sweep_2_11_3_count", DEFAULT_SWEEP_2_11_3_COUNT)
        )
        self.challenge_city = str(prefs.get("challenge_city", DEFAULT_CHALLENGE_CITY))
        self.explore_teams = dict(
            prefs.get("explore_teams")
            or {name: DEFAULT_EXPLORE_TEAM for name in EXPLORE_TEAM_NAMES}
        )
        self.explore_mode = str(prefs.get("explore_mode", DEFAULT_EXPLORE_MODE))
        self.explore_custom_teams = dict(
            prefs.get("explore_custom_teams")
            or {name: EXPLORE_CUSTOM_OPTIONS[0] for name in EXPLORE_TEAM_NAMES}
        )
        self.explore_custom_rounds = int(
            prefs.get("explore_custom_rounds", DEFAULT_EXPLORE_CUSTOM_ROUNDS)
        )
        self.run_status = RunStatus.IDLE
        self.task_status: dict[str, TaskStatus] = {
            item.task_id: TaskStatus.TODO for item in all_catalog_items()
        }
        self._restore_today_status()
        # 扫城进度日志去重：这三份集合每轮开始时清空。
        self._sweep_allowed: frozenset[str] = frozenset()
        self._sweep_current: str | None = None
        self._sweep_logged_running: set[str] = set()
        self._sweep_logged_done: set[str] = set()
        self._sweep_logged_failed: set[str] = set()
        self.logs: list[LogEntry] = []
        self._stop = threading.Event()
        self._stopping = False           # 这次是「停止」而不是「暂停」：收尾直接回待机
        self._resuming = False           # 这次是暂停后「继续」：跳掉已经跑过的项
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._error: str | None = None
        self.current_task_id: str | None = None
        self._game_status = GameStatus(
            online=False,
            label="模拟器检查中",
            detail="正在检查模拟器是否在线…",
        )
        self._game_checked_at = 0.0
        self._game_refreshing = False
        # 开窗口时先后台检一次，不阻塞构造。
        self._maybe_refresh_game_status(force=True)

    # ---------- 勾选 ----------
    def is_checked(self, task_id: str) -> bool:
        return task_id in self.checked

    def set_checked(self, task_id: str, checked: bool) -> None:
        known = catalog_by_id()
        if task_id not in known:
            raise KeyError(f"未知任务：{task_id}")
        if checked:
            self.checked.add(task_id)
            # 两个孵蛋项互斥：勾一个就取消另一个。
            if task_id == EGG_HATCH_TASK_ID:
                self.checked.discard(EGG_HATCH_PUDDING_TASK_ID)
            elif task_id == EGG_HATCH_PUDDING_TASK_ID:
                self.checked.discard(EGG_HATCH_TASK_ID)
        else:
            self.checked.discard(task_id)
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=self.challenge_city,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )

    def set_sweep_2_11_3_count(self, count: int) -> dict:
        """设置「扫荡 2-11-3」的次数（>= 1 的整数），并落盘。"""
        try:
            value = int(count)
        except (TypeError, ValueError):
            return self.snapshot()
        if value < 1:
            return self.snapshot()
        self.sweep_2_11_3_count = value
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=value,
            challenge_city=self.challenge_city,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )
        return self.snapshot()

    def set_challenge_city(self, city: str) -> dict:
        """设置日常「挑战赛」在哪座城打（五个城之一），并落盘。"""
        name = str(city or "").strip()
        if name not in CHALLENGE_CITIES:
            return self.snapshot()
        self.challenge_city = name
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=name,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )
        return self.snapshot()

    def set_explore_team(self, team: str, map_name: str) -> dict:
        """设置探索队某一队派哪张图（固定七个选项之一），并落盘。"""
        name = str(team or "").strip().upper()
        if name not in EXPLORE_TEAM_NAMES:
            return self.snapshot()
        target = str(map_name or "").strip()
        if target not in EXPLORE_TEAM_OPTIONS:
            return self.snapshot()
        self.explore_teams[name] = target
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=self.challenge_city,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )
        return self.snapshot()

    def set_explore_mode(self, mode: str) -> dict:
        """切换探索队模式（通用 / 自选），并落盘。"""
        value = str(mode or "").strip()
        if value not in EXPLORE_MODES:
            return self.snapshot()
        self.explore_mode = value
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=self.challenge_city,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )
        return self.snapshot()

    def set_explore_custom_team(self, team: str, option: str) -> dict:
        """设置自选模式某一队派哪个消耗档位，并落盘。"""
        name = str(team or "").strip().upper()
        if name not in EXPLORE_TEAM_NAMES:
            return self.snapshot()
        target = str(option or "").strip()
        if target not in EXPLORE_CUSTOM_OPTIONS:
            return self.snapshot()
        self.explore_custom_teams[name] = target
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=self.challenge_city,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )
        return self.snapshot()

    def set_explore_custom_rounds(self, rounds: int) -> dict:
        """设置自选探索队重复轮数（>= 1），并落盘。"""
        try:
            value = int(rounds)
        except (TypeError, ValueError):
            return self.snapshot()
        if value < 1:
            return self.snapshot()
        self.explore_custom_rounds = value
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=self.challenge_city,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )
        return self.snapshot()

    def set_all_commissions_checked(self, checked: bool) -> None:
        """只批量勾选 / 取消「委托」，不动购买商品、兑换布丁挑战券和周常。"""
        commission_ids = {
            recipe.quest_id for recipe in runnable_commissions()
        }
        if checked:
            self.checked.update(commission_ids)
        else:
            self.checked.difference_update(commission_ids)
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=self.challenge_city,
            explore_teams=self.explore_teams,
            explore_mode=self.explore_mode,
            explore_custom_teams=self.explore_custom_teams,
            explore_custom_rounds=self.explore_custom_rounds,
        )

    def checked_ids(self) -> list[str]:
        order = [item.task_id for item in all_catalog_items()]
        return [task_id for task_id in order if task_id in self.checked]

    def allowed_commission_ids(self) -> frozenset[str]:
        return frozenset(
            recipe.quest_id
            for recipe in runnable_commissions()
            if recipe.quest_id in self.checked
        )

    # ---------- 状态过渡 ----------
    def _today_text(self) -> str:
        """上海日期，用来判断存盘是不是今天的。"""
        return self._clock().strftime("%Y-%m-%d")

    def _persist_today_status(self) -> None:
        today_status.save(
            self._today_text(),
            {task_id: status.value for task_id, status in self.task_status.items()},
        )

    def _restore_today_status(self) -> None:
        """读回当天的状态；RUNNING 不读回（当 TODO），隔天的文件会被删掉。"""
        stored = today_status.load(self._today_text())
        if not stored:
            return
        for task_id, value in stored.items():
            if task_id not in self.task_status:
                continue
            try:
                status = TaskStatus(value)
            except ValueError:
                continue
            if status is TaskStatus.RUNNING:
                continue
            self.task_status[task_id] = status

    def set_task_status(self, task_id: str, status: TaskStatus) -> None:
        self.task_status[task_id] = status
        self._persist_today_status()

    def mark_work_done(self, task_id: str) -> None:
        """活已经干完，但还没领奖 → 待领取。

        购买商品、兑换布丁挑战券、扫荡 2-11-3 和两个周常都没有领奖步骤，干完就是已完成。
        """
        if task_id in {
            SHOP_TASK_ID,
            PUDDING_TICKET_TASK_ID,
            SERAM_STAR_COIN_TASK_ID,
            SWEEP_2_11_3_TASK_ID,
            WEEKLY_FOREST_CASTLE,
            WEEKLY_CRYSTAL_MINE,
            WEEKLY_CHALLENGE,
            EGG_HATCH_TASK_ID,
            EGG_HATCH_PUDDING_TASK_ID,
            EVENT_DOUBLE_MINE,
            EVENT_DOUBLE_SLIME,
        }:
            self.task_status[task_id] = TaskStatus.DONE
        else:
            self.task_status[task_id] = TaskStatus.CLAIM
        self._persist_today_status()

    def mark_claimed(self, task_ids: list[str] | None = None) -> None:
        """一起领奖成功后，待领取变为已完成。"""
        targets = task_ids if task_ids is not None else [
            task_id
            for task_id, status in self.task_status.items()
            if status is TaskStatus.CLAIM
        ]
        for task_id in targets:
            if self.task_status.get(task_id) is TaskStatus.CLAIM:
                self.task_status[task_id] = TaskStatus.DONE
        self._persist_today_status()

    def commissions_done_count(self) -> int:
        """计入 0/6 的是已经做完活的委托（待领取或已完成）。"""
        return sum(
            1
            for recipe in runnable_commissions()
            if self.task_status.get(recipe.quest_id) in {TaskStatus.CLAIM, TaskStatus.DONE}
        )

    def has_pending_claim(self) -> bool:
        return any(status is TaskStatus.CLAIM for status in self.task_status.values())

    # ---------- 日志 ----------
    def add_log(
        self,
        task: str,
        status: str,
        result: str,
        *,
        sample: bool = False,
        when: datetime | None = None,
    ) -> LogEntry:
        stamp = (when or self._clock()).strftime("%H:%M:%S")
        entry = LogEntry(time=stamp, task=task, status=status, result=result, sample=sample)
        self.logs.append(entry)
        return entry

    # ---------- 开始 / 暂停 ----------
    def request_stop(self) -> None:
        self._stop.set()

    def _current_task_label(self) -> str:
        """「正在做：xxx」里的 xxx。查不到就退回原来的说明。"""
        task_id = self.current_task_id
        if not task_id:
            return "还没开始"
        if task_id == "claim":
            return "领取奖励"
        item = catalog_by_id().get(task_id)
        return item.name if item is not None else task_id

    # ---------- 运行计时 ----------
    def _start_timer(self, *, reset: bool) -> None:
        if reset:
            self._elapsed_base = 0.0
        if self._run_started_at is None:
            self._run_started_at = self._timer_clock()

    def _stop_timer(self) -> None:
        if self._run_started_at is not None:
            self._elapsed_base += self._timer_clock() - self._run_started_at
            self._run_started_at = None

    def elapsed_seconds(self) -> float:
        seconds = self._elapsed_base
        if self._run_started_at is not None:
            seconds += self._timer_clock() - self._run_started_at
        return max(0.0, seconds)

    @staticmethod
    def format_duration(seconds: float) -> str:
        total = int(seconds)
        hours, rest = divmod(total, 3600)
        minutes, secs = divmod(rest, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def should_stop(self) -> bool:
        return self._stop.is_set()

    def _explore_wait_seconds(self, teams: dict[str, str]) -> int:
        durations = {
            "60 / 6小时": 6 * 3600,
            "90 / 9小时": 9 * 3600,
        }
        return max((durations.get(name, 0) for name in teams.values()), default=0)

    def pause(self) -> None:
        """立即请求暂停。正在跑的 live 循环会在下一步或等待间隙停下。"""
        self._stop.set()
        with self._lock:
            if self.run_status is RunStatus.RUNNING:
                self._stop_timer()
                self.run_status = RunStatus.PAUSED
                if self.current_task_id:
                    current = self.task_status.get(self.current_task_id)
                    if current is TaskStatus.RUNNING:
                        self.task_status[self.current_task_id] = TaskStatus.PAUSED
                self.add_log("系统", "已暂停", "已请求立即暂停，不会等整条委托跑完。")

    def stop(self) -> None:
        """立即停止本次运行：不留在「已暂停」，直接回待机。"""
        self._stopping = True
        self._stop.set()
        alive = self._thread is not None and self._thread.is_alive()
        with self._lock:
            if self.run_status is RunStatus.RUNNING or alive:
                # 线程还没退出（运行中，或刚暂停、正等这一步收尾）：交给线程收尾时回待机，
                # 这里别抢先 settle，否则线程随后返回 paused 又会把状态改回「已暂停」。
                self.add_log("系统", "正在停止", "已请求停止，当前这一步退出后回到待机。")
                return
            # 线程已经结束或本来待机：直接收尾。
            self._settle_stopped()

    def _settle_stopped(self) -> None:
        """停止收尾：回待机、清当前项、未完成的回到待执行并写盘。"""
        self._stopping = False
        self._resuming = False
        if self._executor is not None:
            self._executor.discard_paused_sweep()
        self._reset_unfinished_tasks()
        self._stop_timer()
        self.current_task_id = None
        self.run_status = RunStatus.IDLE
        self._persist_today_status()

    def _reset_unfinished_tasks(self) -> None:
        """失败/跳过/未出现/暂停/不可用/正在跑的项回到待执行；已完成、待领取保留。"""
        for task_id, status in list(self.task_status.items()):
            if status in {
                TaskStatus.FAILED,
                TaskStatus.SKIPPED,
                TaskStatus.ABSENT,
                TaskStatus.PAUSED,
                TaskStatus.UNAVAILABLE,
                TaskStatus.RUNNING,
            }:
                if self.task_status[task_id] is not TaskStatus.CLAIM:
                    self.task_status[task_id] = TaskStatus.TODO

    def refresh_game_status(self) -> GameStatus:
        """同步做一次新鲜检查（一键开始门禁用）。"""
        status = self._status_probe()
        with self._lock:
            self._game_status = status
            self._game_checked_at = time.monotonic()
        return status

    def _maybe_refresh_game_status(self, *, force: bool = False) -> None:
        """先返回缓存；过期时在后台更新，避免每次 poll 都打 adb。"""
        now = time.monotonic()
        with self._lock:
            age_ok = (now - self._game_checked_at) < GAME_CHECK_INTERVAL_SEC
            if not force and age_ok:
                return
            if self._game_refreshing:
                return
            self._game_refreshing = True

        def worker() -> None:
            try:
                status = self._status_probe()
                with self._lock:
                    self._game_status = status
                    self._game_checked_at = time.monotonic()
            finally:
                with self._lock:
                    self._game_refreshing = False

        threading.Thread(
            target=worker,
            name="myrzx-game-status",
            daemon=True,
        ).start()

    def current_game_status(self) -> GameStatus:
        """给 snapshot 用：立刻返回上次结果，并按需后台刷新。"""
        self._maybe_refresh_game_status(force=False)
        with self._lock:
            return self._game_status

    def start(self, *, background: bool = True) -> None:
        if self._thread is not None and self._thread.is_alive():
            self.add_log("系统", "待机", "上一步还在收尾，稍后再点")
            return
        if self.run_status is RunStatus.RUNNING:
            return
        # 开始前新鲜检查；未连接则保持待机，不进跑任务序列。
        status = self.refresh_game_status()
        if not status.online:
            self.add_log(
                "系统",
                "待机",
                status.detail if status.detail else OFFLINE_HINT,
            )
            return
        resuming = self.run_status is RunStatus.PAUSED
        self._resuming = resuming
        self._stopping = False
        self._stop.clear()
        self._error = None
        self.run_status = RunStatus.RUNNING
        # 暂停后继续：接着累计；从待机开始：清零重计。
        self._start_timer(reset=not resuming)
        self._ever_ran = True
        if not resuming:
            # 从待机开始：未完成的条目回到待执行（已完成/待领取保留），旧扫城进度也丢掉。
            self._reset_unfinished_tasks()
            if self._executor is not None:
                self._executor.discard_paused_sweep()
        if background:
            self._thread = threading.Thread(target=self.run_sequence, name="myrzx-ui-run", daemon=True)
            self._thread.start()
        else:
            self.run_sequence()

    def _current_egg_task(self) -> tuple[str, str] | None:
        """当前勾选的孵蛋项：(task_id, kind)；两个都没勾返回 None。"""
        if EGG_HATCH_PUDDING_TASK_ID in self.checked:
            return EGG_HATCH_PUDDING_TASK_ID, "egg_hatch_pudding"
        if EGG_HATCH_TASK_ID in self.checked:
            return EGG_HATCH_TASK_ID, "egg_hatch"
        return None

    def start_egg_hatch(self, *, background: bool = True) -> None:
        """孵蛋页自己的「开始孵蛋」：只跑当前勾选的那一项，不扫城、不领奖。"""
        if self._thread is not None and self._thread.is_alive():
            self.add_log("系统", "待机", "上一步还在收尾，稍后再点")
            return
        if self.run_status is RunStatus.RUNNING:
            return
        current = self._current_egg_task()
        if current is None:
            self.add_log(
                "孵蛋",
                "待机",
                "没有勾选孵蛋项目：先勾「自助孵蛋」或「孵布丁史莱姆」，再点开始。",
            )
            return
        task_id = current[0]
        status = self.refresh_game_status()
        if not status.online:
            self.add_log(
                "系统",
                "待机",
                status.detail if status.detail else OFFLINE_HINT,
            )
            return
        self._stopping = False
        self._stop.clear()
        self._error = None
        self.run_status = RunStatus.RUNNING
        egg_status = self.task_status.get(task_id)
        if egg_status in {
            TaskStatus.FAILED,
            TaskStatus.SKIPPED,
            TaskStatus.ABSENT,
            TaskStatus.PAUSED,
            TaskStatus.UNAVAILABLE,
            TaskStatus.RUNNING,
        }:
            self.task_status[task_id] = TaskStatus.TODO
        if background:
            self._thread = threading.Thread(
                target=self.run_egg_hatch_only, name="myrzx-ui-egg-hatch", daemon=True
            )
            self._thread.start()
        else:
            self.run_egg_hatch_only()

    def run_egg_hatch_only(self) -> None:
        """线程目标：只跑当前勾选的那个孵蛋项。"""
        try:
            current = self._current_egg_task()
            if current is None:
                self.add_log("孵蛋", "待机", "没有勾选孵蛋项目，这次不跑。")
                return
            task_id, kind = current
            item = catalog_by_id()[task_id]
            self._run_one(task_id, item.name, kind)
        except Exception as exc:  # noqa: BLE001 - 窗口线程里不能把异常吞没成崩溃
            self._error = str(exc)
            self.add_log("系统", "失败", f"运行出错：{exc}")
            self.run_status = RunStatus.IDLE
        finally:
            self.current_task_id = None
            if self._stopping:
                self._settle_stopped()
            elif self.run_status is RunStatus.RUNNING:
                self.run_status = RunStatus.IDLE
            self._stopping = False    # 别把停止标记留到下一次运行

    def start_explore_team(self, *, background: bool = True) -> None:
        """探索队页自己的「开始探索队」：只派三支小队，不扫城、不领奖、不进今日状态。"""
        if self._thread is not None and self._thread.is_alive():
            self.add_log("系统", "待机", "上一步还在收尾，稍后再点")
            return
        if self.run_status is RunStatus.RUNNING:
            return
        if self.explore_mode == "custom":
            all_none = all(
                name == EXPLORE_CUSTOM_OPTIONS[0]
                for name in self.explore_custom_teams.values()
            )
        else:
            all_none = all(
                name == DEFAULT_EXPLORE_TEAM for name in self.explore_teams.values()
            )
        if all_none:
            self.add_log("探索队", "待机", "三队都选了「不派」，这次不跑。")
            return
        status = self.refresh_game_status()
        if not status.online:
            self.add_log(
                "系统",
                "待机",
                status.detail if status.detail else OFFLINE_HINT,
            )
            return
        self._stopping = False
        self._stop.clear()
        self._error = None
        self.run_status = RunStatus.RUNNING
        if background:
            self._thread = threading.Thread(
                target=self.run_explore_team_only, name="myrzx-ui-explore-team", daemon=True
            )
            self._thread.start()
        else:
            self.run_explore_team_only()

    def run_explore_team_only(self) -> None:
        """线程目标：只跑探索队（三支小队各派一张图）。"""
        try:
            self.add_log("探索队", "正在执行", "开始执行。")
            custom = self.explore_mode == "custom"
            teams = dict(self.explore_custom_teams if custom else self.explore_teams)
            rounds = self.explore_custom_rounds if custom else 1
            for i in range(1, rounds + 1):
                if self._stop.is_set():
                    break
                if rounds > 1:
                    self.add_log("探索队", "正在执行", f"第 {i}/{rounds} 轮开始执行。")
                outcome = self._require_executor().run_explore_team(
                    teams, self._stop.is_set, custom=custom
                )
                for team in outcome.failed_ids:
                    self.add_log(
                        "探索队",
                        "失败",
                        f"小队{team}：没派成。{outcome.failed_reasons.get(team, '')}",
                    )
                if outcome.status == "done":
                    self.add_log("探索队", "已完成", outcome.message or "三支小队都派好了。")
                elif outcome.status == "paused":
                    self.add_log("探索队", "已暂停", outcome.message or "已暂停。")
                else:
                    self.add_log("探索队", "失败", outcome.message or "探索队没派成。")
                if outcome.status != "done":
                    break
                if i < rounds:
                    wait_seconds = self._explore_wait_seconds(teams)
                    self.add_log(
                        "探索队",
                        "等待",
                        f"等待 {wait_seconds} 秒（{wait_seconds // 3600} 小时）后开始下一轮。",
                    )
                    self._stop.wait(wait_seconds)
        except Exception as exc:  # noqa: BLE001 - 窗口线程里不能把异常吞没成崩溃
            self._error = str(exc)
            self.add_log("系统", "失败", f"运行出错：{exc}")
            self.run_status = RunStatus.IDLE
        finally:
            self.current_task_id = None
            if self._stopping:
                self._settle_stopped()
            elif self.run_status is RunStatus.RUNNING:
                self.run_status = RunStatus.IDLE
            self._stopping = False    # 别把停止标记留到下一次运行

    def _run_checked_events(self) -> None:
        """跑已勾选的活动：已接入的直接跑，未接入的明确提示后继续别的任务。"""
        for event in event_items():
            if self.should_stop():
                self._finish_paused()
                return
            if event.task_id not in self.checked:
                continue
            if self._skip_when_resuming(event.task_id):
                continue
            if event.implemented:
                if event.task_id == EVENT_DOUBLE_MINE:
                    kind = "event_double_mine"
                elif event.task_id == EVENT_DOUBLE_SLIME:
                    kind = "event_double_slime"
                else:
                    kind = event.task_id
                if not self._run_one(event.task_id, event.name, kind):
                    return
                continue
            self.add_log(event.name, "尚未接入", WEEKLY_NOT_READY)
            self.task_status[event.task_id] = TaskStatus.UNAVAILABLE

    def start_event(self, *, background: bool = True) -> None:
        """活动页自己的「开始活动」：只跑已勾选的活动，不扫城、不领奖、不跑日常周常。"""
        if self._thread is not None and self._thread.is_alive():
            self.add_log("系统", "待机", "上一步还在收尾，稍后再点")
            return
        if self.run_status is RunStatus.RUNNING:
            return
        status = self.refresh_game_status()
        if not status.online:
            self.add_log(
                "系统",
                "待机",
                status.detail if status.detail else OFFLINE_HINT,
            )
            return
        self._stopping = False
        self._stop.clear()
        self._error = None
        self.run_status = RunStatus.RUNNING
        for event in event_items():
            if event.task_id not in self.checked:
                continue
            if self.task_status.get(event.task_id) in {
                TaskStatus.FAILED,
                TaskStatus.SKIPPED,
                TaskStatus.ABSENT,
                TaskStatus.PAUSED,
                TaskStatus.UNAVAILABLE,
                TaskStatus.RUNNING,
            }:
                self.task_status[event.task_id] = TaskStatus.TODO
        if background:
            self._thread = threading.Thread(
                target=self.run_event_only, name="myrzx-ui-event", daemon=True
            )
            self._thread.start()
        else:
            self.run_event_only()

    def run_event_only(self) -> None:
        """线程目标：只跑已勾选的活动这一组。"""
        try:
            self._run_checked_events()
        except Exception as exc:  # noqa: BLE001 - 窗口线程里不能把异常吞没成崩溃
            self._error = str(exc)
            self.add_log("系统", "失败", f"运行出错：{exc}")
            self.run_status = RunStatus.IDLE
        finally:
            self.current_task_id = None
            if self._stopping:
                self._settle_stopped()
            elif self.run_status is RunStatus.RUNNING:
                self.run_status = RunStatus.IDLE
            self._stopping = False    # 别把停止标记留到下一次运行

    def run_sequence(self) -> None:
        """购买商品 → 已勾选委托扫城 → 有待领取则一起领奖。周常未接入只提示。"""
        try:
            self._run_sequence_body()
        except Exception as exc:  # noqa: BLE001 - 窗口线程里不能把异常吞没成崩溃
            self._error = str(exc)
            self.add_log("系统", "失败", f"运行出错：{exc}")
            self.run_status = RunStatus.IDLE
        finally:
            self.current_task_id = None
            # 出错时 except 已经把状态改成 IDLE，这里也要停表，否则「本次用时」会一直涨。
            self._stop_timer()
            if self._stopping:
                self._settle_stopped()
            elif self.run_status is RunStatus.RUNNING:
                self.run_status = RunStatus.IDLE
            self._stopping = False    # 别把停止标记留到下一次运行
            self._resuming = False

    def _skip_when_resuming(self, task_id: str) -> bool:
        """暂停后继续：这一项之前已经跑过就不是「待执行/正在跑/暂停中」，跳过它。"""
        if not self._resuming:
            return False
        return self.task_status.get(task_id) not in {
            TaskStatus.TODO,
            TaskStatus.RUNNING,
            TaskStatus.PAUSED,
        }

    def _run_sequence_body(self) -> None:
        catalog = catalog_by_id()
        # 孵蛋排在最前面（勾了才跑）；两个孵蛋项互斥，最多跑一个。
        # 孵蛋页自己的「开始孵蛋」不走这条。
        for egg_id, egg_kind in (
            (EGG_HATCH_PUDDING_TASK_ID, "egg_hatch_pudding"),
            (EGG_HATCH_TASK_ID, "egg_hatch"),
        ):
            if egg_id not in self.checked:
                continue
            if self._skip_when_resuming(egg_id):
                break            # 继续时这一项已经跑过：另一个孵蛋项也不跑（互斥）
            if not self._run_one(egg_id, catalog[egg_id].name, egg_kind):
                return
            break

        # 周常：已接入的直接跑，未接入的明确提示后继续别的任务。
        for weekly in weekly_items():
            if self.should_stop():
                self._finish_paused()
                return
            if weekly.task_id not in self.checked:
                continue
            if self._skip_when_resuming(weekly.task_id):
                continue
            if weekly.implemented:
                if weekly.task_id == WEEKLY_CRYSTAL_MINE:
                    kind = "weekly_crystal_mine"
                elif weekly.task_id == WEEKLY_FOREST_CASTLE:
                    kind = "weekly_castle"
                else:
                    kind = "weekly_castle"
                if not self._run_one(weekly.task_id, weekly.name, kind):
                    return
                continue
            self.add_log(weekly.name, "尚未接入", WEEKLY_NOT_READY)
            self.task_status[weekly.task_id] = TaskStatus.UNAVAILABLE

        self._run_checked_events()

        if self.should_stop():
            self._finish_paused()
            return

        if self.should_stop():
            self._finish_paused()
            return

        if SHOP_TASK_ID in self.checked and not self._skip_when_resuming(SHOP_TASK_ID):
            if not self._run_one(SHOP_TASK_ID, catalog[SHOP_TASK_ID].name, "shop"):
                return

        if PUDDING_TICKET_TASK_ID in self.checked and not self._skip_when_resuming(
            PUDDING_TICKET_TASK_ID
        ):
            if not self._run_one(
                PUDDING_TICKET_TASK_ID, catalog[PUDDING_TICKET_TASK_ID].name, "pudding"
            ):
                return

        if SERAM_STAR_COIN_TASK_ID in self.checked and not self._skip_when_resuming(
            SERAM_STAR_COIN_TASK_ID
        ):
            if not self._run_one(
                SERAM_STAR_COIN_TASK_ID,
                catalog[SERAM_STAR_COIN_TASK_ID].name,
                "seram_star_coin",
            ):
                return

        if WEEKLY_CHALLENGE in self.checked and not self._skip_when_resuming(WEEKLY_CHALLENGE):
            if not self._run_one(
                WEEKLY_CHALLENGE, catalog[WEEKLY_CHALLENGE].name, "weekly_challenge"
            ):
                return

        if SWEEP_2_11_3_TASK_ID in self.checked and not self._skip_when_resuming(
            SWEEP_2_11_3_TASK_ID
        ):
            if not self._run_one(
                SWEEP_2_11_3_TASK_ID,
                catalog[SWEEP_2_11_3_TASK_ID].name,
                "sweep_2_11_3",
            ):
                return

        allowed = self.allowed_commission_ids()
        skipped_all_done = False
        if allowed and self._resuming:
            pending = [
                quest_id
                for quest_id in allowed
                if self.task_status.get(quest_id)
                in {TaskStatus.TODO, TaskStatus.RUNNING, TaskStatus.PAUSED}
            ]
            if not pending:
                allowed = frozenset()      # 已勾选的委托都跑过了：继续时不再扫
                skipped_all_done = True
        if allowed:
            if self.should_stop():
                self._finish_paused()
                return
            if not self._run_sweep(allowed):
                return
        elif skipped_all_done:
            self.add_log("每日委托", "已跳过", "已勾选的委托暂停前都跑过了，接着跑不再扫城。")
        elif any(item.kind == "commission" and item.task_id in self.checked for item in all_catalog_items()):
            self.add_log("每日委托", "已跳过", "没有已勾选且可跑的委托。")

        if self.should_stop():
            self._finish_paused()
            return

        # 只有本轮勾了每日委托才领奖：只勾周常/商店/布丁时，挂着的待领取与本轮无关。
        if self.has_pending_claim() and any(
            item.kind == "commission" and item.task_id in self.checked
            for item in all_catalog_items()
        ):
            self._run_claim()

        if self.run_status is RunStatus.PAUSED:
            return
        self.add_log("系统", "待机", "本轮已结束。")

    def _finish_paused(self) -> None:
        if self._stopping:
            # 这次是停止：不留「已暂停」，直接待机。
            self._settle_stopped()
            return
        self._stop_timer()
        self.run_status = RunStatus.PAUSED
        if self.current_task_id and self.task_status.get(self.current_task_id) is TaskStatus.RUNNING:
            self.task_status[self.current_task_id] = TaskStatus.PAUSED

    def _run_one(self, task_id: str, name: str, kind: str) -> bool:
        """执行单项。返回 False 表示本轮应停下（已暂停）。失败则跳过并继续。"""
        self.current_task_id = task_id
        self.task_status[task_id] = TaskStatus.RUNNING
        self.add_log(name, "正在执行", "开始执行。")
        executor = self._require_executor()
        if kind == "shop":
            outcome = executor.run_shop(self.should_stop)
        elif kind == "pudding":
            outcome = executor.run_pudding_ticket(self.should_stop)
        elif kind == "seram_star_coin":
            outcome = executor.run_seram_star_coin(self.should_stop)
        elif kind == "sweep_2_11_3":
            outcome = executor.run_sweep_2_11_3(self.sweep_2_11_3_count, self.should_stop)
        elif kind == "weekly_castle":
            outcome = executor.run_weekly_castle(self.should_stop)
        elif kind == "weekly_crystal_mine":
            outcome = executor.run_weekly_crystal_mine(self.should_stop)
        elif kind == "weekly_challenge":
            outcome = executor.run_weekly_challenge(self.challenge_city, self.should_stop)
        elif kind == "egg_hatch":
            outcome = executor.run_egg_hatch(self.should_stop)
        elif kind == "egg_hatch_pudding":
            outcome = executor.run_egg_hatch_pudding(self.should_stop)
        elif kind == "event_double_mine":
            outcome = executor.run_event_double_mine(self.should_stop)
        elif kind == "event_double_slime":
            outcome = executor.run_event_double_slime(self.should_stop)
        else:
            raise ValueError(f"未知步骤：{kind}")
        return self._apply_outcome(task_id, name, outcome, shop=True)

    def _on_sweep_progress(
        self,
        current_id: str | None,
        done_ids: tuple[str, ...],
        failed_ids: tuple[str, ...],
    ) -> None:
        """扫城过程中，按执行器报的进度更新「正在执行 / 待领取 / 失败」。"""
        catalog = catalog_by_id()

        def name_of(quest_id: str) -> str:
            item = catalog.get(quest_id)
            return item.name if item else quest_id

        for quest_id in done_ids:
            if quest_id in self._sweep_logged_done:
                continue
            self._sweep_logged_done.add(quest_id)
            self.mark_work_done(quest_id)
            self.add_log(name_of(quest_id), "待领取", "活已干完，尚未领取奖励。")

        for quest_id in failed_ids:
            if quest_id in self._sweep_logged_failed:
                continue
            self._sweep_logged_failed.add(quest_id)
            self.task_status[quest_id] = TaskStatus.FAILED
            self.add_log(name_of(quest_id), "失败", "本条失败，已跳过并继续下一项。")

        if not current_id or current_id not in self._sweep_allowed:
            # 只是赶路/看板子：把还挂着「正在执行」的那条退回待执行，不写「正在执行」。
            previous = self._sweep_current
            if (
                previous
                and previous in self._sweep_allowed
                and self.task_status.get(previous) is TaskStatus.RUNNING
            ):
                self.task_status[previous] = TaskStatus.TODO
            if not current_id:
                self._sweep_current = None
            return
        if current_id == self._sweep_current:
            return
        if self.task_status.get(current_id) not in {TaskStatus.TODO, TaskStatus.RUNNING}:
            return
        # 上一条还在 RUNNING（既没完成也没失败）：退回待执行
        previous = self._sweep_current
        if (
            previous
            and previous in self._sweep_allowed
            and self.task_status.get(previous) is TaskStatus.RUNNING
        ):
            self.task_status[previous] = TaskStatus.TODO
        self._sweep_current = current_id
        self.task_status[current_id] = TaskStatus.RUNNING
        self.current_task_id = current_id
        if current_id not in self._sweep_logged_running:
            self._sweep_logged_running.add(current_id)
            self.add_log(name_of(current_id), "正在执行", "")

    def _run_sweep(self, allowed: frozenset[str]) -> bool:
        self._sweep_allowed = allowed
        self._sweep_current = None
        if not self._resuming:
            # 继续扫城时别清：已经记过的「待领取」「失败」不要重复写日志。
            self._sweep_logged_running.clear()
            self._sweep_logged_done.clear()
            self._sweep_logged_failed.clear()
        # 不提前标「正在执行」：赶路/看板阶段还没接取任何委托，
        # 具体哪一条在跑由执行器每帧报的进度决定。
        self.current_task_id = None
        try:
            first_recipe_for_sweep(allowed_ids=allowed)
        except RuntimeError as exc:
            self.add_log("每日委托", "已跳过", str(exc))
            return True
        self.add_log("每日委托", "正在执行", "按高/中/低扫已勾选的委托。")
        outcome = self._require_executor().run_sweep(
            allowed, self.should_stop, on_progress=self._on_sweep_progress
        )
        # 逐条回写
        for quest_id in outcome.completed_ids:
            self.mark_work_done(quest_id)
            if quest_id in self._sweep_logged_done:
                continue        # 进度回调里已经记过这一条
            item = catalog_by_id().get(quest_id)
            self.add_log(item.name if item else quest_id, "待领取", "活已干完，尚未领取奖励。")
        for quest_id in outcome.failed_ids:
            self.task_status[quest_id] = TaskStatus.FAILED
            if quest_id in self._sweep_logged_failed:
                continue        # 进度回调里已经记过这一条
            item = catalog_by_id().get(quest_id)
            reason = "本条失败，已跳过并继续下一项。"
            if quest_id == outcome.stopped_quest_id:
                # 整轮停下时卡住的那条：如实说明是停住了，不是「跳过继续」。
                reason = (
                    "扫城总超时停止，本条未完成。"
                    if outcome.stop_reason == "timeout"
                    else "扫城中途停止，本条未完成。"
                )
            self.add_log(item.name if item else quest_id, "失败", reason)
        for quest_id in outcome.skipped_ids:
            self.task_status[quest_id] = TaskStatus.SKIPPED
            item = catalog_by_id().get(quest_id)
            self.add_log(item.name if item else quest_id, "已跳过", "已跳过，不占次数。")
        # 「今日未出现」只在扫城真正跑完时才写：中途停下时还没跑到的城必须保持待执行。
        if outcome.status == "done":
            for quest_id in outcome.absent_ids:
                # 今日未出现：不算失败，不用失败红。
                self.task_status[quest_id] = TaskStatus.ABSENT
                item = catalog_by_id().get(quest_id)
                self.add_log(item.name if item else quest_id, "今日未出现", "今天协会板上没刷出来，不算失败，也不占次数。")
            # 勾了但执行器没提到的，视为今日未出现。
            mentioned = set(outcome.completed_ids) | set(outcome.failed_ids) | set(outcome.skipped_ids) | set(outcome.absent_ids)
            for quest_id in allowed:
                if quest_id not in mentioned and self.task_status.get(quest_id) in {TaskStatus.TODO, TaskStatus.RUNNING}:
                    self.task_status[quest_id] = TaskStatus.ABSENT
        if outcome.status == "paused":
            self.add_log("每日委托", "已暂停", outcome.message or "已暂停。")
            self._finish_paused()
            return False
        if outcome.status == "failed":
            self.add_log("每日委托", "失败", outcome.message or "扫城遇到失败，已尽量继续。")
        else:
            self.add_log("每日委托", "待领取" if self.has_pending_claim() else "待机", outcome.message or "扫城结束。")
        self._persist_today_status()
        return True

    def _run_claim(self) -> bool:
        name = "领取奖励"
        self.current_task_id = "claim"
        self.add_log(name, "正在执行", "满次数或没有更多可做之后，一起领取已做完的委托奖励。")
        outcome = self._require_executor().run_claim(self.should_stop)
        if outcome.status == "paused":
            self.add_log(name, "已暂停", outcome.message or "已暂停。")
            self._finish_paused()
            return False
        if outcome.status == "done":
            self.mark_claimed(list(outcome.completed_ids) if outcome.completed_ids else None)
            self.add_log(name, "已完成", outcome.message or "已经领到奖励。")
            self._persist_today_status()
            return True
        self.add_log(name, "失败", outcome.message or "领取失败。已做完的委托仍是待领取。")
        self._persist_today_status()
        return True

    def _apply_outcome(self, task_id: str, name: str, outcome: StepOutcome, *, shop: bool) -> bool:
        if outcome.status == "paused":
            self.add_log(name, "已暂停", outcome.message or "已暂停。")
            self._finish_paused()
            return False
        if outcome.status == "done":
            self.mark_work_done(task_id)
            label = "已完成" if shop else "待领取"
            self.add_log(name, label, outcome.message or ("购买完成。" if shop else "活已干完，尚未领取奖励。"))
            return True
        if outcome.status == "skipped":
            self.task_status[task_id] = TaskStatus.SKIPPED
            self.add_log(name, "已跳过", outcome.message or "已跳过，继续下一项。")
            self._persist_today_status()
            return True
        self.task_status[task_id] = TaskStatus.FAILED
        self.add_log(name, "失败", outcome.message or "失败，已跳过并继续下一项。")
        self._persist_today_status()
        return True

    def _require_executor(self) -> TaskExecutor:
        if self._executor is None:
            self._executor = LiveTaskExecutor()
        return self._executor

    # ---------- 给窗口的快照 ----------
    def snapshot(self) -> dict:
        now = self._clock()
        weekdays = "一二三四五六日"
        date_text = f"{now.year}年{now.month}月{now.day}日 星期{weekdays[now.weekday()]}"
        shop = shop_item()
        checked_commissions = [
            recipe for recipe in runnable_commissions() if recipe.quest_id in self.checked
        ]
        pudding = pudding_item()
        seram_star_coin = seram_star_coin_item()
        sweep_task = sweep_2_11_3_item()
        shop_checked = SHOP_TASK_ID in self.checked
        pudding_checked = PUDDING_TICKET_TASK_ID in self.checked
        seram_star_coin_checked = SERAM_STAR_COIN_TASK_ID in self.checked
        bits = []
        if shop_checked:
            bits.append("购买商品")
        if pudding_checked:
            bits.append("兑换布丁挑战券")
        if seram_star_coin_checked:
            bits.append("购买赛拉姆之星硬币")
        if EGG_HATCH_TASK_ID in self.checked:
            bits.append("自助孵蛋")
        if EGG_HATCH_PUDDING_TASK_ID in self.checked:
            bits.append("孵布丁史莱姆")
        if SWEEP_2_11_3_TASK_ID in self.checked:
            bits.append("扫荡 2-11-3")
        if checked_commissions:
            bits.append(f"{len(checked_commissions)} 条委托")
        if WEEKLY_CHALLENGE in self.checked:
            bits.append("挑战赛")
        # 挑战赛算日常，不占「N 条周常」。
        checked_weeklies = [
            item
            for item in weekly_items()
            if item.task_id in self.checked and item.task_id != WEEKLY_CHALLENGE
        ]
        if checked_weeklies:
            bits.append(f"{len(checked_weeklies)} 条周常")
        checked_events = [item for item in event_items() if item.task_id in self.checked]
        if checked_events:
            bits.append("、".join(item.name for item in checked_events))
        if bits:
            if len(bits) == 1:
                joined = bits[0]
            else:
                joined = "、".join(bits[:-1]) + "和 " + bits[-1]
            hero_desc = (
                f"已勾选{joined}。"
                "委托出现在协会板上才会接，满 "
                f"{config.DAILY_COMMISSION_CAP} 次后一起领取奖励。"
            )
        else:
            hero_desc = "还没有勾选任何任务。一键开始只执行已勾选的任务。"
        elapsed = self.format_duration(self.elapsed_seconds())
        if self.run_status is RunStatus.RUNNING:
            hero_title = f"正在做日常 · 已运行 {elapsed}"
            label = self._current_task_label()
            # 没有当前任务（「还没开始」）或查不到名字（返回 id）时，保留原来的「已勾选…」说明。
            if label and label != "还没开始" and label != self.current_task_id:
                hero_desc = f"正在做：{label}"
        elif self.run_status is RunStatus.PAUSED:
            hero_title = f"已暂停 · 已运行 {elapsed}"
        elif self.commissions_done_count() >= config.DAILY_COMMISSION_CAP and self.has_pending_claim():
            hero_title = "委托已做完，待领取奖励"
        elif all(
            self.task_status.get(item.task_id) is TaskStatus.DONE
            for item in all_catalog_items()
            if item.task_id in self.checked and item.implemented
        ) and (shop_checked or checked_commissions):
            hero_title = "今日已勾选的任务已完成"
        else:
            hero_title = "还没开始做日常"
        if self.run_status is RunStatus.IDLE and self._ever_ran:
            hero_title = f"{hero_title} · 本次用时 {elapsed}"

        def item_payload(item: CatalogItem) -> dict:
            status = self.task_status.get(item.task_id, TaskStatus.TODO)
            payload = {
                "id": item.task_id,
                "name": item.name,
                "kind": item.kind,
                "place": item.place,
                "tier": item.tier,
                "goods": list(item.goods),
                "implemented": item.implemented,
                "note": item.note,
                "checked": item.task_id in self.checked,
                "status": status.value,
                "status_label": status.label,
            }
            return payload

        groups = [
            {"tier": label, "items": [item_payload(item) for item in rows]}
            for label, rows in commission_groups()
        ]
        done = self.commissions_done_count()
        cap = config.DAILY_COMMISSION_CAP
        game = self.current_game_status()
        return {
            "date": date_text,
            "run_status": self.run_status.value,
            "run_status_label": self.run_status.label,
            "hero_title": hero_title,
            "hero_desc": hero_desc,
            "commission_done": done,
            "commission_cap": cap,
            "shop": item_payload(shop),
            "egg_hatch": item_payload(catalog_by_id()[EGG_HATCH_TASK_ID]),
            "egg_hatch_pudding": item_payload(catalog_by_id()[EGG_HATCH_PUDDING_TASK_ID]),
            "pudding": item_payload(pudding),
            "seram_star_coin": item_payload(seram_star_coin),
            "challenge": item_payload(catalog_by_id()[WEEKLY_CHALLENGE]),
            "sweep_2_11_3": dict(
                item_payload(sweep_task), count=self.sweep_2_11_3_count
            ),
            "sweep_2_11_3_count": self.sweep_2_11_3_count,
            "challenge_city": self.challenge_city,
            "explore": {
                "mode": self.explore_mode,
                "teams": dict(self.explore_teams),
                "options": list(EXPLORE_TEAM_OPTIONS),
                "custom_teams": dict(self.explore_custom_teams),
                "custom_options": list(EXPLORE_CUSTOM_OPTIONS),
                "custom_rounds": self.explore_custom_rounds,
            },
            "challenge_cities": list(CHALLENGE_CITIES),
            "groups": groups,
            "weeklies": [item_payload(item) for item in weekly_items()],
            "events": [item_payload(item) for item in event_items()],
            "logs": [entry.to_dict() for entry in self.logs],
            "error": self._error,
            "hint": "只执行已勾选的任务",
            "pending_claim": self.has_pending_claim(),
            "game": game.to_dict(),
        }


class LiveTaskExecutor(TaskExecutor):
    """真正连 ADB 的执行器，接到现有 --live / --shop / --claim 流程。

    构造时不连模拟器；暂停时把扫城进度留着，继续时接上。
    """

    def __init__(self) -> None:
        self._paused_sweep = None      # 暂停时存下来的 SweepState

    def discard_paused_sweep(self) -> None:
        self._paused_sweep = None

    def run_shop(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.shop_buy import ShopBuyTask

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = ShopBuyTask()
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        frame_source = AdbFrameSource(device)
        clicker = AdbClicker(device)
        result = run_live(
            task,
            frame_source.grab,
            clicker,
            should_stop=should_stop,
            replay_recorder=recorder,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        if not should_stop():
            # 失败多半还停在商店里：点一次「离开」收尾，免得下一个任务从商店起步。
            try:
                frame = frame_source.grab()
                leave = task._require(frame, "shop_leave")
                if leave is not None:
                    clicker.click(*leave.box.center)
                    time.sleep(config.ACTION_INTERVAL_SEC)
            except Exception:  # noqa: BLE001 - 收尾失败不影响「失败」这个结论
                pass
        return StepOutcome(status="failed", message=result.message)

    def run_pudding_ticket(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.pudding_ticket import PuddingTicketTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = PuddingTicketTask(ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=1800,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_seram_star_coin(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.seram_star_coin import SeramStarCoinTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = SeramStarCoinTask(ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=1800,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_sweep(
        self,
        allowed_ids: frozenset[str],
        should_stop: Callable[[], bool],
        on_progress: Callable[[str | None, tuple[str, ...], tuple[str, ...]], None] | None = None,
    ) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.daily_commission import DailyCommissionTask, Phase
        from src.vision.rapid_ocr import CardTitleOcr

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        recipe = first_recipe_for_sweep(allowed_ids=allowed_ids)
        # OCR 只用来核对委托板上的卡片标题（read_text），普通帧不做整屏 OCR。
        task = DailyCommissionTask(recipe=recipe, ocr=CardTitleOcr())
        task.auto_sweep = True
        paused = self._paused_sweep
        if paused is not None and paused.allowed_ids == allowed_ids:
            # 暂停后继续：沿用原来的扫城进度，不从头扫。
            task.sweep = paused
        else:
            task.sweep = SweepState.start(allowed_ids=allowed_ids)
        task.recipe = task.sweep.travel_recipe()
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        def should_stop_with_progress() -> bool:
            # run_live 每帧都会问一次「要不要停」，顺手把当前进度报给界面。
            # 赶路 / 看委托板未接取（ACCEPT）时 task.recipe 只是占位导航配方，
            # 不能当成正在执行，这时报 None。
            if on_progress is not None:
                current_id = (
                    None
                    if task.phase is Phase.ACCEPT
                    else getattr(task.recipe, "quest_id", None)
                )
                on_progress(
                    current_id,
                    tuple(task.sweep.done_ids),
                    tuple(task.sweep.failed_ids),
                )
            return should_stop()

        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop_with_progress,
            replay_recorder=recorder,
            timeout_sec=3600,
        )
        # 暂停就留着进度和回放，继续时接上；其它情况清掉。
        self._paused_sweep = task.sweep if result.status == "paused" else None
        # 有委托失败跳过就别删回放：留着截图排查失败原因。
        if result.status == "done" and not task.sweep.failed_ids:
            shutil.rmtree(recorder.directory, ignore_errors=True)
        return sweep_outcome_from_live(
            result.status,
            result.message,
            done_ids=tuple(task.sweep.done_ids),
            finished_ids=tuple(task.sweep.finished_ids),
            allowed_ids=allowed_ids,
            current_quest_id=getattr(task.recipe, "quest_id", None),
            failed_sweep_ids=tuple(task.sweep.failed_ids),
            last_step_status=getattr(result.last, "status", "") or "",
        )

    def run_egg_hatch(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.egg_hatch import EggHatchTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = EggHatchTask(ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=1800,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_egg_hatch_pudding(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.egg_hatch import EggHatchTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = EggHatchTask(ocr=RapidOcrProvider(), pudding_only=True)
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=1800,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_explore_team(
        self,
        teams: dict[str, str],
        should_stop: Callable[[], bool],
        custom: bool = False,
    ) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.explore_team import ExploreTeamTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = ExploreTeamTask(teams, ocr=RapidOcrProvider(), custom=custom)
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=1800,
        )
        failed_ids = tuple(t for t in ("A", "B", "C") if t in task.failed_reasons)
        failed_reasons = dict(task.failed_reasons)
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(
                status="paused",
                message=result.message,
                failed_ids=failed_ids,
                failed_reasons=failed_reasons,
            )
        if result.status == "done":
            return StepOutcome(
                status="done",
                message=result.message,
                failed_ids=failed_ids,
                failed_reasons=failed_reasons,
            )
        return StepOutcome(
            status="failed",
            message=result.message,
            failed_ids=failed_ids,
            failed_reasons=failed_reasons,
        )

    def run_sweep_2_11_3(self, count: int, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.sweep_2_11_3 import Sweep2113Task
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = Sweep2113Task(count=count, ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=1800,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_weekly_castle(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.weekly_castle import WeeklyCastleTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = WeeklyCastleTask(ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=3600,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_weekly_crystal_mine(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.weekly_crystal_mine import WeeklyCrystalMineTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = WeeklyCrystalMineTask(ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=3600,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_event_double_slime(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.event_double_slime import EventDoubleSlimeTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = EventDoubleSlimeTask(ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=7200,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_event_double_mine(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.event_double_mine import EventDoubleMineTask
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = EventDoubleMineTask(ocr=RapidOcrProvider())
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=3600,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_weekly_challenge(self, city: str, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.weekly_challenge import WeeklyChallengeTask, city_by_name
        # 和委托一样用卡片标题 OCR：整屏识别会把关卡图左上角「北赛拉姆地区」读进去，
        # 公共寻路据此认错地方。
        from src.vision.rapid_ocr import CardTitleOcr

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = WeeklyChallengeTask(ocr=CardTitleOcr(), city=city_by_name(city))
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
            timeout_sec=3600,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)

    def run_claim(self, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.claim_dailies import ClaimDailiesTask

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = ClaimDailiesTask()
        recorder = ReplayRecorder(
            directory=Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
        result = run_live(
            task,
            AdbFrameSource(device).grab,
            AdbClicker(device),
            should_stop=should_stop,
            replay_recorder=recorder,
        )
        if result.status == "done":
            shutil.rmtree(recorder.directory, ignore_errors=True)
        if result.status == "paused":
            return StepOutcome(status="paused", message=result.message)
        if result.status == "done":
            return StepOutcome(status="done", message=result.message)
        return StepOutcome(status="failed", message=result.message)


