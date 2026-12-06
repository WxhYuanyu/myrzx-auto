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
    SHOP_TASK_ID,
    EGG_HATCH_TASK_ID,
    WEEKLY_CHALLENGE,
    WEEKLY_CRYSTAL_MINE,
    WEEKLY_FOREST_CASTLE,
    CatalogItem,
    all_catalog_items,
    catalog_by_id,
    commission_groups,
    pudding_item,
    sweep_2_11_3_item,
    SWEEP_2_11_3_TASK_ID,
    runnable_commissions,
    shop_item,
    weekly_items,
)
from src.ui.game_status import OFFLINE_HINT, GameStatus, probe_emulator_online
from src.ui import today_status
from src.ui.preferences import (
    CHALLENGE_CITIES,
    DEFAULT_CHALLENGE_CITY,
    DEFAULT_SWEEP_2_11_3_COUNT,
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
    ) -> StepOutcome:
        raise NotImplementedError

    def run_claim(self, should_stop: Callable[[], bool]) -> StepOutcome:
        raise NotImplementedError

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

    def run_pudding_ticket(self, should_stop: Callable[[], bool]) -> StepOutcome:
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
        self._status_probe = status_probe or probe_emulator_online
        prefs = load_preferences(preferences_path)
        self.checked: set[str] = set(prefs["checked"])
        self.sweep_2_11_3_count = int(
            prefs.get("sweep_2_11_3_count", DEFAULT_SWEEP_2_11_3_COUNT)
        )
        self.challenge_city = str(prefs.get("challenge_city", DEFAULT_CHALLENGE_CITY))
        self.run_status = RunStatus.IDLE
        self.task_status: dict[str, TaskStatus] = {
            item.task_id: TaskStatus.TODO for item in all_catalog_items()
        }
        self._restore_today_status()
        self.logs: list[LogEntry] = []
        self._stop = threading.Event()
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
        else:
            self.checked.discard(task_id)
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=self.challenge_city,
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
        )
        return self.snapshot()

    def set_challenge_city(self, city: str) -> dict:
        """设置周常「挑战赛」在哪座城打（五个城之一），并落盘。"""
        name = str(city or "").strip()
        if name not in CHALLENGE_CITIES:
            return self.snapshot()
        self.challenge_city = name
        save_preferences(
            self.checked_ids(),
            path=self._preferences_path,
            sweep_2_11_3_count=self.sweep_2_11_3_count,
            challenge_city=name,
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
            SWEEP_2_11_3_TASK_ID,
            WEEKLY_FOREST_CASTLE,
            WEEKLY_CRYSTAL_MINE,
            WEEKLY_CHALLENGE,
            EGG_HATCH_TASK_ID,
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

    def should_stop(self) -> bool:
        return self._stop.is_set()

    def pause(self) -> None:
        """立即请求暂停。正在跑的 live 循环会在下一步或等待间隙停下。"""
        self._stop.set()
        with self._lock:
            if self.run_status is RunStatus.RUNNING:
                self.run_status = RunStatus.PAUSED
                if self.current_task_id:
                    current = self.task_status.get(self.current_task_id)
                    if current is TaskStatus.RUNNING:
                        self.task_status[self.current_task_id] = TaskStatus.PAUSED
                self.add_log("系统", "已暂停", "已请求立即暂停，不会等整条委托跑完。")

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
        self._stop.clear()
        self._error = None
        self.run_status = RunStatus.RUNNING
        # 重新开始时，未完成的条目回到待执行，已完成/待领取保留。
        for task_id, status in list(self.task_status.items()):
            if status in {TaskStatus.FAILED, TaskStatus.SKIPPED, TaskStatus.ABSENT, TaskStatus.PAUSED, TaskStatus.UNAVAILABLE, TaskStatus.RUNNING}:
                if self.task_status[task_id] is not TaskStatus.CLAIM:
                    self.task_status[task_id] = TaskStatus.TODO
        if background:
            self._thread = threading.Thread(target=self.run_sequence, name="myrzx-ui-run", daemon=True)
            self._thread.start()
        else:
            self.run_sequence()

    def start_egg_hatch(self, *, background: bool = True) -> None:
        """孵蛋页自己的「开始孵蛋」：只跑自助孵蛋，不扫城、不领奖。"""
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
        self._stop.clear()
        self._error = None
        self.run_status = RunStatus.RUNNING
        egg_status = self.task_status.get(EGG_HATCH_TASK_ID)
        if egg_status in {
            TaskStatus.FAILED,
            TaskStatus.SKIPPED,
            TaskStatus.ABSENT,
            TaskStatus.PAUSED,
            TaskStatus.UNAVAILABLE,
            TaskStatus.RUNNING,
        }:
            self.task_status[EGG_HATCH_TASK_ID] = TaskStatus.TODO
        if background:
            self._thread = threading.Thread(
                target=self.run_egg_hatch_only, name="myrzx-ui-egg-hatch", daemon=True
            )
            self._thread.start()
        else:
            self.run_egg_hatch_only()

    def run_egg_hatch_only(self) -> None:
        """线程目标：只跑自助孵蛋这一项。"""
        try:
            item = catalog_by_id()[EGG_HATCH_TASK_ID]
            self._run_one(EGG_HATCH_TASK_ID, item.name, "egg_hatch")
        except Exception as exc:  # noqa: BLE001 - 窗口线程里不能把异常吞没成崩溃
            self._error = str(exc)
            self.add_log("系统", "失败", f"运行出错：{exc}")
            self.run_status = RunStatus.IDLE
        finally:
            self.current_task_id = None
            if self.run_status is RunStatus.RUNNING:
                self.run_status = RunStatus.IDLE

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
            if self.run_status is RunStatus.RUNNING:
                self.run_status = RunStatus.IDLE

    def _run_sequence_body(self) -> None:
        catalog = catalog_by_id()
        # 周常：已接入的直接跑，未接入的明确提示后继续别的任务。
        for weekly in weekly_items():
            if self.should_stop():
                self._finish_paused()
                return
            if weekly.task_id not in self.checked:
                continue
            if weekly.implemented:
                if weekly.task_id == WEEKLY_CHALLENGE:
                    kind = "weekly_challenge"
                elif weekly.task_id == WEEKLY_CRYSTAL_MINE:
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

        if self.should_stop():
            self._finish_paused()
            return

        if self.should_stop():
            self._finish_paused()
            return

        if SHOP_TASK_ID in self.checked:
            if not self._run_one(SHOP_TASK_ID, catalog[SHOP_TASK_ID].name, "shop"):
                return

        if PUDDING_TICKET_TASK_ID in self.checked:
            if not self._run_one(
                PUDDING_TICKET_TASK_ID, catalog[PUDDING_TICKET_TASK_ID].name, "pudding"
            ):
                return

        if SWEEP_2_11_3_TASK_ID in self.checked:
            if not self._run_one(
                SWEEP_2_11_3_TASK_ID,
                catalog[SWEEP_2_11_3_TASK_ID].name,
                "sweep_2_11_3",
            ):
                return

        allowed = self.allowed_commission_ids()
        if allowed:
            if self.should_stop():
                self._finish_paused()
                return
            if not self._run_sweep(allowed):
                return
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
        else:
            raise ValueError(f"未知步骤：{kind}")
        return self._apply_outcome(task_id, name, outcome, shop=True)

    def _run_sweep(self, allowed: frozenset[str]) -> bool:
        self.current_task_id = next(iter(allowed), None)
        # 把已勾选且仍是待执行的委托标成即将扫描；具体「正在执行」由执行器结果回写。
        running_name = "每日委托"
        try:
            first = first_recipe_for_sweep(allowed_ids=allowed)
            running_name = first.name
            self.current_task_id = first.quest_id
            self.task_status[first.quest_id] = TaskStatus.RUNNING
        except RuntimeError as exc:
            self.add_log("每日委托", "已跳过", str(exc))
            return True
        self.add_log("每日委托", "正在执行", f"按高/中/低扫已勾选的委托，从「{running_name}」开始。")
        outcome = self._require_executor().run_sweep(allowed, self.should_stop)
        # 逐条回写
        for quest_id in outcome.completed_ids:
            self.mark_work_done(quest_id)
            item = catalog_by_id().get(quest_id)
            self.add_log(item.name if item else quest_id, "待领取", "活已干完，尚未领取奖励。")
        for quest_id in outcome.failed_ids:
            self.task_status[quest_id] = TaskStatus.FAILED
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
        sweep_task = sweep_2_11_3_item()
        shop_checked = SHOP_TASK_ID in self.checked
        pudding_checked = PUDDING_TICKET_TASK_ID in self.checked
        bits = []
        if shop_checked:
            bits.append("购买商品")
        if pudding_checked:
            bits.append("兑换布丁挑战券")
        if SWEEP_2_11_3_TASK_ID in self.checked:
            bits.append("扫荡 2-11-3")
        if checked_commissions:
            bits.append(f"{len(checked_commissions)} 条委托")
        checked_weeklies = [item for item in weekly_items() if item.task_id in self.checked]
        if checked_weeklies:
            bits.append(f"{len(checked_weeklies)} 条周常")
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
        if self.run_status is RunStatus.RUNNING:
            hero_title = "正在做日常"
        elif self.run_status is RunStatus.PAUSED:
            hero_title = "已暂停"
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
            "pudding": item_payload(pudding),
            "sweep_2_11_3": dict(
                item_payload(sweep_task), count=self.sweep_2_11_3_count
            ),
            "sweep_2_11_3_count": self.sweep_2_11_3_count,
            "challenge_city": self.challenge_city,
            "challenge_cities": list(CHALLENGE_CITIES),
            "groups": groups,
            "weeklies": [item_payload(item) for item in weekly_items()],
            "logs": [entry.to_dict() for entry in self.logs],
            "error": self._error,
            "hint": "只执行已勾选的任务",
            "pending_claim": self.has_pending_claim(),
            "game": game.to_dict(),
        }


class LiveTaskExecutor(TaskExecutor):
    """接到现有 --live / --shop / --claim 流程。构造时不连模拟器。"""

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

    def run_sweep(
        self,
        allowed_ids: frozenset[str],
        should_stop: Callable[[], bool],
    ) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.daily_commission import DailyCommissionTask
        from src.vision.rapid_ocr import CardTitleOcr

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        recipe = first_recipe_for_sweep(allowed_ids=allowed_ids)
        # OCR 只用来核对委托板上的卡片标题（read_text），普通帧不做整屏 OCR。
        task = DailyCommissionTask(recipe=recipe, ocr=CardTitleOcr())
        task.auto_sweep = True
        task.sweep = SweepState.start(allowed_ids=allowed_ids)
        task.recipe = task.sweep.travel_recipe()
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

    def run_weekly_challenge(self, city: str, should_stop: Callable[[], bool]) -> StepOutcome:
        from src.adb_io import AdbClicker, AdbError, AdbFrameSource, connect_adb
        from src.live import run_live
        from src.tasks.weekly_challenge import WeeklyChallengeTask, city_by_name
        from src.vision.rapid_ocr import RapidOcrProvider

        try:
            device = connect_adb()
        except AdbError as exc:
            return StepOutcome(status="failed", message=f"未能连接模拟器 ADB: {exc}")
        task = WeeklyChallengeTask(ocr=RapidOcrProvider(), city=city_by_name(city))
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


