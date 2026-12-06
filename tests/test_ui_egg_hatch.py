"""孵化蛋页：清单条目、snapshot 字段，以及只勾孵蛋跑一轮。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from src.ui.catalog import EGG_HATCH_TASK_ID, catalog_by_id
from src.ui.session import RunStatus, StepOutcome, TaskExecutor, TaskStatus, UiSession
from src.ui.session import SHANGHAI
from src.ui.game_status import online_status_for_tests
from src.ui.catalog import all_catalog_items


class EggFakeExecutor(TaskExecutor):
    """只关心孵蛋：其它任务都当成已完成，并记录有没有被调用。"""

    def __init__(self) -> None:
        self.egg_calls = 0
        self.claim_calls = 0
        self.other_calls: list[str] = []

    def run_shop(self, should_stop):
        self.other_calls.append("shop")
        return StepOutcome(status="done", message="商店完成。")

    def run_sweep(self, allowed_ids, should_stop):
        self.other_calls.append("sweep")
        return StepOutcome(status="done", message="扫城完成。")

    def run_claim(self, should_stop):
        self.claim_calls += 1
        return StepOutcome(status="done", message="领奖完成。")

    def run_weekly_castle(self, should_stop):
        self.other_calls.append("castle")
        return StepOutcome(status="done", message="古堡完成。")

    def run_weekly_crystal_mine(self, should_stop):
        self.other_calls.append("mine")
        return StepOutcome(status="done", message="矿洞完成。")

    def run_weekly_challenge(self, city, should_stop):
        self.other_calls.append("challenge")
        return StepOutcome(status="done", message="挑战赛完成。")

    def run_egg_hatch(self, should_stop):
        self.egg_calls += 1
        if should_stop():
            return StepOutcome(status="paused", message="已暂停。")
        return StepOutcome(status="done", message="自助孵蛋结束（放好 4 颗蛋）。")

    def run_pudding_ticket(self, should_stop):
        self.other_calls.append("pudding")
        return StepOutcome(status="done", message="布丁完成。")

    def run_sweep_2_11_3(self, count, should_stop):
        self.other_calls.append("sweep_2_11_3")
        return StepOutcome(status="done", message="扫荡完成。")


def _session(tmp_path: Path, executor: EggFakeExecutor) -> UiSession:
    return UiSession(
        preferences_path=tmp_path / "ui_preferences.json",
        executor=executor,
        clock=lambda: datetime(2026, 12, 6, 12, 0, tzinfo=SHANGHAI),
        status_probe=lambda: online_status_for_tests(online=True),
    )


def test_catalog_has_egg_hatch_item():
    item = catalog_by_id()[EGG_HATCH_TASK_ID]

    assert item.kind == "egg_hatch"
    assert item.name == "自助孵蛋"
    assert "培育室" in (item.place or "")
    assert item in all_catalog_items()


def test_snapshot_carries_egg_hatch(tmp_path):
    session = _session(tmp_path, EggFakeExecutor())

    snapshot = session.snapshot()

    assert "egg_hatch" in snapshot
    assert snapshot["egg_hatch"]["id"] == EGG_HATCH_TASK_ID
    assert snapshot["egg_hatch"]["kind"] == "egg_hatch"


def test_one_click_does_not_run_egg_hatch(tmp_path):
    """一键开始不再跑孵蛋（它有自己的按钮）。"""
    executor = EggFakeExecutor()
    session = _session(tmp_path, executor)
    for item in all_catalog_items():
        session.set_checked(item.task_id, True)

    session.start()
    if session._thread is not None:
        session._thread.join(timeout=10)

    assert executor.egg_calls == 0
    assert session.task_status[EGG_HATCH_TASK_ID] is not TaskStatus.DONE


def test_start_egg_hatch_runs_only_egg_hatch(tmp_path):
    executor = EggFakeExecutor()
    session = _session(tmp_path, executor)

    session.start_egg_hatch()
    if session._thread is not None:
        session._thread.join(timeout=10)

    assert executor.egg_calls == 1
    assert session.task_status[EGG_HATCH_TASK_ID] is TaskStatus.DONE
    assert executor.claim_calls == 0
    assert executor.other_calls == [], "只该跑孵蛋，商店/扫城/领奖都不碰"
    assert session.run_status is RunStatus.IDLE
