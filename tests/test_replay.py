"""截图回放骨架：保存/读回字段一致、回放能对照判定、旁路不影响主循环。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src import config
from src.diagnostics import replay as replay_mod
from src.diagnostics.replay import (
    ReplayRecorder,
    compare_results,
    load_step,
    replay_step,
    save_step,
)
from src.interaction import DryRunClicker
from src.live import run_live
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask
from src.vision.types import Scene


def _sample_result() -> StepResult:
    return StepResult(
        scene=Scene.ASSOCIATION,
        reason="测试：看到协会",
        action=PlannedAction(
            kind="click",
            label="委托",
            x=940,
            y=1740,
            hold_ms=120,
            delay_sec=0.5,
            message="进入委托",
        ),
        status="continue",
        message="按计划点击",
    )


def test_save_then_load_roundtrip_fields_identical(tmp_path):
    """纯函数：手工构造 StepResult 写入临时目录再读回，字段必须一致。"""
    frame = np.full((16, 24, 3), 90, dtype=np.uint8)
    result = _sample_result()
    json_path = save_step(tmp_path, 1, frame, result)

    assert json_path.exists()
    assert (tmp_path / "step-0001.png").exists()

    loaded_frame, loaded = load_step(json_path)
    assert np.array_equal(loaded_frame, frame)
    assert loaded.scene is result.scene
    assert loaded.status == result.status
    assert loaded.reason == result.reason
    assert loaded.message == result.message
    assert loaded.action is not None and result.action is not None
    for name in ("kind", "label", "x", "y", "x2", "y2", "hold_ms", "delay_sec", "message"):
        assert getattr(loaded.action, name) == getattr(result.action, name), name
    assert compare_results(result, loaded).ok


def test_compare_results_allows_small_coord_offset():
    """坐标允许 2 像素误差，其他关键字段必须一致。"""
    expected = _sample_result()
    within = _sample_result()
    within.action = replace(expected.action, x=942, y=1739)
    assert compare_results(expected, within).ok

    outside = _sample_result()
    outside.action = replace(expected.action, x=950, y=1740)
    assert not compare_results(expected, outside).ok


def test_replay_step_uses_planner_and_compares(tmp_path):
    """回放读入样本，把画面交给传入的 planner，并对照关键判定。"""
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    result = _sample_result()
    json_path = save_step(tmp_path, 2, frame, result)

    assert replay_step(json_path, lambda _img: result).ok

    changed = _sample_result()
    changed.action = PlannedAction(kind="click", label="别的按钮", x=10, y=20)
    comparison = replay_step(json_path, lambda _img: changed)
    assert not comparison.ok
    assert any("action.label" in line for line in comparison.mismatches)


def test_replay_against_stable_fixture(screens, templates, tmp_path):
    """对已稳定的现有夹具跑真实 task.plan，回放得到同样的关键字段。"""
    frame = screens["world"]
    expected = DailyCommissionTask(specs=templates).plan(frame)
    json_path = save_step(tmp_path, 1, frame, expected)

    def replayer(image_bgr: np.ndarray) -> StepResult:
        return DailyCommissionTask(specs=templates).plan(image_bgr)

    comparison = replay_step(json_path, replayer)
    assert comparison.ok, comparison.mismatches
    assert expected.action is not None
    assert expected.action.kind == "click"
    assert expected.action.label == "王城莉莉托斯"


class _ScriptedTask:
    def __init__(self, results: list[StepResult]) -> None:
        self._results = list(results)

    def plan(self, image_bgr: np.ndarray) -> StepResult:
        return self._results.pop(0)


def _grab() -> np.ndarray:
    return np.zeros((8, 8, 3), dtype=np.uint8)


def _two_steps() -> list[StepResult]:
    return [
        StepResult(
            scene=Scene.ASSOCIATION,
            reason="",
            action=PlannedAction(kind="click", label="委托", x=1, y=2),
            status="continue",
        ),
        StepResult(
            scene=Scene.LOOT_REWARD,
            reason="",
            action=None,
            status="done",
            message="完成",
        ),
    ]


def test_run_live_records_samples_when_enabled(tmp_path, monkeypatch):
    """开启保存时，run_live 在临时目录写出成对的 png + json。"""
    monkeypatch.setattr(config, "REPLAY_DIR", tmp_path)
    monkeypatch.setattr(config, "REPLAY_RECORD_ENABLED", True)
    clicker = DryRunClicker()
    result = run_live(
        _ScriptedTask(_two_steps()),
        _grab,
        clicker,
        sleep=lambda _s: None,
        timeout_sec=5,
    )

    assert result.status == "done"
    assert clicker.history == [(1, 2)]
    pngs = sorted(tmp_path.rglob("step-*.png"))
    jsons = sorted(tmp_path.rglob("step-*.json"))
    assert len(pngs) == 2 and len(jsons) == 2

    _, first = load_step(jsons[0])
    assert first.scene is Scene.ASSOCIATION
    assert first.action is not None and first.action.label == "委托"


def test_run_live_switch_off_writes_nothing_and_keeps_behavior(tmp_path, monkeypatch):
    """关闭开关时不写文件，规划结果与点击行为都不变。"""
    monkeypatch.setattr(config, "REPLAY_DIR", tmp_path)
    monkeypatch.setattr(config, "REPLAY_RECORD_ENABLED", False)
    clicker = DryRunClicker()
    result = run_live(
        _ScriptedTask(_two_steps()),
        _grab,
        clicker,
        sleep=lambda _s: None,
        timeout_sec=5,
    )

    assert result.status == "done"
    assert result.steps == 2
    assert clicker.history == [(1, 2)]
    assert list(tmp_path.rglob("*.png")) == []
    assert list(tmp_path.rglob("*.json")) == []


def test_run_live_continues_when_save_fails(monkeypatch):
    """保存失败只记日志并继续：委托循环不中断，动作不变。"""

    def boom(*_args, **_kwargs):
        raise OSError("模拟保存失败")

    monkeypatch.setattr(replay_mod, "save_step", boom)
    recorder = ReplayRecorder(directory=Path("unused"), enabled=True)
    clicker = DryRunClicker()
    result = run_live(
        _ScriptedTask(_two_steps()),
        _grab,
        clicker,
        sleep=lambda _s: None,
        timeout_sec=5,
        replay_recorder=recorder,
    )

    assert result.status == "done"
    assert result.steps == 2
    assert clicker.history == [(1, 2)]
