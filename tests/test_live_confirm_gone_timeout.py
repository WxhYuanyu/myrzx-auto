"""离开牧场的等待不能缩短整次 --live 的超时。"""

from __future__ import annotations

import numpy as np

from src import config
from src.live import run_live
from src.tasks.base import PlannedAction, StepResult
from src.vision.types import Scene


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, float(seconds))


class _Clicker:
    def __init__(self) -> None:
        self.history: list[tuple[int, int]] = []

    def click(self, x: int, y: int, *, hwnd: int | None = None, hold_ms: int | None = None) -> None:
        self.history.append((int(x), int(y)))


class ScriptedTask:
    def __init__(self, results: list[StepResult]) -> None:
        self._results = list(results)

    def plan(self, image_bgr: np.ndarray) -> StepResult:
        if not self._results:
            return StepResult(
                scene=Scene.UNKNOWN,
                reason="",
                action=None,
                status="done",
                message="买完了",
            )
        return self._results.pop(0)


def _grab() -> np.ndarray:
    return np.zeros((8, 8, 3), dtype=np.uint8)


def test_confirm_gone_wait_does_not_cut_short_the_live_timeout(monkeypatch):
    """等「出门」消失若接近 8 秒，随后点「商店」仍应继续，不能误报整次运行超时。"""
    monkeypatch.setattr(config, "CONFIRM_TIMEOUT_SEC", 8.0)
    monkeypatch.setattr(config, "CONFIRM_POLL_SEC", 0.35)
    monkeypatch.setattr(config, "ACTION_INTERVAL_SEC", 0.45)

    clock = _Clock()
    visible_until = clock.t + 7.6

    def still_visible(_task, _frame) -> bool:
        return clock.now() < visible_until

    monkeypatch.setattr("src.tasks.verbs.ranch_exit_still_visible", still_visible)

    task = ScriptedTask(
        [
            StepResult(
                scene=Scene.UNKNOWN,
                reason="",
                action=PlannedAction(
                    kind="click",
                    label="出门",
                    x=890,
                    y=1870,
                    confirm_gone=True,
                ),
                status="continue",
            ),
            StepResult(
                scene=Scene.UNKNOWN,
                reason="",
                action=PlannedAction(
                    kind="click",
                    label="商店",
                    x=685,
                    y=685,
                ),
                status="continue",
            ),
            StepResult(
                scene=Scene.UNKNOWN,
                reason="",
                action=None,
                status="done",
                message="金币商店买完了。",
            ),
        ]
    )
    clicker = _Clicker()
    result = run_live(
        task,
        _grab,
        clicker,
        sleep=clock.sleep,
        now=clock.now,
        timeout_sec=30,
        max_steps=10,
    )
    assert result.status == "done"
    assert result.message == "金币商店买完了。"
    assert clicker.history == [(890, 1870), (685, 685)]
