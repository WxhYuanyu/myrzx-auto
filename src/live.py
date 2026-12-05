"""--live 循环：截图 → 规划 → 执行。默认关闭，需显式打开。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config
from src.diagnostics.replay import ReplayRecorder
from src.interaction import Clicker
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask

logger = logging.getLogger("myrzx.live")


@dataclass
class LiveRunResult:
    status: str
    message: str
    steps: int = 0
    last: StepResult | None = None
    history: list[str] = field(default_factory=list)


def _recover_sweep_stuck(task: DailyCommissionTask) -> bool:
    """卡住时给任务一次「换下一条继续」的机会。没有这个能力就返回 False。"""
    recover = getattr(task, "recover_from_stuck", None)
    if not callable(recover):
        return False
    try:
        return bool(recover())
    except Exception:  # noqa: BLE001 - 恢复失败就按原逻辑停下，不吞掉后续流程
        logger.warning("卡住后尝试换下一条时出错，按原逻辑停下", exc_info=True)
        return False


def is_sweep_action(action: PlannedAction | None) -> bool:
    if action is None or action.kind != "click":
        return False
    return "扫荡" in (action.label or "")


def _sleep_interruptible(
    sleep: Callable[[float], None],
    wait_for: float,
    should_stop: Callable[[], bool] | None,
    now: Callable[[], float],
) -> bool:
    """等待时也能响应暂停。没有停止钩子时，行为与直接 sleep 相同。"""
    if should_stop is None:
        sleep(wait_for)
        return False
    deadline = now() + max(0.0, wait_for)
    while now() < deadline:
        if should_stop():
            return True
        remaining = deadline - now()
        if remaining <= 0:
            break
        sleep(min(0.05, remaining))
    return False


def run_live(
    task: DailyCommissionTask,
    grab: Callable[[], np.ndarray],
    clicker: Clicker,
    *,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    timeout_sec: float | None = None,
    max_steps: int | None = None,
    log: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    replay_recorder: ReplayRecorder | None = None,
) -> LiveRunResult:
    """按当前画面一路执行到完成、停住或超时。

    从世界地图、区域地图、城镇或协会都能起步；认不出的中间页先等，
    不会点「扫荡」。战斗中只在出现「跳过剧情」时点击，其余时间等待。
    should_stop 用于桌面 UI 的立即暂停：在每一步开始、点击之前和等待期间检查，
    不会等整条委托跑完。不传时命令行 --live 行为不变。
    暂停钩子不会改变战斗中的规划：一旦 IN_BATTLE，认不出的帧仍继续等待胜利。
    replay_recorder 为旁路截图记录的钩子；不传时按 config 开关决定，保存失败
    不影响主循环。它只观察 frame 与规划结果，不改变何时点击、点哪里、何时停止。
    """
    timeout_sec = config.LIVE_TIMEOUT_SEC if timeout_sec is None else timeout_sec
    emit = log or (lambda _line: None)
    deadline = now() + timeout_sec
    if replay_recorder is None:
        replay_dir = Path(config.REPLAY_DIR) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        replay_recorder = ReplayRecorder(
            directory=replay_dir,
            enabled=bool(config.REPLAY_RECORD_ENABLED),
        )
    steps = 0
    history: list[str] = []
    miss_streak = 0
    same_streak = 0
    last_key: tuple | None = None
    last_result: StepResult | None = None
    last_frame_sig: np.ndarray | None = None

    def _paused() -> LiveRunResult:
        message = "已暂停。"
        emit(message)
        return LiveRunResult("paused", message, steps, last_result, history)

    while now() < deadline:
        if should_stop is not None and should_stop():
            return _paused()
        if max_steps is not None and steps >= max_steps:
            message = f"已达到最大步数 {max_steps}，停止。"
            emit(message)
            return LiveRunResult("timeout", message, steps, last_result, history)

        frame = grab()
        frame_sig = _frame_signature(frame)
        result = task.plan(frame)
        # 旁路：保存当前画面与判定，失败只记日志，绝不改变后续控制流。
        replay_recorder.record(frame, result)
        last_result = result
        steps += 1
        line = _format_step(steps, result)
        history.append(line)
        emit(line)
        logger.info("%s", line)

        if result.status == "done":
            message = result.message or "委托已完成。"
            emit(message)
            return LiveRunResult("done", message, steps, result, history)

        action = result.action
        if is_sweep_action(action) and not getattr(task, "allow_sweep", False):
            message = "计划要点「扫荡」，已停止以免误点。"
            emit(message)
            return LiveRunResult("refused", message, steps, result, history)

        key = (
            result.status,
            result.scene.value if result.scene is not None else "",
            action.kind if action else "",
            action.label if action else "",
            action.x if action else None,
            action.y if action else None,
        )
        if key == last_key:
            # 商店清单、背包、地图找边界都会反复发出同一条滑动。
            # 只有画面也几乎没变，才算卡住；清单还在动时不能提前停。
            if (
                action is not None
                and action.kind == "swipe"
                and _frame_moved(last_frame_sig, frame_sig)
            ):
                same_streak = 0
            else:
                same_streak += 1
        else:
            same_streak = 0
            last_key = key
        last_frame_sig = frame_sig

        if result.status in {"halt_missing", "unknown"}:
            miss_streak += 1
            if miss_streak >= config.LIVE_UNKNOWN_RETRY:
                message = result.message or (
                    action.message if action else "无法继续"
                )
                emit(f"停止：{message}")
                return LiveRunResult("halted", message, steps, result, history)
            if _sleep_interruptible(sleep, config.CONFIRM_POLL_SEC, should_stop, now):
                return _paused()
            continue
        miss_streak = 0

        if result.status == "waiting_battle" or (action and action.kind == "wait"):
            if result.status != "waiting_battle" and same_streak >= config.LIVE_STUCK_LIMIT:
                if _recover_sweep_stuck(task):
                    same_streak = 0
                    miss_streak = 0
                    continue
                message = (
                    result.message
                    or (action.message if action else None)
                    or "连续多次停在同一等待，画面没有变化，已停止。"
                )
                emit(f"停止：{message}")
                return LiveRunResult("stuck", message, steps, result, history)
            wait_for = (
                action.delay_sec
                if action and action.delay_sec
                else (
                    config.BATTLE_POLL_SEC
                    if result.status == "waiting_battle"
                    else config.CONFIRM_POLL_SEC
                )
            )
            if _sleep_interruptible(sleep, wait_for, should_stop, now):
                return _paused()
            continue

        if result.status == "skip_unknown" or action is None:
            if same_streak >= config.LIVE_STUCK_LIMIT:
                if _recover_sweep_stuck(task):
                    same_streak = 0
                    miss_streak = 0
                    continue
                message = (
                    result.message
                    or (action.message if action else None)
                    or "连续多次无法规划下一步，已停止。"
                )
                emit(f"停止：{message}")
                return LiveRunResult("stuck", message, steps, result, history)
            if _sleep_interruptible(sleep, config.CONFIRM_POLL_SEC, should_stop, now):
                return _paused()
            continue

        if action.kind == "halt":
            message = action.message or result.message or action.label
            emit(f"停止：{message}")
            return LiveRunResult("halted", message, steps, result, history)

        if should_stop is not None and should_stop():
            return _paused()

        if action.kind == "click":
            if action.x is None or action.y is None:
                message = f"点击「{action.label}」缺少坐标，已停止。"
                emit(message)
                return LiveRunResult("halted", message, steps, result, history)
            if same_streak >= config.LIVE_STUCK_LIMIT:
                if _recover_sweep_stuck(task):
                    same_streak = 0
                    miss_streak = 0
                    continue
                message = (
                    f"连续 {same_streak + 1} 次计划点击「{action.label}」"
                    f"@ ({action.x}, {action.y})，画面没有变化，已停止。"
                )
                emit(message)
                return LiveRunResult("stuck", message, steps, result, history)
            click_kwargs = {}
            if getattr(action, "hold_ms", None):
                click_kwargs["hold_ms"] = action.hold_ms
            if getattr(action, "confirm_gone", False):
                from src.tasks import verbs

                clicker.click(action.x, action.y, **click_kwargs)
                # 必须用单独的时限，不能改写外层 live 循环的 deadline。
                # 否则等「出门」消失若接近 CONFIRM_TIMEOUT_SEC（默认 8 秒），
                # 随后点「商店」时整次运行会被误判为已超时而直接结束。
                gone_deadline = now() + config.CONFIRM_TIMEOUT_SEC
                disappeared = False
                while now() < gone_deadline:
                    if _sleep_interruptible(sleep, config.CONFIRM_POLL_SEC, should_stop, now):
                        return _paused()
                    frame = grab()
                    if not verbs.ranch_exit_still_visible(task, frame):
                        disappeared = True
                        break
                if not disappeared:
                    message = verbs.RANCH_EXIT_TIMEOUT_MESSAGE
                    emit(f"停止：{message}")
                    return LiveRunResult("stuck", message, steps, result, history)
                continue
            clicker.click(action.x, action.y, **click_kwargs)
            sleep(action.delay_sec or config.ACTION_INTERVAL_SEC)
            continue

        if action.kind == "swipe":
            swipe = getattr(clicker, "swipe", None)
            if not callable(swipe) or None in (
                action.x,
                action.y,
                action.x2,
                action.y2,
            ):
                message = "需要滑动画面，但当前点击后端不能滑动，已停止。"
                emit(message)
                return LiveRunResult("halted", message, steps, result, history)
            if same_streak >= config.LIVE_STUCK_LIMIT:
                if _recover_sweep_stuck(task):
                    same_streak = 0
                    miss_streak = 0
                    continue
                label = action.label or ""
                if any(word in label for word in ("清单", "商店", "背包")):
                    message = "清单滑动多次后画面没有变化，已停止。"
                else:
                    message = "地图滑动多次后仍看不到目标，已停止。"
                emit(message)
                return LiveRunResult("stuck", message, steps, result, history)
            swipe(action.x, action.y, action.x2, action.y2)
            sleep(action.delay_sec or config.ACTION_INTERVAL_SEC)
            continue

        message = f"未处理的动作：{action.kind} {action.label}"
        emit(message)
        return LiveRunResult("halted", message, steps, result, history)

    message = f"在 {timeout_sec:.0f} 秒内没有完成委托，已停止。"
    emit(message)
    return LiveRunResult("timeout", message, steps, last_result, history)


def _frame_signature(frame: np.ndarray) -> np.ndarray | None:
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    gray = frame if frame.ndim == 2 else frame.mean(axis=2)
    step_y = max(1, gray.shape[0] // 48)
    step_x = max(1, gray.shape[1] // 32)
    return gray[::step_y, ::step_x]


def _frame_moved(previous: np.ndarray | None, current: np.ndarray | None) -> bool:
    if previous is None or current is None:
        return True
    if previous.shape != current.shape:
        return True
    diff = float(np.mean(np.abs(previous.astype(np.int16) - current.astype(np.int16))))
    return diff >= 6.0


def _format_step(steps: int, result: StepResult) -> str:
    action = result.action.brief() if result.action else "无动作"
    return f"[{steps}] {result.scene.zh_name} / {result.status} → {action}"
