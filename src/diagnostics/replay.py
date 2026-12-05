"""最小截图回放骨架：把每步画面与当时的规划判定成对保存，并可重新对照。

只负责保存 / 读回 / 对照，不接入任何识别引擎，也不改变点击与滑动策略。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.tasks.base import PlannedAction, StepResult
from src.vision.types import Box, Match, Scene

logger = logging.getLogger("myrzx.diagnostics.replay")


def _scene_value(scene: Scene | None) -> str | None:
    if scene is None:
        return None
    return scene.value if isinstance(scene, Scene) else str(scene)


def _box_to_dict(box: Box) -> dict:
    return {"x": box.x, "y": box.y, "w": box.w, "h": box.h}


def _box_from_dict(data: dict) -> Box:
    return Box(x=int(data["x"]), y=int(data["y"]), w=int(data["w"]), h=int(data["h"]))


def _match_to_dict(match: Match | None) -> dict | None:
    if match is None:
        return None
    return {
        "template_id": match.template_id,
        "label": match.label,
        "scene": _scene_value(match.scene),
        "role": match.role,
        "box": _box_to_dict(match.box),
        "score": match.score,
        "scale": match.scale,
    }


def _match_from_dict(data: dict | None) -> Match | None:
    if not data:
        return None
    scene_val = data.get("scene")
    return Match(
        template_id=data["template_id"],
        label=data["label"],
        scene=Scene(scene_val) if scene_val is not None else None,
        role=data["role"],
        box=_box_from_dict(data["box"]),
        score=float(data["score"]),
        scale=float(data["scale"]),
    )


def _action_to_dict(action: PlannedAction | None) -> dict | None:
    if action is None:
        return None
    return {
        "kind": action.kind,
        "label": action.label,
        "x": action.x,
        "y": action.y,
        "x2": action.x2,
        "y2": action.y2,
        "match": _match_to_dict(action.match),
        "message": action.message,
        "delay_sec": action.delay_sec,
        "hold_ms": action.hold_ms,
    }


def _action_from_dict(data: dict | None) -> PlannedAction | None:
    if not data:
        return None
    return PlannedAction(
        kind=data["kind"],
        label=data["label"],
        x=data.get("x"),
        y=data.get("y"),
        x2=data.get("x2"),
        y2=data.get("y2"),
        match=_match_from_dict(data.get("match")),
        message=data.get("message", ""),
        delay_sec=data.get("delay_sec"),
        hold_ms=data.get("hold_ms"),
    )


def serialize_step(step_no: int, result: StepResult, image_name: str) -> dict:
    """把一次规划结果转成可 JSON 化的字典（纯函数）。"""
    return {
        "step": step_no,
        "image": image_name,
        "status": result.status,
        "scene": _scene_value(result.scene),
        "reason": result.reason,
        "message": result.message,
        "action": _action_to_dict(result.action),
        "matches": [_match_to_dict(item) for item in result.matches],
    }


def deserialize_step(data: dict) -> StepResult:
    """从字典还原 StepResult（纯函数）。"""
    scene_val = data.get("scene")
    return StepResult(
        scene=Scene(scene_val) if scene_val is not None else None,
        reason=data.get("reason", ""),
        matches=[_match_from_dict(item) for item in data.get("matches", []) if item],
        action=_action_from_dict(data.get("action")),
        status=data.get("status", "continue"),
        message=data.get("message", ""),
    )


def _write_png(path: Path, frame: np.ndarray) -> None:
    """用 imencode + tofile 写入，规避 Windows 中文路径下 cv2.imwrite 失败。"""
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("PNG 编码失败")
    buf.tofile(str(path))


def save_step(
    directory: Path | str, step_no: int, frame: np.ndarray, result: StepResult
) -> Path:
    """保存一步的截图与 JSON，返回 JSON 路径。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    image_name = f"step-{step_no:04d}.png"
    json_path = directory / f"step-{step_no:04d}.json"
    _write_png(directory / image_name, frame)
    payload = serialize_step(step_no, result, image_name)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return json_path


def load_step(json_path: Path | str) -> tuple[np.ndarray, StepResult]:
    """读回一步的截图与判定。"""
    json_path = Path(json_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    image_path = json_path.parent / data["image"]
    frame = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"无法读取回放截图：{image_path}")
    return frame, deserialize_step(data)


@dataclass
class ReplayComparison:
    ok: bool
    mismatches: list[str] = field(default_factory=list)


def compare_results(
    expected: StepResult, actual: StepResult, *, coord_tol: int = 2
) -> ReplayComparison:
    """对照两次判定的关键字段；坐标允许 coord_tol 像素误差。"""
    mismatches: list[str] = []

    if expected.status != actual.status:
        mismatches.append(f"status: {expected.status!r} != {actual.status!r}")
    if _scene_value(expected.scene) != _scene_value(actual.scene):
        mismatches.append(
            f"scene: {_scene_value(expected.scene)!r} != {_scene_value(actual.scene)!r}"
        )
    if expected.reason != actual.reason:
        mismatches.append(f"reason: {expected.reason!r} != {actual.reason!r}")
    if expected.message != actual.message:
        mismatches.append(f"message: {expected.message!r} != {actual.message!r}")

    expected_action, actual_action = expected.action, actual.action
    if (expected_action is None) != (actual_action is None):
        mismatches.append(f"action 有无不一致: {expected_action!r} != {actual_action!r}")
    elif expected_action is not None and actual_action is not None:
        for name in ("kind", "label", "message", "hold_ms", "delay_sec"):
            left, right = getattr(expected_action, name), getattr(actual_action, name)
            if left != right:
                mismatches.append(f"action.{name}: {left!r} != {right!r}")
        for name in ("x", "y", "x2", "y2"):
            left, right = getattr(expected_action, name), getattr(actual_action, name)
            if left is None or right is None:
                if left != right:
                    mismatches.append(f"action.{name}: {left!r} != {right!r}")
            elif abs(int(left) - int(right)) > coord_tol:
                mismatches.append(f"action.{name}: {left} 与 {right} 相差超过 {coord_tol}")

    return ReplayComparison(not mismatches, mismatches)


def replay_step(
    json_path: Path | str,
    planner: Callable[[np.ndarray], StepResult],
    *,
    coord_tol: int = 2,
) -> ReplayComparison:
    """读回一步样本，用 planner(frame) 重新规划，与当时判定对照。"""
    frame, expected = load_step(json_path)
    actual = planner(frame)
    return compare_results(expected, actual, coord_tol=coord_tol)


@dataclass
class ReplayRecorder:
    """一次运行一个目录的记录器；保存失败只记日志，不向调用方抛错。"""

    directory: Path
    enabled: bool = True
    _count: int = field(default=0, init=False, repr=False)

    def record(self, frame: np.ndarray, result: StepResult) -> None:
        if not self.enabled:
            return
        try:
            self._count += 1
            save_step(self.directory, self._count, frame, result)
        except Exception:
            logger.exception("保存回放样本失败，忽略并继续运行")
