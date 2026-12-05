"""点「出门」后要等按钮消失，不能按 0.45 秒间隔连点。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src import config
from src.live import run_live
from src.tasks.base import PlannedAction, StepResult, TaskBase
from src.tasks.verbs import (
    RANCH_EXIT_TIMEOUT_MESSAGE,
    RANCH_EXIT_WAIT_MESSAGE,
    leave_ranch,
)
from src.vision.classify import Classification
from src.vision.match import find_template
from src.vision.templates import TemplateSpec
from src.vision.types import Scene
from src.vision.image import load_bgr


_ROOT = Path(__file__).resolve().parents[1]
_FIXTURE = _ROOT / "tests" / "fixtures" / "navigation" / "ranch_home.png"
_CHU_MEN_PNG = _ROOT / "assets" / "templates" / "ranch_chu_men.png"
_PEI_YU_PNG = _ROOT / "assets" / "templates" / "ranch_pei_yu_shi.png"
_CHU_MEN_BOX = (800, 1832, 980, 1908)


def _cover(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    out = image.copy()
    out[y1:y2, x1:x2] = 0
    return out


def _spec(template_id: str, path: Path, label: str) -> TemplateSpec:
    image = cv2.imread(str(path))
    assert image is not None, path
    return TemplateSpec(
        id=template_id,
        file=path.name,
        scene=None,
        role="click_only" if template_id == "ranch_chu_men" else "status",
        label=label,
        image_bgr=image,
        threshold=0.9,
        scales=(1.0, 0.9, 0.95, 1.05, 1.1),
    )


class _RanchTask(TaskBase):
    """只具备出门所需的 _require / _click_result，plan 本身不写出门。"""

    name = "ranch_confirm_probe"

    def __init__(self) -> None:
        super().__init__()
        self.by_id = {
            "ranch_chu_men": _spec("ranch_chu_men", _CHU_MEN_PNG, "出门"),
            "ranch_pei_yu_shi": _spec("ranch_pei_yu_shi", _PEI_YU_PNG, "培育室"),
        }
        self._match_cache: dict = {}

    def plan(self, image_bgr: np.ndarray) -> StepResult:
        return StepResult(
            scene=Scene.UNKNOWN,
            reason="测试任务自己不处理牧场",
            action=PlannedAction(
                kind="halt",
                label="卡住",
                message="没有出门逻辑，若点到这里说明共用导航没生效。",
            ),
            status="halt_missing",
            message="没有出门逻辑，若点到这里说明共用导航没生效。",
        )

    def _require(self, image, template_id: str):
        if template_id in self._match_cache:
            return self._match_cache[template_id]
        spec = self.by_id.get(template_id)
        if spec is None:
            self._match_cache[template_id] = None
            return None
        match = find_template(image, spec)
        self._match_cache[template_id] = match
        return match

    def _click_result(self, scene, clf, matches, match, click_message, *, delay_sec=None, status="continue"):
        x, y = match.box.center
        action = PlannedAction(
            kind="click",
            label=match.label,
            x=x,
            y=y,
            match=match,
            message=click_message,
            delay_sec=delay_sec,
        )
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=action,
            status=status,
            message=action.brief(),
        )


@pytest.fixture
def ranch_image() -> np.ndarray:
    if not _FIXTURE.is_file() or not _CHU_MEN_PNG.is_file() or not _PEI_YU_PNG.is_file():
        pytest.skip("缺少牧场 fixture 或出门/培育室模板")
    return load_bgr(_FIXTURE)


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


def test_first_plan_clicks_chu_men_and_marks_confirm_gone(ranch_image):
    result = _RanchTask().plan(ranch_image)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "出门"
    assert result.action.confirm_gone is True
    assert result.action.label not in {"培育室", "管理", "战阵"}
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert result.action.x is not None and result.action.y is not None
    assert x1 < result.action.x < x2
    assert y1 < result.action.y < y2


def test_second_plan_while_chu_men_visible_waits_does_not_reclick(ranch_image):
    task = _RanchTask()
    first = task.plan(ranch_image)
    assert first.action is not None
    assert first.action.kind == "click"
    assert first.action.label == "出门"
    second = task.plan(ranch_image)
    assert second.action is not None
    assert second.action.kind != "click"
    assert second.action.label != "出门"
    assert second.action.kind == "wait"
    assert "消失" in (second.message or "")
    assert "出门" in (second.message or second.action.message)
    assert second.action.label not in {"培育室", "管理", "战阵"}


def test_timeout_while_chu_men_visible_halts_instead_of_reclick(ranch_image, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_TIMEOUT_SEC", 8.0)
    task = _RanchTask()
    first = task.plan(ranch_image)
    assert first.action is not None and first.action.kind == "click"
    task._ranch_exit_pending_since = 0.0
    later = task.plan(ranch_image)
    assert later.action is not None
    assert later.action.kind == "halt"
    assert later.action.label != "出门"
    assert later.status == "halt_missing"
    assert "反复点击" in later.message or "仍在底栏" in later.message
    assert later.action.label not in {"培育室", "管理", "战阵"}


def test_run_live_clicks_once_then_continues_when_chu_men_disappears(ranch_image, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_TIMEOUT_SEC", 2.0)
    monkeypatch.setattr(config, "CONFIRM_POLL_SEC", 0.2)
    ranch = ranch_image
    gone = _cover(ranch, _CHU_MEN_BOX)
    frames = {"n": 0, "clicked": 0}

    clicker = _Clicker()

    def grab() -> np.ndarray:
        # After the click, subsequent polls / replans see a frame without 出门.
        if clicker.history:
            return gone
        return ranch

    clock = _Clock()
    task = _RanchTask()
    result = run_live(
        task,
        grab,
        clicker,
        sleep=clock.sleep,
        now=clock.now,
        timeout_sec=20,
        max_steps=6,
    )
    assert len(clicker.history) == 1
    x, y = clicker.history[0]
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert x1 < x < x2 and y1 < y < y2
    # 出门消失后共用导航让路，任务自己的 plan 会 halt；不能再点出门。
    assert result.status in {"halted", "done", "timeout"}
    assert all(x1 < cx < x2 and y1 < cy < y2 for cx, cy in clicker.history)


def test_run_live_clicks_once_and_stops_if_chu_men_never_leaves(ranch_image, monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_TIMEOUT_SEC", 1.0)
    monkeypatch.setattr(config, "CONFIRM_POLL_SEC", 0.2)

    clicker = _Clicker()

    def grab() -> np.ndarray:
        return ranch_image

    clock = _Clock()
    task = _RanchTask()
    result = run_live(
        task,
        grab,
        clicker,
        sleep=clock.sleep,
        now=clock.now,
        timeout_sec=20,
        max_steps=8,
    )
    assert len(clicker.history) == 1
    assert result.status == "stuck"
    assert "反复点击" in result.message or "仍在底栏" in result.message
    assert "培育室" in result.message
    x, y = clicker.history[0]
    x1, y1, x2, y2 = _CHU_MEN_BOX
    assert x1 < x < x2 and y1 < y < y2
