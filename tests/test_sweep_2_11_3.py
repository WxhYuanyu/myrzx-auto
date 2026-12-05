"""扫荡 2-11-3：模板、选区、三条扫荡路径、体力不足收尾。

不连模拟器，不跑 --live，不截图。
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.live import run_live
from src.tasks.base import PlannedAction, StepResult
from src.tasks.sweep_2_11_3 import Sweep2113Task
from src.vision.match import find_template
from src.vision.templates import load_templates, templates_by_id
from src.vision.types import Box, Match, Scene

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SHOTS = FIXTURES / "sweep_2_11_3"

STAGE_SWEEPING = SHOTS / "stage_selected.png"          # 箭头在「完全探索」上方
STAGE_NOT_SELECTED = SHOTS / "stage_not_selected.png"  # 箭头在「初步探索」上方
EVENT = SHOTS / "event.png"
LOOT = SHOTS / "loot.png"


def _image(path: Path):
    image = cv2.imread(str(path))
    assert image is not None, f"缺少图片 {path}"
    return image


class _FlagOcr:
    """假 OCR：按需返回「2-11」文字框，并记录调用。"""

    def __init__(self, found: bool = True) -> None:
        self.found = found
        self.calls: list[str] = []

    def find_text(self, image_bgr, text):
        self.calls.append(text)
        if not self.found:
            return []
        return [Match("ocr:rapid", text, None, "ocr_text", Box(430, 1000, 90, 40), 0.96, 1.0)]


def test_new_templates_match_real_screenshots():
    specs = templates_by_id(load_templates())
    cases = [
        ("stage_sweep_btn", STAGE_SWEEPING),
        ("stage_node_selected_arrow", STAGE_SWEEPING),
        ("sweep_event_title", EVENT),
        ("sweep_event_ok", EVENT),
    ]
    for template_id, path in cases:
        found = find_template(_image(path), specs[template_id])
        assert found is not None, f"{template_id} 在 {path.name} 上没认出来"
        assert found.score >= 0.85, f"{template_id} 只有 {found.score:.3f}"


def test_region_map_swipes_first_then_reads_id():
    """进地区图先划一次；划完之前不跑 OCR。"""
    region = _image(FIXTURES / "lianhu_region_1080.png")
    ocr = _FlagOcr()
    task = Sweep2113Task(count=2, ocr=ocr)

    first = task.plan(region)
    assert first.action is not None and first.action.kind == "swipe"
    assert first.action.label == "从右边缘向中间滑动地图"
    assert ocr.calls == [], "还没划完就去找编号了，应该先划"

    second = task.plan(region)
    assert ocr.calls == ["2-11"], "划完之后才按编号找"
    assert second.action is not None and second.action.kind == "click"
    assert "2-11" in (second.action.message or "")


def test_region_map_falls_back_to_flag_when_ocr_reads_nothing():
    """OCR 读不到编号时，只按旗帜点（旗帜阈值已经过线）。"""
    region = _image(FIXTURES / "lianhu_region_1080.png")
    ocr = _FlagOcr(found=False)
    task = Sweep2113Task(count=2, ocr=ocr)
    task.plan(region)               # 先划过
    step = task.plan(region)

    assert ocr.calls == ["2-11"]
    assert step.action is not None and step.action.kind == "click"
    assert step.action.label == "2-11"


def test_region_map_halts_when_id_is_far_from_flag():
    """编号读出来却和旗帜对不上（像是别的关卡）：宁可停下也不点错。"""
    region = _image(FIXTURES / "lianhu_region_1080.png")

    class _FarOcr:
        def find_text(self, image_bgr, text):
            return [Match("ocr:rapid", text, None, "ocr_text", Box(980, 400, 60, 30), 0.97, 1.0)]

    task = Sweep2113Task(count=2, ocr=_FarOcr())
    task.plan(region)
    step = task.plan(region)

    assert step.action is not None and step.action.kind == "halt"
    assert "2-11" in (step.message or "")


def test_stage_page_clicks_full_node_when_arrow_is_elsewhere():
    task = Sweep2113Task(count=2)
    step = task.plan(_image(STAGE_NOT_SELECTED))

    assert step.action is not None and step.action.kind == "click"
    assert step.action.label == "完全探索"
    assert task._awaiting_sweep is False, "没选中时不能直接点扫荡"
    # 实机踩过：点文字那行（y≈1121）游戏不响应，要点上方的星星/小岛
    full = task._match_full_node(_image(STAGE_NOT_SELECTED))
    assert full is not None
    assert step.action.y < full.box.y, "点击点必须在文字框上方"
    assert 1000 <= step.action.y <= 1075, f"y={step.action.y} 没落在星星区"
    assert step.action.y < 1100, "不能落在「完全探索」那行字上"


def test_stage_page_clicks_sweep_when_arrow_is_above_full():
    task = Sweep2113Task(count=2)
    step = task.plan(_image(STAGE_SWEEPING))

    assert step.action is not None and step.action.kind == "click"
    assert step.action.label == "扫荡"
    assert task._awaiting_sweep is True


def test_event_popup_clicks_ok():
    task = Sweep2113Task(count=2)
    step = task.plan(_image(EVENT))

    assert step.action is not None and step.action.kind == "click"
    assert step.action.label == "确定"


def test_path_event_then_loot_counts_once():
    """② 事件（点确定）→ 获得物品 → 回选关页记 1 次。"""
    task = Sweep2113Task(count=3)

    task.plan(_image(EVENT))
    loot = task.plan(_image(LOOT))
    assert loot.action is not None and "触摸继续" in (loot.action.label or "")
    assert task._pending_count is True

    stage = task.plan(_image(STAGE_SWEEPING))
    assert task.sweeps_done == 1
    assert stage.action is not None and stage.action.label == "扫荡", "记完次数继续下一次"


def test_path_battle_then_victory_then_loot_counts_once():
    """① 直接战斗 → 胜利 → 获得物品 → 回选关页记 1 次。"""
    task = Sweep2113Task(count=3)
    task._awaiting_sweep = True

    battle = task.plan(_image(FIXTURES / "multi_battle" / "08_battle_start.png"))
    assert battle.status == "waiting_battle"

    victory = task.plan(_image(FIXTURES / "multi_battle" / "09_victory.png"))
    assert victory.action is not None and victory.action.kind == "click"

    loot = task.plan(_image(FIXTURES / "multi_battle" / "10_battle_loot.png"))
    assert task._pending_count is True
    assert loot.action is not None and "触摸继续" in (loot.action.label or "")

    task.plan(_image(STAGE_SWEEPING))
    assert task.sweeps_done == 1


def test_path_event_then_battle_then_loot_counts_once():
    """③ 事件（点确定）→ 战斗 → 胜利 → 获得物品 → 记 1 次。"""
    task = Sweep2113Task(count=3)
    task._awaiting_sweep = True

    task.plan(_image(EVENT))
    task.plan(_image(FIXTURES / "multi_battle" / "08_battle_start.png"))
    task.plan(_image(FIXTURES / "multi_battle" / "09_victory.png"))
    task.plan(_image(FIXTURES / "multi_battle" / "10_battle_loot.png"))
    assert task._pending_count is True

    task.plan(_image(STAGE_SWEEPING))
    assert task.sweeps_done == 1


def test_reaching_count_returns_done():
    task = Sweep2113Task(count=2)
    task.sweeps_done = 1
    task._pending_count = True

    step = task.plan(_image(STAGE_SWEEPING))

    assert task.sweeps_done == 2
    assert step.status == "done"
    assert step.action is None
    assert "2/2" in (step.message or "")


def test_stamina_runs_out_stops_with_done():
    """点了扫荡却一直没结果：当体力/面包不够，直接 done 并写明次数。"""
    task = Sweep2113Task(count=10)
    task.sweeps_done = 4
    task._awaiting_sweep = True

    first = task.plan(_image(STAGE_SWEEPING))
    assert first.status == "skip_unknown" and task.sweeps_done == 4

    second = task.plan(_image(STAGE_SWEEPING))
    assert second.status == "done"
    assert second.action is None
    assert "4/10" in (second.message or "")
    assert "体力" in (second.message or "") or "面包" in (second.message or "")


def test_zero_count_returns_done_immediately():
    task = Sweep2113Task(count=0)
    step = task.plan(_image(STAGE_SWEEPING))

    assert step.status == "done"
    assert step.action is None


def test_other_region_goes_through_navigation_before_swiping():
    """不在莉安湖地区时先交给公共导航（回程/赶路），不能先划屏找 2-11。"""
    task = Sweep2113Task(count=2)
    step = task.plan(_image(FIXTURES / "nan_seram_region_4_21_1080.png"))

    assert step.action is not None
    assert step.action.kind == "click"
    assert step.action.label == "回程", "非莉安湖地区应交给公共导航退回"
    assert task._swiped_for_2_11 is False, "不该先划屏"


def test_stage_page_waits_when_full_node_unreadable():
    """认不出「完全探索」节点时只等一帧，不盲点扫荡。"""
    task = Sweep2113Task(count=2)
    task.by_id.pop("stage_node_full", None)

    step = task.plan(_image(STAGE_SWEEPING))

    assert step.action is not None
    assert step.action.kind == "wait"
    assert step.action.label == "等确认完全探索"
    assert task._awaiting_sweep is False, "没确认选中态不能点扫荡"


def test_lianhu_city_clicks_explore_not_world_map():
    """实机 10-live-start.png：站在莉安湖城里要点右下「探险」，不能点「大地图」或左上标题。"""
    task = Sweep2113Task(count=1)

    step = task.plan(_image(SHOTS / "lianhu_city.png"))

    assert step.action is not None
    assert step.action.kind == "click"
    assert step.action.label == "探险", f"应点探险，实际 {step.action.label}"
    assert step.action.y > 1500, "必须是右下那颗「探险」，不是左上的城市标题"
    assert step.action.x > 700


class _SweepClickTask:
    """只吐一次「扫荡」点击，用来验证 run_live 是否放行。"""

    def __init__(self) -> None:
        self._sent = False

    def plan(self, image_bgr):
        if not self._sent:
            self._sent = True
            return StepResult(
                scene=Scene.UNKNOWN,
                reason="测试",
                matches=[],
                action=PlannedAction(kind="click", label="扫荡", x=520, y=1785),
                status="continue",
                message="点扫荡",
            )
        return StepResult(
            scene=Scene.UNKNOWN,
            reason="测试",
            matches=[],
            action=None,
            status="done",
            message="扫完了",
        )


class _RecordingClicker:
    def __init__(self) -> None:
        self.history = []

    def click(self, x, y, **kwargs):
        self.history.append((x, y))


def _run_one_sweep(task):
    clicker = _RecordingClicker()
    result = run_live(
        task,
        lambda: __import__("numpy").zeros((8, 8, 3), dtype="uint8"),
        clicker,
        sleep=lambda _s: None,
        timeout_sec=5,
    )
    return result, clicker


def test_sweep_task_declares_allow_sweep_and_live_lets_it_click():
    assert Sweep2113Task.allow_sweep is True

    class _Allowed(_SweepClickTask):
        allow_sweep = True

    result, clicker = _run_one_sweep(_Allowed())

    assert result.status == "done", result.message
    assert clicker.history == [(520, 1785)], "声明了 allow_sweep 就该真的点下去"


def test_plain_task_still_refused_on_sweep():
    class _Plain(_SweepClickTask):
        allow_sweep = False

    class _NoFlag(_SweepClickTask):
        pass

    for task in (_Plain(), _NoFlag()):
        result, clicker = _run_one_sweep(task)
        assert result.status == "refused", f"{type(task).__name__} 应该被拦下"
        assert clicker.history == [], "被拦下就不许点"
