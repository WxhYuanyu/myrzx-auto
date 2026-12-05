"""读关卡编号的测试：只测识别与解析，不测点击。

真图用仓库已有 1080 夹具；半截/低分/字母编号等用合成文本注入 detector，
不新增大图或模型，不跑游戏。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.vision.stage_id import (
    MIN_OCR_SCORE,
    REREAD_MIN_SCORE,
    StageIdRead,
    _parse_stage_id,
    _reread_filter,
    _reread_would_shorten,
    read_stage_id,
    reset_cooldown,
)
from src.vision.templates import load_templates, templates_by_id
from src.vision.match import find_template
from src.vision.types import Box


@pytest.fixture(autouse=True)
def _clear_cooldown():
    """每个用例前后清一次按框冷却，避免模块级状态在用例间串味。"""
    reset_cooldown()
    yield
    reset_cooldown()


class ScriptedDetector:
    """可记录调用次数、按第几次调用返回不同结果的识别器。"""

    def __init__(self, responses: list[list[tuple[str, float]]]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        index = self.calls
        self.calls += 1
        return self.responses[index] if index < len(self.responses) else []


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _blank_box() -> Box:
    return Box(x=10, y=10, w=40, h=40)


def _tiny_image() -> np.ndarray:
    # 留足画布，让冷却测试里换框 (200,200) 也落在图内，避免裁出空图。
    return np.zeros((300, 300, 3), dtype=np.uint8)


def _fixture(path: str):
    image = cv2.imread(path)
    if image is None:
        pytest.skip(f"夹具缺失：{path}")
    return image


def _flag_box(image, template_id: str) -> Box:
    spec = templates_by_id(load_templates())[template_id]
    match = find_template(image, spec)
    if match is None:
        pytest.skip(f"夹具中未找到旗子：{template_id}")
    return match.box


def test_reads_stage_id_from_walkthrough_fixture():
    """现有夹具：12_stage_map 的 1-3 旗框裁切读出 1-3。"""
    image = _fixture("tests/fixtures/walkthrough/12_stage_map.png")
    box = _flag_box(image, "stage_flag_1_3")
    result = read_stage_id(image, box)
    assert result.stage_id == "1-3", result.raw_texts


def test_reads_stage_id_from_battle_map_fixture():
    """现有夹具：04_stage_map 的 9-7 旗框裁切读出 9-7。"""
    image = _fixture("tests/fixtures/multi_battle/04_stage_map.png")
    box = _flag_box(image, "stage_flag_9_7")
    result = read_stage_id(image, box)
    assert result.stage_id == "9-7", result.raw_texts


def test_no_number_near_box_returns_none():
    """附近没有编号时返回没读到，并保留原始识别文本。"""
    image = _fixture("tests/fixtures/walkthrough/12_stage_map.png")
    # 天空区域（没有旗子/编号）
    empty_box = Box(x=500, y=200, w=120, h=100)
    result = read_stage_id(image, empty_box)
    assert result.stage_id is None
    assert isinstance(result.raw_texts, list)


def test_low_confidence_is_dropped():
    """低分命中被丢掉，不在低分里取最高来凑编号。"""
    image = _fixture("tests/fixtures/walkthrough/12_stage_map.png")
    box = Box(x=0, y=0, w=40, h=40)
    detector = lambda _crop: [("1-3", MIN_OCR_SCORE - 0.01), ("9-7", MIN_OCR_SCORE - 0.02)]
    result = read_stage_id(image, box, detector=detector)
    assert result.stage_id is None
    assert result.raw_texts == ["1-3", "9-7"]


def test_partial_id_is_not_completed():
    """半截编号 8- 不会被当成 8-B4，也不会被自动补全。"""
    image = _fixture("tests/fixtures/walkthrough/12_stage_map.png")
    box = Box(x=0, y=0, w=40, h=40)
    result = read_stage_id(image, box, detector=lambda _crop: [("8-", 0.99)])
    assert result.stage_id is None
    assert "8-" in result.raw_texts


def test_ambiguous_two_ids_return_none():
    """同一裁切能解释成两个不同编号时返回没读到。"""
    image = _fixture("tests/fixtures/walkthrough/12_stage_map.png")
    box = Box(x=0, y=0, w=40, h=40)
    result = read_stage_id(image, box, detector=lambda _crop: [("1-3", 0.99), ("9-7", 0.98)])
    assert result.stage_id is None


def test_letter_id_from_synthetic_detector():
    """字母编号 8-B4 格式（夹具里不清晰，用合成文本覆盖）。"""
    image = _fixture("tests/fixtures/walkthrough/12_stage_map.png")
    box = Box(x=0, y=0, w=40, h=40)
    result = read_stage_id(image, box, detector=lambda _crop: [("8-B4", 0.97)])
    assert result.stage_id == "8-B4"


def test_parse_accepts_known_formats_and_rejects_partial():
    """解析规则：接受 5-5 / 2-11 / 3-20 / 8-B4 / 5-A2 / 9-7-1，拒绝半截与杂字。"""
    for text in ["5-5", "2-11", "3-20", "8-B4", "5-A2", "9-7-1", " 1-3 "]:
        assert _parse_stage_id(text) is not None, text
    for text in ["8-", "1-3 已读", "abc", "--", "1-3-4-5", "B4-8"]:
        assert _parse_stage_id(text) is None, text


def test_neighbouring_flag_number_not_mixed_in():
    """04_stage_map 上 9-7 与 9-16/9-17 相隔很远；各旗框只裁自己的编号。"""
    image = _fixture("tests/fixtures/multi_battle/04_stage_map.png")
    box_9_7 = _flag_box(image, "stage_flag_9_7")
    # 9-16 编号框实测约 (729,707)-(816,747)，与 9-7 旗框 y 相差 ~290 像素。
    far_box = Box(x=729, y=707, w=87, h=40)
    assert abs(box_9_7.center[1] - far_box.center[1]) > 200
    result = read_stage_id(image, box_9_7)
    assert result.stage_id == "9-7"


def test_result_object_defaults():
    empty = StageIdRead(stage_id=None)
    assert empty.stage_id is None and empty.raw_texts == []


# ---------------------------------------------------------------------------
# 3b：重读梯、严格置信、覆盖保护、冷却
# ---------------------------------------------------------------------------

def test_success_skips_reread():
    """首读已解析出合法编号：直接返回，不发动重读（调用次数为 1）。"""
    detector = ScriptedDetector([[("1-3", 0.95)]])
    result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
    assert result.stage_id == "1-3"
    assert detector.calls == 1


def test_reread_stops_at_first_trusted_result():
    """首读为空，加边原尺寸读出即停，不再跑 2x/3x。"""
    detector = ScriptedDetector([[], [("9-7", 0.95)]])
    result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
    assert result.stage_id == "9-7"
    # 首读 1 次 + 加边档 1 次 = 2；不应有第三、四次。
    assert detector.calls == 2


def test_reread_at_upscaled_step():
    """首读与加边档为空，2x 档读出合法编号。"""
    detector = ScriptedDetector([[], [], [("8-B4", 0.92)]])
    result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
    assert result.stage_id == "8-B4"
    assert detector.calls == 3


def test_reread_all_fail_returns_none_with_raw_texts():
    """重读全失败仍是没读到，raw_texts 可观察各档原始文本。"""
    detector = ScriptedDetector([[], [("8-", 0.95)], [], []])
    result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
    assert result.stage_id is None
    assert "8-" in result.raw_texts


def test_reread_score_not_strict_enough_is_dropped():
    """重读分数 0.6 < 0.8：不采纳。"""
    detector = ScriptedDetector([[], [("1-3", 0.6)], [], []])
    result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
    assert result.stage_id is None


def test_reread_single_dash_or_x_not_hit():
    """单独的 - / X / x 即使高分也不当命中。"""
    for token in ("-", "X", "x"):
        detector = ScriptedDetector([[], [(token, 0.99)], [], []])
        result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
        assert result.stage_id is None, token
    # 单字符非数字即便不带连字符也被严格过滤丢掉
    detector = ScriptedDetector([[], [("B", 0.99)], [], []])
    assert read_stage_id(_tiny_image(), _blank_box(), detector=detector).stage_id is None


def test_reread_filter_rules():
    """重读过滤：高分合法编号保留；低分、单独 -/X/x、低分单数字丢掉。"""
    kept = _reread_filter([("9-7", 0.95), ("1-3", 0.6), ("-", 0.99), ("X", 0.95), ("8", 0.85)])
    assert [t for t, _s in kept] == ["9-7"]
    # 单个数字达到 0.9 才保留
    assert [t for t, _s in _reread_filter([("8", 0.92)])] == ["8"]


def test_shorter_reread_does_not_override_first():
    """更短的高分重读不覆盖首读已含数字原文；半截首读可被更完整重读补全。"""
    # 首读原文含数字（8-B4 形态），重读更短的 8-4 视为读丢
    assert _reread_would_shorten(["8-B4"], "8-4") is True
    assert _reread_would_shorten(["9-7-1"], "9-7") is True
    # 首读只读到半截，重读更完整合法编号，不算覆盖
    assert _reread_would_shorten(["8-"], "8-B4") is False

    # 端到端：首读到 8-B4 已解析成功 -> 不进重读（调用 1 次）
    detector = ScriptedDetector([[("8-B4", 0.7)], [("8-4", 0.99)]])
    result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
    assert result.stage_id == "8-B4"
    assert detector.calls == 1


def test_partial_id_in_reread_is_not_completed():
    """8- 即使出现在重读结果里也不是命中，不补全成 8-B4。"""
    detector = ScriptedDetector([[], [("8-", 0.99)], [("8-", 0.99)], [("8-", 0.99)]])
    result = read_stage_id(_tiny_image(), _blank_box(), detector=detector)
    assert result.stage_id is None
    assert "8-" in result.raw_texts


def test_cooldown_suppresses_repeat_reread_for_same_box():
    """同一空框短时再调不重复完整梯；换一个框不受影响。"""
    clock = FakeClock()
    image = _tiny_image()
    box_a = _blank_box()

    # 首次空读：跑完整梯，调用次数 = 1(首读) + 3(加边/2x/3x) = 4
    detector_a = ScriptedDetector([[], [], [], []])
    first = read_stage_id(image, box_a, detector=detector_a, now=clock, cooldown_sec=1.0)
    assert first.stage_id is None
    assert detector_a.calls == 4

    # 冷却期内对同一框再调：只做首读，跳过重读梯
    clock.advance(0.5)
    detector_a2 = ScriptedDetector([[]])
    second = read_stage_id(image, box_a, detector=detector_a2, now=clock, cooldown_sec=1.0)
    assert second.stage_id is None
    assert detector_a2.calls == 1

    # 换一个不同坐标的空框：不受前面冷却影响，仍跑完整梯
    box_b = Box(x=200, y=200, w=40, h=40)
    detector_b = ScriptedDetector([[], [], [], []])
    other = read_stage_id(image, box_b, detector=detector_b, now=clock, cooldown_sec=1.0)
    assert other.stage_id is None
    assert detector_b.calls == 4


def test_cooldown_cleared_when_first_read_succeeds():
    """冷却期内首读读出合法编号：直接返回并清掉该框冷却状态。"""
    clock = FakeClock()
    image = _tiny_image()
    box = _blank_box()

    read_stage_id(image, box, detector=ScriptedDetector([[], [], [], []]), now=clock, cooldown_sec=5.0)
    clock.advance(0.2)
    detector = ScriptedDetector([[("1-3", 0.95)]])
    result = read_stage_id(image, box, detector=detector, now=clock, cooldown_sec=5.0)
    assert result.stage_id == "1-3"
    assert detector.calls == 1

    # 冷却已清：再对同一框空读，应重新跑完整梯
    clock.advance(0.2)
    detector2 = ScriptedDetector([[], [], [], []])
    read_stage_id(image, box, detector=detector2, now=clock, cooldown_sec=5.0)
    assert detector2.calls == 4


def test_fixture_first_read_still_no_padding_change():
    """夹具上首读就能读出，不靠改默认 padding 制造重读；调用次数应为 1。"""
    image = _fixture("tests/fixtures/walkthrough/12_stage_map.png")
    box = _flag_box(image, "stage_flag_1_3")
    detector = ScriptedDetector([[("1-3", 0.95)]])
    result = read_stage_id(image, box, detector=detector)
    assert result.stage_id == "1-3"
    assert detector.calls == 1
