"""编号加气泡规则：旁边没有任务对话圈就不能点。地标不能否决。不跑 --live。"""

from types import SimpleNamespace

from src.tasks.priority_flows import _aux_allows_flag_click


def _flag(score: float = 0.95):
    return SimpleNamespace(score=score)


def test_nearby_bubble_confirms_even_when_landmark_disagrees():
    ok, why = _aux_allows_flag_click(
        _flag(),
        0.85,
        nearby_bubbles=[object()],
        other_bubbles=[],
        landmark_ok=False,
    )
    assert ok is True
    assert "对话圈" in why


def test_without_nearby_bubble_does_not_click():
    ok, why = _aux_allows_flag_click(
        _flag(),
        0.85,
        nearby_bubbles=[],
        other_bubbles=[],
        landmark_ok=True,
    )
    assert ok is False
    assert "对话圈" in why


def test_bubble_elsewhere_does_not_allow_click():
    ok, why = _aux_allows_flag_click(
        _flag(),
        0.91,
        nearby_bubbles=[],
        other_bubbles=[object()],
        landmark_ok=True,
    )
    assert ok is False
    assert "对话圈" in why
