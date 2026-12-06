"""周常「挑战赛」四个模板：协会按钮、标题、开始匹配、离开。

来源图都是 2026-12-05 实机 1080×1920 截图，原图直接裁、没缩放。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from src.vision.match import find_template
from src.vision.templates import load_templates, templates_by_id

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
ASSOCIATION = FIXTURES / "challenge_01_association.png"
PAGE = FIXTURES / "challenge_02_page.png"

CASES = (
    ("association_challenge", ASSOCIATION),
    ("challenge_title", PAGE),
    ("challenge_start_match", PAGE),
    ("challenge_leave", PAGE),
)


def _image(path: Path):
    image = cv2.imread(str(path))
    assert image is not None, f"缺少夹具 {path}"
    return image


@pytest.fixture(scope="module")
def by_id():
    return templates_by_id(load_templates())


@pytest.mark.parametrize("template_id, frame", CASES)
def test_template_matches_its_own_frame(by_id, template_id, frame):
    match = find_template(_image(frame), by_id[template_id])

    assert match is not None, f"{template_id} 在自己的来源图上没命中"
    assert match.score >= 0.85, f"{template_id} 只有 {match.score:.3f}"


def test_challenge_title_does_not_match_the_association_frame(by_id):
    """协会室内那张图不是挑战赛页：标题模板不能误命中。"""
    match = find_template(_image(ASSOCIATION), by_id["challenge_title"])

    assert match is None or match.score < 0.85, match


def test_templates_load_with_expected_sizes(by_id):
    assert by_id["association_challenge"].image_bgr.shape[:2] == (200, 195)
    assert by_id["challenge_title"].image_bgr.shape[:2] == (120, 770)
    assert by_id["challenge_start_match"].image_bgr.shape[:2] == (270, 300)
    assert by_id["challenge_leave"].image_bgr.shape[:2] == (100, 210)
    for template_id, _frame in CASES:
        assert by_id[template_id].threshold == 0.85
