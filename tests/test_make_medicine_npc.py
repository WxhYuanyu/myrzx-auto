"""「制作药物」城内头像模板：2026-12-06 实机帧上要能直接命中。

旧模板（估缩放的特写）在这一帧只有约 0.71，已按该帧重裁。
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.recipes import get_recipe
from src.vision.templates import load_templates, templates_by_id

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "tests" / "fixtures" / "make_medicine_city_189.png"


def _image():
    image = cv2.imread(str(FRAME))
    assert image is not None, f"缺少夹具 {FRAME}"
    return image


def test_npc_make_medicine_hits_the_npc_in_this_frame():
    task = DailyCommissionTask(specs=load_templates(), recipe=get_recipe("制作药物"))

    match = task._require(_image(), "npc_make_medicine")

    assert match is not None, "新模板在该帧上必须命中"
    assert match.score >= 0.85, f"只有 {match.score:.3f}"
    # 左下角头像处（这一帧实测中心 (87,1317)）
    assert match.box.center[0] < 200, match.box.center
    assert 1200 < match.box.center[1] < 1450, match.box.center


def test_template_size_and_threshold_match_the_manifest():
    spec = templates_by_id(load_templates())["npc_make_medicine"]
    h, w = spec.image_bgr.shape[:2]
    assert (w, h) == (155, 155)
    assert spec.threshold == 0.85
    assert tuple(spec.scales) == (0.95, 1.0, 1.05)
