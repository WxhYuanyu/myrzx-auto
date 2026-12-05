"""共用找图尺度带测试：默认 0.8–1.2 与模板自带尺度取并集，阈值不降。"""

from __future__ import annotations

import cv2
import numpy as np

from src import config
from src.vision.match import _scales_for, find_template
from src.vision.templates import TemplateSpec, load_templates, templates_by_id


def _spec(image, *, scales=None, threshold=None) -> TemplateSpec:
    return TemplateSpec(
        id="probe",
        file="probe.png",
        scene=None,
        role="click_only",
        label="probe",
        image_bgr=image,
        threshold=threshold,
        scales=scales,
    )


def test_default_band_values():
    """默认尺度带覆盖 1.0 上下（含放大档），阈值仍是 0.75。"""
    assert config.MATCH_THRESHOLD == 0.75
    band = config.DEFAULT_SCALE_BAND
    assert 1.0 in band and 1.2 in band
    assert min(band) <= 0.8 and max(band) >= 1.2


def test_union_keeps_template_special_scales_and_adds_12():
    """npc_child 自带 0.4–0.7：并集必须同时含 1.2（放大）与 0.4（缩小）。"""
    by_id = templates_by_id(load_templates())
    spec = by_id["npc_child"]
    assert 1.2 not in (spec.scales or ())          # 模板自己没写 1.2
    eff = _scales_for(spec, None)
    assert eff is not None
    assert 1.2 in eff and 1.0 in eff
    for low in (0.4, 0.45, 0.5, 0.6, 0.7):
        assert low in eff, f"模板自带的 {low} 不能被挤掉"


def test_union_keeps_22_style_special_scale():
    """模板自带 2.2 这类特殊档时，并集里仍保留 2.2，同时补上 1.2。"""
    spec = _spec(np.zeros((60, 50, 3), dtype=np.uint8), scales=(1.0, 2.2))
    eff = _scales_for(spec, None)
    assert eff is not None
    assert 2.2 in eff and 1.2 in eff and 0.8 in eff


def test_no_template_scales_uses_global_default():
    """模板没写 scales 时沿用全局默认（返回 None，交给 match_template 的默认逻辑）。"""
    spec = _spec(np.zeros((60, 50, 3), dtype=np.uint8), scales=None)
    assert _scales_for(spec, None) is None


def _canvas_with(template: np.ndarray, scale: float, *, h=700, w=520) -> np.ndarray:
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    tw = int(round(template.shape[1] * scale))
    th = int(round(template.shape[0] * scale))
    resized = cv2.resize(template, (tw, th), interpolation=cv2.INTER_CUBIC)
    x, y = 40, 120
    canvas[y : y + th, x : x + tw] = resized
    return canvas


def test_template_smaller_than_target_matches_at_about_12():
    """核心：模板比画面目标略小、需要放大到约 1.2 才能对上——现在能过 0.75。"""
    tpl = np.zeros((150, 130, 3), dtype=np.uint8)
    cv2.rectangle(tpl, (10, 10), (120, 140), (60, 180, 240), -1)
    cv2.circle(tpl, (65, 75), 35, (20, 40, 200), -1)
    canvas = _canvas_with(tpl, 1.2)
    match = find_template(canvas, _spec(tpl, scales=(1.0, 0.4, 0.5)))
    assert match is not None, "放大 1.2 的目标应该能匹配上"
    assert match.score >= config.MATCH_THRESHOLD
    assert abs(match.scale - 1.2) < 0.06


def test_shrunk_target_still_matches():
    """模板比目标大（目标缩小到 0.5）时，旧的 0.4–0.7 档仍有效。"""
    tpl = np.zeros((150, 130, 3), dtype=np.uint8)
    cv2.rectangle(tpl, (10, 10), (120, 140), (60, 180, 240), -1)
    canvas = _canvas_with(tpl, 0.5)
    match = find_template(canvas, _spec(tpl, scales=(1.0, 0.5)))
    assert match is not None and match.score >= config.MATCH_THRESHOLD
    assert abs(match.scale - 0.5) < 0.06


def test_explicit_scales_argument_still_wins():
    """调用方显式传 scales 时仍以其为准（不会被默认带覆盖）。"""
    tpl = np.zeros((150, 130, 3), dtype=np.uint8)
    cv2.rectangle(tpl, (10, 10), (120, 140), (60, 180, 240), -1)
    canvas = _canvas_with(tpl, 1.2)
    only_one = find_template(canvas, _spec(tpl), scales=(1.0,))
    assert only_one is None, "只搜 1.0 时不该命中 1.2 倍的目标"


def test_default_path_keeps_band_on_large_screen():
    """模板没写 scales：1080×1920 大图上也要能放大到 1.2 找到（默认带不被提速过滤吃掉）。"""
    tpl = np.zeros((150, 130, 3), dtype=np.uint8)
    cv2.rectangle(tpl, (10, 10), (120, 140), (60, 180, 240), -1)
    cv2.circle(tpl, (65, 75), 30, (200, 60, 60), -1)
    canvas = _canvas_with(tpl, 1.2, h=1920, w=1080)
    match = find_template(canvas, _spec(tpl, scales=None))
    assert match is not None, "默认路径应保留 0.8–1.2 的尺度带"
    assert match.score >= config.MATCH_THRESHOLD
    assert abs(match.scale - 1.2) < 0.06
