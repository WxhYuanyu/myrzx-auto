"""根据场景标记模板判断当前页面。"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence

import numpy as np

from src.vision.match import find_all_templates
from src.vision.ocr import OcrProvider
from src.vision.templates import TemplateSpec, load_templates
from src.vision.types import Match, Scene


# 更具体的页面 / 叠加层优先。任务详情或获得物品背后仍露出日志/列表标题，
# 分数接近时必须选更具体的一页。胜利结算时战斗 HUD 可能残留，故 VICTORY 高于 BATTLE。
_SCENE_PRIORITY = (
    Scene.LOOT_REWARD,
    Scene.VICTORY,
    Scene.STORY_DIALOG,
    Scene.QUEST_DETAIL,
    Scene.STAGE_EVENT,
    Scene.QUEST_LOG,
    Scene.BATTLE,
    Scene.STAGE_9_7,
    Scene.STAGE_1_3,
    Scene.STAGE_DESERT,
    Scene.STAGE_MAP,
    Scene.COMMISSION_LIST,
    Scene.ASSOCIATION,
    Scene.CITY_TURANDON,
    Scene.CITY_LILITOS,
    Scene.REGION_CRYSTIA,
    Scene.WORLD_MAP,
)

# 最高分与次高分差距不超过该值时，按页面特异性打破平局。
_CLOSE_SCORE_GAP = 0.08

# 战斗左下角「活力点」条：深色/半透明地图上模板只剩 0.63 左右，过不了阈值，
# 结果会是 UNKNOWN 时用这一小块 OCR 认字兜底（只有 UNKNOWN 才跑，约 1 秒一次）。
_BATTLE_AP_ROI = (0, 1600, 300, 1700)   # x0, y0, x1, y1
_AP_OCR: OcrProvider | None = None
_AP_OCR_READY = False


def _ap_ocr_provider(ocr: OcrProvider | None) -> OcrProvider | None:
    """优先用调用方给的 OCR；没给就用现成工厂建一次并缓存，避免每帧加载模型。"""
    global _AP_OCR, _AP_OCR_READY
    if ocr is not None:
        return ocr
    if not _AP_OCR_READY:
        from src.vision.ocr import make_ocr_provider

        _AP_OCR = make_ocr_provider()
        _AP_OCR_READY = True
    return _AP_OCR


def _battle_ap_unknown(image_bgr: np.ndarray, ocr: OcrProvider | None, matches: list[Match]):
    """模板都判不出来时：左下「活力点」条能 OCR 读到「活力点」就算战斗中，否则返回 None。"""
    provider = _ap_ocr_provider(ocr)
    if provider is None:
        return None
    x0, y0, x1, y1 = _BATTLE_AP_ROI
    roi = image_bgr[y0:y1, x0:x1]
    if getattr(roi, "size", 0) == 0:
        return None
    hits = provider.find_text(roi, "活力点") or []
    if not hits:
        return None
    return Classification(
        scene=Scene.BATTLE,
        reason="模板没过阈值，但左下活力点条 OCR 读到「活力点」，判为战斗中",
        matches=matches,
    )

# 这些控件在很多关卡页上都会出现（3-C1、3-23、9-7 都有「深入探索」和「进入」）。
# 不能拿它们给「莉莉托斯近郊 1-3」投票。1-3 只认左上标题。
_NOT_STAGE_1_3 = frozenset(
    {
        "stage_node_basic",
        "stage_node_basic_09",
        "stage_node_deep",
        "stage_node_full",
        "stage_enter",
    }
)


@dataclass
class Classification:
    scene: Scene
    reason: str
    matches: list[Match] = field(default_factory=list)
    best: Match | None = None

    def brief(self) -> str:
        if self.scene is Scene.UNKNOWN:
            return f"页面=UNKNOWN（{self.reason}）"
        extra = f"，依据 {self.best.brief()}" if self.best else ""
        return f"页面={self.scene.value}（{self.scene.zh_name}）{extra}；{self.reason}"


def classify_scene(
    image_bgr: np.ndarray,
    specs: Sequence[TemplateSpec] | None = None,
    *,
    threshold: float | None = None,
    ocr: OcrProvider | None = None,
) -> Classification:
    """识别已知页面之一。纯函数，可直接对 fixture 单测。"""
    specs = list(specs) if specs is not None else load_templates()
    markers = [s for s in specs if s.is_scene_marker]
    # 先扫更像页面标题/叠加层的标记；高置信命中后不再扫探索节点、进入等点击模板。
    primary_ids = {
        "world_aglaen",
        "world_lilitos",
        "world_lilitos_full",
        "world_crystia",
        "city_capital_subtitle",
        "city_turandon_title",
        "association_commission",
        "association_turandon_header",
        "association_lilitos_header",
        "commission_center_title",
        "commission_adventurer_title",
        "quest_detail_title",
        "stage_map_sweet_cave",
        "stage_1_3_title",
        "skip_story",
        "battle_ap",
        "battle_start_banner",
        "battle_victory",
        "desert_stage_header",
        "stage_9_7_title",
        "stage_event_title",
        "quest_log_title",
        "loot_title",
    }
    primary = [s for s in markers if s.id in primary_ids]
    secondary = [s for s in markers if s.id not in primary_ids]
    matches = find_all_templates(image_bgr, primary or markers, threshold=threshold, ocr=ocr)
    if (not matches or max(m.score for m in matches) < 0.90) and secondary:
        extra = find_all_templates(image_bgr, secondary, threshold=threshold, ocr=ocr)
        # 合并去重
        by_id = {m.template_id: m for m in matches}
        for item in extra:
            prev = by_id.get(item.template_id)
            if prev is None or item.score > prev.score:
                by_id[item.template_id] = item
        matches = sorted(by_id.values(), key=lambda m: m.score, reverse=True)
    if not matches:
        fallback = _battle_ap_unknown(image_bgr, ocr, [])
        if fallback is not None:
            return fallback
        return Classification(
            scene=Scene.UNKNOWN,
            reason="没有任何场景模板超过匹配阈值",
            matches=[],
        )

    best_by_scene: dict[Scene, Match] = {}
    for match in matches:
        if match.scene is None or match.template_id in _NOT_STAGE_1_3:
            continue
        current = best_by_scene.get(match.scene)
        if current is None or match.score > current.score:
            best_by_scene[match.scene] = match
    # 标题不在画面上时，不许靠通用按钮把这一页判成 1-3。
    if not any(item.template_id == "stage_1_3_title" for item in matches):
        best_by_scene.pop(Scene.STAGE_1_3, None)

    if not best_by_scene:
        fallback = _battle_ap_unknown(image_bgr, ocr, matches)
        if fallback is not None:
            return fallback
        return Classification(
            scene=Scene.UNKNOWN,
            reason="匹配到模板但没有关联场景",
            matches=matches,
        )

    max_score = max(item.score for item in best_by_scene.values())
    close = [
        scene
        for scene, match in best_by_scene.items()
        if max_score - match.score <= _CLOSE_SCORE_GAP
    ]

    def _prio(scene: Scene) -> int:
        try:
            return _SCENE_PRIORITY.index(scene)
        except ValueError:
            return 99

    scene = min(close, key=_prio)
    best = best_by_scene[scene]
    others = [
        f"{s.value}:{best_by_scene[s].score:.3f}"
        for s in best_by_scene
        if s is not scene
    ]
    reason = f"最高分场景标记为「{best.label}」score={best.score:.3f}"
    if len(close) > 1:
        close_desc = ", ".join(
            f"{s.value}:{best_by_scene[s].score:.3f}" for s in close if s is not scene
        )
        reason += f"；与最高分相差不超过 {_CLOSE_SCORE_GAP} 的场景按特异性优先选 {scene.value}（近并列：{close_desc}）"
    if others:
        reason += "；其他过阈场景 " + ", ".join(others)
    return Classification(scene=scene, reason=reason, matches=matches, best=best)
