"""回放回归：真实 OCR 接进已接受 ocr= 的识别函数，已过线命中不得退步。

只用现有夹具，不截图、不跑 --live。第 4 份锁住的 14 处退步已在「过线模板
优先」合并规则修好后转为普通通过，本文件现无 xfail。
真实引擎：仅当 rapidocr_onnxruntime 不能导入时才 skip 需要引擎的用例。

性能说明：classify_scene 会对几十个模板逐个调用 find_text（每次对整图跑
OCR），逐次跑会非常慢。这里给真实 RapidOcrProvider 装一个「按图像内容缓存
原始 OCR 输出」的引擎包装：同一张图只跑一次真实 OCR，之后复用结果；过滤与
Match 构造仍走 rapid_ocr.py 原有 find_text，不是假识别器、不改识别行为。
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest

from src.vision.classify import classify_scene
from src.vision.match import find_template
from src.vision.ocr import NullOcrProvider, make_ocr_provider
from src.vision.rapid_ocr import RapidOcrProvider
from src.vision.templates import load_templates, templates_by_id
from src.vision.types import Scene
from src.tasks.daily_commission import DailyCommissionTask
from tests.conftest import (
    SCREEN_FILES,
    WALKTHROUGH_FILES,
    WALKTHROUGH_ORDER,
)

MATCH_THRESHOLD = 0.75

# 第 4 份锁住的 14 处退步已在「过线模板优先」规则修好后全部转为普通通过，
# xfail 标记已去除（本文件现已无 xfail）。保留一个空映射仅为历史说明，
# 避免误以为还有未修的退步。
KNOWN_REGRESSIONS: dict[str, dict[str, str]] = {}


def _param_cases(cases, label):
    """生成参数化用例；label 仅用于生成可读 id，不再附加 xfail 标记。"""
    out = []
    for args in cases:
        if label == "classify":
            case_id = args[0]
        else:  # anchor: (模板id, 路径, 最低分)
            case_id = f"{args[0]}@{args[1].name}"
        out.append(pytest.param(*args, id=case_id))
    return out


def _engine_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


class _CachingEngine:
    """按图像内容缓存真实 RapidOCR 的原始输出；同一张图只跑一次 OCR。"""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._real = RapidOCR()
        self._cache: dict[str, object] = {}

    @staticmethod
    def _key(image_bgr: np.ndarray) -> str:
        return hashlib.blake2b(
            np.ascontiguousarray(image_bgr).tobytes(), digest_size=16
        ).hexdigest()

    def __call__(self, image_bgr: np.ndarray):
        key = self._key(image_bgr)
        if key not in self._cache:
            self._cache[key] = self._real(image_bgr)
        return self._cache[key]


@pytest.fixture(scope="module")
def ocr_provider():
    if not _engine_available():
        pytest.skip("未安装 rapidocr-onnxruntime，跳过需要真实引擎的回归用例")
    provider = RapidOcrProvider()
    provider._engine = _CachingEngine()  # 底层仍是真实 RapidOCR，仅缓存原始输出
    return provider


def _image(path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        pytest.skip(f"夹具缺失：{path}")
    return image


# ---- A/B：已过线模板命中，接 OCR 后必须仍在 ------------------------------------
# (模板 id, 夹具路径, 现有锚点最低分数)
A_ANCHORS = [
    ("world_aglaen", SCREEN_FILES["world"], 0.85),
    ("world_lilitos", SCREEN_FILES["world"], 0.85),
    ("city_association", SCREEN_FILES["city"], 0.85),
    ("association_commission", SCREEN_FILES["association"], 0.85),
    ("association_leave", SCREEN_FILES["association"], 0.85),
    ("commission_center_title", SCREEN_FILES["commission"], 0.85),
    ("commission_zhazha_bulin", SCREEN_FILES["commission"], 0.85),
    ("quest_detail_title", SCREEN_FILES["quest_detail"], 0.85),
    ("quest_accept", SCREEN_FILES["quest_detail"], 0.85),
    ("quest_not_accepted", SCREEN_FILES["quest_detail"], 0.85),
    ("city_capital_subtitle", SCREEN_FILES["city_explore"], 0.85),
    ("city_explore", SCREEN_FILES["city_explore"], 0.85),
    ("city_association", SCREEN_FILES["city_explore"], 0.85),
    ("stage_map_sweet_cave", SCREEN_FILES["stage_map"], 0.85),
    ("stage_flag_1_3", SCREEN_FILES["stage_map"], 0.85),
    ("stage_1_3_title", SCREEN_FILES["stage_1_3"], 0.85),
    ("stage_node_basic", SCREEN_FILES["stage_1_3"], 0.85),
    ("stage_node_deep", SCREEN_FILES["stage_1_3"], 0.85),
    ("stage_node_full", SCREEN_FILES["stage_1_3"], 0.85),
    ("stage_enter", SCREEN_FILES["stage_1_3"], 0.85),
    ("quest_bubble", SCREEN_FILES["explore_bubble"], 0.85),
]

B_ANCHORS = [
    ("world_lilitos_full", WALKTHROUGH_FILES["wt_world_lilitos"], 0.90),
    ("stage_flag_1_3", WALKTHROUGH_FILES["wt_stage_map"], 0.90),
    ("npc_child", WALKTHROUGH_FILES["wt_stage_1_3_npc"], 0.90),
    ("skip_story", WALKTHROUGH_FILES["wt_story_dialog"], 0.90),
    ("battle_victory", WALKTHROUGH_FILES["wt_victory"], 0.90),
    ("touch_continue", WALKTHROUGH_FILES["wt_victory"], 0.90),
    ("quest_scroll_check", WALKTHROUGH_FILES["wt_stage_quest_done"], 0.90),
    ("quest_log_zhazha", WALKTHROUGH_FILES["wt_quest_log"], 0.90),
    ("quest_finish", WALKTHROUGH_FILES["wt_quest_finish"], 0.90),
    ("loot_title", WALKTHROUGH_FILES["wt_loot"], 0.90),
]


@pytest.mark.parametrize(
    "template_id,path,min_score",
    _param_cases(A_ANCHORS + B_ANCHORS, "anchor"),
)
def test_ocr_does_not_displace_passing_template(template_id, path, min_score, templates, ocr_provider):
    """不传 OCR 已过线：接上真实 OCR 后仍是原模板、分数≥0.75、框仍是同一处。"""
    image = _image(path)
    spec = templates_by_id(templates)[template_id]
    baseline = find_template(image, spec)
    if baseline is None or baseline.score < MATCH_THRESHOLD:
        pytest.skip(f"锚点无 OCR 时未过线，跳过：{template_id}@{path.name}")
    assert baseline.score >= min_score, f"既有锚点分数低于 {min_score}"

    with_ocr = find_template(image, spec, ocr=ocr_provider)
    assert with_ocr is not None, f"接 OCR 后丢失命中：{template_id}@{path.name}"
    assert with_ocr.template_id == template_id, (
        f"OCR 把模板命中换成了 {with_ocr.template_id}：{template_id}@{path.name}"
    )
    assert with_ocr.score >= MATCH_THRESHOLD
    assert baseline.box.iou(with_ocr.box) >= 0.5, (
        f"OCR 后框被换到别处：{template_id} IoU={baseline.box.iou(with_ocr.box):.2f}"
    )


# ---- C：无 OCR 找不到的对照，接 OCR 后不得抬成该模板过线 ------------------------
C_CONTROLS = [
    ("quest_scroll_check", WALKTHROUGH_FILES["wt_stage_1_3_npc"]),
    ("quest_accept", WALKTHROUGH_FILES["wt_after_accept"]),
]


@pytest.mark.parametrize("template_id,path", C_CONTROLS,
                         ids=[f"{t}@{p.name}" for t, p in C_CONTROLS])
def test_ocr_does_not_promote_weak_template(template_id, path, templates, ocr_provider):
    """无 OCR 找不到：接 OCR 后不得出现「该模板 id、分数≥0.75」的命中。"""
    image = _image(path)
    spec = templates_by_id(templates)[template_id]
    baseline = find_template(image, spec)
    if baseline is not None and baseline.score >= MATCH_THRESHOLD:
        pytest.skip(f"该对照无 OCR 时已过线，不作弱分对照：{template_id}")
    with_ocr = find_template(image, spec, ocr=ocr_provider)
    if with_ocr is not None:
        assert not (with_ocr.template_id == template_id and with_ocr.score >= MATCH_THRESHOLD), (
            f"OCR 把弱分/空结果抬成过线命中：{template_id} score={with_ocr.score:.3f}"
        )


# ---- D：分类期望不得改变 -------------------------------------------------------
SCREEN_CLASSIFY = {
    "world": Scene.WORLD_MAP,
    "association": Scene.ASSOCIATION,
    "commission": Scene.COMMISSION_LIST,
    "quest_detail": Scene.QUEST_DETAIL,
    "city_explore": Scene.CITY_LILITOS,
    "stage_map": Scene.STAGE_MAP,
    "stage_1_3": Scene.STAGE_1_3,
}
WALKTHROUGH_CLASSIFY = {
    "wt_world_south": Scene.WORLD_MAP,
    "wt_world_lilitos": Scene.WORLD_MAP,
    "wt_city": Scene.CITY_LILITOS,
    "wt_association": Scene.ASSOCIATION,
    "wt_commission_list": Scene.COMMISSION_LIST,
    "wt_quest_detail": Scene.QUEST_DETAIL,
    "wt_after_accept_toast": Scene.QUEST_DETAIL,
    "wt_after_accept": Scene.QUEST_DETAIL,
    "wt_list_after_accept": Scene.COMMISSION_LIST,
    "wt_association_leave": Scene.ASSOCIATION,
    "wt_city_explore": Scene.CITY_LILITOS,
    "wt_stage_map": Scene.STAGE_MAP,
    "wt_stage_1_3_npc": Scene.STAGE_1_3,
    "wt_story_dialog": Scene.STORY_DIALOG,
    "wt_battle": Scene.BATTLE,
    "wt_victory": Scene.VICTORY,
    "wt_post_story": Scene.STORY_DIALOG,
    "wt_stage_quest_done": Scene.STAGE_1_3,
    "wt_quest_log": Scene.QUEST_LOG,
    "wt_quest_finish": Scene.QUEST_DETAIL,
    "wt_loot": Scene.LOOT_REWARD,
    "wt_quest_log_done": Scene.QUEST_LOG,
}
_CLASSIFY_CASES = [(name, path, scene) for name, scene in SCREEN_CLASSIFY.items()
                   for path in [SCREEN_FILES[name]]] + [
                   (name, WALKTHROUGH_FILES[name], scene)
                   for name, scene in WALKTHROUGH_CLASSIFY.items()]


@pytest.mark.parametrize(
    "name,path,expected",
    _param_cases(_CLASSIFY_CASES, "classify"),
)
def test_ocr_does_not_change_classification(name, path, expected, templates, ocr_provider):
    """接 OCR 后页面不变；原 best 存在且≥0.75 的，仍在且分数仍≥0.75。"""
    image = _image(path)
    before = classify_scene(image, templates)
    after = classify_scene(image, templates, ocr=ocr_provider)
    assert before.scene is expected, f"{name} 无 OCR 基线不符：{before.scene}"
    assert after.scene is expected, (
        f"{name} 接 OCR 后页面变了：{before.scene.value} -> {after.scene.value}；{after.reason}"
    )
    if before.best is not None and before.best.score >= MATCH_THRESHOLD:
        assert after.best is not None
        assert after.best.score >= MATCH_THRESHOLD


def test_ocr_keeps_negative_classifications(screens, templates, ocr_provider):
    """02 裁切不是城内、09 气泡局部不是 1-3：接 OCR 后否定仍成立。"""
    city = classify_scene(screens["city"], templates, ocr=ocr_provider)
    assert city.scene is not Scene.CITY_LILITOS
    bubble = classify_scene(screens["explore_bubble"], templates, ocr=ocr_provider)
    assert bubble.scene is not Scene.STAGE_1_3


# ---- E：规划关键字段不得改变 ---------------------------------------------------
def _key_fields(result):
    action = result.action
    return (
        result.scene,
        result.status,
        action.kind if action else None,
        action.label if action else None,
    )


def test_ocr_does_not_change_screens_plan(templates, ocr_provider, screens):
    """test_full_known_path_through_bubble 的 screens 路径，关键字段逐个对照。"""
    base_task = DailyCommissionTask(specs=templates)
    ocr_task = DailyCommissionTask(specs=templates, ocr=ocr_provider)
    for name in ("world", "city_explore", "association", "commission", "quest_detail",
                 "city_explore", "stage_map", "stage_1_3"):
        base = _key_fields(base_task.plan(screens[name]))
        after = _key_fields(ocr_task.plan(screens[name]))
        assert after == base, f"{name}: 无OCR={base} 有OCR={after}"


def test_ocr_does_not_change_walkthrough_plan(templates, ocr_provider, walkthrough):
    """22 帧实走路径连续跑（同 test_walkthrough_full_path），逐帧对照关键字段。

    连续跑而非逐帧独立建 task：规划依赖 task.phase 推进，独立帧会把每帧都放在
    初始 phase，制造真实路径里不存在的状态（例如 wt_city 在初始 phase 下会因
    world_aglaen 的 OCR 文字命中走不同分支），那不是本份要修的合并问题。
    """
    base_task = DailyCommissionTask(specs=templates)
    ocr_task = DailyCommissionTask(specs=templates, ocr=ocr_provider)
    for name in WALKTHROUGH_ORDER:
        base = _key_fields(base_task.plan(walkthrough[name]))
        after = _key_fields(ocr_task.plan(walkthrough[name]))
        assert after == base, f"{name}: 无OCR={base} 有OCR={after}"


# ---- 隔离与空实现 --------------------------------------------------------------
def test_null_provider_matches_no_ocr(templates, screens):
    """NullOcrProvider 与不传 ocr 的模板命中一致。"""
    image = screens["world"]
    by_id = templates_by_id(templates)
    plain = find_template(image, by_id["world_aglaen"])
    with_null = find_template(image, by_id["world_aglaen"], ocr=NullOcrProvider())
    assert with_null is not None and plain is not None
    assert with_null.template_id == plain.template_id
    assert with_null.score == plain.score
    assert with_null.box == plain.box


def test_replay_dir_stays_clean():
    """本份测试不得往项目 data/replay/ 写文件。"""
    from src import config

    replay_dir = config.PROJECT_ROOT / "data" / "replay"
    if replay_dir.exists():
        assert list(replay_dir.iterdir()) == [], f"data/replay 不是空的：{replay_dir}"
