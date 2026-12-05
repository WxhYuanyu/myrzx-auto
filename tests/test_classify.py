"""已知 fixture 应被正确分类，且不应互相误判。"""

from __future__ import annotations

import cv2
from pathlib import Path

from src.vision.classify import classify_scene
from src.vision.match import find_template
from src.vision.types import Scene


EXPECTED = {
    "world": Scene.WORLD_MAP,
    "association": Scene.ASSOCIATION,
    "commission": Scene.COMMISSION_LIST,
    "quest_detail": Scene.QUEST_DETAIL,
    "city_explore": Scene.CITY_LILITOS,
    "stage_map": Scene.STAGE_MAP,
    "stage_1_3": Scene.STAGE_1_3,
}

WALKTHROUGH_EXPECTED = {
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


def test_classify_each_known_screen(screens, templates):
    for name, expected in EXPECTED.items():
        result = classify_scene(screens[name], templates)
        assert result.scene is expected, (
            f"{name} 应识别为 {expected.value}，实际是 {result.scene.value}："
            f"{result.reason}"
        )
        assert result.best is not None
        assert result.best.score >= 0.75


def test_classify_walkthrough_screens(walkthrough, templates):
    for name, expected in WALKTHROUGH_EXPECTED.items():
        result = classify_scene(walkthrough[name], templates)
        assert result.scene is expected, (
            f"{name} 应识别为 {expected.value}，实际是 {result.scene.value}："
            f"{result.reason}"
        )
        assert result.best is not None
        assert result.best.score >= 0.75


def test_world_map_uses_aglaen_or_lilitos(screens, templates):
    result = classify_scene(screens["world"], templates)
    labels = {m.label for m in result.matches}
    assert "阿格莱恩" in labels or "王城莉莉托斯" in labels
    assert result.scene is Scene.WORLD_MAP


def test_commission_list_prefers_title_over_short_words(screens, templates):
    """列表标题含「协会」「委托」，不应被城内或室内模板抢走。"""
    result = classify_scene(screens["commission"], templates)
    assert result.scene is Scene.COMMISSION_LIST
    assert any(m.label == "驯养师协会委托中心" for m in result.matches)


def test_quest_detail_beats_background_list_title(screens, templates):
    """详情弹窗背后仍露出变暗的委托中心标题，必须判为任务详情。"""
    result = classify_scene(screens["quest_detail"], templates)
    assert result.scene is Scene.QUEST_DETAIL
    labels = {m.label for m in result.matches}
    assert "任务详情" in labels or "接收" in labels


def test_claim_detail_beats_quest_log(walkthrough, templates):
    """领取详情打开时背景仍是任务日志，必须判为任务详情。"""
    result = classify_scene(walkthrough["wt_quest_finish"], templates)
    assert result.scene is Scene.QUEST_DETAIL


def test_loot_beats_quest_log(walkthrough, templates):
    """获得物品弹窗叠在任务日志上，必须判为获得物品。"""
    result = classify_scene(walkthrough["wt_loot"], templates)
    assert result.scene is Scene.LOOT_REWARD


def test_victory_beats_battle_hud(walkthrough, templates):
    """胜利结算时战斗 HUD 可能残留，必须判为战斗胜利。"""
    result = classify_scene(walkthrough["wt_victory"], templates)
    assert result.scene is Scene.VICTORY


def test_capital_comes_from_the_subtitle_not_the_association(screens, templates):
    """没有标题栏的裁切只剩共用的「协会」，不能判成王城莉莉托斯。"""
    cropped = classify_scene(screens["city"], templates)
    full = classify_scene(screens["city_explore"], templates)
    assert cropped.scene is not Scene.CITY_LILITOS
    assert full.scene is Scene.CITY_LILITOS
    assert full.best is not None
    assert full.best.label == "阿格莱恩独立王国首都"


def test_bubble_crop_alone_is_not_stage_1_3(screens, templates):
    """局部图只有「初步探索」，不能当成莉莉托斯近郊 1-3。"""
    result = classify_scene(screens["explore_bubble"], templates)
    assert result.scene is not Scene.STAGE_1_3
    assert any(m.label == "初步探索" for m in result.matches)


NAV_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "navigation"


def _subtitle(specs):
    return {spec.id: spec for spec in specs}["city_capital_subtitle"]


def test_litril_city_is_not_read_as_capital(templates):
    """利特利尔城内：副标题不在这块木牌上，不能被 0.79 的误命中标成王城。"""
    for name in ("city_litrile_trapped_0081.png", "city_litrile_live.png"):
        image = cv2.imread(str(NAV_FIXTURES / name))
        assert image is not None, name
        clf = classify_scene(image, templates)
        assert clf.scene is not Scene.CITY_LILITOS, f"{name} 不该判成王城"
        assert find_template(image, _subtitle(templates)) is None, f"{name} 副标题不该过线"


def test_capital_subtitle_needs_085_and_stays_top_left(templates):
    """副标题阈值 0.85、只在左上找：王城夹具仍命中，浪人岬地区图不再误命中。"""
    spec = _subtitle(templates)
    assert spec.threshold == 0.85
    assert spec.roi == (0.0, 0.0, 0.65, 0.28)

    for image, floor in (
        (cv2.imread(str(NAV_FIXTURES.parent / "screens" / "06_city_explore_nav.png")), 0.99),
        (cv2.imread(str(NAV_FIXTURES.parent / "walkthrough" / "03_city.png")), 0.90),
        (cv2.imread(str(NAV_FIXTURES.parent / "walkthrough" / "11_city_explore.png")), 0.90),
    ):
        assert image is not None
        found = find_template(image, spec)
        assert found is not None, "王城夹具应仍能命中副标题"
        assert found.score >= floor
        assert found.box.y < image.shape[0] * 0.28, "命中应在左上"
        assert classify_scene(image, templates).scene is Scene.CITY_LILITOS

    region = cv2.imread(str(NAV_FIXTURES / "langren_region_after_swipe_live.png"))
    assert region is not None
    assert find_template(region, spec) is None, "地区图不该再命中副标题"
