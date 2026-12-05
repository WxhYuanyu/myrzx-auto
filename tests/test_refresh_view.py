"""同城连做委托前刷新地区图视角：设 refresh_view_place、_target 跟着改。

不跑实机。
"""

from __future__ import annotations

from types import SimpleNamespace

from src.tasks import navigation
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.locations import (
    BEI_SERAM,
    LIANHU,
    LILITOS,
    LITRILE,
    NAN_SERAM,
    NAR,
    TURANDON,
)
from src.tasks.recipes import get_recipe
from src.tasks.priority_flows import _finish_sweep_quest
from src.vision.classify import Classification
from src.vision.types import Scene


def _clf() -> Classification:
    return Classification(scene=Scene.CITY_LILITOS, reason="测试刷新视角")


class _FakeSweep:
    """只实现 _finish_sweep_quest 用到的接口。"""

    def __init__(self, *, place_id: str, candidates: bool, next_recipe) -> None:
        self.place_id = place_id
        self._candidates = candidates
        self._next = next_recipe
        self.completed = 1
        self.tier = SimpleNamespace(zh_name="高级")

    def mark_done(self, recipe) -> None:
        pass

    def cap_reached(self) -> bool:
        return False

    def candidates_here(self):
        return ["下一条"] if self._candidates else []

    def advance_place_or_tier(self) -> bool:
        # 换城之后新城通常也有委托；这里模拟「换了城就有下一条」。
        self._candidates = True
        return True

    def travel_recipe(self):
        return self._next


def _task(location=LIANHU):
    task = SimpleNamespace(
        recipe=SimpleNamespace(name="下一条", location=location),
        phase=None,
        step_index=3,
        step_armed=True,
        node_selected=True,
        item_ready=None,
        bag_swipes=0,
        bag_tab_ready=False,
        bag_scroll=None,
        sweep=None,
        refresh_view_place=None,
        refresh_view_explored=False,
        _reset_quest_state=lambda: None,
    )
    return task


def test_same_city_sets_refresh_place_to_another_city():
    next_recipe = SimpleNamespace(name="下一条", location=NAN_SERAM)
    task = _task()
    task.sweep = _FakeSweep(place_id=NAN_SERAM.id, candidates=True, next_recipe=next_recipe)

    _finish_sweep_quest(task, _clf())

    place = task.refresh_view_place
    assert place is not None
    assert place.id == BEI_SERAM.id, "阿格莱恩的城刷新视角要挑同区域的北赛拉姆"
    assert place.id != NAN_SERAM.id, "刷新用的城不能还是本城"
    assert task.refresh_view_explored is False
    assert task.recipe is next_recipe


def test_changing_city_does_not_set_refresh_place():
    next_recipe = SimpleNamespace(name="下一条", location=BEI_SERAM)
    task = _task()
    task.sweep = _FakeSweep(place_id=NAN_SERAM.id, candidates=False, next_recipe=next_recipe)

    _finish_sweep_quest(task, _clf())

    assert task.refresh_view_place is None
    assert task.refresh_view_explored is False


def test_target_returns_refresh_place_until_cleared():
    task = SimpleNamespace(
        recipe=SimpleNamespace(location=LIANHU),
        refresh_view_place=None,
    )
    assert navigation._target(task) is LIANHU

    task.refresh_view_place = BEI_SERAM
    assert navigation._target(task) is BEI_SERAM

    task.refresh_view_place = None
    assert navigation._target(task) is LIANHU


def test_place_follows_refresh_target_until_cleared():
    """刷新视角期间，世界图要点的城也跟着换成刷新目标城。"""
    recipe = get_recipe("保证商路畅通", location="南赛拉姆")
    task = DailyCommissionTask(recipe=recipe)
    assert task._place() is NAN_SERAM

    task.refresh_view_place = LILITOS
    assert task._place() is LILITOS

    task.refresh_view_place = None
    assert task._place() is NAN_SERAM


def _refresh_target(current):
    """跑一次 _finish_sweep_quest，返回它设的 refresh_view_place。"""
    task = _task()
    task.sweep = _FakeSweep(
        place_id=current.id,
        candidates=True,
        next_recipe=SimpleNamespace(name="下一条", location=current),
    )
    _finish_sweep_quest(task, _clf())
    return task.refresh_view_place


def test_aglaen_cities_refresh_with_bei_seram():
    """阿格莱恩：普通城都挑同区域的北赛拉姆，不再跑回王城莉莉托斯。"""
    for current in (NAN_SERAM, LILITOS, LIANHU):
        place = _refresh_target(current)
        assert place is not None, current.id
        assert place.id == BEI_SERAM.id, f"{current.id} 应挑北赛拉姆，实际 {place.id}"


def test_bei_seram_refreshes_with_lianhu():
    place = _refresh_target(BEI_SERAM)
    assert place is not None
    assert place.id == LIANHU.id


def test_crystia_cities_refresh_with_litril():
    """克里斯汀：普通城都挑同区域的利特利尔大区，不跨大陆。"""
    for current in (TURANDON, NAR):
        place = _refresh_target(current)
        assert place is not None, current.id
        assert place.id == LITRILE.id, f"{current.id} 应挑利特利尔，实际 {place.id}"


def test_litril_refreshes_with_nar():
    place = _refresh_target(LITRILE)
    assert place is not None
    assert place.id == NAR.id
