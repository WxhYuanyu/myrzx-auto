"""每日次数按「已接取」算：接取后失败也占一次。"""

from __future__ import annotations

from src import config
from src.tasks.daily_sweep import SweepState, recipes_in_sweep_order
from src.tasks.recipes import CommissionTier


def _recipes(n: int):
    """取 n 条现成配方（三档扫城顺序里真实存在的）。"""
    pool = [
        recipe
        for tier in CommissionTier
        for recipe in recipes_in_sweep_order(tier)
    ]
    assert len(pool) >= n, "配方不够用"
    return pool[:n]


def _finished(state: SweepState, recipe) -> None:
    """模拟「这条已经干完」，只加完成数，不碰其它字段。"""
    state.mark_done(recipe)


def test_accepted_failure_counts_toward_the_cap():
    cap = config.DAILY_COMMISSION_CAP
    recipes = _recipes(cap)          # 完成 cap-1 条 + 失败 1 条
    state = SweepState.start()
    for recipe in recipes[: cap - 1]:
        _finished(state, recipe)

    assert state.cap_reached() is False

    state.fail(recipes[cap - 1], accepted=True)

    assert state.failed_after_accept == 1
    assert state.cap_reached() is True


def test_failure_before_accept_does_not_count():
    cap = config.DAILY_COMMISSION_CAP
    recipes = _recipes(cap)
    state = SweepState.start()
    for recipe in recipes[: cap - 1]:
        _finished(state, recipe)

    state.fail(recipes[cap - 1], accepted=False)

    assert state.failed_after_accept == 0
    assert state.cap_reached() is False


def test_failed_quest_is_marked_failed_and_finished():
    recipe = _recipes(1)[0]
    state = SweepState.start()

    state.fail(recipe, accepted=True)

    assert recipe.quest_id in state.failed_ids
    assert recipe.quest_id in state.finished_ids
    assert state.completed == 0, "失败不算完成"
