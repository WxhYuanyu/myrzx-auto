"""因「接收已达上限」停下时，没接上的那条不算失败。"""

from __future__ import annotations

from src.ui.session import sweep_outcome_from_live

CURRENT = "adventure_squad"
ALLOWED = frozenset({CURRENT, "road_blocker"})


def _outcome(last_step_status: str):
    return sweep_outcome_from_live(
        "halted",
        "停在任务详情页。",
        done_ids=(),
        finished_ids=(),
        allowed_ids=ALLOWED,
        current_quest_id=CURRENT,
        failed_sweep_ids=(),
        last_step_status=last_step_status,
    )


def test_daily_limit_halt_does_not_mark_the_quest_failed():
    outcome = _outcome("halt_daily_limit")

    assert CURRENT not in outcome.failed_ids
    assert outcome.stopped_quest_id == CURRENT, "停在哪条还是要记下来"


def test_other_halts_still_mark_the_quest_failed():
    outcome = _outcome("halt_missing")

    assert CURRENT in outcome.failed_ids
    assert outcome.stopped_quest_id == CURRENT
