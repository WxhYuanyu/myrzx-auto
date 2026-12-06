"""周常「挑战赛」：进所选城的协会 → 点「挑战赛」→ 反复「开始匹配」打完剩余次数 → 离开。

只做这些：
  城里（navigation.step 负责走过去、点「协会」）→ 协会里点「挑战赛」→ 等挑战赛页
  → 读「剩余 N/8」：N 为 0 就点「离开」回协会，再走 step_leave_association 结束；
    N > 0 就点「开始匹配」，匹配/战斗自动，战斗用 _plan_battle 等，结算用 _plan_victory，
    「获得物品」用 dismiss_loot（不是任务结算）→ 回到挑战赛页再来一轮。
不点「徽章兑换」「战阵登记」「排行榜」「?」「扫荡」「兑换」「战阵」「购买」。
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from src.tasks import navigation, verbs
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.locations import BEI_SERAM, LANGREN, LIANHU, LILITOS, NAN_SERAM, scale_point
from src.tasks.phase import Phase
from src.vision.classify import Classification, classify_scene
from src.vision.types import Scene

# 五个可选城（下拉框用），默认王城莉莉托斯。
CHALLENGE_CITIES = (LILITOS, LIANHU, BEI_SERAM, NAN_SERAM, LANGREN)
DEFAULT_CHALLENGE_CITY = LILITOS

# 「剩余 N/8」在 1080×1920 上的位置（左、上、右、下）。
REMAINING_BOX = (440, 1475, 630, 1525)
# 「剩余 N/8」：OCR 有时把斜杠读成全角「／」、把这一行拆成两段（「剩余：8／」+「/8」），
# 所以先把这一小块读到的文字拼起来，再抓斜杠前面的数字。
_REMAINING_RE = re.compile(r"(\d+)\s*[/／]")

# 只比这一步用得到的场景图，别把全部场景标记都扫一遍。
SCENE_SPEC_IDS = frozenset(
    {
        "world_aglaen",
        "world_crystia",
        "world_lilitos",
        "city_capital_subtitle",
        "city_turandon_title",
        "loot_title",
        "battle_ap",
        "battle_victory",
        "skip_story",
    }
)


def city_by_name(name: str):
    """按中文城名找 MapPlace；不认识就回退默认城。"""
    for place in CHALLENGE_CITIES:
        if place.name == name:
            return place
    return DEFAULT_CHALLENGE_CITY


class WeeklyChallengeTask(DailyCommissionTask):
    """复用 DailyCommissionTask 的公共导航，只把「进了挑战赛页之后」的流程换掉。"""

    name = "weekly_challenge"

    def __init__(self, ocr=None, specs=None, city=None) -> None:
        super().__init__(specs=specs, ocr=ocr, recipe=None)
        place = city or DEFAULT_CHALLENGE_CITY
        self.city = place
        # 导航只要地点：所选城的 MapPlace。phase 必须是 ACCEPT 才会点「协会」。
        self.recipe = SimpleNamespace(
            name="挑战赛",
            location=place,
            unmapped_place=None,
            flow="",
            steps=(),
            quest_id="weekly_challenge",
        )
        self.phase = Phase.ACCEPT
        self.on_challenge_page = False     # 已经进过挑战赛页（之后不再调 navigation.step）
        self.matched = False               # 这一轮已经点过「开始匹配」
        self.leaving = False               # 剩余为 0，正在点「离开」/退出协会
        self.rounds = 0
        self._scene_specs = [
            spec for spec in self.specs if (not spec.is_scene_marker) or spec.id in SCENE_SPEC_IDS
        ]

    def _place(self):
        """公共导航问「要去哪座城」时回答所选城。"""
        return self.city

    # ---------- 读剩余次数 ----------
    def read_remaining(self, image_bgr: np.ndarray) -> int | None:
        """只裁「剩余 N/8」那一小块读字；读不到返回 None。"""
        left, top, right, bottom = REMAINING_BOX
        x0, y0 = scale_point(image_bgr, left, top)
        x1, y1 = scale_point(image_bgr, right, bottom)
        crop = image_bgr[y0:y1, x0:x1]
        if crop.size == 0 or self.ocr is None:
            return None
        try:
            texts = self.ocr.read_text(crop)
        except Exception:  # OCR 异常当读不到，不乱点
            return None
        joined = "".join(text for text, _score in texts).replace("：", ":")
        found = _REMAINING_RE.search(joined)
        return int(found.group(1)) if found else None

    # ---------- 主流程 ----------
    def plan(self, image_bgr: np.ndarray) -> StepResult:
        clf = classify_scene(image_bgr, self._scene_specs)
        for match in clf.matches:
            self._match_cache.setdefault(match.template_id, match)

        loot = self._require(image_bgr, "loot_title")
        if clf.scene is Scene.LOOT_REWARD or loot is not None:
            self.matched = False
            return verbs.dismiss_loot(
                self,
                image_bgr,
                clf,
                finishes_quest=False,
                message="关掉「获得物品」，回到挑战赛页再进下一轮。这一页不是任务结算。",
            )

        touch = self._require(image_bgr, "touch_continue")
        if clf.scene is Scene.VICTORY or touch is not None or self._require(image_bgr, "battle_victory") is not None:
            self.matched = False
            return self._plan_victory(image_bgr, clf)

        # 挑战赛页优先于「等战斗」：打完回到这一页要看剩余再进下一轮。
        title = self._require(image_bgr, "challenge_title")
        if title is not None:
            return self._plan_challenge_page(image_bgr, clf)

        if clf.scene is Scene.BATTLE or self._require(image_bgr, "battle_ap") is not None or self.matched:
            return self._plan_battle(image_bgr, clf)

        if self.leaving:
            return self._plan_leaving(image_bgr, clf)

        if self.on_challenge_page:
            # 已经开始过（匹配动画/转场）：不回头找协会，等下一帧。
            return _wait(clf, "等待挑战赛页面", "匹配中或页面正在切换，先等下一帧，不点别的。")

        # 已经在协会里（看得见「挑战赛」）就先点它，别再让导航去理协会。
        # 点了不一定进得去：只有真的看到 challenge_title 才算进了挑战赛页，所以这里不改标记。
        challenge = self._require(image_bgr, "association_challenge")
        if challenge is not None:
            return self._click_result(
                clf.scene,
                clf,
                list(clf.matches) + [challenge],
                challenge,
                "在协会里点左下角「挑战赛」，进入驯养师挑战赛页面。"
                "不点「转换」「委托」，也不点「徽章兑换」「战阵登记」「排行榜」。",
            )

        # 还没进协会：交给公共导航（去城、点协会）。
        nav = navigation.step(self, image_bgr, clf)
        if nav is not None:
            return nav
        return _wait(
            clf,
            "等待进入协会",
            "还没看到协会里的「挑战赛」按钮，先把路走完。不点「扫荡」或其他按钮。",
        )

    # ---------- 挑战赛页 ----------
    def _plan_challenge_page(self, image_bgr: np.ndarray, clf: Classification) -> StepResult:
        self.on_challenge_page = True
        self.matched = False
        remaining = self.read_remaining(image_bgr)
        if remaining is None:
            # 读不到就先等：等 0 的时候不能误点「开始匹配」。
            return _wait(
                clf,
                "等待剩余次数",
                "这一帧没读到「剩余 N/8」，先等下一帧再读；不点「开始匹配」，也不点别的。",
            )
        if remaining <= 0:
            leave = self._require(image_bgr, "challenge_leave")
            if leave is None:
                return _wait(clf, "等待离开", "剩余次数是 0，但没认到左下「离开」，先等下一帧。")
            self.leaving = True
            return self._click_result(
                clf.scene,
                clf,
                list(clf.matches) + [leave],
                leave,
                "剩余次数已为 0，点左下「离开」回协会，再退出协会。不点「徽章兑换」「战阵登记」。",
            )
        start = self._require(image_bgr, "challenge_start_match")
        if start is None:
            return _wait(clf, "等待开始匹配", "挑战赛页上没认到「开始匹配」，先等下一帧，不点别的。")
        self.matched = True
        self.rounds += 1
        left = f"（剩余 {remaining}/8）"
        return self._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [start],
            start,
            f"点中央「开始匹配」{left}开打；匹配和战斗会自动进行。"
            "不点「徽章兑换」「战阵登记」「排行榜」或「?」。",
        )

    # ---------- 收尾 ----------
    def _plan_leaving(self, image_bgr: np.ndarray, clf: Classification) -> StepResult:
        from src.tasks.priority_flows import ADVANCE, step_leave_association

        result = step_leave_association(self, image_bgr, clf)
        if result is ADVANCE:
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(
                    kind="halt",
                    label="挑战赛结束",
                    message=f"剩余次数已为 0，已退出协会。本轮共匹配 {self.rounds} 次，挑战赛结束。",
                ),
                status="done",
                message=f"周常「挑战赛」结束（匹配 {self.rounds} 次）。",
            )
        return result


def _wait(clf: Classification, label: str, message: str) -> StepResult:
    return StepResult(
        scene=clf.scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=PlannedAction(kind="wait", label=label, message=message),
        status="skip_unknown",
        message=message,
    )
