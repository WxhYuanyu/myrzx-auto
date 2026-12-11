"""日常「挑战赛」：进所选城的协会 → 点「挑战赛」→ 反复「开始匹配」打到进不去为止 → 离开。

只做这些：
  城里（navigation.step 负责走过去、点「协会」）→ 协会里点「挑战赛」→ 等挑战赛页
  → 点「开始匹配」，匹配/战斗自动，战斗用 _plan_battle 等，结算用 _plan_victory，
    「获得物品」用 dismiss_loot（不是任务结算）→ 回到挑战赛页再来一轮；
    连点 3 次都进不去战斗，就当次数用完，点「离开」回协会，再走 step_leave_association 结束。
  不读屏幕上的「剩余 N/8」，挑战赛不再调用 OCR。
不点「徽章兑换」「战阵登记」「排行榜」「?」「扫荡」「兑换」「战阵」「购买」。
"""

from __future__ import annotations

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
        self.start_clicks = 0              # 点了「开始匹配」但还没进战斗的次数
        self.leaving = False               # 次数用完，正在点「离开」/退出协会
        # 判画面和委托（DailyCommissionTask）保持一致：用全量模板。
        # 之前只留 SCENE_SPEC_IDS 几张场景标记，同一张关卡图会判成 UNKNOWN，
        # 公共寻路据此看错位置，会在大地图上连划被当成卡住。
        self._scene_specs = list(self.specs)

    def _place(self):
        """公共导航问「要去哪座城」时回答所选城。"""
        return self.city

    # ---------- 主流程 ----------
    def plan(self, image_bgr: np.ndarray) -> StepResult:
        clf = classify_scene(image_bgr, self._scene_specs)
        for match in clf.matches:
            self._match_cache.setdefault(match.template_id, match)

        loot = self._require(image_bgr, "loot_title")
        if clf.scene is Scene.LOOT_REWARD or loot is not None:
            self.matched = False
            self.start_clicks = 0      # 已经进去过了：重新从 0 数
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
            self.start_clicks = 0
            return self._plan_victory(image_bgr, clf)

        # 挑战赛页优先于「等战斗」：打完回到这一页再进下一轮。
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

        # 还没进协会：整套交给公共寻路（和委托同一条路），去城、点协会都由它管。
        nav = navigation.step(self, image_bgr, clf)
        if nav is not None:
            return nav

        # 寻路已经没别的可说、而画面里就是协会里的「挑战赛」按钮：点它。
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
        return _wait(
            clf,
            "等待进入协会",
            "还没看到协会里的「挑战赛」按钮，先把路走完。不点「扫荡」或其他按钮。",
        )

    # ---------- 挑战赛页 ----------
    def _plan_challenge_page(self, image_bgr: np.ndarray, clf: Classification) -> StepResult:
        self.on_challenge_page = True
        self.matched = False
        if self.start_clicks >= 3:
            # 连点三次都没进战斗，说明次数已经没了，这一页的「开始匹配」不会再响应。
            leave = self._require(image_bgr, "challenge_leave")
            if leave is None:
                return _wait(clf, "等待离开", "次数已用完，但没认到左下「离开」，先等下一帧。")
            self.leaving = True
            return self._click_result(
                clf.scene,
                clf,
                list(clf.matches) + [leave],
                leave,
                "连点 3 次开始匹配都没进去，挑战赛次数已用完，点左下「离开」",
            )
        start = self._require(image_bgr, "challenge_start_match")
        if start is None:
            return _wait(clf, "等待开始匹配", "挑战赛页上没认到「开始匹配」，先等下一帧，不点别的。")
        self.matched = True
        self.start_clicks += 1
        return self._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [start],
            start,
            "点中央「开始匹配」开打；匹配和战斗会自动进行。"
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
                    message=f"挑战赛次数已用完，已退出协会。",
                ),
                status="done",
                message="日常「挑战赛」结束。",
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
