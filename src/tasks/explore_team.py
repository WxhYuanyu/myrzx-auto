"""探索队：进探索队页 → 三支小队各选页签、找地图卡片、配队长与两名队员、点「出发」。

只做「派出去」这一件事：
  - 收尾点右上返回箭头回地区图；
  - 不处理队伍正在探索中、面包不足；
  - 不点「扫荡」「兑换」「战阵」「购买」。
自选模式（custom=True）另外处理「探索完毕」领奖：点「· 点击领取奖励 ·」→ 关「获得物品」弹窗
→ 等画面自动回到配置页再继续选卡；派完留在探索队页。
画面刚切换时有一次缩放，每发一次点击/划动都先等画面稳定（签名两帧相同）再认模板。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.tasks import navigation, verbs
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.locations import LILITOS
from src.tasks.weekly_castle import ENTER_HOLD_MS
from src.tasks.phase import Phase
from src.vision.classify import Classification, classify_scene
from src.vision.match import _roi_view, _shift_box, find_template, match_template
from src.vision.types import Match, Scene

TEAM_NAMES = ("A", "B", "C")
UNDISPATCHED = "不派"

# 地图名 → 模板 id（带 explore_team_map_ 前缀）
MAP_TEMPLATES = {
    "破败仓库": "explore_team_map_warehouse",
    "断崖幽谷": "explore_team_map_valley",
    "神秘森林": "explore_team_map_mystic_forest",
    "幽影雨林": "explore_team_map_rainforest",
    "无垠沙漠": "explore_team_map_desert",
    "禁军岗哨": "explore_team_map_outpost",
}
TAB_TEMPLATES = {
    "A": "explore_team_tab_a",
    "B": "explore_team_tab_b",
    "C": "explore_team_tab_c",
}
STAGE_NAMES = {
    "tab": "页签",
    "card": "卡片",
    "leader": "队长",
    "claim_loot": "领奖弹窗",
    "claim_done": "领奖收尾",
    "list_leader": "队长列表",
    "member1": "队员1",
    "list_member1": "队员1列表",
    "member2": "队员2",
    "list_member2": "队员2列表",
    "go": "出发",
    "confirm_go": "确认出发",
}
CUSTOM_COST_TARGETS = {
    "60 / 6小时": ("60", "6小时"),
    "90 / 9小时": ("90", "9小时"),
}

# 1080×1920 上的固定点
CLAIM_TAP = (540, 990)               # 探索完毕：点「· 点击领取奖励 ·」文字中间
TAB_TAPS = {                         # 自选模式三个小队页签的固定点击点
    "A": (190, 482),
    "B": (540, 482),
    "C": (890, 482),
}
MONSTER_TAP = (218, 700)             # 魔物列表第一只
SWIPE_FROM = (900, 1245)
SWIPE_TO = (200, 1245)
LEADER_HOLD_NONE = 0

TO_REGION_SCENE_IDS = frozenset(
    {
        "world_aglaen",
        "world_lilitos",
        "world_lilitos_full",
        "region_tab_crystia",
        "city_capital_subtitle",
        "city_turandon_title",
        "city_world_map",
        "city_explore",
        "city_association",
    }
)


class ExploreTeamTask(DailyCommissionTask):
    """探索队。三队按 A、B、C 顺序派，选「不派」的直接跳过。"""

    name = "explore_team"

    def __init__(
        self, teams: dict[str, str], ocr=None, specs=None, custom: bool = False
    ) -> None:
        super().__init__(specs=specs, ocr=ocr, recipe=None)
        self.custom = bool(custom)
        self.recipe = SimpleNamespace(
            name="探索队",
            location=LILITOS,
            unmapped_place=None,
            flow="",
            steps=(),
            quest_id="explore_team",
        )
        self.phase = Phase.GO_STAGE
        self.teams = {
            name: str(teams.get(name) or UNDISPATCHED).strip() for name in TEAM_NAMES
        }
        self.failed_reasons: dict[str, str] = {}
        self.sent: list[str] = []
        # 自己的阶段：to_region → teams → finish → await_region（halted 表示已停）
        self.step = "to_region"
        self.team_index = 0
        self.team_stage = "tab"
        self._sig: np.ndarray | None = None       # 稳定闸记下的画面签名
        self._counts: dict[tuple[str, str, str], int] = {}
        self._entering_page = False               # 已点「探索队」按钮，等页面切出来
        self._confirm_go_seen = 0                 # 点「出发」后看了几次画面
        self._skip_gate = False                   # 刚认到「正在探索」后的下一步不等画面稳定
        self._custom_swipe_sig = None             # 自选模式划动前的画面签名
        self._claim_wait_seen = 0                 # 点领奖后等「获得物品」弹窗的帧计数
        self._scene_specs_to_region = tuple(
            spec for spec in self.specs if spec.id in TO_REGION_SCENE_IDS
        )

    # ---------- 入口 ----------
    def _place(self):
        """公共导航问「要去哪座城」时回答莉莉托斯。"""
        return LILITOS

    def plan(self, image_bgr: np.ndarray) -> StepResult:
        return self._plan_once(image_bgr)

    def _plan_once(self, image_bgr: np.ndarray) -> StepResult:
        clf = classify_scene(image_bgr, self._scene_specs_to_region)
        if self.step == "to_region":
            return self._plan_to_region(image_bgr, clf)
        if self.step == "teams":
            return self._plan_team(image_bgr, clf)
        if self.step == "finish":
            return self._plan_finish(image_bgr, clf)
        if self.step == "await_region":
            return self._plan_await_region(image_bgr, clf)
        return self._halt(clf, "停止", "已经在停止状态，不再点击。")

    # ---------- 进探索队页 ----------
    def _plan_to_region(self, image: np.ndarray, clf: Classification) -> StepResult:
        # 先判：探索队页底部也有「回程」和「探索队」，必须先认清这一页。
        if self._require(image, "quest_detail_back") is not None:
            self.step = "teams"
            self.team_index = 0
            self.team_stage = "tab"
            self._sig = None
            return self._plan_team(image, clf)
        if self.custom:
            self.step = "halted"
            return self._halt(
                clf,
                self._lbl("进探索队页", "停止"),
                "自选探索队需要先手动进入活动探索队页，再点开始。",
            )
        if self._entering_page:
            # 点过「探索队」了：等画面稳定，稳定后还认不到探索队页就停，不反复点按钮。
            gate = self._gate(image, clf, "进探索队页")
            if gate is not None:
                return gate
            reason = "没进到探索队页面"
            for name in TEAM_NAMES[self.team_index:]:
                if self.teams.get(name, UNDISPATCHED) != UNDISPATCHED:
                    self.failed_reasons[name] = reason
            self.step = "halted"
            return self._halt(
                clf,
                self._lbl("进探索队页", "停止"),
                f"{reason}。点完「探索队」画面稳定后仍没认到右上角返回箭头，探索队停下。",
            )
        city = clf.scene in {Scene.CITY_LILITOS, Scene.CITY_TURANDON} or navigation.in_city(
            self, image
        )
        if city:
            explore = verbs.best_of(self, image, ("city_explore_label", "city_explore"))
            if explore is not None:
                return self._tap(
                    clf,
                    explore,
                    "进地区图",
                    "在城里稍微按住「探险」进地区图，再从右下角进探索队。",
                    hold_ms=ENTER_HOLD_MS,
                )
            return self._wait(
                clf,
                self._lbl("进地区图", "等探险按钮"),
                "在城里但还没认到「探险」，等下一帧；不点协会、商店或别的建筑。",
            )
        region = clf.scene in {Scene.STAGE_MAP, Scene.STAGE_DESERT} or (
            self._require(image, "stage_return") is not None
        )
        if region:
            gate = self._gate(image, clf, "进探索队页")
            if gate is not None:
                return gate
            button = self._require(image, "explore_team_button")
            if button is not None:
                self._entering_page = True
                return self._tap(
                    clf,
                    button,
                    "进探索队页",
                    "在地区图点右下角「探索队」，打开探索队页；不点「回程」「矿洞」。",
                )
            return self._wait(
                clf,
                self._lbl("进探索队页", "等探索队按钮"),
                "地区图上还没认到「探索队」，等下一帧；不点「回程」「矿洞」。",
            )
        nav = navigation.step(self, image, clf)
        if nav is not None and nav.action is not None:
            return nav
        return self._wait(
            clf,
            self._lbl("进地区图", "等画面"),
            "还没认到城内、大地图或地区图，等下一帧；不自己乱点。",
        )

    # ---------- 三支小队 ----------
    def _plan_team(self, image: np.ndarray, clf: Classification) -> StepResult:
        while self.team_index < len(TEAM_NAMES):
            map_name = self.teams.get(TEAM_NAMES[self.team_index], UNDISPATCHED)
            if map_name != UNDISPATCHED:
                break
            self._next_team()
        if self.team_index >= len(TEAM_NAMES):
            self.step = "finish"
            self._sig = None
            return self._plan_finish(image, clf)

        team = TEAM_NAMES[self.team_index]
        map_name = self.teams[team]
        ctx = f"小队{team}·{STAGE_NAMES[self.team_stage]}"
        if self.team_stage == "confirm_go":
            return self._stage_confirm_go(image, clf, team, map_name, ctx)
        if self.team_stage == "tab":
            self._skip_gate = False
            return self._stage_tab(image, clf, team, map_name, ctx)
        if self._skip_gate:
            self._skip_gate = False
        else:
            gate = self._gate(image, clf, ctx)
            if gate is not None:
                return gate
        handler = getattr(self, f"_stage_{self.team_stage}")
        return handler(image, clf, team, map_name, ctx)

    def _next_team(self) -> None:
        self.team_index += 1
        self.team_stage = "tab"
        self._custom_swipe_sig = None

    def _stage_tab(self, image, clf, team, map_name, ctx) -> StepResult:
        if self.custom:
            # 探索完毕或选中高亮的页签认不到 tab 模板，自选模式直接点固定页签坐标。
            result = self._tap_point(
                clf,
                TAB_TAPS[team],
                ctx,
                f"小队{team}页签",
                f"点小队{team}页签，先切到这一队；不点别的队。",
            )
            self.team_stage = "card"
            return result
        tab = self._require(image, TAB_TEMPLATES[team])
        if tab is None:
            return self._fail(clf, ctx, team, f"没认到小队{team}页签")
        result = self._tap(clf, tab, ctx, f"点小队{team}页签，先切到这一队；不点别的队。")
        self.team_stage = "card"
        return result

    def _stage_card(self, image, clf, team, map_name, ctx) -> StepResult:
        if self.custom:
            if self._require(image, "explore_team_claim") is not None:
                self._claim_wait_seen = 0
                self.team_stage = "claim_loot"
                return self._tap_point(
                    clf,
                    CLAIM_TAP,
                    ctx,
                    "领取奖励",
                    "点画面中部「· 点击领取奖励 ·」领奖；不点「扫荡」「兑换」「战阵」「购买」，也不点右上返回。",
                )
            cost_text, hour_text = CUSTOM_COST_TARGETS[map_name]
            strip = image[1355:1420, :]
            costs = self.ocr.find_text(strip, cost_text)
            hours = self.ocr.find_text(strip, hour_text)
            pairs = [
                (cost, hour)
                for cost in costs
                for hour in hours
                if 0 < hour.box.x - cost.box.x < 260
            ]
            if not pairs:
                current = navigation._map_signature(image)
                previous = self._custom_swipe_sig
                if (
                    previous is not None
                    and current is not None
                    and not navigation._map_moved(previous, current)
                ):
                    reason = f"找不到地图卡片『{map_name}』"
                    self.failed_reasons[team] = reason
                    self._next_team()
                    return self._plan_team(image, clf)
                self._custom_swipe_sig = current
                return self._swipe(clf, ctx, "卡片往左划一屏继续找；只往左划，不往回划。")
            cost, hour = min(pairs, key=lambda pair: pair[0].box.x)
            x = (cost.box.x + hour.box.x + hour.box.w) // 2
            self._custom_swipe_sig = None
            self.team_stage = "leader"
            return self._tap_point(
                clf,
                (x, 1280),
                ctx,
                "地图卡片",
                f"点地图卡片「{map_name}」中上部；不点别的地图，也不点「出发」。",
            )
        card = self._require(image, MAP_TEMPLATES[map_name])
        if card is not None:
            result = self._tap(
                clf, card, ctx, f"点地图卡片「{map_name}」；不点别的地图，也不点「出发」。"
            )
            self.team_stage = "leader"
            return result
        # 这一屏已经划到最右（看得到禁军岗哨卡）还是没有目标卡片：这队找不到，跳下一队。
        if self._require(image, "explore_team_map_outpost") is not None:
            reason = f"找不到地图卡片『{map_name}』"
            self.failed_reasons[team] = reason
            self._next_team()
            return self._plan_team(image, clf)
        return self._swipe(clf, ctx, "卡片往左划一屏继续找；只往左划，不往回划。")

    def _stage_claim_loot(self, image, clf, team, map_name, ctx) -> StepResult:
        if self._require(image, "loot_title") is not None:
            self.team_stage = "claim_done"
            return verbs.dismiss_loot(
                self,
                image,
                clf,
                finishes_quest=False,
                message="关掉领奖的「获得物品」弹窗，点「触摸继续」；不要点别的按钮。",
            )
        self._claim_wait_seen += 1
        if self._claim_wait_seen >= 3:
            return self._fail(clf, ctx, team, "点「点击领取奖励」后没认到获得物品弹窗")
        return self._wait(
            clf,
            self._lbl(ctx, "等获得物品"),
            "点了「点击领取奖励」还没认到「获得物品」弹窗，等下一帧。",
        )

    def _stage_claim_done(self, image, clf, team, map_name, ctx) -> StepResult:
        if (
            self._require(image, "explore_team_claim") is not None
            or self._require(image, "explore_team_go") is None
        ):
            return self._wait(
                clf,
                self._lbl(ctx, "等回到配置页"),
                "领奖弹窗已关，等画面自动回到该小队待配置页（出现「出发」）。",
            )
        self.team_stage = "card"
        return self._stage_card(image, clf, team, map_name, ctx)

    def _stage_leader(self, image, clf, team, map_name, ctx) -> StepResult:
        slot = self._require(image, "explore_team_leader_slot")
        if slot is None:
            if (
                self.custom
                and not self._find_all(image, "explore_team_member_slot")
                and self._require(image, "explore_team_go") is not None
            ):
                self.team_stage = "go"
                return self._stage_go(image, clf, team, map_name, ctx)
            return self._fail(clf, ctx, team, "没认到队长空位")
        result = self._tap(clf, slot, ctx, "点中间队长空位，弹出魔物列表选队长。")
        self.team_stage = "list_leader"
        return result

    def _stage_list_leader(self, image, clf, team, map_name, ctx) -> StepResult:
        title = self._require(image, "explore_team_list_title")
        if title is None:
            return self._fail(clf, ctx, team, "没认到魔物列表")
        result = self._tap_point(clf, MONSTER_TAP, ctx, "点第一只", "点列表第一只当队长。")
        self.team_stage = "member1"
        return result

    def _stage_member1(self, image, clf, team, map_name, ctx) -> StepResult:
        return self._tap_member(image, clf, team, ctx, "list_member1")

    def _stage_member2(self, image, clf, team, map_name, ctx) -> StepResult:
        return self._tap_member(image, clf, team, ctx, "list_member2")

    def _tap_member(self, image, clf, team, ctx, next_stage: str) -> StepResult:
        slots = sorted(self._find_all(image, "explore_team_member_slot"), key=lambda m: m.box.x)
        if not slots:
            return self._fail(clf, ctx, team, "没认到队员空位")
        result = self._tap(clf, slots[0], ctx, "点最左边的队员空位，弹出魔物列表。")
        self.team_stage = next_stage
        return result

    def _stage_list_member1(self, image, clf, team, map_name, ctx) -> StepResult:
        title = self._require(image, "explore_team_list_title")
        if title is None:
            return self._fail(clf, ctx, team, "没认到魔物列表")
        result = self._tap_point(clf, MONSTER_TAP, ctx, "点第一只", "点列表第一只当队员。")
        self.team_stage = "member2"
        return result

    def _stage_list_member2(self, image, clf, team, map_name, ctx) -> StepResult:
        title = self._require(image, "explore_team_list_title")
        if title is None:
            return self._fail(clf, ctx, team, "没认到魔物列表")
        result = self._tap_point(clf, MONSTER_TAP, ctx, "点第一只", "点列表第一只当第二名队员。")
        self.team_stage = "go"
        return result

    def _stage_go(self, image, clf, team, map_name, ctx) -> StepResult:
        go = self._require(image, "explore_team_go")
        if go is None:
            return self._fail(clf, ctx, team, "没认到「出发」")
        result = self._tap(clf, go, ctx, "三只都选好了，点「出发」把这一队派出去。")
        self.team_stage = "confirm_go"
        self._confirm_go_seen = 0
        return result

    def _stage_confirm_go(self, image, clf, team, map_name, ctx) -> StepResult:
        self._confirm_go_seen += 1
        if self._require(image, "explore_team_exploring") is not None:
            self.sent.append(team)
            self._next_team()
            self._skip_gate = True
            return self._plan_team(image, clf)
        if self._confirm_go_seen >= 3:
            reason = "出发后没认到正在探索"
            for name in TEAM_NAMES[TEAM_NAMES.index(team):]:
                if self.teams.get(name, UNDISPATCHED) != UNDISPATCHED:
                    self.failed_reasons.setdefault(name, reason)
            self.step = "halted"
            return self._halt(
                clf,
                self._lbl(ctx, "停止"),
                f"小队{team}：{reason}。探索队停下，不点「扫荡」「兑换」「战阵」「购买」。",
            )
        return self._wait(
            clf,
            self._lbl(ctx, "等正在探索"),
            "点完「出发」还没认到「正在探索」，等下一帧。",
        )

    # ---------- 收尾 ----------
    def _plan_finish(self, image: np.ndarray, clf: Classification) -> StepResult:
        if self.custom:
            names = "、".join(f"小队{name}" for name in self.sent) or "没有队伍"
            return self._done(clf, f"{names}已派出，留在探索队页，自选探索队结束。")
        if self._skip_gate:
            self._skip_gate = False
        else:
            gate = self._gate(image, clf, "收尾")
            if gate is not None:
                return gate
        if self._require(image, "quest_detail_back") is not None:
            result = verbs.close_with_back(
                self,
                image,
                clf,
                clf.scene,
                "点右上角返回箭头回地区图；不点左下「回程」，也不点「探索队」。",
            )
            if result is not None:
                self._sig = None
                self.step = "await_region"
                return result
        return self._wait(
            clf,
            self._lbl("收尾", "等返回箭头"),
            "还没认到右上角返回箭头，等下一帧；不点左下「回程」，也不点别的。",
        )

    def _plan_await_region(self, image: np.ndarray, clf: Classification) -> StepResult:
        gate = self._gate(image, clf, "等回到地区图")
        if gate is not None:
            return gate
        back = self._require(image, "quest_detail_back")
        button = self._require(image, "explore_team_button")
        if back is None and button is not None:
            self.step = "done"
            names = "、".join(f"小队{name}" for name in self.sent) or "没有队伍"
            return self._done(clf, f"{names}已派出，已回到地区图，探索队结束。")
        return self._wait(
            clf,
            self._lbl("等回到地区图", "等返回"),
            "还没回到地区图，等下一帧；不点「回程」「矿洞」或任何按钮。",
        )

    # ---------- 稳定闸 ----------
    def _gate(self, image: np.ndarray, clf: Classification, ctx: str) -> StepResult | None:
        current = navigation._map_signature(image)
        previous = self._sig
        if previous is None or current is None or navigation._map_moved(previous, current):
            self._sig = current
            return self._wait(
                clf,
                self._lbl(ctx, "等画面稳定"),
                "刚进画面或刚点完，人物还在缩放，等画面稳定再认模板。",
            )
        return None

    def _clear_sig(self) -> None:
        self._sig = None

    # ---------- 小工具 ----------
    def _lbl(self, ctx: str, text: str) -> str:
        """标签带阶段和第几次，免得同一 key 连续太多次被 live 判卡死。"""
        key = (self.step, ctx, text)
        self._counts[key] = self._counts.get(key, 0) + 1
        return f"{text}·{ctx}·第{self._counts[key]}次"

    def _tap(
        self,
        clf: Classification,
        match: Match,
        ctx: str,
        message: str,
        *,
        hold_ms: int = LEADER_HOLD_NONE,
    ) -> StepResult:
        x, y = self._click_point(match)
        self._clear_sig()
        action = PlannedAction(
            kind="click",
            label=self._lbl(ctx, f"点击{match.label}"),
            x=x,
            y=y,
            match=match,
            message=message,
            hold_ms=hold_ms,
        )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=self._with(clf, match),
            action=action,
            status="continue",
            message=message,
        )

    def _tap_point(
        self, clf: Classification, point: tuple[int, int], ctx: str, label: str, message: str
    ) -> StepResult:
        self._clear_sig()
        action = PlannedAction(
            kind="click",
            label=self._lbl(ctx, f"点击{label}"),
            x=point[0],
            y=point[1],
            message=message,
        )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=message,
        )

    def _swipe(self, clf: Classification, ctx: str, message: str) -> StepResult:
        self._clear_sig()
        action = PlannedAction(
            kind="swipe",
            label=self._lbl(ctx, "划动"),
            x=SWIPE_FROM[0],
            y=SWIPE_FROM[1],
            x2=SWIPE_TO[0],
            y2=SWIPE_TO[1],
            message=message,
        )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=message,
        )

    def _wait(self, clf: Classification, label: str, message: str) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="wait", label=label, message=message),
            status="skip_unknown",
            message=message,
        )

    def _halt(self, clf: Classification, label: str, message: str) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="halt", label=label, message=message),
            status="halt_missing",
            message=message,
        )

    def _done(self, clf: Classification, message: str) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="halt", label="已完成", message=message),
            status="done",
            message=message,
        )

    def _fail(self, clf: Classification, ctx: str, team: str, reason: str) -> StepResult:
        """停之前把当前这队和后面还没处理的、选了地图的队都记上原因。"""
        start = TEAM_NAMES.index(team)
        for name in TEAM_NAMES[start:]:
            if self.teams.get(name, UNDISPATCHED) != UNDISPATCHED:
                self.failed_reasons.setdefault(name, reason)
        self.step = "halted"
        message = (
            f"小队{team}：{reason}。探索队停下，不点「扫荡」「兑换」「战阵」「购买」，"
            "也不点「出发」以外的按钮。"
        )
        return self._halt(clf, self._lbl(ctx, "停止"), message)

    def _with(self, clf: Classification, *matches: Match | None) -> list[Match]:
        out = list(clf.matches)
        for match in matches:
            if match is not None and match not in out:
                out.append(match)
        return out

    def _require(self, image_bgr: np.ndarray, template_id: str):
        """常规模板匹配不带 OCR；同一帧结果缓存。"""
        image_key = id(image_bgr)
        if getattr(self, "_match_cache_image_id", None) != image_key:
            self._match_cache = {}
            self._match_cache_image_id = image_key
        if template_id in self._match_cache:
            return self._match_cache[template_id]
        spec = self.by_id.get(template_id)
        if spec is None:
            self.log.error("manifest 中缺少模板 %s", template_id)
            return None
        match = find_template(image_bgr, spec, ocr=None)
        self._match_cache[template_id] = match
        return match

    def _find_all(self, image: np.ndarray, template_id: str) -> list[Match]:
        spec = self.by_id.get(template_id)
        if spec is None:
            return []
        threshold = spec.threshold if spec.threshold is not None else 0.8
        search, offset_x, offset_y = _roi_view(image, spec.roi)
        found = match_template(
            search,
            spec.image_bgr,
            threshold=threshold,
            scales=spec.scales,
            max_results=8,
        )
        return [
            Match(
                template_id=template_id,
                label=spec.label,
                scene=spec.scene,
                role=spec.role,
                box=_shift_box(box, offset_x, offset_y),
                score=score,
                scale=scale,
            )
            for box, score, scale in found
        ]

