"""日常「扫荡 2-11-3」：在莉安湖 2-11 选关页反复扫荡「完全探索」，扫够次数就停。

流程（只做这些）：
  导航到莉安湖地区 → 先从左边缘往中间划一次，再 OCR 读「2-11」配合旗帜点进 2-11
  → 确认「完全探索」被选中（箭头在它上方），没选中就先点一次节点，然后点「扫荡」
  → 扫荡后可能是：直接战斗 / 先弹「事件」再进战斗 / 先弹「事件」再「获得物品」
  → 点掉事件（确定）、打完战斗、点掉「获得物品」，回到选关页记 1 次
  → 够 count 次就 done；面包/体力不够时直接 done 并写明已完成次数。

不点「进入」「战阵」「下一关卡」「兑换」。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.tasks import navigation, verbs
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.locations import LIANHU
from src.tasks.phase import Phase
from src.vision.classify import Classification, classify_scene
from src.vision.match import find_template
from src.vision.types import Box, Match, Scene

DEFAULT_COUNT = 10
_FLAG = "stage_flag_2_11"
_SWEEP_BTN = "stage_sweep_btn"
_FULL_NODE = "stage_node_full"
_ARROW = "stage_node_selected_arrow"
_EVENT_TITLE = "sweep_event_title"
_EVENT_OK = "sweep_event_ok"
_STAGE_ID_TEXT = "2-11"
# 箭头和「完全探索」节点的水平容差：箭头就在节点正上方。
_ARROW_DX_TOLERANCE = 160
# 点了「扫荡」后连续这么多帧还在选关页且什么都没变，就当体力/面包不够。
_SWEEP_NOOP_LIMIT = 2
# 编号文字和旗帜的水平容差。
_ID_NEAR_PX = 260
# 「完全探索」节点模板偏小（140×37，来自早期截图），实机字更粗更大：
# 只在这条任务里用 2.0~2.4 倍尺度 + 0.70 下限去认它（约 0.73 分，位置稳定）。
_FULL_NODE_SCALES = (2.0, 2.2, 2.4)
_FULL_NODE_FLOOR = 0.70
_FULL_NODE_KEY = "stage_node_full@loose"
# 「完全探索」要点的星星/小岛在这行文字上方约 45 像素；点文字游戏不响应。
_FULL_NODE_STAR_LIFT = 45

# 只比这一步用得到的场景图，别把全部场景标记都扫一遍。
SCENE_SPEC_IDS = frozenset(
    {
        "world_aglaen",
        "world_crystia",
        "world_lilitos",
        "city_capital_subtitle",
        "city_turandon_title",
        "loot_title",
        "stage_map_sweet_cave",
        "skip_story",
        "battle_ap",
        "battle_victory",
    }
)


class Sweep2113Task(DailyCommissionTask):
    """复用公共导航 + 每日委托已有的战斗/胜利/领奖处理，只把主循环换成「扫荡 2-11-3」。"""

    name = "sweep_2_11_3"
    # 这条日常的玩法就是扫荡：明确声明后 run_live 不再把「扫荡」当误点拦下。
    allow_sweep = True

    def __init__(self, count: int = DEFAULT_COUNT, ocr=None, specs=None) -> None:
        super().__init__(specs=specs, ocr=ocr, recipe=None)
        # 导航只要地点：莉安湖、GO_STAGE（只负责走过去）。
        self.recipe = SimpleNamespace(
            name="扫荡 2-11-3",
            location=LIANHU,
            unmapped_place=None,
            flow="",
            steps=(),
            quest_id="sweep_2_11_3",
        )
        self.phase = Phase.GO_STAGE
        self.count = max(0, int(count))
        self.sweeps_done = 0
        self._swiped_for_2_11 = False   # 进地区图后只划一次
        self._pending_count = False     # 刚点掉「获得物品」，回到选关页要记 1 次
        self._awaiting_sweep = False    # 刚点过「扫荡」，等结果
        self._sweep_noop = 0
        self._scene_specs = [
            spec for spec in self.specs if (not spec.is_scene_marker) or spec.id in SCENE_SPEC_IDS
        ]

    def _place(self):
        """公共导航问「要去哪座城」时回答莉安湖。"""
        return LIANHU

    def _require(self, image_bgr: np.ndarray, template_id: str):
        """常规模板匹配不带 OCR：整屏 OCR 只在找 2-11 编号时按需调用。"""
        image_key = id(image_bgr)
        if getattr(self, "_match_cache_image_id", None) != image_key:
            self._match_cache = {}
            self._match_cache_image_id = image_key
        if template_id in self._match_cache:
            return self._match_cache[template_id]
        spec = self.by_id.get(template_id)
        if spec is None:
            return None
        match = find_template(image_bgr, spec, ocr=None)
        self._match_cache[template_id] = match
        return match

    # ---------- 主流程 ----------
    def plan(self, image_bgr: np.ndarray) -> StepResult:
        clf = classify_scene(image_bgr, self._scene_specs)

        if self.count <= 0 or self.sweeps_done >= self.count:
            return self._done(clf)

        event = self._plan_event(image_bgr, clf)
        if event is not None:
            return event

        battle = self._plan_combat(image_bgr, clf)
        if battle is not None:
            return battle

        sweep_btn = self._require(image_bgr, _SWEEP_BTN)
        if sweep_btn is not None:
            return self._plan_stage_page(image_bgr, clf, sweep_btn)

        # 已经到了莉安湖就自己处理：城内点「探险」、地区图上找 2-11。
        # 别的城 / 别的地区图 / 大地图才交给公共导航，避免「城里⇄大地图」来回。
        if self._in_lianhu_city(image_bgr, clf):
            explore = self._best_explore(image_bgr)
            if explore is not None:
                return self._click_result(
                    clf.scene,
                    clf,
                    list(clf.matches) + [explore],
                    explore,
                    "到了莉安湖城内，点右下「探险」进地区图。不点「大地图」「协会」「商店」。",
                )
        if self._on_region(image_bgr, clf) and self._is_lianhu_region(image_bgr):
            found = self._plan_find_2_11(image_bgr, clf)
            if found is not None:
                return found

        nav = navigation.step(self, image_bgr, clf)
        if nav is not None:
            return nav
        return self._plan_idle(image_bgr, clf)

    # ---------- 「! 事件」弹窗 ----------
    def _plan_event(self, image_bgr: np.ndarray, clf: Classification) -> StepResult | None:
        if self._require(image_bgr, _EVENT_TITLE) is None:
            return None
        ok = self._require(image_bgr, _EVENT_OK)
        if ok is None:
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(kind="wait", label="等事件弹窗", message="扫荡弹出了「事件」，等「确定」按钮出现。"),
                status="skip_unknown",
                message="等事件弹窗",
            )
        return self._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [ok],
            ok,
            "扫荡弹出了「事件」，点「确定」关掉，再继续本次扫荡。不点「进入」。",
        )

    # ---------- 战斗 / 胜利 / 获得物品 ----------
    def _plan_combat(self, image_bgr: np.ndarray, clf: Classification) -> StepResult | None:
        if clf.scene is Scene.VICTORY:
            return self._plan_victory(image_bgr, clf)
        if clf.scene is Scene.LOOT_REWARD or self._require(image_bgr, "loot_title") is not None:
            # 点掉「获得物品」后回到选关页才记一次扫荡完成。
            self._pending_count = True
            self._sweep_noop = 0
            # 扫荡没有「委托完成」这一步，别把阶段推到 CLAIM。
            return verbs.dismiss_loot(self, image_bgr, clf, finishes_quest=False)
        skip = verbs.best_of(self, image_bgr, ("skip_story", "skip_story_tight"))
        if clf.scene is Scene.STORY_DIALOG or skip is not None:
            if skip is None:
                return StepResult(
                    scene=clf.scene,
                    reason=clf.reason,
                    matches=list(clf.matches),
                    action=PlannedAction(
                        kind="wait", label="等跳过剧情", message="出现剧情对话，等右上「跳过剧情」。"
                    ),
                    status="skip_unknown",
                    message="等跳过剧情",
                )
            return self._click_result(
                clf.scene,
                clf,
                _merge(list(clf.matches), skip),
                skip,
                "出现剧情对话，点右上「跳过剧情」。",
            )
        if clf.scene is Scene.BATTLE or self._require(image_bgr, "battle_ap") is not None:
            return self._plan_battle(image_bgr, clf)
        return None

    # ---------- 2-11 选关页 ----------
    def _plan_stage_page(
        self, image_bgr: np.ndarray, clf: Classification, sweep_btn: Match
    ) -> StepResult:
        if self._pending_count:
            # 上一次扫荡的奖励已经点掉，这一帧回到选关页 = 完成 1 次。
            self.sweeps_done += 1
            self._pending_count = False
            self._awaiting_sweep = False
            self._sweep_noop = 0
            if self.sweeps_done >= self.count:
                return self._done(clf)

        if self._awaiting_sweep:
            # 点了「扫荡」却什么都没发生：多半是面包/体力不够。
            self._sweep_noop += 1
            if self._sweep_noop >= _SWEEP_NOOP_LIMIT:
                return self._done(clf, reason="体力/面包不够，扫荡没法继续")
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(
                    kind="wait", label="等扫荡结果", message="刚点过「扫荡」，等这一帧的结果，不重复点。"
                ),
                status="skip_unknown",
                message="等扫荡结果",
            )

        full = self._match_full_node(image_bgr)
        if full is None:
            # 认不出「完全探索」就不敢扫：等下一帧再确认选中态。
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(
                    kind="wait",
                    label="等确认完全探索",
                    message="这一帧没认出「完全探索」节点，先等一帧确认选中态，不盲点「扫荡」。",
                ),
                status="skip_unknown",
                message="等确认完全探索",
            )
        arrow = self._require(image_bgr, _ARROW)
        if not _arrow_above(arrow, full):
            x, y = full.box.center[0], full.box.y - _FULL_NODE_STAR_LIFT
            y = max(0, y)
            action = PlannedAction(
                kind="click",
                label=full.label,
                x=x,
                y=y,
                match=full,
                message=(
                    "「完全探索」还没被选中（箭头不在它上方），先点一次「完全探索」的星星选中 2-11-3。"
                    "点星星、不点下面那行字；不要点「进入」「战阵」「下一关卡」。"
                ),
            )
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches) + [full],
                action=action,
                status="continue",
                message=action.brief(),
            )

        self._awaiting_sweep = True
        self._sweep_noop = 0
        return self._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [sweep_btn],
            sweep_btn,
            f"「完全探索」已选中，点「扫荡」扫第 {self.sweeps_done + 1}/{self.count} 次。"
            "不点「进入」「战阵」「下一关卡」。",
        )

    # ---------- 地区图：先划一次，再 OCR 读 2-11 ----------
    _LIANHU_LANDMARKS = ("stage_flag_2_11", "npc_hot_spring", "stage_flag_2_10")

    def _is_lianhu_region(self, image_bgr: np.ndarray) -> bool:
        """这张地区图是不是莉安湖：标题读到「莉安」，或看到莉安湖自己的地标。"""
        try:
            heading = navigation.read_heading(self, image_bgr) or ""
        except Exception:  # noqa: BLE001 - 读不到标题就只看地标
            heading = ""
        if "莉安" in str(heading):
            return True
        return any(self._require(image_bgr, tid) is not None for tid in self._LIANHU_LANDMARKS)

    def _plan_find_2_11(self, image_bgr: np.ndarray, clf: Classification) -> StepResult | None:
        if not self._on_region(image_bgr, clf):
            return None
        if not self._is_lianhu_region(image_bgr):
            return None
        if not self._swiped_for_2_11:
            self._swiped_for_2_11 = True
            action = navigation._edge_to_center_swipe(image_bgr, "east")
            action.message = (
                "进莉安湖地区图后先划一次：手指从右边缘往中间划，把 2-11 那一侧拉进画面。"
                "划完再按编号「2-11」去找旗帜，不要在这之前反复找。"
            )
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=action,
                status="continue",
                message=action.message,
            )

        flag = self._require(image_bgr, _FLAG)
        texts = self._read_stage_id(image_bgr)
        target = _pick_2_11(flag, texts)
        if target is None:
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(
                    kind="halt",
                    label="未找到 2-11",
                    message="划完一遍后还是没有对得上编号「2-11」的旗帜，停止。"
                    "不会把 2-10、2-12 或其他关卡当 2-11，也不会点「扫荡」。",
                ),
                status="halt_missing",
                message="未找到 2-11",
            )
        return self._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [target],
            target,
            "点击关卡「2-11」的旗帜（编号已按 OCR 核对，日常扫荡不看任务气泡）。"
            "不要点 2-10、2-12 或「回程」。",
        )

    def _match_full_node(self, image_bgr: np.ndarray) -> Match | None:
        """认「完全探索」节点：用小尺度 + 放宽下限，只用于判断箭头在不在它上方。"""
        image_key = id(image_bgr)
        if getattr(self, "_match_cache_image_id", None) != image_key:
            self._match_cache = {}
            self._match_cache_image_id = image_key
        cached = self._match_cache.get(_FULL_NODE_KEY)
        if cached is not None:
            return cached
        match = match_full_node(self.by_id.get(_FULL_NODE), image_bgr)
        self._match_cache[_FULL_NODE_KEY] = match
        return match

    def _read_stage_id(self, image_bgr: np.ndarray) -> list[Match]:
        ocr = getattr(self, "ocr", None)
        if ocr is None:
            return []
        try:
            return list(ocr.find_text(image_bgr, _STAGE_ID_TEXT) or [])
        except Exception:  # noqa: BLE001 - OCR 出问题就只靠旗帜，不让它挡住流程
            return []

    def _on_region(self, image_bgr: np.ndarray, clf: Classification) -> bool:
        if clf.scene in {Scene.STAGE_MAP, Scene.STAGE_DESERT, Scene.STAGE_1_3, Scene.STAGE_9_7}:
            return True
        return self._require(image_bgr, "stage_return") is not None

    # ---------- 其它画面交给公共导航 ----------
    def _in_lianhu_city(self, image_bgr: np.ndarray, clf: Classification) -> bool:
        """是不是就站在莉安湖城里。

        莉安湖没有城内招牌裁切，`city_is_target` 在这里往往是假；这时只要没认出
        是别的城，就按目标城处理（本任务只去莉安湖）。认出别的城就交回公共导航。
        """
        if not navigation.in_city(self, image_bgr):
            return False
        if navigation.city_is_target(self, image_bgr, clf):
            return True
        named = navigation.confirmed_city_name(self, image_bgr, clf)
        return not named or named == LIANHU.name

    def _plan_idle(self, image_bgr: np.ndarray, clf: Classification) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(
                kind="wait", label="等画面稳定", message="公共导航这一步没有可执行的动作，等下一帧再判断。"
            ),
            status="skip_unknown",
            message="等画面稳定",
        )

    def _best_explore(self, image_bgr: np.ndarray) -> Match | None:
        for template_id in ("city_explore_label", "city_explore"):
            match = self._require(image_bgr, template_id)
            if match is not None:
                return match
        return None

    # ---------- 收尾 ----------
    def _done(self, clf: Classification, *, reason: str | None = None) -> StepResult:
        self.phase = Phase.DONE
        head = f"已扫荡 2-11-3 {self.sweeps_done}/{self.count} 次"
        if reason:
            message = f"{head}，{reason}，先停这里。没有点「完成」「兑换」「战阵」。"
        elif self.count <= 0:
            message = "次数为 0，不需要扫荡。"
        else:
            message = f"{head}，扫够了，停下。没有点「完成」「兑换」「战阵」。"
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=None,
            status="done",
            message=message,
        )


def _merge(matches, extra):
    """把额外命中去重后并进已有列表。"""
    out = list(matches)
    if extra is not None and extra not in out:
        out.append(extra)
    return out


def match_full_node(spec, image_bgr: np.ndarray) -> Match | None:
    """认「完全探索」节点：2.0~2.4 倍、0.70 下限。扫荡和按关卡的委托共用这一套。"""
    if spec is None:
        return None
    return find_template(
        image_bgr, spec, threshold=_FULL_NODE_FLOOR, scales=_FULL_NODE_SCALES
    )


def _arrow_above(arrow: Match | None, full: Match) -> bool:
    """橙色双箭头是不是就在「完全探索」节点正上方。"""
    if arrow is None:
        return False
    dx = abs(arrow.box.center[0] - full.box.center[0])
    return arrow.box.center[1] < full.box.center[1] and dx <= _ARROW_DX_TOLERANCE


def _pick_2_11(flag: Match | None, texts: list[Match]) -> Match | None:
    """旗帜和 OCR 编号对得上才点；只有其一就按有的那个点。"""
    if flag is not None and texts:
        for text in texts:
            if abs(text.box.center[0] - flag.box.center[0]) <= _ID_NEAR_PX:
                return flag
        return None
    if flag is not None:
        return flag
    if texts:
        return texts[0]
    return None


def _box_near(left: Box, right: Box, tolerance: int = _ID_NEAR_PX) -> bool:
    return abs(left.center[0] - right.center[0]) <= tolerance
