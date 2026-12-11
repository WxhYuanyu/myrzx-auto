"""活动「双倍粘液」：北赛拉姆 3-B 里反复进双倍关刷粘液。

前半段照 `PuddingTicketTask` 的走法（公共寻路 → 城里「探险」→ 地区图点 3-B），
到了 3-B 之后照旧脚本 `agent-tools/farm_event.ps1` 的循环搬成 Python：
  选关页 → 点双倍关 (530,850) → 0.5 秒后点「进入」(540,1610)
  战斗中 → 等
  胜利页/领奖页 → 点 (540,1100)
  点了「进入」3 秒后还停在选关页 = 一次进不去，连续 2 次就停（这一项算完成）
  另外照搬：120 分钟总时限、单场战斗超过 6 分钟、连续 3 次认不出画面
不点「战阵」「扫荡」「兑换」「购买」。不留体力预留。
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from src.tasks import navigation, verbs
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.locations import BEI_SERAM
from src.tasks.phase import Phase
from src.vision.classify import Classification, classify_scene
from src.vision.types import Match, Scene

# 旧脚本的点击点（1080×1920）
SELECT_STAGE_TAP = (530, 850)      # 选关页：双倍关
ENTER_TAP = (540, 1610)            # 选关页：进入
CONTINUE_TAP = (540, 1100)         # 胜利页 / 领奖页
SELECT_STATE_BOX = (480, 1550, 600, 1670)   # 取色判画面的区域
TWO_TAP_GAP_SEC = 0.5              # 点双倍关和点进入之间
ENTER_WAIT_SEC = 3.0              # 点了进入多久还停在选关页算没进去
MAX_FAIL_ENTER = 2                 # 连续进不去几次就停
TOTAL_LIMIT_SEC = 120 * 60         # 总时限
BATTLE_LIMIT_SEC = 6 * 60          # 单场战斗上限
MAX_UNKNOWN = 3                    # 连续认不出画面几次就停

SCENE_SPEC_IDS = frozenset(
    {
        "world_aglaen",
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


class EventDoubleSlimeTask(DailyCommissionTask):
    """活动双倍粘液。导航沿用 DailyCommissionTask，进 3-B 之后换成旧脚本的循环。"""

    name = "event_double_slime"

    def __init__(self, ocr=None, specs=None, clock=None) -> None:
        super().__init__(specs=specs, ocr=ocr, recipe=None)
        self.recipe = SimpleNamespace(
            name="双倍粘液",
            location=BEI_SERAM,
            unmapped_place=None,
            flow="",
            steps=(),
            quest_id="event_double_slime",
        )
        self.phase = Phase.GO_STAGE
        self.entered_region = False     # 已经点了「探险」
        self.in_stage = False           # 已经在 3-B（选关页）
        self.runs = 0                   # 进战斗的场数
        self.fail_enter = 0             # 连续进不去次数
        self.unknown_count = 0          # 连续认不出画面次数
        self.stage_tapped_at: float | None = None   # 点了双倍关、等点进入
        self.enter_tapped_at: float | None = None   # 点了进入的时刻
        self.battle_since: float | None = None
        self.started_at: float | None = None
        self.last_state: str = ""
        self._clock = clock or time.monotonic
        self._scene_specs = [
            spec for spec in self.specs if (not spec.is_scene_marker) or spec.id in SCENE_SPEC_IDS
        ]

    def _place(self):
        """公共导航问「要去哪座城」时回答北赛拉姆。"""
        return BEI_SERAM

    def _require(self, image_bgr: np.ndarray, template_id: str):
        """常规模板匹配走缓存，不重复跑 OCR。"""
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
        from src.vision.match import find_template

        match = find_template(image_bgr, spec, ocr=None)
        self._match_cache[template_id] = match
        return match

    # ---------- 判画面（照旧脚本 Get-ScreenState 的取色规则） ----------
    @staticmethod
    def _screen_state(image_bgr: np.ndarray) -> str:
        height, width = image_bgr.shape[:2]
        if width < 1000 or height < 1800:
            return "unknown"
        x1, y1, x2, y2 = SELECT_STATE_BOX
        crop = image_bgr[y1:y2:4, x1:x2:4]
        if crop.size == 0:
            return "unknown"
        blue, green, red = (float(v) for v in crop.reshape(-1, 3).mean(axis=0))
        lum = (red + green + blue) / 3.0
        if lum >= 120 and red >= green - 5 and red >= 140:
            return "select"
        if lum >= 95 and green > red + 8:
            return "battle"
        if lum < 40:
            return "loot"
        if 40 <= lum < 100:
            return "victory"
        return "unknown"

    # ---------- 主流程 ----------
    def plan(self, image_bgr: np.ndarray) -> StepResult:
        clf = classify_scene(image_bgr, self._scene_specs)
        for match in clf.matches:
            self._match_cache.setdefault(match.template_id, match)
        now = self._clock()
        if self.started_at is None:
            self.started_at = now

        if not self.in_stage:
            result = self._plan_navigate(image_bgr, clf)
            if not self.in_stage:
                return result
            return result

        return self._plan_loop(image_bgr, clf, now)

    # ---------- 怎么算「已经在 3-B 选关页」 ----------
    def _in_3b_select(self, image_bgr: np.ndarray, title: str | None = None) -> bool:
        """有「兑换」按钮，且左上标题读出「3-B」，才算已经在选关页。"""
        if self._require(image_bgr, "stage_3b_exchange") is None:
            return False
        if title is None:
            title = self._read_title(image_bgr)
        return "3-B" in title

    def _read_title(self, image_bgr: np.ndarray) -> str:
        """只读左上标题那一小块（y 200~300、x 0~600），不整屏认字。"""
        ocr = self.ocr
        if ocr is None:
            return ""
        from src.vision.rapid_ocr import CardTitleOcr

        if isinstance(ocr, CardTitleOcr):
            ocr = ocr._provider
        patch = image_bgr[200:300, 0:600]
        if patch.size == 0:
            return ""
        try:
            hits = ocr.read_text(patch) or []
        except Exception:  # 认字异常当没看到
            return ""
        return "".join(str(text) for text, _score in hits)

    # ---------- 还没进 3-B：走导航 ----------
    def _plan_navigate(self, image_bgr: np.ndarray, clf: Classification) -> StepResult:
        state = self._screen_state(image_bgr)
        if state in {"victory", "loot"}:
            return self._tap_result(
                clf, CONTINUE_TAP, "等进 3-B", "还没进 3-B，先把胜利/领奖页点掉。"
            )

        # 这一帧的左上标题只读一次，选关页判断和地区图判断共用。
        title = self._read_title(image_bgr)

        # 开跑时就已经在 3-B 选关页：有「兑换」且左上标题含「3-B」，直接开刷。
        # 不先交给寻路：寻路会把标题「北赛拉姆空中花园 3-B」当地图地名长按，一直进不去。
        if self._in_3b_select(image_bgr, title):
            self.in_stage = True
            self.last_state = ""
            return self._wait(clf, "已进 3-B", "已经在 3-B 选关页，开始刷双倍关。")

        # 已经在北赛拉姆地区图：同样不交给寻路（寻路会把「北赛拉姆地区」当地名长按）。
        if "北赛拉姆地区" in title:
            region_result = self._plan_region(image_bgr, clf)
            if region_result is not None:
                return region_result

        step = navigation.step(self, image_bgr, clf)
        if step is not None:
            return step

        # 已经在 3-B 页（有「兑换」按钮）：开始刷
        if self._require(image_bgr, "stage_3b_exchange") is not None:
            self.in_stage = True
            self.last_state = ""
            return self._wait(clf, "已进 3-B", "已经在 3-B 选关页，开始刷双倍关。")

        in_city = navigation.in_city(self, image_bgr)
        if in_city and navigation.city_is_target(self, image_bgr, clf):
            explore = verbs.best_of(self, image_bgr, ("city_explore_label", "city_explore"))
            if explore is None:
                return self._halt(clf, "未找到探险", "已经在北赛拉姆城内，但没认到「探险」，停下，不点协会或商店。")
            self.entered_region = True
            return self._click_result(
                clf.scene,
                clf,
                self._with(clf, explore),
                explore,
                "到了北赛拉姆城内，点右下「探险」进地区图，再点 3-B。",
            )

        region_result = self._plan_region(image_bgr, clf)
        if region_result is not None:
            return region_result

        return self._wait(clf, "等画面稳定", "公共导航这一步没有可执行的动作，等下一帧再判断。")

    def _plan_region(self, image_bgr: np.ndarray, clf: Classification) -> StepResult | None:
        """北赛拉姆地区图上：认到 3-B 就点它；认不到就停（这里不滑动）。"""
        flag = self._require(image_bgr, "stage_flag_3_b")
        if flag is not None:
            return self._click_result(
                clf.scene,
                clf,
                self._with(clf, flag),
                flag,
                "点北赛拉姆地区图上的 3-B（双倍粘液就在这里进）。3-B 在默认视角内，不滑动。",
            )

        if self._require(image_bgr, "stage_return") is not None or clf.scene in {
            Scene.STAGE_MAP,
            Scene.STAGE_DESERT,
        }:
            return self._halt(
                clf,
                "未找到 3-B",
                "已经在北赛拉姆地区图上，但没认到 3-B。这里不滑动，直接停下，不点其他旗帜。",
            )
        return None

    # ---------- 已进 3-B：旧脚本的循环 ----------
    def _plan_loop(self, image_bgr: np.ndarray, clf: Classification, now: float) -> StepResult:
        if self.started_at is not None and now - self.started_at > TOTAL_LIMIT_SEC:
            return self._done(clf, "超过 120 分钟总时限，双倍粘液这次到此为止。")

        state = self._screen_state(image_bgr)
        if state != self.last_state:
            self.last_state = state
            self.unknown_count = 0
            if state == "battle":
                self.battle_since = now
                self.runs += 1
                self.fail_enter = 0

        if state == "select":
            self.unknown_count = 0
            if self.enter_tapped_at is not None:
                if now - self.enter_tapped_at < ENTER_WAIT_SEC:
                    return self._wait(clf, "等进战斗", "已经点了「进入」，等画面切进战斗。")
                # 3 秒还停在选关页：算一次没进去
                self.enter_tapped_at = None
                self.fail_enter += 1
                if self.fail_enter >= MAX_FAIL_ENTER:
                    return self._done(
                        clf,
                        f"连续 {self.fail_enter} 次点了「进入」都没进去（可能次数用完了），"
                        f"本轮进了 {self.runs} 场，双倍粘液结束。",
                    )
            if self.stage_tapped_at is None:
                self.stage_tapped_at = now
                return self._tap_result(
                    clf, SELECT_STAGE_TAP, "点双倍关",
                    "选关页先点双倍关，0.5 秒后再点「进入」。",
                )
            if now - self.stage_tapped_at < TWO_TAP_GAP_SEC:
                return self._wait(clf, "等一下再点进入", "刚点了双倍关，等 0.5 秒再点「进入」。")
            self.stage_tapped_at = None
            self.enter_tapped_at = now
            return self._tap_result(
                clf, ENTER_TAP, "进入",
                "点「进入」开打；3 秒后还停在选关页就算一次没进去。",
            )

        if state == "battle":
            self.fail_enter = 0
            self.stage_tapped_at = None
            self.enter_tapped_at = None
            if self.battle_since is not None and now - self.battle_since > BATTLE_LIMIT_SEC:
                return self._done(clf, f"单场战斗超过 6 分钟，本轮进了 {self.runs} 场，双倍粘液结束。")
            # 战斗中不算卡住：live.py 只对连续 5 次 skip_unknown 判定卡住。
            return self._wait(
                clf, "战斗中", "正在自动战斗，等着，不点任何按钮。", status="waiting_battle"
            )

        if state in {"victory", "loot"}:
            self.fail_enter = 0
            self.stage_tapped_at = None
            self.enter_tapped_at = None
            return self._tap_result(
                clf, CONTINUE_TAP, "触摸继续",
                "胜利/领奖页点一下继续，回到选关页再进下一场。",
            )

        # 认不出画面
        self.unknown_count += 1
        if self.unknown_count >= MAX_UNKNOWN:
            return self._done(
                clf, f"连续 {self.unknown_count} 次认不出画面，本轮进了 {self.runs} 场，双倍粘液结束。"
            )
        if self.unknown_count == 2:
            return self._tap_result(clf, CONTINUE_TAP, "触摸继续", "还认不出画面，点一下中间继续试试。")
        return self._wait(clf, "等画面", "这一帧认不出是选关/战斗/胜利/领奖，等下一帧。")

    # ---------- 小工具 ----------
    def _halt(self, clf: Classification, label: str, message: str) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="halt", label=label, message=message),
            status="halt_missing",
            message=message,
        )

    def _with(self, clf: Classification, *matches: Match | None) -> list[Match]:
        out = list(clf.matches)
        for match in matches:
            if match is not None and match not in out:
                out.append(match)
        return out

    def _tap_result(self, clf: Classification, point: tuple[int, int], label: str, message: str) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="click", label=label, x=point[0], y=point[1], message=message),
            status="continue",
            message=message,
        )

    def _wait(
        self, clf: Classification, label: str, message: str, *, status: str = "skip_unknown"
    ) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="wait", label=label, message=message),
            status=status,
            message=message,
        )

    def _done(self, clf: Classification, message: str) -> StepResult:
        self.phase = Phase.DONE
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="halt", label="已完成", message=message),
            status="done",
            message=message,
        )
