"""日常「兑换布丁挑战券」：图 3 北赛拉姆的 3-B（北赛拉姆空中花园）里换券。

流程（只做这些）：
  北赛拉姆地区图（3-B 在默认视角，不滑动）→ 点 3-B → 点右下「兑换」
  → 「物品兑换」里按顺序处理前 4 行布丁挑战券：0/1 跳过、点「兑换」
  → 弹「使用数量」就点「确定」→ 弹「获得物品」就点触摸继续 → 下一行
  → 4 行处理完结束。粘液不够、点完没弹窗的行直接跳过。
不点「进入」「战阵」「扫荡」「打造」。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.tasks import navigation, verbs
from src.tasks.base import PlannedAction, StepResult
from src.tasks.daily_commission import DailyCommissionTask
from src.tasks.locations import BEI_SERAM
from src.tasks.phase import Phase
from src.vision.classify import Classification, classify_scene
from src.vision.match import find_template, match_template
from src.vision.types import Match, Scene

# 只处理前 4 行布丁挑战券，第 5 行及以后不碰。
ROW_LIMIT = 4
_ROW_ICON = "exchange_ticket_icon"
_ROW_BUTTON = "exchange_row_button"
_ROW_TOLERANCE = 60          # 行图标与按钮的纵向容差（行距 216）
_SOLD_OUT_TEXT = "0/1"
# 只拿这套场景图做分类：本任务只在这些页面之间移动，全量 49 个场景标记太慢。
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


class PuddingTicketTask(DailyCommissionTask):
    """复用 DailyCommissionTask 的公共导航（navigation.step 需要的 _require/_click_result/
    _plan_region_to_place 等），只把「到了北赛拉姆之后」的流程换成兑换布丁挑战券。"""

    name = "pudding_ticket"

    def __init__(self, ocr=None, specs=None) -> None:
        super().__init__(specs=specs, ocr=ocr, recipe=None)
        # 导航只要地点和目标阶段：北赛拉姆、GO_STAGE（只负责走过去，不接委托）。
        self.recipe = SimpleNamespace(
            name="兑换布丁挑战券",
            location=BEI_SERAM,
            unmapped_place=None,
            flow="",
            steps=(),
            quest_id="pudding_ticket",
        )
        self.phase = Phase.GO_STAGE
        self.row_index = 0          # 下一条要处理的行（0 起）
        self.pending_row: int | None = None   # 刚点过这一行的「兑换」，等下一帧看有没有弹窗
        self.exchanged = 0
        self.skipped = 0
        self.entered_region = False  # 已经点了「探险」进地区图
        self.exiting = False        # 前 4 行处理完，正在退出「物品兑换」→ 3-B → 地区图
        # 分类只比这一步用得到的图，别把 49 个场景标记全扫一遍。
        self._scene_specs = [
            spec for spec in self.specs if (not spec.is_scene_marker) or spec.id in SCENE_SPEC_IDS
        ]

    def _place(self):
        """公共导航问「要去哪座城」时回答北赛拉姆。"""
        return BEI_SERAM

    def _require(self, image_bgr: np.ndarray, template_id: str):
        """常规模板匹配不带 OCR：整屏 OCR 由 self.ocr 单独给行文字用，别在这里重复跑。"""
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

    # ---------- 主流程 ----------
    def plan(self, image_bgr: np.ndarray) -> StepResult:
        clf = classify_scene(image_bgr, self._scene_specs)
        for match in clf.matches:
            self._match_cache.setdefault(match.template_id, match)

        loot = self._require(image_bgr, "loot_title")
        if clf.scene is Scene.LOOT_REWARD or loot is not None:
            self.pending_row = None
            return verbs.dismiss_loot(
                self,
                image_bgr,
                clf,
                finishes_quest=False,
                message="关掉兑换后的「获得物品」，继续换下一条布丁挑战券。不点「完成」。",
            )

        if self._in_confirm(image_bgr):
            return self._plan_confirm(image_bgr, clf)

        rows = self._rows(image_bgr)
        if not self.exiting and self.row_index >= ROW_LIMIT:
            # 前 4 行都点过了（可能最后一单把列表自己关掉了）：直接进退出流程，别再点「兑换」。
            self.exiting = True
        if self.exiting:
            return self._plan_exit(image_bgr, clf, rows)
        if rows:
            return self._plan_rows(image_bgr, clf, rows)

        # 商店画面底栏也有「兑换」页签（和 3-B 那个很像）：在商店里绝不点它，
        # 交给公共寻路把店离掉，回到地区图再找 3-B。
        in_shop = (
            self._require(image_bgr, "shop_gold_title") is not None
            or self._require(image_bgr, "shop_tab_gold") is not None
        )
        exchange = None if in_shop else self._require(image_bgr, "stage_3b_exchange")
        if exchange is not None:
            return self._click_result(
                clf.scene,
                clf,
                self._with(clf, exchange),
                exchange,
                "在 3-B「北赛拉姆空中花园」点右下角「兑换」，打开「物品兑换」。"
                "不点「进入」「战阵」，也不点「扫荡」。",
            )

        flag = self._require(image_bgr, "stage_flag_3_b")
        if flag is not None:
            return self._click_result(
                clf.scene,
                clf,
                self._with(clf, flag),
                flag,
                "点北赛拉姆地区图上的 3-B（布丁挑战券兑换点）。3-B 在默认视角内，不滑动。"
                "不点 3-C1、3-11，也不点底部「矿洞」「探索队」。",
            )

        step = navigation.step(self, image_bgr, clf)
        if step is not None:
            return step
        return self._plan_after_navigation(image_bgr, clf)

    # ---------- 「物品兑换」前 4 行 ----------
    def _rows(self, image: np.ndarray) -> list[tuple[Match, Match | None]]:
        icons = self._find_all(image, _ROW_ICON)
        if not icons:
            return []
        icons.sort(key=lambda item: item.box.y)
        buttons = self._find_all(image, _ROW_BUTTON)
        rows: list[tuple[Match, Match | None]] = []
        for icon in icons[:ROW_LIMIT]:
            center_y = icon.box.center[1]
            best: Match | None = None
            best_dy: int | None = None
            for button in buttons:
                dy = abs(button.box.center[1] - center_y)
                if dy <= _ROW_TOLERANCE and (best_dy is None or dy < best_dy):
                    best, best_dy = button, dy
            rows.append((icon, best))
        return rows

    def _plan_rows(
        self,
        image: np.ndarray,
        clf: Classification,
        rows: list[tuple[Match, Match | None]],
    ) -> StepResult:
        if self.pending_row is not None:
            # 上一行点了「兑换」又回到列表：没弹「使用数量」（粘液不够），跳过这一行。
            self.skipped += 1
            self.row_index = max(self.row_index, self.pending_row + 1)
            self.pending_row = None

        while self.row_index < len(rows) and self.row_index < ROW_LIMIT:
            index = self.row_index
            icon, button = rows[index]
            if button is None:
                self.row_index += 1
                continue
            if self._sold_out(image, icon, button):
                self.row_index += 1
                continue
            self.pending_row = index
            return self._click_result(
                clf.scene,
                clf,
                self._with(clf, icon, button),
                button,
                f"点第 {index + 1} 行布丁挑战券的「兑换」；弹「使用数量」就点「确定」。"
                "只换前 4 行，不碰第 5 行，也不点「扫荡」。",
            )

        # 前 4 行都处理完：先关掉「物品兑换」，再退出 3-B，最后在地区图收工。
        self.exiting = True
        return self._plan_exit(image, clf, rows)

    def _plan_exit(
        self,
        image: np.ndarray,
        clf: Classification,
        rows: list[tuple[Match, Match | None]],
    ) -> StepResult:
        """收尾：列表 → 右上返回箭头；3-B → 左下「离开」；回到地区图 → done。"""
        if rows:
            closed = verbs.close_with_back(
                self,
                image,
                clf,
                clf.scene,
                "前 4 行都换完了，点「物品兑换」右上角的返回箭头关掉窗口，回到 3-B。"
                "不点底部「扫荡」。",
            )
            if closed is not None:
                return closed
            return self._halt(
                clf,
                "前 4 行换完了，但「物品兑换」窗口上没认到右上返回箭头。"
                "不会点底部「扫荡」「回程」「矿洞」或「探索队」。",
            )

        if self._require(image, "stage_3b_exchange") is not None:
            return verbs.leave_stage_select(
                self,
                image,
                clf,
                clf.scene,
                "已经回到 3-B，点左下「离开」退出关卡页。"
                "不点「进入」「战阵」「扫荡」「打造」，也不再点右下「兑换」。",
            )

        if (
            self._in_region(image)
            or self._require(image, "stage_flag_3_b") is not None
            or navigation.in_city(self, image)
        ):
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=None,
                status="done",
                message=self._done_message(),
            )

        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(
                kind="wait",
                label="等退出 3-B",
                message="正在退出 3-B，等画面回到北赛拉姆地区图再收工。",
            ),
            status="skip_unknown",
            message="等退出 3-B",
        )

    def _row_crop(self, image: np.ndarray, icon: Match, button: Match) -> np.ndarray | None:
        """整行的裁切：从「每日兑换次数」那行文字到按钮下沿，别把 0/1 切掉。"""
        x0 = max(0, int(icon.box.x) - 10)
        y0 = max(0, int(icon.box.y) - 60)      # 「每日兑换次数：X/1」在券图上方
        x1 = min(image.shape[1], int(button.box.x2) + 40)
        y1 = min(image.shape[0], int(button.box.y2) + 10)
        if x1 <= x0 or y1 <= y0:
            return None
        return image[y0:y1, x0:x1]

    def _sold_out(self, image: np.ndarray, icon: Match, button: Match) -> bool:
        """这一行是不是已经 0/1（今天换完）。读不出就当成还能换。"""
        if self.ocr is None:
            return False
        crop = self._row_crop(image, icon, button)
        if crop is None:
            return False
        try:
            hits = self.ocr.find_text(crop, _SOLD_OUT_TEXT) or []
        except Exception:  # noqa: BLE001 - OCR 异常不阻塞流程，按「还能换」处理
            self.log.warning("读兑换次数失败，按还能换处理", exc_info=True)
            return False
        return bool(hits)

    # ---------- 「使用数量」弹窗 ----------
    def _in_confirm(self, image: np.ndarray) -> bool:
        return (
            self._require(image, "exchange_confirm_title") is not None
            or self._require(image, "exchange_confirm_ok") is not None
        )

    def _plan_confirm(self, image: np.ndarray, clf: Classification) -> StepResult:
        ok = self._require(image, "exchange_confirm_ok")
        if ok is None:
            return self._halt(
                clf,
                "弹出了「使用数量」，但没认到「确定」按钮。不会点弹窗外，也不会瞎猜坐标。",
            )
        self.exchanged += 1
        self.pending_row = None
        self.row_index = min(self.row_index + 1, ROW_LIMIT)
        return self._click_result(
            clf.scene,
            clf,
            self._with(clf, ok),
            ok,
            "「使用数量」弹窗点「确定」，真正兑换布丁挑战券。",
        )

    # ---------- 到了北赛拉姆之后：只有目标城内才点「探险」 ----------
    def _plan_after_navigation(self, image_bgr: np.ndarray, clf: Classification) -> StepResult:
        """公共导航没给出动作时：在北赛拉姆城内点「探险」，其余情况停下等或报错。"""
        in_city = navigation.in_city(self, image_bgr)
        if in_city and navigation.city_is_target(self, image_bgr, clf):
            explore = verbs.best_of(self, image_bgr, ("city_explore_label", "city_explore"))
            if explore is None:
                return self._halt(
                    clf,
                    "已经在北赛拉姆城内，但没认到「探险」。不会改点协会、商店或酒馆。",
                )
            self.entered_region = True
            return self._click_result(
                clf.scene,
                clf,
                self._with(clf, explore),
                explore,
                "到了北赛拉姆城内，点右下「探险」进地区图。3-B 在默认视角内。",
            )
        if clf.scene in {
            Scene.STAGE_MAP,
            Scene.STAGE_DESERT,
            Scene.STAGE_1_3,
            Scene.STAGE_9_7,
        } or self._in_region(image_bgr):
            return self._halt(
                clf,
                "已经在北赛拉姆地区图上，但没认到 3-B。3-B 应在默认视角内，这里不滑动，直接停下。"
                "不点 3-C1、3-11，也不点底部「矿洞」「回程」「探索队」。",
            )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(
                kind="wait",
                label="等画面稳定",
                message="公共导航这一步没有可执行的动作，等下一帧再判断。",
            ),
            status="skip_unknown",
            message="等画面稳定",
        )

    def _in_region(self, image_bgr: np.ndarray) -> bool:
        """在地区图上（有底栏「回程」）；此时认不到 3-B 就直接停，不滑动。"""
        return self._require(image_bgr, "stage_return") is not None

    def _done_message(self) -> str:
        return (
            f"布丁挑战券前 {ROW_LIMIT} 行已处理：兑换 {self.exchanged} 次，跳过 {self.skipped} 行"
            "（已 0/1 或没弹「使用数量」）。不点「进入」「战阵」「扫荡」「打造」。"
        )

    # ---------- 公共小工具 ----------
    def _find_all(self, image: np.ndarray, template_id: str) -> list[Match]:
        spec = self.by_id.get(template_id)
        if spec is None:
            return []
        threshold = spec.threshold if spec.threshold is not None else 0.8
        found = match_template(
            image,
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
                box=box,
                score=score,
                scale=scale,
            )
            for box, score, scale in found
        ]

    def _halt(self, clf: Classification, message: str) -> StepResult:
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="halt", label="停止", message=message),
            status="halt_missing",
            message=message,
        )

    def _with(self, clf: Classification, *matches: Match | None) -> list[Match]:
        out = list(clf.matches)
        for match in matches:
            if match is not None and match not in out:
                out.append(match)
        return out
