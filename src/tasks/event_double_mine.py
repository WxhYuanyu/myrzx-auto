"""活动「双倍矿洞」：进莉莉托斯地区 → 点底部「矿洞」→ 划到第 10 层 → 按蓝、绿、黄、红循环开采。

不点「扫荡」「兑换」「战阵」「购买」。矿开采完还在原地，所以不按「每层几场」收尾；
进不去（没体力）时这一项就算做完。
"""

from __future__ import annotations

from src.tasks import navigation
from src.tasks.locations import LILITOS
from src.tasks.scroll import ListScroll, cell_signature
from src.tasks.weekly_castle import (
    DESCEND_SWIPE_FROM,
    DESCEND_SWIPE_TO,
    ENTER_HOLD_MS,
    EXPEL_ROI_LEFT,
    EXPEL_ROI_RIGHT,
    EXPEL_ROI_UP,
    TEXT_MINING,
    CastleView,
    _Step,
    WeeklyCastleTask,
)
from src.tasks.base import PlannedAction
from src.vision.classify import classify_scene
from src.vision.types import Box

# 矿洞画面（两条层带）在 1080×1920 上的区域，用来判「划到底了」。
MINE_SCROLL_REGION = (0, 360, 1080, 1640)
MINE_MAX_SWIPES = 12


class EventDoubleMineTask(WeeklyCastleTask):
    """活动双倍矿洞。能复用古堡那套的地方一律直接复用。"""

    name = "event_double_mine"

    MINE_BUTTON_ID = "event_mine_button"
    ORE_IDS = (
        "event_mine_ore_blue",
        "event_mine_ore_green",
        "event_mine_ore_yellow",
        "event_mine_ore_red",
    )
    BOTTOM_LAYER = 10
    FLOOR_PREFIX = "第"          # 矿洞层名是「第10层」
    TEXT_FLOOR_WORD = "第"
    DONE_MESSAGE = "双倍矿洞结束。"
    LEAVE_DONE_MESSAGE = "已回到地区图，活动「双倍矿洞」结束。"

    def __init__(self, ocr=None, specs=None, monster_finder=None) -> None:
        super().__init__(ocr=ocr, specs=specs, monster_finder=monster_finder)
        # 只在不在城里时给公共寻路当目标；人在任意城里仍直接点「探险」。
        self.travel_place = LILITOS
        self.pending_city: str | None = None
        # 只做最底层：层号直接记成第 10 层，找矿时只认这一层的矿。
        self.layer_n = self.BOTTOM_LAYER
        self.scroll = ListScroll(region=MINE_SCROLL_REGION, max_swipes=MINE_MAX_SWIPES)
        self._ore_active: str | None = None

    # ---------- 认矿 ----------
    def _find_mining(self, image):
        """矿洞的「开采」弹框可能在点击点上方也可能在下方，上下都找。"""
        if self.ocr is None or self.last_tap is None:
            return None
        x, y = self.last_tap
        found = self._find_text_in(
            image,
            TEXT_MINING,
            x - EXPEL_ROI_LEFT,
            y - EXPEL_ROI_UP,
            x + EXPEL_ROI_RIGHT,
            y + EXPEL_ROI_UP,
        )
        return max(found, key=lambda m: m.score) if found else None

    def _floor_span(self, image) -> tuple[int | None, int | None, int | None]:
        """不做层过滤：第 9 层的蓝、绿矿也要认，画面上四种矿都算候选。"""
        return None, self.BOTTOM_LAYER, None

    def _chest_template_ids(self) -> tuple[str, ...]:
        """当前在找哪一种颜色的矿；没指定时按蓝、绿、黄、红的顺序全给。"""
        if self._ore_active is not None:
            return (self._ore_active,)
        return self.ORE_IDS

    def _next_candidate(self, view: CastleView) -> tuple[str, Box] | None:
        """按蓝、绿、黄、红的顺序取第一个没点过的矿；红打完自然回到蓝。"""
        image = self._frame
        if image is None:
            return None
        for template_id in self.ORE_IDS:
            self._ore_active = template_id
            for box in self._chests(image):
                if (int(box.x), int(box.y), int(box.w), int(box.h)) not in self.tried:
                    self._ore_active = None
                    return "chest", box
        self._ore_active = None
        return None

    def _table_full(self, extra: int = 0) -> bool:
        """矿洞不按「每层几场」收尾，永远不算打满。"""
        return False

    def _decide_clear_layer(self, view: CastleView) -> _Step:
        if view.battle:
            return self._decide_fight(view)
        candidate = self._next_candidate(view)
        if candidate is None:
            # 一圈都点过了：清空记录，原地等下一批矿刷出来（矿开采完还在原地）。
            self.tried.clear()
            return _Step(
                PlannedAction(
                    kind="wait",
                    label="等矿刷新",
                    message="这一屏的矿都点过一遍了，原地等下一批，不点「扫荡」也不点别的。",
                ),
                "clear_layer",
            )
        _kind, box = candidate
        return self._tap_chest(box)

    # ---------- 到底 ----------
    def _decide_to_bottom(self, view: CastleView) -> _Step:
        """往下划，直到画面不再动（ListScroll 判到底）。"""
        image = self._frame
        decision = self.scroll.observe(
            image,
            lambda img, box: cell_signature(img[box[1] : box[3], box[0] : box[2]]),
        )
        if decision in {"swipe", "inconclusive"}:
            return _Step(
                PlannedAction(
                    kind="swipe",
                    label="往下划找最底层",
                    x=DESCEND_SWIPE_FROM[0],
                    y=DESCEND_SWIPE_FROM[1],
                    x2=DESCEND_SWIPE_TO[0],
                    y2=DESCEND_SWIPE_TO[1],
                    message="往下划一层；划到画面不再动（最底层）就开始找矿。",
                ),
                "to_bottom",
            )
        self.bottom_reached = True
        self._floor_cache = None
        self._floor_read = False
        return _Step(
            PlannedAction(
                kind="wait",
                label="已到最底层",
                message="画面不再往下动了，已经在最底层，开始按蓝、绿、黄、红找矿。",
            ),
            "clear_layer",
        )

    # ---------- 进矿洞 ----------
    def _decide_to_region(self, view: CastleView) -> _Step:
        image = self._frame
        if view.city:
            # 任意一座城都行：认到「探险」就进地区图，认不到就等下一帧。
            if view.explore_button is not None:
                box = view.explore_button.box
                return _Step(
                    PlannedAction(
                        kind="click",
                        label="探险",
                        x=box.center[0],
                        y=box.center[1],
                        hold_ms=ENTER_HOLD_MS,
                        match=view.explore_button,
                        message="在城里稍微按住「探险」进地区图，再从底部「矿洞」进洞。",
                    ),
                    "to_region",
                )
            return _Step(
                PlannedAction(
                    kind="wait",
                    label="等探险按钮",
                    message="在城里但还没认到「探险」，等下一帧；不点协会、商店或别的建筑。",
                ),
                "to_region",
                status="skip_unknown",
            )
        if view.region and image is not None:
            mine = self._match(image, self.MINE_BUTTON_ID)
            if mine is not None:
                x, y = self._click_point(mine)
                return _Step(
                    PlannedAction(
                        kind="click",
                        label="矿洞",
                        x=x,
                        y=y,
                        hold_ms=ENTER_HOLD_MS,
                        match=mine,
                        message="在地区图点底部「矿洞」进双倍矿洞，稍微按住。",
                    ),
                    "confirm_castle",
                )
            return _Step(
                PlannedAction(
                    kind="wait",
                    label="等矿洞按钮",
                    message="地区图上没认到底部「矿洞」，等下一帧；不点「探索队」「回程」或旗帜。",
                ),
                "to_region",
                status="skip_unknown",
            )
        # 城外/大地图：整条交给公共寻路（和委托同一条路）。
        if image is not None:
            clf = classify_scene(image, self._scene_specs_to_region)
            nav = navigation.step(self, image, clf)
            if nav is not None and nav.action is not None:
                return _Step(nav.action, "to_region", status=nav.status, message=nav.message or "")
        return _Step(
            PlannedAction(
                kind="wait",
                label="等画面稳定",
                message="还没认到城内、大地图或地区图，等下一帧。",
            ),
            "to_region",
            status="skip_unknown",
        )

    # ---------- 没体力就收尾 ----------
    def _stop_no_stamina(self) -> _Step:
        self.phase = "done"
        return _Step(
            PlannedAction(
                kind="halt",
                label="没有体力",
                message="提示没有体力，进不去矿洞了，这一项算完成。",
            ),
            "done",
            status="done",
        )
