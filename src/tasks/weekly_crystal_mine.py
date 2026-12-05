"""周常「结晶矿洞」：和林中古堡同一套清层流程，只换层名、层数、小怪/矿物模板和进入方式。

矿洞的层名是「矿坑N层」，一共 7 层；矿物当古堡的箱子用（点开找「开采」），
小怪点开找「驱赶」。其它（换层、战斗、领奖、驱赶的位置判断）全部沿用 weekly_castle。
"""

from __future__ import annotations

from src.tasks import navigation
from src.tasks.base import PlannedAction
from src.tasks.locations import NAN_SERAM
from src.tasks.weekly_castle import (
    ENTER_HOLD_MS,
    CastleView,
    WeeklyCastleTask,
    _Step,
)

TEXT_MINING = "开采"


class WeeklyCrystalMineTask(WeeklyCastleTask):
    name = "weekly_crystal_mine"

    FLOOR_PREFIX = "矿坑"                 # 「矿坑N层」
    TEXT_FLOOR_WORD = "矿坑"              # OCR 找层名用的词
    LAST_LAYER = 7
    # 每层要打的个数：矿物算一个
    LAYER_COUNT = {1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 2, 7: 1}
    # 每层小怪模板：5 层、7 层没有小怪；矿洞不退回 find_monsters
    MONSTER_TEMPLATES = {
        1: ("mine_mon_L1_1",),
        2: ("mine_mon_L2_2",),
        3: ("mine_mon_L3_1",),
        4: ("mine_mon_L4_2",),
        6: ("mine_mon_L6_2",),
    }
    MONSTER_FALLBACK = False
    # 矿物按层取，当箱子用
    ORE_TEMPLATES = {
        2: ("mine_ore_L2_1",),
        4: ("mine_ore_L4_1",),
        5: ("mine_ore_L5_1",),
        6: ("mine_ore_L6_1",),
        7: ("mine_ore_L7_1",),
    }
    DONE_MESSAGE = "7 层打完，矿洞结束。"
    LEAVE_DONE_MESSAGE = "已回到地区图，周常「结晶矿洞」结束。"
    WORLD_TARGET_ID = "world_nan_seram"
    ENTRY_ID = "mine_entrance"

    def _chest_template_ids(self) -> tuple[str, ...]:
        """这一层的矿物模板（矿洞的「箱子」）。"""
        return self.ORE_TEMPLATES.get(self.layer_n, ())

    def _decide_to_region(self, view: CastleView) -> _Step:
        """大地图找南赛拉姆 → 城里「探险」→ 地区图上不划屏，直接长按「结晶矿洞」。"""
        image = self._frame
        if view.region:
            match = self._match(image, self.ENTRY_ID) if image is not None else None
            if match is None:
                return self._halt(
                    "未找到结晶矿洞",
                    "地区图上没认到「结晶矿洞」入口，停止；不点 4-7、4-6 或其他旗帜，"
                    "也不点底部「矿洞」「回程」「探索队」。",
                )
            x, y = self._click_point(match)
            return _Step(
                PlannedAction(
                    kind="click",
                    label="结晶矿洞",
                    x=x,
                    y=y,
                    hold_ms=ENTER_HOLD_MS,
                    match=match,
                    message="稍微长按地区图上的「结晶矿洞」入口进去；不点 4-7、4-6 或底部按钮。",
                ),
                "confirm_castle",
            )

        if view.city:
            if self.reached_target_city and view.explore_button is not None:
                box = view.explore_button.box
                return _Step(
                    PlannedAction(
                        kind="click",
                        label="探险",
                        x=box.center[0],
                        y=box.center[1],
                        hold_ms=ENTER_HOLD_MS,
                        match=view.explore_button,
                        message="已经在南赛拉姆城内，稍微按住「探险」进地区图。",
                    ),
                    "to_region",
                )
            button = view.world_map_button
            if button is None:
                return self._halt("未找到大地图", "在城里但没认到「大地图」，停止，不点别的。")
            return _Step(
                PlannedAction(
                    kind="click",
                    label="大地图",
                    x=button.box.center[0],
                    y=button.box.center[1],
                    match=button,
                    message="先退回大地图，再去南赛拉姆。不点「协会」「探险」「商店」。",
                ),
                "to_region",
            )

        if view.world and view.langren is not None:
            box = view.langren.box
            self.reached_target_city = True
            return _Step(
                PlannedAction(
                    kind="click",
                    label="南赛拉姆",
                    x=box.center[0],
                    y=box.center[1],
                    hold_ms=ENTER_HOLD_MS,
                    match=view.langren,
                    message="大地图上稍微长按「南赛拉姆」进去。",
                ),
                "to_region",
            )

        if view.world and image is not None:
            direction = navigation.pan_direction(self, image, NAN_SERAM)
            if direction is not None:
                action = navigation._swipe(image, direction)
                action.message = "大地图上没看到「南赛拉姆」，先把画面往目标方向拉，再找。"
                return _Step(action, "to_region")

        return _Step(
            PlannedAction(kind="wait", label="等画面稳定", message="还没认到城内、大地图或地区图，等下一帧。"),
            "to_region",
            status="skip_unknown",
        )
