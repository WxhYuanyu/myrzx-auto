"""周常「林中古堡」流程。

流程（与简报一一对应）：
1. 回大地图，进浪人岬地区。
2. 横向从 x=1000 划到 x=100，连划两次；再下划一次，距离约 6 格。
3. 稍微长按「林中古堡」进入。
4. 在这一层找和背景明显不同的小人，点一下；OCR 认到「驱赶」就点，认不到换下一个小人。
5. 点驱赶后若提示没有体力，直接停止。
6. 战斗自动打完，点「领取奖励」，回这一层继续找下一个。
7. 这层没怪了就下划到底，到下一层，重复 4-6。
8. 全部打完点左下「离开」回地区图，结束。

每一步只读这一步需要的东西（不整屏全读）：
- 进地区图阶段：只看场景（城内/大地图/地区图）和已有的城内/大地图模板。
- 找古堡：只用「林中古堡」截图模板（assets/templates/forest_castle.png）。
- 层内：认「离开」、「地下N层」才用 OCR；认「驱赶」只读点击位置上方一小块。
- 战斗、胜利、获得物品：用现成的场景判断 classify_scene，获得物品用 verbs.dismiss_loot。

禁止点「打造」「兑换」「战阵」「扫荡」。

设计：perceive() 把一帧读成 CastleView，decide() 只做状态机判定。
实机用 OCR/模板/颜色显著性；单测直接喂 CastleView，不依赖截图。
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from src import config
from src.tasks import navigation, verbs
from src.tasks.locations import LANGREN
from src.tasks.base import PlannedAction, StepResult, TaskBase
from src.vision.match import find_template, match_template
from src.vision.templates import load_templates, templates_by_id
from src.vision.types import Box, Match, Scene

logger = logging.getLogger("myrzx.task.weekly_castle")

REGION_SWIPE_FROM = (1000, 960)      # 简报指定：横向 x=1000 → x=100
REGION_SWIPE_TO = (100, 960)
REGION_SWIPE_TIMES = 2

# 横划之后再下划一次，约 6 格（100px/格）：手指往上推，内容下移看下一段。
REGION_DOWN_FROM = (12, 5)
REGION_DOWN_TO = (6, 5)

DESCEND_SWIPE_FROM = (540, 1400)     # 下划换层：手指往上推
DESCEND_SWIPE_TO = (540, 700)

# 两次划屏之间的等待：比默认 ACTION_INTERVAL_SEC(0.45) 适当缩短。
SWIPE_INTERVAL_SEC = 0.2

# 大地图找浪人岬的备用平移（通用导航优先，这里只兜底）。
WORLD_SWIPES = (
    ((540, 1190), (540, 614)),
    ((540, 1190), (540, 614)),
    ((756, 960), (345, 960)),
)

ENTER_HOLD_MS = 500                  # 进古堡要稍微按住

TEXT_EXPEL = "驱赶"
TEXT_LEAVE = "离开"
TEXT_STAMINA = "体力"                # 点驱赶后只读这一个字，再看是不是「没有体力/体力不足/体力不够」
TEXT_NO_STAMINA = ("没有体力", "体力不足", "体力不够")
TEXT_FLOOR = "地下"                   # 用来找「地下N层」，不是顶部那句「地下室…」
TEXT_MINING = "开采"                  # 宝箱弹框上的「开采」按钮
CHEST_TEMPLATE_IDS = ("castle_chest", "castle_chest_blue", "castle_chest_red")  # 黄箱、蓝箱、红箱
# 有截图的层：先按这些模板在本层范围里找怪；一个都没认到或该层没登记，就退回原来的找法。
LAYER_MONSTER_TEMPLATES: dict[int, tuple[str, ...]] = {
    1: ("castle_mon_L1_1",),
    2: ("castle_mon_L2_1", "castle_mon_L2_2"),
    3: ("castle_mon_L3_1", "castle_mon_L3_2"),
    4: ("castle_mon_L4_1",),
    5: ("castle_mon_L5_1", "castle_mon_L5_2", "castle_mon_L5_3"),
    8: ("castle_mon_L8_1",),
    9: ("castle_mon_L9_1",),
    10: ("castle_mon_L10_1", "castle_mon_L10_2"),
}
BOTTOM_SWIPE_LIMIT = 3                # 划到底最多划这么多次，到上限就当到底
MINING_ROI = (340, 1180, 720, 1400)   # 开采按钮所在区域（实测约 (524,1290)）

# 每层要打赢的场数。表里没有的层：候选全点过一遍且一个驱赶都没出来，就算打完。
LAYER_MONSTER_COUNT = {1: 1, 2: 2, 3: 2, 4: 1, 5: 3, 6: 1, 7: 2, 8: 2, 9: 2, 10: 2, 11: 1, 12: 1}  # 箱子也算一只怪


@dataclass
class CastleView:
    """一帧画面的判定结果。单测直接构造它，不需要真截图。"""

    city: bool = False
    world: bool = False
    region: bool = False
    battle: bool = False
    texts: tuple[str, ...] = ()
    text_matches: dict[str, Match] = field(default_factory=dict)
    monsters: tuple[Box, ...] = ()
    world_map_button: Match | None = None   # 城内的「大地图」
    explore_button: Match | None = None     # 城内的「探险」
    langren: Match | None = None            # 大地图上的「浪人岬」
    leave_text: Match | None = None
    nav_action: PlannedAction | None = None  # 通用寻路给出的动作（大地图找城）
    moved: bool = True
    in_target_city: bool = False            # 这座城是不是本任务的目标城（浪人岬）
    scene: Scene = Scene.UNKNOWN
    castle: Match | None = None             # 地区图上的「林中古堡」模板
    fight: StepResult | None = None         # 战斗胜利/获得物品：通用流程给出的动作
    layer: int | None = None                # 最下面那个「地下N层」的 N
    back_on_layer: bool = False             # 战后回到本层：认到「离开」或「地下N层」
    chests: tuple[Box, ...] = ()            # 本层还没领的普通宝箱
    mining: Match | None = None             # 宝箱弹框上的「开采」
    left_layer: bool = False                # 点完候选后已不在本层画面（进了战斗/过场）


@dataclass
class _Step:
    action: PlannedAction
    phase: str
    status: str = "continue"
    message: str = ""


class WeeklyCastleTask(TaskBase):
    name = "weekly_castle"

    # 各周常地牢的差异都收在这里；林中古堡的值就是默认值。
    FLOOR_PREFIX = "地下"                 # 「地下N层」；矿洞是「矿坑N层」
    TEXT_FLOOR_WORD = TEXT_FLOOR          # OCR 找层名用的词
    LAST_LAYER = 12                       # 最深层
    LAYER_COUNT = LAYER_MONSTER_COUNT     # 每层要打的个数（箱子/矿物也算一个）
    MONSTER_TEMPLATES = LAYER_MONSTER_TEMPLATES   # 有截图的层先按这些模板找怪
    MONSTER_FALLBACK = True               # 模板没认到时是否退回 find_monsters
    CHEST_IDS = CHEST_TEMPLATE_IDS        # 当箱子用的模板（矿洞是矿物，按层取）
    TEXT_EXPEL_WORD = TEXT_EXPEL          # 点怪之后要点的字：古堡「驱赶」，矿洞也是「驱赶」
    EXPEL_LABEL = TEXT_EXPEL              # 动作名，跟着 TEXT_EXPEL_WORD 走
    DONE_MESSAGE = "12 层打完，古堡结束。"
    # 点「离开」回到地区图后的结束文案。矿洞继承时覆盖，不要写死古堡名。
    LEAVE_DONE_MESSAGE = "已回到地区图，周常「林中古堡」结束。"
    WORLD_TARGET_ID = "world_langren"     # 大地图上要按的地名模板
    ENTRY_ID = "forest_castle"            # 地区图上的入口模板
    # 每帧只拿这一步用得到的场景图去分类，别把五十多张全比一遍。
    TO_REGION_SCENE_IDS = (
        "world_aglaen",
        "world_lilitos",
        "world_lilitos_full",
        "region_tab_crystia",
        "city_capital_subtitle",
        "city_turandon_title",
        "city_world_map",
        "city_explore",
        "city_association",
    )
    BATTLE_SCENE_IDS = (
        "battle_ap",
        "battle_start_banner",
        "battle_victory",
        "touch_continue",
        "loot_title",
        "loot_touch",
    )

    def __init__(self, ocr=None, specs=None, monster_finder=None) -> None:
        super().__init__()
        self.specs = list(specs) if specs is not None else load_templates()
        self.by_id = templates_by_id(self.specs)
        # 按 phase 先把「这一步要用的场景图」筛好，perceive 每帧直接取，不再重筛。
        to_region_ids = set(self.TO_REGION_SCENE_IDS) | {self.WORLD_TARGET_ID} | set(self.BATTLE_SCENE_IDS)
        self._scene_specs_to_region = tuple(spec for spec in self.specs if spec.id in to_region_ids)
        self._scene_specs_battle_only = tuple(
            spec for spec in self.specs if spec.id in set(self.BATTLE_SCENE_IDS)
        )
        self.ocr = ocr
        self._monster_finder = monster_finder
        # 通用寻路要知道目标城：「林中古堡只在浪人岬」，矿洞改成南赛拉姆。
        self.travel_place = LANGREN
        self.pending_city: str | None = None
        # 实机联调用：置 1 时点出「驱赶」就停，不点驱赶。
        self.stop_at_expel = os.environ.get("WEEKLY_CASTLE_STOP_AT_EXPEL") == "1"
        self.phase = "to_region"
        self.region_swipes = 0
        self.world_swipes = 0
        self.reached_target_city = False
        self.tried: set[tuple[int, int, int, int]] = set()
        self.last_tap: tuple[int, int] | None = None
        self._frame: np.ndarray | None = None          # 最近一次 perceive 的帧，点小怪时用
        self.succubus_box: Box | None = None           # 11 层：点小怪那一帧认到的魅魔框
        self.battle_seen = False
        self.reward_seen = False             # 本场战斗已见到胜利/获得物品
        self.battle_started_at: float | None = None
        self.layer_n: int | None = 1         # 程序自己记的当前层，从 1 开始
        self.layer_fights = 0                # 本层已打赢的场数
        self.layer_expels = 0                # 本层出现过的驱赶次数
        self.chest_done = False              # 本层箱子已领
        self.opened_chests: set[tuple[int, int, int, int]] = set()  # 本层已点开的箱子，换层才清
        self.in_chest_fight = False          # 当前战斗是箱子「开采」引出的，不计入 layer_fights
        self.bottom_swipes = 0
        self._seen_layer: int | None = None
        # 本层的层名位置和层数：划到底后认一次，本层后续都复用，下一次划到底再重认。
        self._floor_cache: tuple[int, int | None] | None = None
        self._below_y: int | None = None      # 最近一次找怪用的层名下沿，_chests 复用
        self._above_y: int | None = None      # 11 层用：「地下12层」文字上沿，只在它上面找
        self._floor_read = False               # 这一帧已经读过层名（哪怕没读到），_chests 不再重复 OCR
        self.bottom_reached = False            # 划到上限仍无位移：已经在最底层
        self._match_cache: dict = {}
        self._last_frame_sig: np.ndarray | None = None

    # ---------------- 感知 ----------------

    def _match(self, image, template_id: str) -> Match | None:
        spec = self.by_id.get(template_id)
        return find_template(image, spec) if spec is not None else None

    def _ocr_best(self, image, text: str) -> Match | None:
        if self.ocr is None:
            return None
        found = self.ocr.find_text(image, text) or []
        return max(found, key=lambda m: m.score) if found else None

    def _leave_text(self, image) -> Match | None:
        return self._ocr_best(image, TEXT_LEAVE)

    def _stamina_hits(self, image) -> dict[str, Match]:
        """点驱赶之后：读「体力」，label 里带「没有体力/体力不足/体力不够」才算。"""
        if self.ocr is None:
            return {}
        hits: dict[str, Match] = {}
        for match in self.ocr.find_text(image, TEXT_STAMINA) or []:
            for phrase in TEXT_NO_STAMINA:
                if phrase in match.label:
                    hits[phrase] = match
        return hits

    # 通用流程（verbs.dismiss_loot 等）要求任务有这几个方法，写法同 claim_dailies。
    def _require(self, image, template_id: str):
        image_key = id(image)
        if getattr(self, "_match_cache_image_id", None) != image_key:
            self._match_cache = {}
            self._match_cache_image_id = image_key
        if template_id in self._match_cache:
            return self._match_cache[template_id]
        spec = self.by_id.get(template_id)
        match = find_template(image, spec) if spec is not None else None
        self._match_cache[template_id] = match
        return match

    def _click_point(self, match: Match) -> tuple[int, int]:
        spec = self.by_id.get(match.template_id)
        ox, oy = spec.click_offset if spec is not None else (0, 0)
        x, y = match.box.center
        return (x + int(round(ox * match.scale)), y + int(round(oy * match.scale)))

    def _click_result(self, scene, clf, matches, match, click_message, *, delay_sec=None, hold_ms=None, status="continue"):
        x, y = self._click_point(match)
        action = PlannedAction(
            kind="click",
            label=match.label,
            x=x,
            y=y,
            match=match,
            message=click_message,
            delay_sec=delay_sec,
            hold_ms=hold_ms,
        )
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=action,
            status=status,
            message=action.brief(),
        )

    def _find_text_in(self, image, text: str, x0: int, y0: int, x1: int, y1: int) -> list[Match]:
        """在局部框里认字，把坐标换算回整图。不改 OCR 引擎。"""
        height, width = image.shape[:2]
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(width, int(x1)), min(height, int(y1))
        if self.ocr is None or x1 <= x0 or y1 <= y0:
            return []
        found = self.ocr.find_text(image[y0:y1, x0:x1], text) or []
        shifted: list[Match] = []
        for match in found:
            box = match.box
            shifted.append(
                Match(
                    template_id=match.template_id,
                    label=match.label,
                    scene=match.scene,
                    role=match.role,
                    box=Box(box.x + x0, box.y + y0, box.w, box.h),
                    score=match.score,
                    scale=match.scale,
                )
            )
        return shifted

    def _find_expel(self, image) -> Match | None:
        """只在上次点击附近认「驱赶」。实机：点 (453, 1454) 后驱赶在 (691, 1216)。"""
        if self.last_tap is None:
            return None
        x, y = self.last_tap
        if self.layer_n == 11:
            # 11 层：驱赶弹窗跟着魅魔出，和点击点无关；用点小怪时认到的魅魔框右下角，不再每帧匹配
            x, y = self.succubus_box.x2, self.succubus_box.y2
        down = EXPEL_ROI_DOWN_LAYER11 if self.layer_n == 11 else EXPEL_ROI_DOWN
        found = self._find_text_in(
            image,
            self.TEXT_EXPEL_WORD,
            x - EXPEL_ROI_LEFT,
            y - EXPEL_ROI_UP,
            x + EXPEL_ROI_RIGHT,
            y + down,
        )
        return max(found, key=lambda m: m.score) if found else None

    def _floor_labels(self, image) -> list[Match]:
        if self.ocr is None:
            return []
        return [
            match
            for match in (self.ocr.find_text(image, self.TEXT_FLOOR_WORD) or [])
            if _is_floor_label(match.label, self.FLOOR_PREFIX)
        ]

    def _floor_info(self, image) -> tuple[int | None, int | None]:
        """只判「是否在古堡层里」：看到任意「地下N层」就取位置最下面那个，返回 (文字下沿, N)。

        和 _floor_span 不同：这里不看 self.layer_n，纯粹用来确认「现在在层里」。
        """
        found = self._floor_labels(image)
        if not found:
            return None, None
        hit = max(found, key=lambda m: m.box.y)
        return hit.box.y2, _floor_number(hit)

    def _floor_span(self, image) -> tuple[int | None, int | None, int | None]:
        """返回 (本层层名下沿, N, 下一层层名上沿)：层号用程序自己记的 self.layer_n。

        屏幕上找不到「地下N层」就返回 (None, None, None)；没有「地下N+1层」时上沿为 None（到屏幕底）。
        """
        found = self._floor_labels(image)
        if not found or self.layer_n is None:
            return None, None, None
        current = [m for m in found if _floor_number(m) == self.layer_n]
        if not current:
            return None, None, None
        hit = max(current, key=lambda m: m.box.y)
        below = [
            m for m in found
            if _floor_number(m) == self.layer_n + 1 and m.box.y > hit.box.y
        ]
        above = min(below, key=lambda m: m.box.y).box.y if below else None
        return hit.box.y2, self.layer_n, above

    def _floor_below_y(self, image) -> int | None:
        return self._floor_info(image)[0]

    def _in_castle_layer(self, image) -> bool:
        """在古堡层里：看到左下「离开」或「地下N层」任一就算，不信 classify_scene 的 city。"""
        if self._leave_text(image) is not None:
            return True
        return self._floor_info(image)[0] is not None

    def _chest_template_ids(self) -> tuple[str, ...]:
        """当箱子用的模板；矿洞按层取矿物模板，会覆盖这个方法。"""
        return self.CHEST_IDS

    def _chests(self, image) -> tuple[Box, ...]:
        """层内的普通宝箱（黄箱 castle_chest / 蓝箱 castle_chest_blue）。箱子不是怪，不参与找怪。

        只认当前层名下面的箱子：和找怪用同一个 below_y，上一层的箱子不认、不点。
        """
        if self._floor_cache is not None:
            below_y, above_y = self._floor_cache[0], self._above_y
        elif self._floor_read:
            below_y, above_y = self._below_y, self._above_y
        else:
            below_y, _layer, above_y = self._floor_span(image)
        boxes: list[Box] = []
        for template_id in self._chest_template_ids():
            spec = self.by_id.get(template_id)
            if spec is None:
                continue
            found = match_template(
                image,
                spec.image_bgr,
                threshold=spec.threshold,
                scales=spec.scales,
                max_results=4,
            )
            for box, _score, _scale in found:
                if below_y is not None and box.center[1] < below_y:
                    continue
                if above_y is not None and box.center[1] > above_y:
                    continue
                if any(_overlaps(box, kept) for kept in boxes):
                    continue
                boxes.append(box)
        return tuple(boxes)

    def _find_mining(self, image) -> Match | None:
        """宝箱弹框上的「开采」：和「驱赶」一样，只在点击点上方那块找。"""
        if self.ocr is None or self.last_tap is None:
            return None
        x, y = self.last_tap
        found = self._find_text_in(
            image,
            TEXT_MINING,
            x - EXPEL_ROI_LEFT,
            y - EXPEL_ROI_UP,
            x + EXPEL_ROI_RIGHT,
            y + EXPEL_ROI_DOWN,
        )
        return max(found, key=lambda m: m.score) if found else None

    def _torch_boxes(self, image) -> list[Box]:
        """墙上的火把（每层都有）：只用来把落在火把上的候选去掉，不用来认怪。"""
        boxes: list[Box] = []
        for template_id in ("castle_torch_right", "castle_torch_left"):
            spec = self.by_id.get(template_id)
            if spec is None:
                continue
            for box, _score, _scale in match_template(
                image,
                spec.image_bgr,
                threshold=spec.threshold,
                scales=(1.0,),
                max_results=4,
            ):
                boxes.append(box)
        return boxes

    def _monsters(self, image, fresh: bool = False) -> tuple[Box, ...]:
        """fresh=True（划到底之后）才重认层名；同一层里其余时候复用上次认到的。"""
        if self._monster_finder is not None:
            self._seen_layer = None
            return tuple(self._monster_finder(image))
        if fresh or self._floor_cache is None:
            below_y, layer, self._above_y = self._floor_span(image)
            self._floor_cache = (below_y, layer) if below_y is not None else None
        else:
            below_y, layer = self._floor_cache
        above_y = self._above_y
        self._seen_layer = layer
        self._below_y = below_y
        self._floor_read = True

        boxes: list[Box] = []
        for template_id in self.MONSTER_TEMPLATES.get(layer, ()):
            spec = self.by_id.get(template_id)
            if spec is None:
                continue
            found = match_template(
                image,
                spec.image_bgr,
                threshold=spec.threshold,
                scales=spec.scales,
                max_results=4,
            )
            for box, _score, _scale in found:
                if below_y is not None and box.center[1] < below_y:
                    continue
                if above_y is not None and box.center[1] > above_y:
                    continue
                if any(_overlaps(box, kept) for kept in boxes):
                    continue
                boxes.append(box)
        if boxes:
            return tuple(boxes)

        if not self.MONSTER_FALLBACK:
            return ()
        return tuple(
            find_monsters(image, below_y=below_y, above_y=above_y, torches=self._torch_boxes(image))
        )

    def _read_monsters(self, view: CastleView, image, fresh: bool = False) -> None:
        view.monsters = self._monsters(image, fresh=fresh)
        view.layer = self._seen_layer

    def _frame_moved(self, image) -> bool:
        sig = cv2.resize(image, (68, 120), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._last_frame_sig is None:
            self._last_frame_sig = sig
            return True
        delta = float(np.abs(sig - self._last_frame_sig).mean())
        self._last_frame_sig = sig
        return delta > 4.0

    def perceive(self, image) -> CastleView:
        """按当前阶段，只读这一步需要的东西。"""
        from src.vision.classify import classify_scene

        phase = self.phase
        self._frame = image
        scene_specs = (
            self._scene_specs_to_region if phase == "to_region" else self._scene_specs_battle_only
        )
        clf = classify_scene(image, scene_specs)
        scene = clf.scene
        region = self._match(image, "stage_return") is not None or scene in {
            Scene.STAGE_MAP,
            Scene.STAGE_DESERT,
        }
        city = scene in {Scene.CITY_LILITOS, Scene.CITY_TURANDON} or navigation.in_city(self, image)
        world = scene is Scene.WORLD_MAP
        battle = scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD}
        # 只有出城阶段、又认出城里时，才去判断这座城是不是浪人岬（要读标题，别每帧都算）。
        in_target_city = (
            city and self.phase == "to_region" and navigation.city_is_target(self, image, clf)
        )
        view = CastleView(
            city=city,
            in_target_city=in_target_city,
            world=world,
            region=region,
            battle=battle,
            scene=scene,
            moved=self._frame_moved(image),
        )
        if battle:
            view.fight = self._fight_step(image, clf)

        if phase == "to_region":
            view.world_map_button = (
                self._match(image, "city_world_map_text_grass")
                or self._match(image, "city_world_map_text")
            )
            view.explore_button = self._match(image, "city_explore_label")
            view.langren = self._match(image, self.WORLD_TARGET_ID)
        elif phase == "enter_castle":
            view.castle = self._match(image, self.ENTRY_ID)
        elif phase == "confirm_castle":
            if not region:
                view.leave_text = self._leave_text(image)
        elif phase == "to_bottom":
            # 划到底：画面还在动就继续划；不动了（或已划到上限）才读层名和候选。
            if self.bottom_swipes > 0 and not battle and self._in_castle_layer(image):
                self._read_monsters(view, image, fresh=True)
                # 到底时当前层的箱子也要读，否则 _next_candidate 拿不到箱子会再划一圈。
                view.chests = self._chests(image)
        elif phase in {"clear_layer", "chest_popup"}:
            if not battle and self._in_castle_layer(image):
                self._read_monsters(view, image)
                view.chests = self._chests(image)
                view.monsters = tuple(
                    box
                    for box in view.monsters
                    if not any(_overlaps(box, chest) for chest in view.chests)
                )
                if phase == "chest_popup":
                    view.mining = self._find_mining(image)
        elif phase == "after_tap":
            if not battle:
                expel = self._find_expel(image)
                if expel is not None:
                    view.text_matches[TEXT_EXPEL] = expel
                    view.texts = (TEXT_EXPEL,)
                elif not self._in_castle_layer(image):
                    view.left_layer = True
                else:
                    # 点了没出驱赶会回 clear_layer 选下一个：箱子也要读，否则候选里没有箱子会去划屏。
                    self._read_monsters(view, image)
                    view.chests = self._chests(image)
                    view.monsters = tuple(
                        box
                        for box in view.monsters
                        if not any(_overlaps(box, chest) for chest in view.chests)
                    )
        elif phase == "wait_battle":
            if not battle:
                if self.battle_seen:
                    # 进战斗后认不出的画面继续等；胜利/领奖之后认到「离开」或「地下N层」才算回到本层。
                    if self.reward_seen:
                        view.leave_text = self._leave_text(image)
                        view.back_on_layer = view.leave_text is not None or self._floor_info(image)[0] is not None
                        if view.back_on_layer and not self._table_full(extra=1):
                            self._read_monsters(view, image)
                else:
                    view.text_matches.update(self._stamina_hits(image))
                    view.texts = tuple(view.text_matches)
        elif phase == "leave":
            view.leave_text = self._leave_text(image)
        return view

    def _fight_step(self, image, clf) -> StepResult | None:
        """战斗胜利点「触摸继续」、获得物品用 verbs.dismiss_loot；战斗中返回 None（等）。"""
        if clf.scene is Scene.LOOT_REWARD:
            return verbs.dismiss_loot(
                self,
                image,
                clf,
                finishes_quest=False,
                message="关掉战斗掉落的「获得物品」，回这一层。",
            )
        if clf.scene is Scene.VICTORY:
            touch = self._require(image, "touch_continue")
            if touch is not None:
                return self._click_result(
                    Scene.VICTORY,
                    clf,
                    list(clf.matches) + [touch],
                    touch,
                    "战斗胜利，点击「触摸继续」。",
                )
            height, width = image.shape[:2]
            action = PlannedAction(
                kind="click",
                label="触摸继续",
                x=width // 2,
                y=int(round(height * 1100 / 1920)),
                message="未单独匹配到「触摸继续」文案，点击屏幕中部关闭战斗胜利画面。",
            )
            return StepResult(
                scene=Scene.VICTORY,
                reason=clf.reason,
                matches=list(clf.matches),
                action=action,
                status="continue",
                message=action.message,
            )
        return None

    # ---------------- 判定 ----------------

    def plan(self, image_bgr: np.ndarray) -> StepResult:
        # 古堡在地图右下角，地图有边界：划不够就接着划，不可能划过头。
        # 所以这三次划屏之间不做任何识别，直接连发，划完再识别一次找古堡。
        if self.phase == "region_sequence":
            action = self._next_region_swipe()
            if action is not None:
                return StepResult(
                    scene=Scene.UNKNOWN,
                    reason="周常林中古堡/region_sequence",
                    action=action,
                    status="continue",
                    message=action.message,
                )
            self.phase = "enter_castle"
        view = self.perceive(image_bgr)
        step = self.decide(view)
        return StepResult(
            scene=Scene.UNKNOWN,
            reason=f"周常林中古堡/{step.phase}",
            matches=[m for m in (view.castle, view.leave_text) if m is not None],
            action=step.action,
            status=step.status,
            message=step.message or step.action.message,
        )

    def _next_region_swipe(self) -> PlannedAction | None:
        """地区图固定划屏：横、横、下（6 格）。不看画面，直接发。"""
        index = self.region_swipes
        if index >= REGION_SWIPE_TIMES + 1:
            return None
        self.region_swipes = index + 1
        if index < REGION_SWIPE_TIMES:
            return self._swipe_action(index + 1)
        return self._down_action()

    def decide(self, view: CastleView) -> _Step:
        handler = {
            "to_region": self._decide_to_region,
            "swipe_region": self._decide_swipe_region,
            "region_sequence": self._decide_region_sequence,
            "region_down": self._decide_region_down,
            "enter_castle": self._decide_enter_castle,
            "confirm_castle": self._decide_confirm_castle,
            "clear_layer": self._decide_clear_layer,
            "chest_popup": self._decide_chest_popup,
            "after_tap": self._decide_after_tap,
            "wait_battle": self._decide_wait_battle,
            "to_bottom": self._decide_to_bottom,
            "leave": self._decide_leave,
            "leave_confirm": self._decide_leave_confirm,
            "done": self._decide_done,
        }[self.phase]
        step = handler(view)
        # 处理器只声明「这一步之后到哪个阶段」，由这里统一落地。
        self.phase = step.phase
        return step

    # 1. 回大地图，进浪人岬地区
    def _decide_to_region(self, view: CastleView) -> _Step:
        if view.region:
            # 古堡在右下角、地图有边界：这里起连发固定划屏，中间不再识别。
            self.region_swipes = 0
            return self._decide_region_sequence(view)
        if view.city:
            # 只有确认在浪人岬城内才点「探险」；别的城（南赛拉姆等）先回大地图。
            if view.in_target_city and view.explore_button is not None:
                box = view.explore_button.box
                self.reached_target_city = True
                return _Step(
                    PlannedAction(
                        kind="click",
                        label="探险",
                        x=box.center[0],
                        y=box.center[1],
                        hold_ms=ENTER_HOLD_MS,
                        match=view.explore_button,
                        message="在浪人岬城内，稍微按住「探险」进入地区图。",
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
                    message="先退回大地图，再进浪人岬地区。不点「协会」「探险」「商店」。",
                ),
                "to_region",
            )
        if view.world and view.langren is not None:
            box = view.langren.box
            self.reached_target_city = True
            self.pending_city = "浪人岬"      # 刚从大地图点进这座城
            return _Step(
                PlannedAction(
                    kind="click",
                    label="浪人岬",
                    x=box.center[0],
                    y=box.center[1],
                    hold_ms=ENTER_HOLD_MS,
                    match=view.langren,
                    message="稍微按住「浪人岬」进入，避免点太短进不去。",
                ),
                "to_region",
            )
        if view.world:
            start, end = WORLD_SWIPES[min(self.world_swipes, len(WORLD_SWIPES) - 1)]
            self.world_swipes += 1
            direction = "南边" if start[0] == end[0] else "右边"
            return _Step(
                PlannedAction(
                    kind="swipe",
                    label="把浪人岬拉进画面",
                    x=start[0],
                    y=start[1],
                    x2=end[0],
                    y2=end[1],
                    message=f"浪人岬在阿格莱恩右下角，先把{direction}拉进画面，再找「浪人岬」。",
                ),
                "to_region",
            )
        return _Step(
            PlannedAction(kind="wait", label="等画面稳定", message="还没认到城内、大地图或地区图，等下一帧。"),
            "to_region",
            status="skip_unknown",
        )

    # 2. 横向连划两次
    # 2. 固定划屏序列：横、横、下（6 格），中间不识别
    def _decide_region_sequence(self, view: CastleView) -> _Step:
        action = self._next_region_swipe()
        if action is not None:
            return _Step(action, "region_sequence")
        return self._decide_enter_castle(view)

    def _decide_swipe_region(self, view: CastleView) -> _Step:
        if self.region_swipes < REGION_SWIPE_TIMES:
            self.region_swipes += 1
            return _Step(self._swipe_action(self.region_swipes), "swipe_region")
        self.phase = "region_down"
        return self._decide_region_down(view)

    # 2. 横划两次后，再下划一次约 6 格
    def _decide_region_down(self, view: CastleView) -> _Step:
        return _Step(self._down_action(), "enter_castle")

    def _swipe_action(self, index: int) -> PlannedAction:
        return PlannedAction(
            kind="swipe",
            label="横向扫地区图",
            x=REGION_SWIPE_FROM[0],
            y=REGION_SWIPE_FROM[1],
            x2=REGION_SWIPE_TO[0],
            y2=REGION_SWIPE_TO[1],
            delay_sec=SWIPE_INTERVAL_SEC,
            message=(
                "浪人岬地区图从 x=1000 划到 x=100，"
                f"第 {index}/{REGION_SWIPE_TIMES} 次。"
            ),
        )

    def _down_action(self) -> PlannedAction:
        from src.tasks import grid

        action = grid.grid_swipe(REGION_DOWN_FROM, REGION_DOWN_TO, label="下划地区图")
        action.delay_sec = SWIPE_INTERVAL_SEC
        action.message = (
            "两次横划之后，再下划一次（约 6 格），把下一段拉进画面，"
            "然后长按「林中古堡」。"
        )
        return action

    # 3. 长按进入古堡：用「林中古堡」截图模板找，点击偏移落在文字上
    def _decide_enter_castle(self, view: CastleView) -> _Step:
        match = view.castle
        if match is None:
            return self._halt("未找到林中古堡", "横向划到底也没认到「林中古堡」，停止，不点别的东西。")
        x, y = self._click_point(match)
        return _Step(
            PlannedAction(
                kind="click",
                label="林中古堡",
                x=x,
                y=y,
                hold_ms=ENTER_HOLD_MS,
                match=match,
                message="稍微长按「林中古堡」进入。不点「打造」「兑换」「战阵」「扫荡」。",
            ),
            "confirm_castle",
        )

    # 3. 长按后确认真进了古堡：地牢层有左下「离开」，且不再是地区图，才开始清层
    def _decide_confirm_castle(self, view: CastleView) -> _Step:
        if view.leave_text is not None and not view.region:
            return self._begin_to_bottom(view)
        return _Step(
            PlannedAction(
                kind="wait",
                label="等进入古堡",
                message="长按「林中古堡」后还没看到地牢层的「离开」，等画面切过去，不当成空层。",
            ),
            "confirm_castle",
        )

    # 4. 本层找怪：偶数层从左往右点，奇数层从右往左点
    def _decide_clear_layer(self, view: CastleView) -> _Step:
        if view.battle:
            return self._decide_fight(view)
        if self._table_full():
            if self.layer_n == self.LAST_LAYER:
                # 最后一层打完：直接走已有的离开流程回地区图（没有二次确认弹窗）
                self.phase = "leave"
                return self._decide_leave(view)
            # 本层打够：层号自己 +1，计数清零，往下一层划一次
            self.layer_n += 1
            self._reset_layer_counts()
            return self._begin_to_bottom(view)
        candidate = self._next_candidate(view)
        if candidate is None:
            return self._layer_exhausted(view)
        kind, box = candidate
        if kind == "chest":
            return self._tap_chest(box)
        return self._tap_monster(box)

    def _has_candidate(self, view: CastleView) -> bool:
        return self._next_candidate(view) is not None

    def _next_candidate(self, view: CastleView) -> tuple[str, Box] | None:
        """本轮候选：小怪 + 本层没点开过的箱子（箱子当小怪扫，点出「开采」就打），按现有单双顺序取第一个没点过的。"""
        layer = self.layer_n
        items: list[tuple[str, Box]] = [
            ("monster", box)
            for box in view.monsters
            if not any(_overlaps(box, chest) for chest in view.chests)
        ]
        items.extend(("chest", box) for box in view.chests if _box_key(box) not in self.opened_chests)
        items.sort(key=lambda item: item[1].center[0], reverse=layer is not None and layer % 2 == 1)
        for kind, box in items:
            if _box_key(box) not in self.tried:
                return kind, box
        return None

    def _tap_chest(self, box: Box) -> _Step:
        """箱子和小怪一起点，点开看「开采」或「获得物品」。不算 layer_fights。"""
        self.tried.add(_box_key(box))
        self.opened_chests.add(_box_key(box))
        self.last_tap = box.center
        return _Step(
            PlannedAction(
                kind="click",
                label="宝箱",
                x=box.center[0],
                y=box.center[1],
                message="箱子当小怪点；点开弹「开采」就开采，直接「获得物品」就关掉。",
            ),
            "chest_popup",
        )

    # 6-7. 怪打够后：本层有箱子就先领箱子，再划到底
    def _maybe_chest(self, view: CastleView) -> _Step:
        left = [box for box in view.chests if _box_key(box) not in self.opened_chests]
        if not left:
            return self._begin_to_bottom(view)
        box = left[0]
        self.opened_chests.add(_box_key(box))
        self.last_tap = box.center
        return _Step(
            PlannedAction(
                kind="click",
                label="宝箱",
                x=box.center[0],
                y=box.center[1],
                message="本层怪打够了，点普通宝箱；弹「开采」就点开采，直接「获得物品」就关掉。",
            ),
            "chest_popup",
        )

    def _decide_chest_popup(self, view: CastleView) -> _Step:
        if view.battle:
            self.in_chest_fight = True
            return self._decide_fight(view)
        if view.mining is not None:
            self.in_chest_fight = True
            self.layer_expels += 1           # 「开采」和「驱赶」一样算出过一次
            self.battle_seen = False
            self.reward_seen = False
            self.battle_started_at = None
            match = view.mining
            return _Step(
                PlannedAction(
                    kind="click",
                    label="开采",
                    x=match.box.center[0],
                    y=match.box.center[1],
                    match=match,
                    message="宝箱弹框，点「开采」进战斗；打赢算本层一只怪。",
                ),
                "wait_battle",
            )
        if view.leave_text is not None:
            # 直接给东西的箱子：见过「获得物品」再回到本层，算本层一只怪
            if self.reward_seen or self.battle_seen:
                self.layer_fights += 1
            self.battle_seen = False
            self.reward_seen = False
            self.in_chest_fight = False
            self.chest_done = True
            self.phase = "clear_layer"
            return self._decide_clear_layer(view)
        return _Step(
            PlannedAction(
                kind="wait",
                label="等宝箱弹框",
                message="点了宝箱，等「开采」弹框或「获得物品」。",
            ),
            "chest_popup",
        )

    def _tap_monster(self, monster: Box) -> _Step:
        self.tried.add(_box_key(monster))
        self.last_tap = monster.center
        if self.layer_n == 11:
            # 11 层：点之前用这一帧认一次魅魔，点完后找驱赶只用这个框
            spec = self.by_id.get("castle_succubus")
            self.succubus_box = match_template(
                self._frame,
                spec.image_bgr,
                threshold=spec.threshold,
                scales=spec.scales,
                max_results=1,
            )[0][0]
        return _Step(
            PlannedAction(
                kind="click",
                label="疑似怪的小人",
                x=monster.center[0],
                y=monster.center[1],
                message="这一层和背景明显不同的小人，先点一下；出现「驱赶」才点，没有就换下一个。",
            ),
            "after_tap",
        )

    def _table_full(self, extra: int = 0) -> bool:
        count = self.LAYER_COUNT.get(self.layer_n)
        return count is not None and self.layer_fights + extra >= count

    def _layer_exhausted(self, view: CastleView) -> _Step:
        """候选都点过了。表里有的层直接划到底；表里没有的层，这一遍出过驱赶就再来一遍，一个都没出就算打完。"""
        if self.layer_n not in self.LAYER_COUNT and self.layer_expels > 0:
            self.tried.clear()
            self.layer_expels = 0
            monster = self._next_monster(view)
            if monster is not None:
                return self._tap_monster(monster)
        return self._begin_to_bottom(view)

    # 4. 点了小人：局部认到「驱赶」才点，认不到换下一个
    def _decide_after_tap(self, view: CastleView) -> _Step:
        if view.battle:
            return self._decide_fight(view)
        if TEXT_EXPEL in view.text_matches:
            if self.stop_at_expel:
                return self._halt_at_expel()
            self.battle_seen = False
            self.reward_seen = False
            self.battle_started_at = None
            self.layer_expels += 1
            return self._click_expel(view)
        if view.left_layer:
            # 点完候选已经进了战斗：按现有的等战斗流程走，不当成本层没怪去划屏
            self.battle_seen = False
            self.reward_seen = False
            self.battle_started_at = None
            self.phase = "wait_battle"
            return self._decide_wait_battle(view)
        self.phase = "clear_layer"
        return self._decide_clear_layer(view)

    # 5-6. 点驱赶后：按通用判断等进入战斗，进战斗前不点别的候选；战后回本层
    def _decide_wait_battle(self, view: CastleView) -> _Step:
        if view.battle:
            return self._decide_fight(view)
        if self.battle_seen:
            if self.reward_seen and view.back_on_layer:
                self.battle_seen = False
                self.reward_seen = False
                self.battle_started_at = None
                # 箱子「开采」打赢也算本层一只怪
                self.in_chest_fight = False
                self.layer_fights += 1
                self.phase = "clear_layer"
                return self._decide_clear_layer(view)
            return self._battle_wait()
        if self._no_stamina(view):
            return self._stop_no_stamina()
        return _Step(
            PlannedAction(
                kind="wait",
                label="等进入战斗",
                message="点了「驱赶」，等进入战斗，进战斗前不点别的候选。",
            ),
            "wait_battle",
        )

    def _decide_fight(self, view: CastleView) -> _Step:
        self.battle_seen = True
        fight = view.fight
        if fight is not None and fight.action is not None:
            if fight.scene in {Scene.VICTORY, Scene.LOOT_REWARD}:
                self.reward_seen = True
                self.battle_started_at = None
            return _Step(fight.action, "wait_battle", status=fight.status)
        return self._battle_wait()

    def _battle_wait(self) -> _Step:
        """进战斗后、没见胜利/领奖前：继续等；和 _plan_battle 一样，超时 halt。"""
        if self.reward_seen:
            return _Step(
                PlannedAction(
                    kind="wait",
                    label="等回到本层",
                    delay_sec=1.0,
                    message="已见到胜利/获得物品，等回到本层（认到「离开」或「地下N层」）才算打赢一场。",
                ),
                "wait_battle",
                status="waiting_battle",
            )
        now = time.monotonic()
        if self.battle_started_at is None:
            self.battle_started_at = now
        elapsed = now - self.battle_started_at
        if elapsed >= config.BATTLE_TIMEOUT_SEC:
            message = f"战斗已等待 {elapsed:.0f} 秒仍未见「战斗胜利」，停止以免误点。"
            return _Step(
                PlannedAction(kind="halt", label="战斗超时", message=message),
                "wait_battle",
                status="halt_missing",
                message=message,
            )
        return _Step(
            PlannedAction(
                kind="wait",
                label="等战斗打完",
                delay_sec=3.0,
                message="战斗自动进行，等胜利结算和「获得物品」。",
            ),
            "wait_battle",
            status="waiting_battle",
        )

    def _halt_at_expel(self) -> _Step:
        self.phase = "done"
        return _Step(
            PlannedAction(
                kind="halt",
                label="测试：已出现驱赶",
                message="已点到小怪并出现「驱赶」。按本次测试要求不点驱赶，停止。",
            ),
            "done",
            status="halt_missing",
        )

    def _click_expel(self, view: CastleView) -> _Step:
        match = view.text_matches[TEXT_EXPEL]
        return _Step(
            PlannedAction(
                kind="click",
                label=self.EXPEL_LABEL,
                x=match.box.center[0],
                y=match.box.center[1],
                match=match,
                message=f"认到「{self.TEXT_EXPEL_WORD}」就点它。不点「打造」「兑换」「战阵」「扫荡」。",
            ),
            "wait_battle",
        )

    def _no_stamina(self, view: CastleView) -> bool:
        return any(text in view.text_matches for text in TEXT_NO_STAMINA)

    def _stop_no_stamina(self) -> _Step:
        self.phase = "done"
        return _Step(
            PlannedAction(kind="halt", label="没有体力", message="提示没有体力，直接停止。"),
            "done",
            status="halt_missing",
        )

    def _next_monster(self, view: CastleView) -> Box | None:
        layer = self.layer_n
        # 箱子不是怪：和箱子重叠的候选直接跳过。
        boxes = [
            box
            for box in view.monsters
            if not any(_overlaps(box, chest) for chest in view.chests)
        ]
        if layer is not None:
            # 偶数层从左往右，奇数层从右往左
            boxes.sort(key=lambda box: box.center[0], reverse=layer % 2 == 1)
        for box in boxes:
            if _box_key(box) not in self.tried:
                return box
        return None

    # 1/7. 划到底：画面还在动就接着划，不动了读层名。
    # 划后画面没变 = 没打完，清空本层记录在本层重新找；画面变了 = 新的一层，也从头找。两种做法一样：
    # 划不动时清空记录、读层名、找怪。
    def _begin_to_bottom(self, view: CastleView) -> _Step:
        if self.bottom_reached and not self._has_candidate(view):
            return self._halt(
                "已经到底",
                "划到底也没有下一层，本层也没有可点的怪或箱子，停止，不点别的东西。",
            )
        self.bottom_swipes = 0
        self._floor_cache = None
        self.phase = "to_bottom"
        return self._decide_to_bottom(view)

    def _decide_to_bottom(self, view: CastleView) -> _Step:
        if self.bottom_swipes == 0:
            self.bottom_swipes += 1
            return _Step(
                PlannedAction(
                    kind="swipe",
                    label="下划换层",
                    x=DESCEND_SWIPE_FROM[0],
                    y=DESCEND_SWIPE_FROM[1],
                    x2=DESCEND_SWIPE_TO[0],
                    y2=DESCEND_SWIPE_TO[1],
                    message="下划一次换到下一层，再读「地下N层」找怪。",
                ),
                "to_bottom",
            )
        if view.layer is None:
            # 划过头了：屏幕上找不到这一层，往上拉 300 往回找，直到看见层名。
            return _Step(
                PlannedAction(
                    kind="swipe",
                    label="往回划",
                    x=540,
                    y=700,
                    x2=540,
                    y2=1000,
                    message="这一屏没有「地下N层」，说明划过头了，往回拉 300 直到看见层名再找。",
                ),
                "to_bottom",
            )
        self.tried.clear()
        self.phase = "clear_layer"
        return self._decide_clear_layer(view)

    def _reset_layer_counts(self) -> None:
        self.layer_fights = 0
        self.layer_expels = 0
        self.chest_done = False
        self.opened_chests.clear()
        self.in_chest_fight = False
        self.bottom_reached = False

    # 8. 离开回地区图
    def _decide_leave(self, view: CastleView) -> _Step:
        match = view.leave_text
        if match is None:
            return self._halt("未找到离开", "全部打完，但没认到左下「离开」，停止，不点别的东西。")
        self.phase = "leave_confirm"
        return _Step(
            PlannedAction(
                kind="click",
                label="离开",
                x=match.box.center[0],
                y=match.box.center[1],
                match=match,
                message="点左下「离开」回地区图。",
            ),
            "leave_confirm",
        )

    # 8. 点了「离开」后确认回到地区图才算完成
    def _decide_leave_confirm(self, view: CastleView) -> _Step:
        if view.region:
            self.phase = "done"
            return _Step(
                PlannedAction(kind="halt", label="已完成", message=self.LEAVE_DONE_MESSAGE),
                "done",
                status="done",
            )
        return _Step(
            PlannedAction(
                kind="wait",
                label="等回到地区图",
                message="点了「离开」，还没回到地区图，等画面变化，不算完成。",
            ),
            "leave_confirm",
        )

    def _decide_done(self, view: CastleView) -> _Step:
        return _Step(
            PlannedAction(kind="halt", label="已完成", message="周常「林中古堡」已结束。"),
            "done",
            status="done",
        )

    def _halt(self, label: str, message: str) -> _Step:
        return _Step(
            PlannedAction(kind="halt", label=label, message=message),
            self.phase,
            status="halt_missing",
        )


def _box_key(box: Box) -> tuple[int, int, int, int]:
    return (int(box.x), int(box.y), int(box.w), int(box.h))


def _overlaps(a: Box, b: Box) -> bool:
    """两个框有没有重叠（箱子不能当成怪）。"""
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    return a.x < bx2 and b.x < ax2 and a.y < by2 and b.y < ay2


# 找怪：不认具体是哪只怪（每层怪都不一样），只找「和背景明显不同」的地方。
# 用局部亮度起伏（窗口内亮度标准差）当分数：小人线条和高光多，比墙、地板起伏大。
# 不设阈值，只取分数靠前的几个位置当候选；点一下后 OCR 认到「驱赶」才算是怪。
# 实机：点 (453, 1454) 后「驱赶」在 (691, 1216)；点 (453, 1362) 后在 (691, 1122)。
# 都在点击目标的右上方，相对点击约 (+238, -238)。按钮约 140×86，
# 相对点击大约 x=+168..+308，y=-283..-195。只读这一小块（500×460），四周留余量。
EXPEL_ROI_LEFT = 100
EXPEL_ROI_RIGHT = 400
EXPEL_ROI_UP = 360
EXPEL_ROI_DOWN = 100
EXPEL_ROI_DOWN_LAYER11 = 200   # 只对 11 层：run9 点 (578,701) 后驱赶在 (670,782,143,86)，往下 100 不够

MONSTER_CANDIDATES = 12
# 贴着左右屏幕边缘的候选不要。回放实测：左边 6 个（x=10/18/99/99/135/180）都是墙和火把，怪在 x=374。
EDGE_MARGIN = 250
MONSTER_WINDOW = 81
MONSTER_BOX_W = 160      # 候选之间的间隔（非极大值抑制范围），约一只小人大小
MONSTER_BOX_H = 240
# 界面按钮区（1080x1920）：顶部头像/信息栏/卷轴/背包，右侧「战阵」，底部「离开」「打造」「兑换」。
# 这些地方不放候选，避免点到不该点的按钮。
UI_EXCLUDE = (
    (0, 0, 1080, 430),
    (860, 1380, 1080, 1680),
    (0, 1600, 1080, 1920),   # 底栏起点提前到 1600：1600~1680 是地板边的切边假候选，真怪最低 y≈1527
)


def _floor_number(match: Match) -> int | None:
    digits = re.search(r"\d+", match.label)
    return int(digits.group()) if digits else None


def _is_floor_label(label: str, prefix: str = "地下") -> bool:
    """只要「地下N层」/「矿坑N层」这种短标签，不要顶部那句「地下室变成了…」。"""
    text = (label or "").strip()
    return text.startswith(prefix) and text.endswith("层") and len(text) <= 8


def find_monsters(
    image_bgr: np.ndarray,
    limit: int = MONSTER_CANDIDATES,
    below_y: int | None = None,
    torches: Sequence[Box] = (),
    above_y: int | None = None,
) -> list[Box]:
    """返回分数靠前的候选小人位置（不设阈值），按分数从高到低。

    below_y 是「地下N层」文字的下沿：只在它下面找，上面的装饰楼层不要。
    """
    height, width = image_bgr.shape[:2]
    if height == 0 or width == 0:
        return []
    sx, sy = width / 1080.0, height / 1920.0
    lum = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    k = (MONSTER_WINDOW, MONSTER_WINDOW)
    mean = cv2.blur(lum, k)
    score = np.sqrt(np.maximum(cv2.blur(lum * lum, k) - mean * mean, 0.0))
    # 分数是按窗口算的，按钮边缘会把分数带到旁边，所以按钮区外扩半个窗口。
    pad = MONSTER_WINDOW // 2
    for x0, y0, x1, y1 in UI_EXCLUDE:
        top, left = max(0, int((y0 - pad) * sy)), max(0, int((x0 - pad) * sx))
        score[top : int((y1 + pad) * sy), left : int((x1 + pad) * sx)] = -1.0
    if below_y is not None:
        score[: max(0, int(below_y) + 1)] = -1.0  # 含文字下沿这一行，只在它下面找
    if above_y is not None:
        score[max(0, int(above_y)) :] = -1.0      # 11 层：只在「地下12层」上面找
    margin = int(EDGE_MARGIN * sx)
    score[:, :margin] = -1.0
    score[:, max(0, width - margin) :] = -1.0
    # 火把框（外扩半个窗口，窗口分数会把火把的起伏带到旁边）里不放候选
    for torch in torches:
        top, left = max(0, torch.y - pad), max(0, torch.x - pad)
        score[top : torch.y2 + pad, left : torch.x2 + pad] = -1.0
    half_w, half_h = int(MONSTER_BOX_W * sx) // 2, int(MONSTER_BOX_H * sy) // 2
    found: list[Box] = []
    for _ in range(limit):
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[y, x] < 0:
            break
        found.append(Box(int(x) - half_w, int(y) - half_h, 2 * half_w, 2 * half_h))
        score[max(0, y - half_h) : y + half_h, max(0, x - half_w) : x + half_w] = -1.0
    return found

