"""「自助孵蛋」的识别函数：空巢/破蛋壳、选蛋页卡片与边框颜色、禁用蛋。

这一份只做识别，不含任务流程；坐标都是 1080×1920 上量好的。
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src import config
from src.tasks.base import PlannedAction, StepResult, TaskBase
from src.tasks.phase import Phase
from src.tasks import verbs
from src.vision.classify import Classification
from src.vision.templates import load_templates, templates_by_id
from src.vision.types import Box, Match, Scene

# 选蛋页 4×4 卡片的左上角（1080×1920 实机量），按从左到右、从上到下。
EGG_CARD_COLS: tuple[int, ...] = (72, 317, 562, 807)
EGG_CARD_ROWS: tuple[int, ...] = (531, 809, 1087, 1365)
EGG_CARD_W = 210
EGG_CARD_H = 215

# 边框取色：卡边是一条约 4 像素的彩线，位于卡片左上角往内 7~11 像素。
_RING_INSET = 7
_RING_THICK = 4
_RING_BAND = (0.40, 0.60)          # 只取竖向边框中间那段，避开角标/星星/数字

# 边框颜色阈值（在 08 / 09 两张图上量的）：
#   绿框  hue 27~55、sat≈146；灰框 sat≈80（hue≈21，低于 GREEN_MIN_SAT）；其它色 hue 111/149 且 sat>120。
GREEN_HUE = (24, 62)
GREEN_MIN_SAT = 110
WHITE_MAX_SAT = 100

_BANNED_TEMPLATES = (
    "egg_banned_water_drip",
    "egg_banned_fire_cream",
    "egg_banned_water_crab",
)


def find_empty_nest(task: Any, image: np.ndarray) -> Match | None:
    """找一个「还没放蛋」的草窝（靠上方蛋气泡定位）。"""
    return task._require(image, "egg_nest_empty")


def find_hatched_nest(task: Any, image: np.ndarray) -> Match | None:
    """找一个已孵出来的草窝（窝里是破蛋壳）。"""
    return task._require(image, "egg_nest_hatched")


def egg_cards(image: np.ndarray) -> tuple[Box, ...]:
    """选蛋页 16 张蛋卡的框，从左到右、从上到下。"""
    boxes = []
    for y in EGG_CARD_ROWS:
        for x in EGG_CARD_COLS:
            boxes.append(Box(x=x, y=y, w=EGG_CARD_W, h=EGG_CARD_H))
    return tuple(boxes)


def _ring_hsv(image: np.ndarray, box: Box) -> tuple[int, int, int]:
    """卡片左右两条竖边框的中段颜色（中位色相/饱和度/亮度）。"""
    x, y, w, h = int(box.x), int(box.y), int(box.w), int(box.h)
    y0 = y + int(h * _RING_BAND[0])
    y1 = y + int(h * _RING_BAND[1])
    left = image[y0:y1, x + _RING_INSET : x + _RING_INSET + _RING_THICK]
    right = image[y0:y1, x + w - _RING_INSET - _RING_THICK : x + w - _RING_INSET]
    pixels = np.concatenate([left.reshape(-1, 3), right.reshape(-1, 3)]).astype(np.uint8)
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return int(np.median(hsv[:, 0])), int(np.median(hsv[:, 1])), int(np.median(hsv[:, 2]))


def card_frame_color(image: np.ndarray, box: Box) -> str:
    """卡片边框颜色："white"（灰框）/ "green"（绿框）/ "other"。"""
    hue, sat, _value = _ring_hsv(image, box)
    if GREEN_HUE[0] <= hue <= GREEN_HUE[1] and sat >= GREEN_MIN_SAT:
        return "green"
    if sat <= WHITE_MAX_SAT:
        return "white"
    return "other"


def _best_in_card(task: Any, image: np.ndarray, template_id: str, box: Box):
    """在这张卡里找模板，返回 (score, 整图坐标中心) 或 (0.0, None)。"""
    spec = task.by_id.get(template_id)
    if spec is None:
        return 0.0, None
    x, y = int(box.x), int(box.y)
    crop = image[y : y + int(box.h), x : x + int(box.w)]
    if crop.size == 0:
        return 0.0, None
    from src.vision.match import find_template

    match = find_template(crop, spec)
    if match is None:
        return 0.0, None
    return float(match.score), match.box.center


def is_banned_egg(task: Any, image: np.ndarray, box: Box) -> bool:
    """这张卡是不是那两颗禁止装填的绿蛋之一。"""
    for template_id in _BANNED_TEMPLATES:
        score, _centre = _best_in_card(task, image, template_id, box)
        if score > 0:
            return True
    return False


def pick_egg(task: Any, image: np.ndarray, color: str) -> Box | None:
    """找一张边框是 color 的卡；找不到返回 None。

    - "white"：只看第一张卡（背包第一格），它不是灰框就返回 None，不往后扫；
    - "green"：按顺序扫全部，跳过 is_banned_egg 的禁用蛋。
    """
    cards = egg_cards(image)
    if not cards:
        return None
    if color == "white":
        first = cards[0]
        return first if card_frame_color(image, first) == "white" else None
    for box in cards:
        if card_frame_color(image, box) != color:
            continue
        if color == "green" and is_banned_egg(task, image, box):
            continue
        return box
    return None


# ---------- 流程任务 ----------
FILTER_WHITE = (554, 470)
FILTER_GREEN = (627, 470)
SWIPE_FROM = (900, 700)
SWIPE_TO = (250, 700)


def _same_frame(a: np.ndarray, b: np.ndarray, tol: float = 8.0) -> bool:
    """两张截图几乎一样（划屏没动）就返回 True。"""
    if a is None or b is None or a.shape != b.shape:
        return False
    small_a = cv2.resize(a, (160, 284), interpolation=cv2.INTER_AREA).astype(np.int16)
    small_b = cv2.resize(b, (160, 284), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float(np.abs(small_a - small_b).mean()) <= tol


def _best_in_card_bgr(
    task: Any, image: np.ndarray, template_id: str, box: Box
) -> float:
    """在卡片里用彩色（BGR）模板匹配打分；到阈值给分数，否则 0.0。

    和 _best_in_card 的区别：不转灰度，颜色不同的同轮廓蛋不会误命中。
    """
    spec = task.by_id.get(template_id)
    if spec is None:
        return 0.0
    template = getattr(spec, "image_bgr", None)
    if template is None or getattr(template, "size", 0) == 0:
        return 0.0
    x, y = int(box.x), int(box.y)
    crop = image[y : y + int(box.h), x : x + int(box.w)]
    if crop.size == 0:
        return 0.0

    best = 0.0
    for scale in spec.scales or (1.0,):
        tmpl = template
        if scale != 1.0:
            tmpl = cv2.resize(
                template,
                None,
                fx=float(scale),
                fy=float(scale),
                interpolation=cv2.INTER_AREA,
            )
        if tmpl.shape[0] > crop.shape[0] or tmpl.shape[1] > crop.shape[1]:
            continue
        result = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
        if result.size == 0:
            continue
        best = max(best, float(result.max()))

    threshold = config.MATCH_THRESHOLD if spec.threshold is None else spec.threshold
    return float(best) if best >= threshold else 0.0


def pick_pudding_slime_egg(task: Any, image: np.ndarray) -> Box | None:
    """选蛋页上分数最高的那张「绿框 + 布丁史莱姆」卡；没有返回 None。"""
    best_box: Box | None = None
    best_score = 0.0
    for box in egg_cards(image):
        if card_frame_color(image, box) != "green":
            continue
        score = _best_in_card_bgr(task, image, "egg_banned_fire_cream", box)
        if score > best_score:
            best_score = score
            best_box = box
    return best_box


class EggHatchTask(TaskBase):
    """「自助孵蛋」：城里→农场→培育室→自动派遣→一颗一颗放蛋→回牧场→出门。

    只做这些。不点「装填」「收取」「抽蛋」「活动」「扫荡」「兑换」「战阵」「购买」。
    """

    name = "egg_hatch"

    def __init__(self, specs=None, ocr=None, pudding_only: bool = False) -> None:
        super().__init__()
        self.specs = list(specs) if specs is not None else load_templates()
        self.by_id = templates_by_id(self.specs)
        self.ocr = ocr
        self.recipe = None
        self.phase = Phase.GO_STAGE
        self._match_cache: dict = {}
        self.entered_nursery = False    # 已经点过「培育室」
        self.dispatched = False         # 本次已经点过「派遣」
        self.need_filter = True         # 刚进选蛋页：先点颜色筛选，下一帧再选卡
        self.color = "white"            # 当前要放的蛋色：先用白色
        self.white_done = False         # 白色已经用完（第一张不是灰框）
        self.picking = False            # 刚点过空巢，等选蛋页
        self.swiped = False             # 已经划过一次屏
        self.prev_image: np.ndarray | None = None
        self.exiting = False            # 巢位页上没空巢了，进入收尾
        self.placed = 0
        self._exit_sent = False
        self.at_left = False                  # 已经划到最左边的巢
        self.left_prev_image: np.ndarray | None = None
        self.pudding_only = pudding_only   # 布丁史莱姆模式：只放绿框布丁蛋，绝不派遣
        if pudding_only:
            # 培育室里跳过「派遣」，选蛋页直接点绿色筛选（白色筛选会混进别的蛋）。
            self.dispatched = True
            self.color = "green"
            self.white_done = True

    # 进培育室的路上不能被共用导航抢先点「出门」。
    def maybe_leave_ranch(self, image_bgr, clf=None):
        return None

    def _require(self, image: np.ndarray, template_id: str):
        """取最佳匹配（同一帧只算一次）。"""
        if template_id in self._match_cache:
            return self._match_cache[template_id]
        from src.vision.match import find_template

        spec = self.by_id.get(template_id)
        if spec is None:
            self._match_cache[template_id] = None
            return None
        match = find_template(image, spec, ocr=self.ocr)
        self._match_cache[template_id] = match
        return match

    def _click_result(self, scene, clf, matches, match, click_message: str) -> StepResult:
        """点一个模板命中的中心，顺手带上点击偏移。"""
        x, y = match.box.center
        spec = self.by_id.get(match.template_id)
        if spec is not None:
            ox, oy = spec.click_offset
            x += int(round(ox * match.scale))
            y += int(round(oy * match.scale))
        action = PlannedAction(
            kind="click", label=match.label, x=x, y=y, match=match, message=click_message
        )
        return StepResult(
            scene=scene or Scene.UNKNOWN,
            reason=clf.reason,
            matches=list(matches),
            action=action,
            status="continue",
            message=action.brief(),
        )

    def _wait(self, clf, label: str, message: str) -> StepResult:
        return StepResult(
            scene=clf.scene or Scene.UNKNOWN,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="wait", label=label, message=message),
            status="skip_unknown",
            message=message,
        )

    def _click_at(self, clf, x: int, y: int, label: str, message: str) -> StepResult:
        action = PlannedAction(kind="click", label=label, x=x, y=y, message=message)
        return StepResult(
            scene=clf.scene or Scene.UNKNOWN,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=action.brief(),
        )

    def _swipe_to_left_edge(self, clf) -> StepResult:
        """划到最左边（看最左边的巢）：手指从左往右推 (250,700) → (900,700)。"""
        action = PlannedAction(
            kind="swipe",
            label="往右划到最左边",
            x=SWIPE_TO[0],
            y=SWIPE_TO[1],
            x2=SWIPE_FROM[0],
            y2=SWIPE_FROM[1],
            message="先把培育室画面划到最左边（手指从 (250,700) 推到 (900,700)），从最左边的巢开始看。",
        )
        return StepResult(
            scene=clf.scene or Scene.UNKNOWN,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=action.brief(),
        )

    def _swipe_left(self, clf) -> StepResult:
        action = PlannedAction(
            kind="swipe",
            label="往左划看后面的巢",
            x=SWIPE_FROM[0],
            y=SWIPE_FROM[1],
            x2=SWIPE_TO[0],
            y2=SWIPE_TO[1],
            message="培育室右边还有巢：手指从 (900,700) 划到 (250,700)，看完再决定放不放蛋。",
        )
        return StepResult(
            scene=clf.scene or Scene.UNKNOWN,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=action.brief(),
        )

    def plan(self, image_bgr: np.ndarray) -> StepResult:
        self._match_cache = {}
        clf = Classification(scene=Scene.UNKNOWN, reason="自助孵蛋", matches=[])
        scene = Scene.UNKNOWN

        city = self._require(image_bgr, "city_farm")
        ranch = self._require(image_bgr, "ranch_pei_yu_shi")
        nests = self._require(image_bgr, "egg_dispatch")
        picker = self._require(image_bgr, "ui_bag_back")
        prompt = self._require(image_bgr, "egg_dispatch_prompt")

        # 收尾：巢位页「农场」→ 牧场「出门」→ 城里 done
        if self.exiting:
            farm_back = self._require(image_bgr, "egg_nests_farm")
            # 城里那张的「农场」也会像这个模板（0.878），所以只在巢位页上才点它。
            if farm_back is not None and nests is not None:
                return self._click_result(
                    scene, clf, [farm_back], farm_back,
                    "巢都放满了：点右下角「农场」回牧场，不点「装填」「收取」。",
                )
            if ranch is not None:
                left = verbs.leave_ranch(
                    self, image_bgr, clf,
                    "培育室处理完了，在牧场点右下「出门」回城里。",
                )
                if left is not None:
                    return left
            if city is not None:
                return StepResult(
                    scene=scene,
                    reason=clf.reason,
                    matches=[city],
                    action=PlannedAction(
                        kind="halt", label="自助孵蛋结束",
                        message=f"回到城里了：本次放好 {self.placed} 颗蛋。自助孵蛋结束。",
                    ),
                    status="done",
                    message=f"自助孵蛋结束（放好 {self.placed} 颗蛋）。",
                )
            return self._wait(clf, "等待回城", "正在回牧场/城里，先等下一帧，不点别的。")

        # 城里 → 农场
        if city is not None and ranch is None:
            return self._click_result(
                scene, clf, [city], city,
                "在城里点左下「农场」进牧场。不点「探险」「紧急」。",
            )

        # 弹框 → 是（只认「自动派遣」标题，不点「否」）
        if prompt is not None:
            if self.pudding_only:
                return self._wait(clf, "禁止派遣", "布丁史莱姆模式不允许点击派遣确认框。")
            yes = self._require(image_bgr, "shop_yes")
            if yes is None:
                return self._wait(clf, "等待派遣确认", "派遣弹框上没认到「是」，先等下一帧。")
            self.dispatched = True
            return self._click_result(
                scene, clf, [prompt, yes], yes,
                "这是「自动派遣」确认框：点「是」。不要点「否」。",
            )

        # 牧场 → 培育室（这条任务必须进培育室，别处的注释说不点，这里是例外）
        if ranch is not None:
            if not self.entered_nursery:
                self.entered_nursery = True
                return self._click_result(
                    scene, clf, [ranch], ranch,
                    "在牧场点底部「培育室」进巢位页。别的任务不点培育室，自助孵蛋是例外。",
                )
            return self._wait(clf, "等待巢位页", "已经在牧场点过「培育室」，等巢位页出来。")

        # 选蛋页
        if picker is not None:
            return self._plan_picker(image_bgr, clf, picker)

        # 巢位页
        if nests is not None:
            return self._plan_nests(image_bgr, clf, nests)

        return self._wait(
            clf, "等待画面",
            "还没认出城里 / 牧场 / 培育室 / 选蛋页。先等下一帧，不点「扫荡」或其他按钮。",
        )

    def _plan_nests(self, image_bgr: np.ndarray, clf: Classification, nests) -> StepResult:
        if not self.dispatched:
            self.dispatched = True       # 只点一次：弹框再点「是」，之后不再点「派遣」
            return self._click_result(
                clf.scene, clf, [nests], nests,
                "培育室底部点「派遣」，只点这一次，后面弹框点「是」。",
            )
        # 进培育室先划到最左边，从最左边的巢开始放；连续两帧一样就当已经到底，当帧继续找空巢。
        if not self.at_left:
            if self.left_prev_image is not None and _same_frame(self.left_prev_image, image_bgr):
                self.at_left = True
                self.left_prev_image = None
            else:
                self.left_prev_image = image_bgr
                return self._swipe_to_left_edge(clf)
        empty = find_empty_nest(self, image_bgr)
        if empty is not None:
            self.picking = True
            return self._click_result(
                clf.scene, clf, [nests, empty], empty,
                "点一个空巢（草窝上方的蛋气泡）打开选蛋页。不点已孵好的破蛋壳，不点「装填」「收取」。",
            )
        if not self.swiped:
            self.swiped = True
            self.prev_image = image_bgr
            return self._swipe_left(clf)
        if _same_frame(self.prev_image, image_bgr):
            self.exiting = True
            return self._wait(clf, "巢都放满了", "这一屏没空巢、划了也不动：进入收尾。")
        self.prev_image = image_bgr
        return self._swipe_left(clf)

    def _plan_picker(self, image_bgr: np.ndarray, clf: Classification, picker) -> StepResult:
        if self.picking:
            # 刚为一个空巢打开选蛋页：每次都要先点当前颜色的筛选，下一帧再选卡。
            self.picking = False
            self.need_filter = True
        if self.need_filter:
            self.need_filter = False
            x, y = FILTER_WHITE if self.color == "white" else FILTER_GREEN
            name = "白色" if self.color == "white" else "绿色"
            return self._click_at(
                clf, x, y, f"{name}筛选",
                f"先点上方{name}筛选钮（{x},{y}），下一帧再选卡。不点蛋、不点「装填」。",
            )
        if self.pudding_only:
            box = pick_pudding_slime_egg(self, image_bgr)
            if box is not None:
                self.placed += 1
                return self._click_at(
                    clf, box.x + box.w // 2, box.y + box.h // 2, "布丁史莱姆蛋",
                    "点这张绿框的布丁史莱姆蛋卡放进空巢。点完会自己回巢位页。",
                )
            self.exiting = True
            return self._click_result(
                clf.scene, clf, [picker], picker,
                "选蛋页没有布丁史莱姆蛋：点右上返回回巢位页，然后收尾回牧场。不回退普通白/绿蛋。",
            )

        box = pick_egg(self, image_bgr, self.color)
        if box is not None:
            self.placed += 1
            蛋色 = "白色" if self.color == "white" else "绿色"
            return self._click_at(
                clf, box.x + box.w // 2, box.y + box.h // 2, "蛋",
                f"点这张{蛋色}蛋卡放进空巢。点完会自己回巢位页。",
            )
        if self.color == "white" and not self.white_done:
            self.white_done = True
            self.color = "green"
            self.need_filter = True
            return self._click_at(
                clf, FILTER_GREEN[0], FILTER_GREEN[1], "绿色筛选",
                "白色没了（第一格不是灰框）：改点绿色筛选，下一帧选绿蛋。",
            )
        # 白绿都没有：返回巢位页，进入收尾
        self.exiting = True
        return self._click_result(
            clf.scene, clf, [picker], picker,
            "白蛋、绿蛋都没了：点右上返回回巢位页，然后收尾回牧场。",
        )
