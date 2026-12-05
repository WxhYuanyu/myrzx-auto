"""各条每日委托共用的动词。

接取（协会里的「委托」、列表上的卡片、「接收」）、离开、
点 NPC 的脸而不是三点气泡、跳过剧情、打开带绿勾的任务卷轴、
点日志里的任务标题而不是「完成」印章、点详情中下部的米色「完成」、
关掉「获得物品」。

配方只决定卡片、标题、NPC、地图入口和要打几场。这些动词不点「扫荡」。
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src import config
from src.tasks.base import PlannedAction, StepResult
from src.tasks.phase import Phase
from src.vision.match import find_template
from src.vision.types import Box, Match, Scene

logger = logging.getLogger(__name__)

# 「“热情”的冒险者」标题是主信号。分数略低时，用这张卡上的头像、紧急、
# 说明和奖励确认，确认不了就不点别的卡。阈值只对这一张卡，不改全局。
_EAGER_CARD = "commission_eager_adventurer"
_EAGER_AUX = (
    "commission_eager_portrait",
    "commission_eager_badge",
    "commission_eager_desc",
    "commission_eager_gold",
    "commission_eager_gem",
)
_EAGER_TITLE_FLOOR = 0.75


def card_missing_message(name: str) -> str:
    return (
        f"当前委托列表中没有找到「{name}」。可能今日尚未刷新、已被接取/完成，"
        "或列表被裁切/分辨率导致标题未匹配。工具在此停止，不会改点其他委托。"
    )


def claim_done_message(name: str) -> str:
    return f"「{name}」已领取完毕，任务日志中不再显示这条委托。"


def work_done_without_claim_message(name: str) -> str:
    return (
        f"「{name}」的流程已经跑完，先不点「完成」。"
        "六次每日委托都做完后再一起领奖。"
    )


def best_of(task: Any, image: Any, template_ids: tuple[str, ...]) -> Match | None:
    """在若干模板里取分数最高的命中。manifest 里没有的 id 会跳过。"""
    found: list[Match] = []
    for template_id in template_ids:
        if template_id not in task.by_id:
            continue
        match = task._require(image, template_id)
        if match is not None:
            found.append(match)
    if not found:
        return None
    return max(found, key=lambda item: item.score)


def _with(matches: list[Match], new: Match | None) -> list[Match]:
    if new is None:
        return matches
    if any(item.template_id == new.template_id for item in matches):
        return matches
    return list(matches) + [new]


def open_commission_board(task: Any, image: Any, clf: Any) -> StepResult:
    """协会室内点右下角「委托」。莉莉托斯和图兰顿的木牌都认。"""
    match = best_of(
        task,
        image,
        ("association_commission", "association_commission_turandon"),
    )
    matches = _with(list(clf.matches), match)
    if match is None:
        return StepResult(
            scene=Scene.ASSOCIATION,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(
                kind="halt",
                label="未找到委托按钮",
                message="已识别为协会室内，但没有匹配到右下角「委托」。",
            ),
            status="halt_missing",
            message="已识别为协会室内，但没有匹配到右下角「委托」。",
        )
    return task._click_result(
        Scene.ASSOCIATION,
        clf,
        matches,
        match,
        "打开协会右下角的委托中心。",
    )


def match_commission_card(task: Any, image: Any, card_id: str | None = None) -> Match | None:
    """按卡片 id 找委托。热情这张会用辅助特征，其他卡仍只认自己的标题。

    模板命中后用 OCR 核对这一张卡标题上的小框：同位置上如果是另一张委托，
    分数偶尔会过线（例如「保证商路畅通」位置上的喳喳卡 0.782），核对不上就当没命中。
    """
    card_id = card_id or task.recipe.card_template
    if card_id == _EAGER_CARD:
        match = _find_eager_card(task, image)
    else:
        match = task._require(image, card_id)
    return _guard_card_title(task, image, card_id, match)


# 核对标题时向外扩一点，别把字边切掉。
_CARD_TITLE_PAD = 8
# 目标和实际读到的最长公共子序列比例，低于这个就当成「另一张委托」。
_CARD_TITLE_MIN_RATIO = 0.6


def _core_chars(text: str) -> str:
    """只留汉字和字母数字：去掉引号、标点、空白，方便部分重合比较。"""
    return "".join(ch for ch in (text or "") if ch.isalnum())


def _lcs_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0]
        for index, other in enumerate(b, start=1):
            cur.append(prev[index - 1] + 1 if ch == other else max(prev[index], cur[-1]))
        prev = cur
    return prev[-1]


def card_title_matches(target: str, read: str) -> bool:
    """标题核对：按核心字的最长公共子序列判断，截断的识别结果也能放行。"""
    want = _core_chars(target)
    got = _core_chars(read)
    if not want or not got:
        return True
    shared = _lcs_len(want, got)
    return shared / max(1, min(len(want), len(got))) >= _CARD_TITLE_MIN_RATIO


def _card_target_name(task: Any, card_id: str) -> str:
    spec = getattr(task, "by_id", {}).get(card_id)
    label = getattr(spec, "label", "") if spec is not None else ""
    if label:
        return label
    recipe = getattr(task, "recipe", None)
    return getattr(recipe, "name", "") or ""


def _guard_card_title(task: Any, image: Any, card_id: str, match: Match | None) -> Match | None:
    """模板命中后，只对这一张卡的标题小框做一次 OCR 核对。没 OCR / 读不出就放行。"""
    if match is None:
        return None
    ocr = getattr(task, "ocr", None)
    reader = getattr(ocr, "read_text", None) if ocr is not None else None
    if reader is None:
        return match
    target = _card_target_name(task, card_id)
    if not target:
        return match
    height, width = image.shape[:2]
    x0 = max(0, int(match.box.x) - _CARD_TITLE_PAD)
    y0 = max(0, int(match.box.y) - _CARD_TITLE_PAD)
    x1 = min(width, int(match.box.x2) + _CARD_TITLE_PAD)
    y1 = min(height, int(match.box.y2) + _CARD_TITLE_PAD)
    if x1 <= x0 or y1 <= y0:
        return match
    try:
        lines = reader(image[y0:y1, x0:x1]) or []
    except Exception:  # noqa: BLE001 - OCR 出问题不能挡住正常选卡
        logger.warning("核对委托卡标题时 OCR 异常，按模板命中处理", exc_info=True)
        return match
    read = "".join(text for text, _score in lines).strip()
    if not _core_chars(read):
        return match
    if card_title_matches(target, read):
        return match
    logger.info(
        "模板命中「%s」(%.3f)，但同位置 OCR 读到「%s」，判成另一张委托，不点。",
        target,
        match.score,
        read,
    )
    return None


def _find_eager_card(task: Any, image: Any) -> Match | None:
    spec = task.by_id.get(_EAGER_CARD)
    if spec is None:
        return None
    title = task._require(image, _EAGER_CARD)
    aux = _eager_aux(task, image)
    if title is not None:
        return title
    # 标题差一点时，再按这张卡自己的下限看一眼，并要求旁边的特征对得上。
    weak = find_template(image, spec, threshold=_EAGER_TITLE_FLOOR)
    if weak is not None and _aux_near(weak.box, aux) >= 2:
        return weak
    confirmed = _eager_cluster(image, aux)
    if confirmed is None:
        return None
    return confirmed


def _eager_aux(task: Any, image: Any) -> list[Match]:
    found: list[Match] = []
    for template_id in _EAGER_AUX:
        if template_id not in task.by_id:
            continue
        match = task._require(image, template_id)
        if match is not None:
            found.append(match)
    return found


def _aux_near(box: Box, aux: list[Match]) -> int:
    cx, cy = box.center
    span = max(box.w, box.h, 80) * 4
    count = 0
    for item in aux:
        ix, iy = item.box.center
        if abs(ix - cx) <= span and abs(iy - cy) <= span:
            count += 1
    return count


def _eager_cluster(image: Any, aux: list[Match]) -> Match | None:
    """没有可靠标题时，说明句加上头像和奖励必须挤在同一张卡上才点。"""
    by_id = {item.template_id: item for item in aux}
    desc = by_id.get("commission_eager_desc")
    portrait = by_id.get("commission_eager_portrait")
    if desc is None or portrait is None:
        return None
    if portrait.box.center[0] > desc.box.center[0] + 40:
        return None
    extras = [
        by_id[key]
        for key in (
            "commission_eager_badge",
            "commission_eager_gold",
            "commission_eager_gem",
        )
        if key in by_id
    ]
    near = [item for item in extras if _aux_near(desc.box, [item]) >= 1]
    if len(near) < 2:
        return None
    height, width = image.shape[:2]
    points = [desc.box.center, portrait.box.center] + [item.box.center for item in near]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    if max(xs) - min(xs) > width * 0.55 or max(ys) - min(ys) > height * 0.45:
        return None
    # 点说明文字，它在这张卡上，不会落到旁边另一张标题上。
    return Match(
        template_id=desc.template_id,
        label="“热情”的冒险者",
        scene=Scene.COMMISSION_LIST,
        role="click_only",
        box=desc.box,
        score=min(item.score for item in [desc, portrait, *near]),
        scale=desc.scale,
    )


def accept_listed_card(task: Any, image: Any, clf: Any) -> StepResult:
    """只点配方指定的那张卡片。列表里没有它就停，不改点别的委托。"""
    name = task.recipe.name
    match = match_commission_card(task, image)
    matches = _with(list(clf.matches), match)
    if match is None:
        message = card_missing_message(name)
        return StepResult(
            scene=Scene.COMMISSION_LIST,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label=name, message=message),
            status="halt_missing",
            message=message,
        )
    return task._click_result(
        Scene.COMMISSION_LIST,
        clf,
        matches,
        match,
        f"打开委托「{name}」的任务详情。",
    )


MAX_RECEIVE_CLICKS = 3


def press_receive(task: Any, image: Any, clf: Any, matches: list[Match]) -> StepResult | None:
    """任务详情上的「接收」。按钮还在就点，不论这一轮是不是已经点过。

    点一次不等于接上：这里**不再**把阶段改成已接取，交给调用方在确认
    「接收」消失之后再改。同一条详情最多点 MAX_RECEIVE_CLICKS 次，
    到上限返回 None，让上层去等，而不是无限重复点击或直接关详情。
    """
    accept = task._require(image, "quest_accept")
    if accept is None:
        return None
    clicks = getattr(task, "receive_clicks", 0)
    if clicks >= MAX_RECEIVE_CLICKS:
        return None
    task.receive_clicks = clicks + 1
    return task._click_result(
        Scene.QUEST_DETAIL,
        clf,
        _with(matches, accept),
        accept,
        f"接取委托「{task.recipe.name}」。看见「接收」还在就再点，确认接上后再返回。",
    )


def close_with_back(
    task: Any,
    image: Any,
    clf: Any,
    scene: Scene,
    message: str,
    matches: list[Match] | None = None,
) -> StepResult | None:
    """点右上的返回箭头，并等关窗动画。不要点屏幕底部的「离开」。"""
    back = task._require(image, "quest_detail_back")
    base = list(clf.matches if matches is None else matches)
    if back is not None:
        return task._click_result(
            scene,
            clf,
            _with(base, back),
            back,
            message,
            delay_sec=config.CLOSE_ANIMATION_SEC,
        )
    # 箭头周围是协会场景，灯光一变大图就对不上。标题栏右侧仍是返回。
    title = None
    for template_id in ("commission_adventurer_title", "commission_center_title"):
        title = task._require(image, template_id)
        if title is not None:
            break
    if title is None:
        return None
    height, width = image.shape[:2]
    x = min(width - 50, title.box.x + title.box.w + 40)
    y = title.box.y + title.box.h // 2
    action = PlannedAction(
        kind="click",
        label="返回",
        x=int(x),
        y=int(y),
        message=message,
        delay_sec=config.CLOSE_ANIMATION_SEC,
    )
    return StepResult(
        scene=scene,
        reason=clf.reason,
        matches=_with(base, title),
        action=action,
        status="continue",
        message=action.brief(),
    )


def open_region_tab(
    task: Any,
    image: Any,
    clf: Any,
    template_id: str,
    message: str,
    scene: Scene,
    matches: list[Match] | None = None,
) -> StepResult:
    """点区域页签切换地图。不点左下「离开」。"""
    match = task._require(image, template_id)
    base = list(clf.matches if matches is None else matches)
    matches = _with(base, match)
    if match is None:
        missing = "要切换区域，但没有匹配到左侧区域页签。不会改点「离开」。"
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="未找到区域页签", message=missing),
            status="halt_missing",
            message=missing,
        )
    return task._click_result(scene, clf, matches, match, message)


def leave_room(
    task: Any,
    image: Any,
    clf: Any,
    scene: Scene,
    message: str,
    matches: list[Match] | None = None,
) -> StepResult:
    """点「离开」。用于协会室内，也用于阿格莱恩区域地图左下角。"""
    match = task._require(image, "association_leave")
    base = list(clf.matches if matches is None else matches)
    matches = _with(base, match)
    if match is None:
        missing = "已识别为当前页面，但没有匹配到「离开」。"
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="未找到离开", message=missing),
            status="halt_missing",
            message=missing,
        )
    return task._click_result(
        scene,
        clf,
        matches,
        match,
        message,
        delay_sec=config.CLOSE_ANIMATION_SEC,
    )


def press_stage_enter(
    task: Any,
    image: Any,
    clf: Any,
    scene: Scene,
    template_id: str,
    message: str,
    matches: list[Match] | None = None,
) -> StepResult:
    """点金色「进入」。点击若落在「扫荡」那一排，就停。"""
    match = task._require(image, template_id)
    base = list(clf.matches if matches is None else matches)
    matches = _with(base, match)
    if match is None:
        missing = "选关页上没有「进入」。不会改点「扫荡」。"
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="未找到进入", message=missing),
            status="halt_missing",
            message=missing,
        )
    x, y = task._click_point(match)
    height = image.shape[0]
    sweep_y = int(round(height * 1750 / 1920))
    if match.label == "扫荡" or y >= sweep_y:
        missing = (
            f"「进入」的点击落在 ({x}, {y})，已经到了「扫荡」那一排（约 y={sweep_y} 以下）。停止。"
        )
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="拒绝扫荡", message=missing),
            status="halt_missing",
            message=missing,
        )
    return task._click_result(scene, clf, matches, match, message)


def confirm_dialog(
    task: Any,
    image: Any,
    clf: Any,
    template_id: str,
    message: str,
    scene: Scene,
) -> StepResult:
    """点弹窗上的「确定」。点击取按钮中心，不点按钮上方的空处。"""
    match = task._require(image, template_id)
    matches = _with(list(clf.matches), match)
    if match is None:
        missing = "事件弹窗上没有「确定」。不会把这一页当成战斗胜利。"
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="未找到确定", message=missing),
            status="halt_missing",
            message=missing,
        )
    x, y = task._click_point(match)
    height = image.shape[0]
    too_high = int(round(height * 1360 / 1920))
    if y < too_high:
        missing = f"「确定」的点击在 ({x}, {y})，偏上会点空。停止。"
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="确定偏上", message=missing),
            status="halt_missing",
            message=missing,
        )
    return task._click_result(scene, clf, matches, match, message)


def leave_stage_select(
    task: Any,
    image: Any,
    clf: Any,
    scene: Scene,
    message: str,
) -> StepResult:
    """选关页点左下「离开」。中间偏下的是「扫荡」，不点。"""
    match = best_of(task, image, ("association_leave", "stage_leave"))
    matches = _with(list(clf.matches), match)
    if match is None:
        missing = "选关页上没有左下「离开」。不会改点「扫荡」或「下一关卡」。"
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="未找到离开", message=missing),
            status="halt_missing",
            message=missing,
        )
    x, y = task._click_point(match)
    width, height = image.shape[1], image.shape[0]
    sweep_y = int(round(height * 1750 / 1920))
    if x > width * 0.4 or (y >= sweep_y and x > width * 0.3):
        missing = f"离开按钮应在左下，当前命中 ({x}, {y}) 太靠中间。停止，以免点到「扫荡」。"
        return StepResult(
            scene=scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="拒绝扫荡", message=missing),
            status="halt_missing",
            message=missing,
        )
    return task._click_result(scene, clf, matches, match, message)


def talk_portrait(
    task: Any,
    image: Any,
    clf: Any,
    scene: Scene,
    template_id: str | None,
    message: str,
) -> StepResult | None:
    """点 NPC 头像。模板只含脸，不含旁边的三点气泡。"""
    if not template_id:
        return None
    npc = task._require(image, template_id)
    if npc is None:
        return None
    return task._click_result(
        scene,
        clf,
        _with(list(clf.matches), npc),
        npc,
        message,
    )


def skip_story(
    task: Any,
    image: Any,
    clf: Any,
    message: str,
    *,
    ocr_fallback: bool = False,
) -> StepResult:
    """点右上角「跳过剧情」。

    ocr_fallback=True 时，模板对不上再到右上 ROI 用 OCR 读「跳过剧情」补一刀
    （商店对话背景会让模板分数掉到门槛以下）。读不到就当没读到，不低分硬点。
    """
    match = best_of(task, image, ("skip_story", "skip_story_tight"))
    if match is None and ocr_fallback:
        from src.vision.dialog_bar import read_skip_story_button

        match = read_skip_story_button(image)
    matches = _with(list(clf.matches), match)
    if match is None:
        missing = "已识别为剧情对话，但没有匹配到右上角「跳过剧情」。"
        return StepResult(
            scene=Scene.STORY_DIALOG,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(kind="halt", label="未找到跳过剧情", message=missing),
            status="halt_missing",
            message=missing,
        )
    return task._click_result(Scene.STORY_DIALOG, clf, matches, match, message)


def open_quest_scroll(
    task: Any,
    image: Any,
    clf: Any,
    scene: Scene,
    message: str,
) -> StepResult | None:
    """右上卷轴出现绿勾时，点卷轴本体。不点邮件，也不点背包。

    绿勾只说明日志里有已完成的委托，不等于当前这条已经做完；
    所以这里**不改阶段**，阶段由本条自己的对话/跳过流程推进。
    """
    check = task._require(image, "quest_scroll_check")
    scroll = task._require(image, "quest_scroll_done")
    if check is None and scroll is None:
        return None
    target = scroll or check
    assert target is not None
    matches = _with(_with(list(clf.matches), check), scroll)
    return task._click_result(scene, clf, matches, target, message)


def click_quest_title(task: Any, image: Any, clf: Any) -> StepResult | None:
    """点日志里的任务标题。绿色「完成」印章只记录，不点。"""
    row = task._require(image, task.recipe.log_template)
    if row is None:
        return None
    matches = list(clf.matches)
    matches = _with(matches, row)
    matches = _with(matches, task._require(image, "quest_complete_stamp"))
    matches = _with(matches, task._require(image, "quest_complete_text"))
    if task.phase is not Phase.DONE:
        task.phase = Phase.CLAIM
    return task._click_result(
        Scene.QUEST_LOG,
        clf,
        matches,
        row,
        f"先点击任务标题「{task.recipe.name}」打开详情，不要点列表上的绿色「完成」印章。",
    )


def tap_finish(task: Any, image: Any, clf: Any, matches: list[Match]) -> StepResult | None:
    """点详情中下部、奖励图标下面的米色「完成」。不是屏幕最底部。"""
    finish = task._require(image, "quest_finish")
    if finish is None:
        return None
    task.phase = Phase.CLAIM
    return task._click_result(
        Scene.QUEST_DETAIL,
        clf,
        _with(matches, finish),
        finish,
        "在任务详情中下部点「完成」领取奖励，不要点屏幕最底部，也不要点返回箭头。",
    )


def dismiss_loot(
    task: Any,
    image: Any,
    clf: Any,
    *,
    finishes_quest: bool = True,
    message: str | None = None,
) -> StepResult:
    """「获得物品」上点「触摸继续」。

    finishes_quest 为假时只关掉这一页（事件掉落或战斗掉落），不把委托标成已领。
    """
    if finishes_quest:
        task.phase = Phase.CLAIM
        task.loot_claimed = True
    if message is None:
        message = (
            "领取奖励，在「获得物品」上点击「触摸继续」。"
            if finishes_quest
            else "关掉「获得物品」。这一页不是任务结算。"
        )
    touch = task._require(image, "loot_touch")
    matches = _with(list(clf.matches), touch)
    if touch is not None:
        return task._click_result(
            Scene.LOOT_REWARD,
            clf,
            matches,
            touch,
            message,
        )
    height, width = image.shape[:2]
    x, y = width // 2, int(round(height * 1212 / 1920))
    action = PlannedAction(
        kind="click",
        label="触摸继续",
        x=x,
        y=y,
        message=message,
    )
    return StepResult(
        scene=Scene.LOOT_REWARD,
        reason=clf.reason,
        matches=matches,
        action=action,
        status="continue",
        message=action.message,
    )


RANCH_EXIT_MESSAGE = (
    "还在牧场。点右下「出门」离开牧场再继续。"
    "不要点「培育室」「管理」「战阵」「活动」或「大转轮」。"
)
RANCH_EXIT_WAIT_MESSAGE = (
    "已点右下「出门」，等待它从底栏消失后再继续。"
    "不要点「培育室」「管理」或「战阵」。"
)
RANCH_EXIT_TIMEOUT_MESSAGE = (
    "点了右下「出门」之后，等待时限内它仍在底栏，没有离开牧场。"
    "已停止，不会反复点击。不要点「培育室」「管理」或「战阵」。"
)


def _reset_template_cache(task: Any, image: Any) -> None:
    """按当前帧清空模板缓存，避免上一帧的「出门」命中留到动画之后。"""
    task._match_cache = {}
    task._match_cache_image_id = id(image)


def find_ranch_exit(task: Any, image: Any) -> Match | None:
    """牧场底栏同时认到「培育室」和右下「出门」时才返回「出门」。所有任务共用。"""
    exit_match = task._require(image, "ranch_chu_men")
    marker = task._require(image, "ranch_pei_yu_shi")
    if exit_match is None or marker is None:
        return None
    if exit_match.label != "出门" or marker.label != "培育室":
        return None
    x, y = exit_match.box.center
    height, width = image.shape[:2]
    if x < width * 0.5 or y < height * 0.7:
        return None
    return exit_match


def ranch_exit_still_visible(task: Any, image: Any) -> bool:
    """点过「出门」后轮询：底栏仍同时有右下「出门」和「培育室」。"""
    _reset_template_cache(task, image)
    return find_ranch_exit(task, image) is not None


def leave_ranch(task: Any, image: Any, clf: Any, message: str = RANCH_EXIT_MESSAGE) -> StepResult | None:
    """任何时候认出牧场就点右下「出门」。日常、商店、领奖和以后的周常都走这里。

    点过一次后，若「出门」还在，改为等待它消失，不再按 0.45 秒间隔连点。
    时限内一直不消失则停止，并说明原因。
    """
    _reset_template_cache(task, image)
    exit_match = find_ranch_exit(task, image)
    if exit_match is None:
        task._ranch_exit_pending_since = None
        return None
    matches = _with(list(clf.matches), exit_match)
    started = getattr(task, "_ranch_exit_pending_since", None)
    if started is not None:
        if time.monotonic() - started >= config.CONFIRM_TIMEOUT_SEC:
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=matches,
                action=PlannedAction(
                    kind="halt",
                    label="出门未消失",
                    message=RANCH_EXIT_TIMEOUT_MESSAGE,
                ),
                status="halt_missing",
                message=RANCH_EXIT_TIMEOUT_MESSAGE,
            )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=matches,
            action=PlannedAction(
                kind="wait",
                label="等待出门消失",
                message=RANCH_EXIT_WAIT_MESSAGE,
                delay_sec=config.CONFIRM_POLL_SEC,
            ),
            status="continue",
            message=RANCH_EXIT_WAIT_MESSAGE,
        )
    result = task._click_result(clf.scene, clf, matches, exit_match, message)
    if result is not None and result.action is not None:
        result.action.confirm_gone = True
        result.message = result.action.brief()
    task._ranch_exit_pending_since = time.monotonic()
    return result
