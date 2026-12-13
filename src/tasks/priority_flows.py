"""按高 / 中 / 低分档的每日委托步骤。

区域地图上的开头仍走 daily_commission._plan_region_to_place（图谱里的地点）。
这里只接「已经要去哪座城」之后的差别：重进协会、关卡上对话、
3-20 去而复返、9-7 深入而不是 9-7-1。缺裁切就停，不造点击。
"""

from __future__ import annotations

import logging
from dataclasses import replace

from src.tasks.base import PlannedAction, StepResult
from src.tasks.phase import Phase
from src.tasks import grid, navigation, verbs
from src.tasks.locations import LANGREN, NAN_SERAM
from src.tasks.scroll import BAG_ITEM_REGION, ListScroll, cell_signature
from src import config
from src.tasks.stage_flag_pick import (
    collect_flag_candidates,
    make_stage_id_reader,
    pick_stage_flag,
)
from src.vision.live_references import reference_blocks_click
from src.vision.match import find_template
from src.vision.types import Scene

logger = logging.getLogger("myrzx.task.daily_commission")


class _Advance:
    """这一步已经完成，同一帧接着看下一步。"""


ADVANCE = _Advance()

_TALK_STEPS = frozenset(
    {
        "talk_dashu",
        "talk_youth",
        "talk_on_stage",
        "talk_task_npc",
        "city_talk",
        "talk_metaya",
        "talk_hunter",
        "talk_mejita",
        "talk_lilitos_shopkeeper",
    }
)

_SHARED_ASSOCIATION = ("city_turandon_association", "city_association")
_KNOWN_HEADERS = (
    ("association_lilitos_header", "王城莉莉托斯"),
    ("association_turandon_header", "图兰顿沙漠"),
)


def plan_priority(task, image, clf) -> StepResult:
    if task.step_armed:
        task.step_index += 1
        task.step_armed = False
    steps = task.recipe.steps
    if not steps:
        return _halt(task, clf, clf.scene, "没有步骤", f"「{task.recipe.name}」没有写下步骤。")
    for _ in range(8):
        if task.step_index >= len(steps):
            task.step_index = len(steps) - 1
        step = steps[task.step_index]
        if _bag_open(task, image) and step != "check_item":
            closed = close_open_bag(
                task,
                image,
                clf,
                "先关掉背包，再继续当前步骤。不要点格子里的物品。",
            )
            if closed is not None:
                return closed
        if clf.scene is Scene.STORY_DIALOG:
            return _on_story(task, image, clf)
        handler = _HANDLERS.get(step)
        if handler is None:
            return _halt(
                task,
                clf,
                clf.scene,
                "未知步骤",
                f"「{task.recipe.name}」的步骤「{step}」没有对应处理。",
            )
        result = handler(task, image, clf)
        if result is ADVANCE:
            task.step_index += 1
            continue
        return result
    return _halt(task, clf, clf.scene, "步骤空转", f"「{task.recipe.name}」的步骤没有推进，已停止。")


def arm_visible_skip_story(task) -> None:
    """画面上已经有「跳过剧情」时，只推进到当前这次该跳过的步骤。

    不要用 steps.index("skip_story") 跳到配方里第一条跳过：
    接取阶段如果还没点「委托」，那样会直接开始找后面的具体任务。
    只有当前是对话步骤、下一步就是跳过时，才把步骤挪过去。
    """
    steps = getattr(task.recipe, "steps", None)
    if not steps or not getattr(task.recipe, "flow", None):
        return
    if task.step_index < 0 or task.step_index >= len(steps):
        return
    current = steps[task.step_index]
    if current == "skip_story":
        task.step_armed = True
        return
    nxt = task.step_index + 1
    if nxt >= len(steps) or steps[nxt] != "skip_story":
        return
    if current in _TALK_STEPS:
        if task.phase is Phase.ACCEPT:
            # 协会对话已经开始，不能再把阶段留在 ACCEPT，否则导航会重新点协会。
            task.phase = Phase.GO_STAGE
        task.step_index = nxt
        task.step_armed = True
        return
    if current == "battle" and getattr(task, "battle_reward_seen", False):
        # 战后对话在领取战斗奖励之后才出现。若这里不推进，plan() 会先点掉
        # 「跳过剧情」，步骤还停在战斗，随后就会空等。
        task.step_index = nxt
        task.step_armed = True


def _on_story(task, image, clf) -> StepResult:
    steps = task.recipe.steps
    current = steps[task.step_index]
    if current == "skip_in_battle":
        return step_skip_in_battle(task, image, clf)
    if current in _TALK_STEPS:
        nxt = task.step_index + 1
        if nxt < len(steps) and steps[nxt] == "skip_story":
            task.step_index = nxt
            current = "skip_story"
    if current == "skip_story":
        task.step_armed = True
    return verbs.skip_story(
        task,
        image,
        clf,
        "点击右上角「跳过剧情」。不要点对话框里的其他地方。",
    )


def _awaiting(task, template_id: str | None) -> bool:
    return bool(template_id) and template_id in task.recipe.awaiting_crops


def _place_name(task) -> str:
    place = task.recipe.location
    if place is not None:
        return place.name
    return task.recipe.unmapped_place or "目标地点"


def _halt(task, clf, scene, label: str, message: str) -> StepResult:
    return StepResult(
        scene=scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=PlannedAction(kind="halt", label=label, message=message),
        status="halt_missing",
        message=message,
    )


def _wait(task, clf, scene, label: str, message: str, status: str = "skip_unknown") -> StepResult:
    return StepResult(
        scene=scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=PlannedAction(kind="wait", label=label, message=message),
        status=status,
        message=message,
    )


def _association_ids(task) -> tuple[str, ...]:
    place = task.recipe.location
    if place is not None and place.association_templates:
        return place.association_templates
    return _SHARED_ASSOCIATION


def _foreign_association(task, image, clf):
    """走进了另一座已走过的城的协会时，离开，不要在那里接这条委托。"""
    place = task.recipe.location
    own = place.association_header if place is not None else None
    for header_id, city_name in _KNOWN_HEADERS:
        if header_id == own:
            continue
        if task._require(image, header_id) is None:
            continue
        return verbs.leave_room(
            task,
            image,
            clf,
            Scene.ASSOCIATION,
            f"当前是「{city_name}」的协会，不是「{_place_name(task)}」。"
            "点击「离开」回城，再经大地图过去。不会在这里接委托。",
        )
    return None


def _wrong_city(task, image, clf) -> bool:
    """只有高分或读出来的标题明确是另一座城时，才认定走错城。

    不靠刚过线的城市场景。浪人岬城里 city_capital_subtitle 曾经只有 0.756，
    若据此当成王城莉莉托斯，离开协会后就会去点「大地图」。
    """
    place = task.recipe.location
    if place is None:
        return False
    confident = navigation._confident_city_name(task, image)
    return bool(confident and confident != place.name)


def _click_association(task, image, clf):
    if _wrong_city(task, image, clf):
        return task._plan_open_world_map(image, clf, clf.scene)
    match = verbs.best_of(task, image, _association_ids(task))
    if match is not None:
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"进入「{_place_name(task)}」的协会。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到协会",
        f"「{_place_name(task)}」城内没有匹配到「协会」。"
        "这座城的室内路线还没走完，不会猜测建筑坐标。",
    )


def _pending_stage_message(task) -> str:
    label = task.recipe.stage_label or (task.recipe.stage_flag_template or "")
    node = task.recipe.stage_node
    if node == "basic":
        extra = "进关后走「初步探索」，不是深入或完全。"
    elif node == "deep":
        extra = "进关后走「深入探索」，不是初步探索。"
    else:
        extra = "没有写初步、深入或完全，不会默认点初步探索。"
    return (
        f"「{task.recipe.name}」要去打「{label}」，但关卡旗帜裁切还没有。"
        f"{extra}不会改点其他旗帜，也不会点「扫荡」。"
    )



def _card_ready_for_sweep(task, recipe) -> bool:
    """扫城时只能点已经有标题裁切、而且流程已经走查过的卡。"""
    card = recipe.card_template
    if not card or card not in task.by_id:
        return False
    if card in recipe.awaiting_crops:
        return False
    if recipe.flow == "pending":
        return False
    return True


# 同城刷新视角优先去的城：同区域的中间城，别跨大陆。
_REFRESH_VIEW_FIRST = {
    "aglaen": ("bei_seram", "lianhu"),
    "crystia": ("litrile", "nar"),
}


def _refresh_view_place_for(current_id: str):
    """同城刷新视角要去的城：同区域里挑中间的城，不跨区域。"""
    from src.tasks.daily_sweep import MAP_PLACES, _PLACE_BY_ID

    current = _PLACE_BY_ID.get(current_id)
    if current is None or current.region is None:
        return None
    region_id = current.region.id
    for candidate_id in _REFRESH_VIEW_FIRST.get(region_id, ()):
        if candidate_id == current_id:
            continue
        candidate = _PLACE_BY_ID.get(candidate_id)
        if candidate is not None and candidate.region is not None and candidate.region.id == region_id:
            return candidate
    for _chapter, place in MAP_PLACES:
        if (
            place.id != current_id
            and place.region is not None
            and place.region.id == region_id
        ):
            return place
    return None


def scan_board_for_lower_tiers(task, image) -> None:
    """扫城打开委托板时，顺手记下这座城有没有更低档、已勾选的委托。

    只在还没看过这座城时记；没对上目标城的板标题就当不在它的板子上，不记。
    """
    sweep = getattr(task, "sweep", None)
    if sweep is None:
        return
    place_id = getattr(sweep, "place_id", None)
    if not place_id or place_id in sweep.inspected_places:
        return
    place = getattr(sweep, "place", None)
    board_title = getattr(place, "board_title", None)
    if board_title and board_title in task.by_id:
        if verbs.best_of(task, image, (board_title,)) is None:
            return
    spotted: list[str] = []
    for recipe in sweep.lower_tier_recipes_here():
        if not _card_ready_for_sweep(task, recipe):
            continue
        if not recipe.card_template:
            continue
        if verbs.match_commission_card(task, image, recipe.card_template) is not None:
            spotted.append(recipe.quest_id)
    sweep.record_board_scan(place_id, spotted)


def _pick_sweep_card(task, image, clf):
    """扫城时只接当前档、当前城里还没做的卡。有更高等级的也不会在中、低档去点。"""
    sweep = task.sweep
    # 站在这座城的板子前：顺手记下它有没有更低档的勾选委托（每天每城的板是固定的）。
    scan_board_for_lower_tiers(task, image)
    candidates = sweep.candidates_here()
    if not candidates:
        return None
    for recipe in candidates:
        if not _card_ready_for_sweep(task, recipe):
            # 缺裁切或还没走查：跳过这条，不占用次数，继续看本城其他卡。
            sweep.skip(recipe)
            continue
        card = recipe.card_template
        match = verbs.match_commission_card(task, image, card)
        if match is None:
            continue
        changed = task.recipe.quest_id != recipe.quest_id
        task.recipe = recipe
        if changed:
            task._reset_quest_state()
        task.phase = Phase.ACCEPT
        if (
            recipe.required_item_template
            and not recipe.skip_pre_accept_item_check
            and getattr(task, "item_ready", None) is not True
        ):
            return step_check_item(task, image, clf)
        return verbs.accept_listed_card(task, image, clf)
    return None


def _sweep_leave_board(task, image, clf, scene):
    if task.sweep is not None:
        for leftover in list(task.sweep.candidates_here()):
            task.sweep.skip(leftover)
    closed = verbs.close_with_back(
        task,
        image,
        clf,
        scene,
        "这一档在这座城里已经没有还能认出的委托。用右上返回关掉列表，换下一站。"
        "不要点屏幕底部「离开」。",
    )
    if closed is not None:
        task.sweep_move_next = True
        return closed
    return _wait(task, clf, scene, "等待返回", "这一页还没有返回箭头。先等下一帧，不点别的。")


def _finish_sweep_quest(task, clf):
    sweep = task.sweep
    sweep.mark_done(task.recipe)
    done_name = task.recipe.name
    cap = config.DAILY_COMMISSION_CAP
    if sweep.cap_reached():
        task.phase = Phase.DONE
        message = (
            f"「{done_name}」已做完，今天的 {cap} 次每日委托已经满了。"
            "先不点「完成」。六次都做完后用 --live --claim 一起领。"
        )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=PlannedAction(kind="halt", label="先不领奖", message=message),
            status="done",
            message=message,
        )
    same_city = bool(sweep.candidates_here())
    if not sweep.candidates_here():
        if not sweep.advance_place_or_tier():
            task.phase = Phase.DONE
            message = (
                f"「{done_name}」已做完。高、中、低三档都看过了，共做了 {sweep.completed} 次。"
                "先不点「完成」。可用 --live --claim 一起领。"
            )
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(kind="halt", label="先不领奖", message=message),
                status="done",
                message=message,
            )
        task.sweep_advance = True
    if same_city:
        # 同城还有下一条：先去同区域另一座城「探险」再「回程」，把地区图视角刷回默认。
        refresh_place = _refresh_view_place_for(sweep.place_id)
        if refresh_place is not None:
            task.refresh_view_place = refresh_place
            task.refresh_view_explored = False
    task.recipe = sweep.travel_recipe()
    task.phase = Phase.ACCEPT
    task._reset_quest_state()
    place = task.recipe.location.name if task.recipe.location is not None else "下一站"
    message = (
        f"「{done_name}」已做完，先不领奖（{sweep.completed}/{cap}）。"
        f"接着看{sweep.tier.zh_name}级：去「{place}」的「{task.recipe.name}」。"
    )
    return _wait(task, clf, clf.scene, "下一条委托", message, status="continue")


def step_pending(task, image, clf):
    return _halt(
        task,
        clf,
        clf.scene,
        "流程还没走查",
        f"「{task.recipe.name}」是{task.recipe.tier.zh_name}级委托，流程还没实机走查。"
        "不会编造点击，也不会点「扫荡」。",
    )


# 安全上限。约 75 行只是观察到的数量，停不停看物品区有没有还在变。
BAG_SWIPE_CAP = 120


def reset_item_check(task) -> None:
    task.item_ready = None
    task.bag_swipes = 0
    task.bag_tab_ready = False
    task.bag_scroll = None


def _bag_scroll(task) -> ListScroll:
    scroll = getattr(task, "bag_scroll", None)
    if scroll is None:
        scroll = ListScroll(region=BAG_ITEM_REGION, max_swipes=BAG_SWIPE_CAP)
        task.bag_scroll = scroll
    return scroll


def _bag_precise(task, image, box):
    x1, y1, x2, y2 = box
    region = image[y1:y2, x1:x2]
    cells = cell_signature(region)
    anchor = None
    item_id = getattr(task.recipe, "required_item_template", None)
    if item_id:
        found = task._require(image, item_id)
        if found is not None:
            cx, cy = found.box.center
            if x1 <= cx < x2 and y1 <= cy < y2:
                anchor = (cy // 8, cx // 8)
    if cells is None and anchor is None:
        return None
    return (anchor, cells)


def _bag_open(task, image) -> bool:
    return task._require(image, "ui_bag_title") is not None


def close_open_bag(task, image, clf, message: str | None = None) -> StepResult | None:
    """背包还开着时先用右上返回关上，不要点格子里的物品，也不要点任务卷轴。"""
    if not _bag_open(task, image):
        return None
    text = message or "先关掉背包，不要点格子里的物品。"
    back = task._require(image, "ui_bag_back")
    if back is None:
        back = task._require(image, "quest_detail_back")
    if back is not None:
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [back],
            back,
            text,
            delay_sec=config.CLOSE_ANIMATION_SEC,
        )
    return _wait(
        task,
        clf,
        clf.scene,
        "等待关闭背包",
        "背包还开着，但没认到返回箭头。先等下一帧，不点物品。",
    )


def _item_name(task) -> str:
    return task.recipe.required_item_name or "所需物品"


# 背包一格大约 180 像素。一次只滑一行，避免可见的物品被整页划走。
BAG_ROW_SWIPE_PX = 180


def _swipe_bag(task, image, clf, message: str) -> StepResult:
    height, width = image.shape[:2]
    # 只在道具格子上滑，避开顶上的分页和返回。
    x = width // 2
    row = int(round(BAG_ROW_SWIPE_PX * height / 1920))
    y1 = int(height * 0.72)
    y2 = y1 - row
    action = PlannedAction(
        kind="swipe",
        label="下翻背包",
        x=x,
        y=y1,
        x2=x,
        y2=y2,
        message=message,
        delay_sec=0.6,
    )
    return StepResult(
        scene=clf.scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=action,
        status="continue",
        message=action.brief(),
    )



def _with_bag_scan(task, message: str) -> str:
    report = getattr(task, "bag_scan_report", None)
    if report:
        return f"背包识别：{report}。{message}"
    return message


def _skip_missing_item(task, image, clf) -> StepResult:
    name = task.recipe.name
    item = _item_name(task)
    scene = clf.scene
    if scene in {Scene.COMMISSION_LIST, Scene.QUEST_DETAIL}:
        closed = verbs.close_with_back(
            task,
            image,
            clf,
            scene,
            _with_bag_scan(task, f"背包里没有「{item}」，不接取「{name}」。用右上返回关掉列表。不要点屏幕底部「离开」。"),
        )
        if closed is not None:
            return closed
    if task.auto_sweep and task.sweep is not None:
        skipped = name
        task.sweep.skip(task.recipe)
        if task.sweep.candidates_here():
            task.recipe = task.sweep.travel_recipe()
            task.phase = Phase.ACCEPT
            task._reset_quest_state()
            return _wait(
                task,
                clf,
                scene,
                "跳过缺物品的委托",
                _with_bag_scan(
                    task,
                    f"背包里没有「{item}」，不接取「{skipped}」，也不占用每日次数。"
                    f"接着看本城的「{task.recipe.name}」。",
                ),
                status="continue",
            )
        if not task.sweep.advance_place_or_tier():
            task.phase = Phase.DONE
            message = _with_bag_scan(
                task,
                f"背包里没有「{item}」，不接取「{skipped}」。"
                f"高、中、低三档都看过了，共做了 {task.sweep.completed} 次。"
                "先不点「完成」。可用 --live --claim 一起领。",
            )
            return StepResult(
                scene=scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(kind="halt", label="扫城结束", message=message),
                status="done",
                message=message,
            )
        task.recipe = task.sweep.travel_recipe()
        task.phase = Phase.ACCEPT
        task._reset_quest_state()
        place = task.recipe.location.name if task.recipe.location is not None else "下一站"
        return _wait(
            task,
            clf,
            scene,
            "跳过缺物品的委托",
            _with_bag_scan(
                task,
                f"背包里没有「{item}」，不接取「{skipped}」，也不占用每日次数。"
                f"接着看{task.sweep.tier.zh_name}级：去「{place}」的「{task.recipe.name}」。",
            ),
            status="continue",
        )
    return _halt(
        task,
        clf,
        scene,
        "没有所需物品",
        _with_bag_scan(task, f"背包里没有「{item}」，不接取「{name}」。这条单跑到此结束，不会占用每日次数。"),
    )



def _scan_bag_item(task, image, template_ids: tuple[str, ...]):
    """检查背包物品时，低于阈值的最高分也记下来，好让日志看得出这一帧有没有识别。"""
    parts: list[str] = []
    best = None
    for template_id in template_ids:
        spec = task.by_id.get(template_id)
        if spec is None:
            parts.append(f"{template_id}缺少模板")
            continue
        threshold = spec.threshold if spec.threshold is not None else config.MATCH_THRESHOLD
        peeked = find_template(image, spec, threshold=0.0, ocr=None)
        label = spec.label or template_id
        if peeked is None:
            parts.append(f"「{label}」没有匹配结果")
            continue
        x, y = peeked.box.center
        hit = peeked.score >= threshold
        parts.append(
            f"「{label}」最高分{peeked.score:.3f}@尺度{peeked.scale:.2f}"
            f"位置({int(x)},{int(y)})（阈值{threshold:.2f}）"
            + ("，已过阈值" if hit else "，未过阈值")
        )
        if hit and (best is None or peeked.score > best.score):
            best = peeked
    return best, "；".join(parts) if parts else "没有可识别的物品模板"


def step_check_item(task, image, clf):
    """接取前先开背包「道具」页，确认有所需物品才继续；没有就不接。"""
    item_id = task.recipe.required_item_template
    if not item_id:
        return ADVANCE
    item = _item_name(task)
    name = task.recipe.name

    if getattr(task, "item_ready", None) is not None:
        if _bag_open(task, image):
            if task.item_ready:
                text = (
                    f"背包里有「{item}」，关上背包后再接取「{name}」。不要点这件物品。"
                )
            else:
                text = (
                    f"翻完「道具」页也没有「{item}」，关上背包，不接取「{name}」。"
                    "不要点格子里的物品。"
                )
            closed = close_open_bag(task, image, clf, text)
            if closed is not None:
                return closed
        if task.item_ready:
            return ADVANCE
        return _skip_missing_item(task, image, clf)

    if not _bag_open(task, image):
        icon = task._require(image, "ui_bag_icon")
        if icon is None:
            return _wait(
                task,
                clf,
                clf.scene,
                "等待打开背包",
                f"还没看到背包入口，先等下一帧。打开后查看是否有「{item}」。"
                "不要点任务卷轴或邮件。",
            )
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [icon],
            icon,
            f"打开背包，查看是否有「{item}」。有才接取「{name}」，没有就不接。"
            "不要点右侧任务卷轴或邮件。",
            delay_sec=config.CLOSE_ANIMATION_SEC,
        )

    if not getattr(task, "bag_tab_ready", False):
        task.bag_tab_ready = True
        tab = task._require(image, "ui_bag_tab_items")
        if tab is not None:
            return task._click_result(
                clf.scene,
                clf,
                list(clf.matches) + [tab],
                tab,
                f"点「道具」页，再找「{item}」。不要点格子里的物品。",
            )
        back = task._require(image, "ui_bag_back")
        if back is not None:
            x = back.box.x + back.box.w // 2 - 20
            y = back.box.y + back.box.h + 80
            action = PlannedAction(
                kind="click",
                label="道具",
                x=int(x),
                y=int(y),
                message=f"点「道具」页，再找「{item}」。不要点格子里的物品。",
            )
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches) + [back],
                action=action,
                status="continue",
                message=action.brief(),
            )
        return _wait(
            task,
            clf,
            clf.scene,
            "等待道具页",
            f"背包已打开，但还没认到「道具」页。先等下一帧，不点物品。",
        )

    # 果汁同时用背包裁切和商店清单图标。无论有没有过阈值，都把识别分数写进日志。
    ids = (item_id, "shop_item_juice") if item_id == "item_suspicious_juice" else (item_id,)
    found, report = _scan_bag_item(task, image, ids)
    task.bag_scan_report = report
    logger.info("背包识别：%s", report)
    if found is not None:
        task.item_ready = True
        closed = close_open_bag(
            task,
            image,
            clf,
            f"背包识别：{report}。背包里有「{item}」，关上背包后再接取「{name}」。不要点这件物品。",
        )
        if closed is not None:
            return closed
        return ADVANCE

    scroll = _bag_scroll(task)
    decision = scroll.observe(image, precise=lambda frame, box: _bag_precise(task, frame, box))
    task.bag_swipes = scroll.swipes
    if decision in {"swipe", "inconclusive"}:
        note = (
            "这一帧物品区认不稳，不把它当成已经到底。"
            if decision == "inconclusive"
            else "物品区还在变化。"
        )
        return _swipe_bag(
            task,
            image,
            clf,
            f"在「道具」页往下翻，找「{item}」。识别：{report}。{note}"
            f"第 {task.bag_swipes}/{BAG_SWIPE_CAP} 次。不要点格子里的物品。",
        )
    if decision == "cap":
        task.item_ready = False
        closed = close_open_bag(
            task,
            image,
            clf,
            f"背包识别：{report}。背包滑到安全次数，还不能确认已经到底，先停下。"
            f"没有确认「{item}」，不接取「{name}」。不要点格子里的物品。",
        )
        if closed is not None:
            return closed
        return _halt(
            task,
            clf,
            clf.scene,
            "背包没有滑到底",
            f"背包识别：{report}。背包滑到安全次数，还不能确认已经到底。"
            f"不把这一帧当成没有「{item}」，也不接取「{name}」。",
        )

    task.item_ready = False
    task.bag_scan_report = report
    closed = close_open_bag(
        task,
        image,
        clf,
        f"背包识别：{report}。「道具」页已经滑到底，没有「{item}」，关上背包，不接取「{name}」。不要点格子里的物品。",
    )
    if closed is not None:
        return closed
    return _skip_missing_item(task, image, clf)


def step_accept_board(task, image, clf):


    if task.phase is not Phase.ACCEPT:
        return ADVANCE
    if task.recipe.unmapped_place and clf.scene is Scene.UNKNOWN:
        return _halt(
            task,
            clf,
            clf.scene,
            "区域不在地图册",
            f"「{task.recipe.name}」在「{task.recipe.unmapped_place}」。"
            "这片区域还不在地图册里，不会编造坐标。",
        )
    card = task.recipe.card_template
    scene = clf.scene
    sweeping = bool(getattr(task, "auto_sweep", False) and getattr(task, "sweep", None) is not None)
    if scene is Scene.COMMISSION_LIST and sweeping:
        picked = _pick_sweep_card(task, image, clf)
        if picked is not None:
            return picked
        # 这一档在这座城已经没有还能认出来的卡，关列表，换下一站。
        return _sweep_leave_board(task, image, clf, scene)
    if _awaiting(task, card) and scene is Scene.COMMISSION_LIST:
        return _halt(
            task,
            clf,
            scene,
            "标题裁切还没有",
            f"「{task.recipe.name}」的标题裁切还没有，不会在委托板上改点别的卡。",
        )
    if scene is Scene.COMMISSION_LIST:
        card = task.recipe.card_template
        if card and card in task.by_id and verbs.match_commission_card(task, image, card) is not None:
            return verbs.accept_listed_card(task, image, clf)
        # 列表里没有这张卡，当作已经接过：关列表，再按后续步骤离开、重进、对话。
        task.phase = Phase.GO_STAGE
        return ADVANCE
    if scene is Scene.QUEST_DETAIL:
        return task._plan_quest_detail(image, clf)
    foreign = _foreign_association(task, image, clf)
    if foreign is not None:
        return foreign
    # 协会室内必须先点右下「委托」打开面板，才能认卡片。
    # 缺标题裁切、或这一页被判成 UNKNOWN（利特利尔等城的「委托」木牌
    # 可能不是场景标记）时，也不能跳过这一步直接去认委托板。
    # 若已确认走进了另一座城的协会，上面已经离开，不会在这里点「委托」。
    board = verbs.best_of(
        task,
        image,
        ("association_commission", "association_commission_turandon"),
    )
    if board is not None:
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [board],
            board,
            "打开协会右下角的委托中心。",
        )
    if scene is Scene.UNKNOWN and card in task.by_id:
        match = task._require(image, card)
        if match is not None:
            return task._click_result(
                scene,
                clf,
                list(clf.matches) + [match],
                match,
                f"打开委托「{task.recipe.name}」的任务详情。",
            )
    if scene is Scene.ASSOCIATION or navigation._in_target_association_room(task, image):
        # 「委托」已经在上面找过。走进了目标协会却对不上木牌，就停，不要改去认委托板。
        return _halt(
            task,
            clf,
            scene,
            "未找到委托",
            f"「{_place_name(task)}」的协会里没有匹配到「委托」。"
            "城内路线还没走完，不会猜测木牌的位置。",
        )
    if scene in {Scene.CITY_LILITOS, Scene.CITY_TURANDON}:
        return _click_association(task, image, clf)
    if scene is Scene.UNKNOWN:
        match = verbs.best_of(task, image, _association_ids(task))
        if match is not None and navigation.city_is_target(task, image, clf):
            return task._click_result(
                scene,
                clf,
                list(clf.matches) + [match],
                match,
                f"进入「{_place_name(task)}」的协会。",
            )
        if match is not None:
            return _halt(
                task,
                clf,
                scene,
                "不能凭协会认城",
                f"看到共用建筑「协会」，但左上角标题不能确认是「{_place_name(task)}」。"
                "不会把别的城当成王城莉莉托斯，也不会点进去。",
            )
        board = verbs.best_of(
            task,
            image,
            ("association_commission", "association_commission_turandon"),
        )
        if board is not None:
            return task._click_result(
                scene,
                clf,
                list(clf.matches) + [board],
                board,
                "打开协会右下角的委托中心。",
            )
        return _halt(
            task,
            clf,
            scene,
            "城内路线未走查",
            f"还不能在这一页接「{task.recipe.name}」。"
            f"「{_place_name(task)}」的城内路线尚未走查，共用的「协会」和「委托」也对不上。"
            "不会猜测点击。",
        )
    return _halt(
        task,
        clf,
        scene,
        "还不能接取",
        f"当前画面还不能接「{task.recipe.name}」。不会猜测点击。",
    )


def step_leave_association(task, image, clf):
    scene = clf.scene
    if scene in {Scene.QUEST_DETAIL, Scene.COMMISSION_LIST}:
        closed = verbs.close_with_back(
            task,
            image,
            clf,
            scene,
            "用卡片右上返回关闭这一页，等动画。不要点屏幕底部「离开」。",
        )
        if closed is not None:
            return closed
        return _wait(task, clf, scene, "等待返回", "这一页还没有返回箭头。先等下一帧，不点别的。")
    if scene is Scene.ASSOCIATION or task._require(image, "association_leave") is not None:
        # 利特利尔等城的协会大厅没有协会标题，整帧会被判成 UNKNOWN；
        # 只要「离开」还高于门槛，就照样点，不要空等大地图。
        return verbs.leave_room(
            task,
            image,
            clf,
            scene,
            "从协会「离开」，回到城内。",
        )
    if scene in {
        Scene.CITY_LILITOS,
        Scene.CITY_TURANDON,
        Scene.WORLD_MAP,
        Scene.REGION_CRYSTIA,
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    }:
        return ADVANCE
    # 莉安湖等城还没有专属场景名，但「协会」「大地图」已经在城里。
    if navigation.in_city(task, image) or navigation.city_is_target(task, image, clf):
        return ADVANCE
    if navigation.find_city_world_map(task, image) is not None:
        return ADVANCE
    if navigation.recognize_region(task, image) is not None:
        return ADVANCE
    return _wait(task, clf, scene, "等待离开协会", "还在离开协会的过渡画面，先等下一帧。")


def step_reenter_association(task, image, clf):
    if clf.scene is Scene.ASSOCIATION:
        foreign = _foreign_association(task, image, clf)
        if foreign is not None:
            return foreign
        return ADVANCE
    if _wrong_city(task, image, clf):
        return task._plan_open_world_map(image, clf, clf.scene, here=clf.scene.zh_name)
    if not navigation.city_is_target(task, image, clf):
        if verbs.best_of(task, image, _association_ids(task)) is not None:
            return _halt(
                task,
                clf,
                clf.scene,
                "不能凭协会认城",
                f"要重新进入「{_place_name(task)}」的协会，但左上角标题对不上这座城。"
                "不会因为看到共用的「协会」就点进去。",
            )
    match = verbs.best_of(task, image, _association_ids(task))
    if match is not None:
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "再次进入协会，去找「协会大叔」。点的是协会入口，不是气泡。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未能重进协会",
        f"要重新进入「{_place_name(task)}」的协会，但没有匹配到「协会」。"
        "城内路线还没走完，不会猜测建筑坐标。",
    )


def _talk_templates(task) -> tuple[str, ...]:
    ids: list[str] = []
    for template_id in (task.recipe.npc_template, *task.recipe.npc_templates):
        if not template_id or template_id in ids:
            continue
        if _awaiting(task, template_id) or template_id not in task.by_id:
            continue
        ids.append(template_id)
    return tuple(ids)


def step_talk_dashu(task, image, clf):
    match = verbs.best_of(task, image, _talk_templates(task))
    if match is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击「协会大叔」的脸。不要点旁边的三点气泡，也不要点名字牌。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到协会大叔",
        "协会里没有匹配到「协会大叔」的脸。不会点对话气泡，也不会改点「委托」。",
    )


def step_talk_youth(task, image, clf):
    # 处理毒桶在 2-9 选关页、奇怪的魔物在 3-20，都是「青年 / 年轻的小哥」。
    match = verbs.best_of(task, image, ("npc_qingnian_29", "npc_qingnian"))
    if match is not None:
        task.step_armed = True
        where = task.recipe.stage_label or "关卡页"
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"在 {where} 点击「青年 / 年轻的小哥」的脸，不要点气泡，"
            "也不要点「进入」或「扫荡」。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到青年",
        f"在「{task.recipe.name}」要对话的关卡页上没有匹配到「青年」的脸。"
        "不会点对话气泡，也不会点「进入」或「扫荡」。",
    )


def step_talk_on_stage(task, image, clf):
    npc = task.recipe.npc_template
    where = task.recipe.stage_label or "关卡页"
    if _awaiting(task, npc) or not npc or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "关卡 NPC 裁切还没有",
            f"「{task.recipe.name}」要在关卡 {where} 上点任务 NPC 的脸，这张裁切还没有。"
            "人在关卡上，不在协会里。不会点「协会大叔」，也不会猜一张脸，"
            "也不要点「进入」或「扫荡」。",
        )
    match = task._require(image, npc)
    if match is not None:
        task.step_armed = True
        task._talk_prev_sig = None
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"在 {where} 点击任务 NPC 的脸，不要点气泡，也不要点「进入」或「扫荡」。",
        )
    # 刚点进关卡页时 NPC 有一次性的缩放，先等画面稳定再认脸，别一帧认不到就判失败。
    current = navigation._map_signature(image)
    previous = getattr(task, "_talk_prev_sig", None)
    if previous is None or current is None or navigation._map_moved(previous, current):
        task._talk_prev_sig = current
        return _wait(
            task,
            clf,
            clf.scene,
            "等画面稳定",
            "刚进关卡页 NPC 还在缩放，等画面稳定再认脸。",
        )
    task._talk_prev_sig = None
    return _halt(
        task,
        clf,
        clf.scene,
        f"未找到 {where} 的 NPC",
        f"已在关卡页，但没有匹配到「{task.recipe.name}」的任务 NPC。"
        "不会点协会大叔，也不会猜一张脸，也不要点「进入」或「扫荡」。",
    )


def step_talk_task_npc(task, image, clf):
    npc = task.recipe.npc_template
    if _awaiting(task, npc) or not npc or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "任务 NPC 裁切还没有",
            f"「{task.recipe.name}」的任务 NPC 脸部裁切还没有。"
            "不会点「小孩」或其他人的脸，也不会编造坐标。",
        )
    match = task._require(image, npc)
    if match is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"点击「{task.recipe.name}」任务 NPC 的脸，不要点气泡。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到任务 NPC",
        f"没有匹配到「{task.recipe.name}」的任务 NPC。不会改点别人的脸。",
    )


_LET_THEM_REST_FACE_ID = "npc_let_them_rest"
_LET_THEM_REST_BUBBLE_ID = "quest_bubble_let_them_rest"
_LET_THEM_REST_NAME_ID = "name_let_them_rest"


def _is_let_them_rest(task) -> bool:
    recipe = getattr(task, "recipe", None)
    if recipe is None:
        return False
    return getattr(recipe, "quest_id", None) == "let_them_rest" or recipe.name == "请让他们安息"


def _bubble_right_of_face(face, bubble) -> bool:
    """城里这张三点气泡在头像右侧，和脸大致同一高度。"""
    if bubble.box.center[0] <= face.box.center[0]:
        return False
    if bubble.box.x < face.box.x2 - 40:
        return False
    if bubble.box.x - face.box.x2 > 80:
        return False
    if bubble.box.y2 < face.box.y or bubble.box.y > face.box.y2:
        return False
    return True


def _name_below_face(face, name) -> bool:
    """名字牌「冒险者 / 年轻的冒险者」就在头像正下方。"""
    if name.box.y < face.box.y2 - 20:
        return False
    if name.box.y - face.box.y2 > 40:
        return False
    if name.box.x2 < face.box.x + 40:
        return False
    if name.box.x > face.box.x2 + 40:
        return False
    return True


def _step_let_them_rest_city_talk(task, image, clf):
    """请让他们安息：头像对上就点。对话气泡和名字牌只是辅助，对不上也可以点。不点气泡和名字牌。"""
    npc = _LET_THEM_REST_FACE_ID
    if _awaiting(task, npc) or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "城内头像裁切还没有",
            "「请让他们安息」的城里头像裁切还没有，不会编造一张脸去点。",
        )
    face = task._require(image, npc)
    if face is None:
        return _wait(
            task,
            clf,
            clf.scene,
            "等待城内头像",
            "这帧没有匹配到「请让他们安息」的城内头像。"
            "不会改点别人的脸，也不会点气泡或名字牌。",
        )
    extras = []
    seen = []
    bubble = None
    name = None
    if _LET_THEM_REST_BUBBLE_ID in task.by_id:
        bubble = task._require(image, _LET_THEM_REST_BUBBLE_ID)
    if _LET_THEM_REST_NAME_ID in task.by_id:
        name = task._require(image, _LET_THEM_REST_NAME_ID)
    if bubble is not None and _bubble_right_of_face(face, bubble):
        extras.append(bubble)
        seen.append("对话气泡")
    if name is not None and _name_below_face(face, name):
        extras.append(name)
        seen.append("「冒险者 / 年轻的冒险者」名字牌")
    if seen:
        message = (
            "已看到旁边的"
            + "和".join(seen)
            + "作为辅助。点击头像，不要点气泡，也不要点名字牌。"
        )
    else:
        message = "点击城里左下角这个人的头像，不要点旁边的气泡，也不要点名字牌。"
    task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [face] + extras,
        face,
        message,
    )


def step_city_talk(task, image, clf):
    """城内对话：头像对上就点。请让他们安息可用气泡和名字牌辅助，对不上也不挡点击。"""
    if _is_let_them_rest(task):
        return _step_let_them_rest_city_talk(task, image, clf)
    npc = task.recipe.npc_template or ""
    if _awaiting(task, npc) or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "城内头像裁切还没有",
            f"「{task.recipe.name}」的城内头像裁切还没有，不会编造一张脸去点。",
        )
    match = task._require(image, npc)
    if match is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击城内协会门口这个人的脸，不要点旁边的气泡，也不要点「紧急」角标。",
        )
    return _wait(
        task,
        clf,
        clf.scene,
        "等待城内头像",
        f"这帧没有匹配到「{task.recipe.name}」的城内头像。"
        "不会改点别人的脸，也不会因为没有另一张实拍就停。",
    )


def step_skip_story(task, image, clf):
    match = verbs.best_of(task, image, ("skip_story", "skip_story_tight"))
    if match is not None or clf.scene is Scene.STORY_DIALOG:
        task.step_armed = True
        return verbs.skip_story(
            task,
            image,
            clf,
            "点击右上角「跳过剧情」。",
        )
    steps = task.recipe.steps
    nxt = task.step_index + 1
    if nxt < len(steps) and steps[nxt] == "leave_shop" and _in_shop(task, image):
        # 对话已经结束，商店界面还在，不必空等「跳过剧情」。
        return ADVANCE
    if nxt < len(steps) and steps[nxt] == "battle" and clf.scene in {
        Scene.BATTLE,
        Scene.VICTORY,
        Scene.LOOT_REWARD,
    }:
        # 第二次对话后战斗可能已经开始，不必再空等「跳过剧情」。
        return ADVANCE
    return _wait(
        task,
        clf,
        clf.scene,
        "等待剧情",
        "还没看到右上「跳过剧情」。先等对话框，不点别的。",
    )


def step_explore(task, image, clf):
    if clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    }:
        return ADVANCE
    region_marks = ["stage_flag_3_20", "stage_node_3_20", "stage_flag_3_23", "stage_return"]
    flag = task.recipe.stage_flag_template
    if flag:
        region_marks.append(flag)
    if verbs.best_of(task, image, tuple(region_marks)) is not None:
        # 已经在地区图上（例如北赛拉姆、浪人岬地区），不必再点城里的「探险」。
        return ADVANCE
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "stage_leave", "stage_return")) is not None:
        # 已经在选关页或地区图，不必再点城里的「探险」。
        flag = task.recipe.stage_flag_template
        if flag and flag in task.by_id and task._require(image, flag) is not None:
            return ADVANCE
        if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter")) is not None:
            return ADVANCE
    if _wrong_city(task, image, clf):
        return task._plan_open_world_map(image, clf, clf.scene, here=clf.scene.zh_name)
    name = navigation.confirmed_city_name(task, image, clf)
    place = task.recipe.location
    if name and place and name != place.name:
        return task._plan_open_world_map(image, clf, clf.scene, here=name)
    match = verbs.best_of(task, image, ("city_explore_label", "city_explore"))
    # 标题认不出来（name 为 None）不能当成走错城。刚离开浪人岬协会时
    # 常常没有高分招牌，但城里已有「协会 / 大地图 / 探险」，应点「探险」。
    if (
        match is not None
        and place is not None
        and name
        and name != place.name
        and place.city_scene is not clf.scene
    ):
        return _halt(
            task,
            clf,
            clf.scene,
            "认不出当前城市",
            f"要在「{_place_name(task)}」点「探险」，但左上角标题认不出这座城。"
            "不会把别的城的「探险」当成目标。",
        )
    if match is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"从「{_place_name(task)}」城内右下稍微按住「探险」进入地区。不点「扫荡」。避免点太短进不去。",
            hold_ms=navigation.REGION_HOLD_MS,
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到探险",
        f"「{_place_name(task)}」城内没有匹配到「探险」。不会猜测按钮位置，也不会点「扫荡」。",
    )


_REGION_PAN_MAX = 24
_REGION_PAN_ORDER = ("east", "south", "west", "north")


def _region_map_markers(task) -> tuple[str, ...]:
    ids = ["stage_return", "stage_flag_3_20", "stage_node_3_20", "stage_flag_3_23"]
    flag = task.recipe.stage_flag_template
    if flag and flag not in ids:
        ids.append(flag)
    return tuple(ids)


def _on_region_map(task, image) -> bool:
    return verbs.best_of(task, image, _region_map_markers(task)) is not None


def _pan_region_for_flag(task, image, clf) -> StepResult:
    """地区图上还看不到目标旗帜时换方向平移，直到看见再点，不猜坐标。"""
    label = task.recipe.stage_label or "目标关卡"
    place = _place_name(task)
    key = f"region-flag:{task.recipe.quest_id}:{label}"
    navigation._arm_pan(task, key)
    if task.map_swipes >= _REGION_PAN_MAX:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到关卡",
            f"在「{place}」地区图上平移了 {_REGION_PAN_MAX} 次，还是没有匹配到「{label}」。"
            "不会改点其他旗帜，也不会编造坐标，不会点「扫荡」。",
        )
    direction = _REGION_PAN_ORDER[task.map_swipes % len(_REGION_PAN_ORDER)]
    task.map_swipes += 1
    action = navigation._swipe(image, direction)
    side = {"east": "东侧", "south": "南边", "west": "西侧", "north": "北边"}[direction]
    action = PlannedAction(
        kind="swipe",
        label=action.label,
        x=action.x,
        y=action.y,
        x2=action.x2,
        y2=action.y2,
        message=(
            f"「{place}」地区图上还看不到「{label}」。先往{side}平移，"
            "直到看见旗帜再点。不要点旁边的对话气泡，也不要点「扫荡」，"
            f"更不要按固定坐标猜点。第 {task.map_swipes}/{_REGION_PAN_MAX} 次滑动。"
        ),
    )
    return StepResult(
        scene=clf.scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=action,
        status="continue",
        message=action.message,
    )


def step_fight_stage(task, image, clf):
    flag = task.recipe.stage_flag_template
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter")) is not None:
        return ADVANCE
    if _awaiting(task, flag) or not flag or flag not in task.by_id:
        return _halt(task, clf, clf.scene, "关卡裁切还没有", _pending_stage_message(task))
    match = task._require(image, flag)
    if match is not None:
        task.map_swipes = 0
        task._pan_key = None
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"点击关卡「{task.recipe.stage_label}」的旗帜和编号，不要点旁边的气泡，也不要点「扫荡」。",
        )
    if _on_region_map(task, image):
        return _pan_region_for_flag(task, image, clf)
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到关卡",
        f"没有匹配到「{task.recipe.stage_label}」，而且现在也不像在地区图上。"
        "不会改点其他旗帜，也不会点「扫荡」。",
    )


def step_enter_basic_starts_battle(task, image, clf):
    """讨伐食人花：在 2-20 选关页点「初步探索」的星星，战斗自己开始。不要点「进入」。"""
    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD, Scene.STORY_DIALOG}:
        return ADVANCE
    node = "stage_2_20_basic"
    if _awaiting(task, node) or node not in task.by_id:
        return _halt(
            task,
            clf,
            scene,
            "初步探索裁切还没有",
            "「讨伐食人花」要在 2-20 点「初步探索」的星星才能开打。"
            "这张裁切还没有。不会点「进入」或「扫荡」，也不会只点四个字。",
        )
    match = task._require(image, node)
    if match is not None:
        task.step_armed = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击 2-20「初步探索」的星星（2-20-1）。不要只点「初步探索」四个字，"
            "也不要点岛上的气泡、「进入」或「扫荡」。点星星后战斗会自己开始。",
        )
    return _halt(
        task,
        clf,
        scene,
        "未找到初步探索",
        "已在 2-20 选关页，但没有匹配到「初步探索」的星星。"
        "不会点「进入」或「扫荡」，也不会改点深入或完全探索。",
    )


def _click_node(task, image, clf, template_id: str, message: str, *, arm: bool):
    if template_id not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "节点裁切还没有",
            f"「{template_id}」还没有裁切，不会编造点击。",
        )
    match = task._require(image, template_id)
    if match is None:
        return None
    if arm:
        task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match],
        match,
        message,
    )


def _click_first(task, image, clf, template_ids: tuple[str, ...], message: str, *, arm: bool):
    available = tuple(template_id for template_id in template_ids if template_id in task.by_id)
    if not available:
        missing = "、".join(template_ids)
        return _halt(
            task,
            clf,
            clf.scene,
            "节点裁切还没有",
            f"「{missing}」还没有裁切，不会编造点击。",
        )
    match = verbs.best_of(task, image, available)
    if match is None:
        return None
    if arm:
        task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match],
        match,
        message,
    )


def step_leave_stage(task, image, clf):
    """选关页点左下「离开」回到地区图。不要点「进入」「扫荡」或「下关卡」。"""
    on_select = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "stage_leave")) is not None
    on_region = clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    } or verbs.best_of(
        task,
        image,
        ("stage_flag_3_20", "stage_node_3_20", "stage_flag_3_23", "stage_return"),
    ) is not None
    if on_region and not on_select:
        return ADVANCE
    if on_select:
        result = verbs.leave_stage_select(
            task,
            image,
            clf,
            clf.scene,
            "点左下「离开」回到地区图。不要点「进入」「扫荡」或「下关卡」。",
        )
        if result.action is not None and result.action.kind == "click":
            task.step_armed = True
        return result
    return _wait(
        task,
        clf,
        clf.scene,
        "等待离开选关",
        "还没回到地区图，也还没看到左下「离开」。先等下一帧，不点「扫荡」。",
    )


_BEISA_SWIPE_CAP = 20


def _reset_beisa_search(task) -> None:
    task._beisa_phase = "up"
    task._beisa_prev = None
    task._beisa_swipes = 0


def _on_beisa_region_map(task, image, clf) -> bool:
    if clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    }:
        return True
    return _on_region_map(task, image)


_THREE_20_IDS = ("stage_flag_3_20", "stage_node_3_20")
_QUEST_BUBBLE_IDS = ("quest_bubble_map", "quest_bubble")
_CITY_ONLY_BUBBLE_IDS = frozenset({"quest_bubble_let_them_rest"})


def _quest_bubble_template_ids(task) -> tuple[str, ...]:
    by_id = getattr(task, "by_id", {}) or {}
    return tuple(
        template_id
        for template_id in by_id
        if str(template_id).startswith("quest_bubble") and template_id not in _CITY_ONLY_BUBBLE_IDS
    )


# 对话圈一般在旗帜右侧，稍靠左或略重叠也算旁边。
# 只有靠得够近时，才把稍低的旗帜分当成 3-20。
_BUBBLE_HELP_SCORE = 0.70
_BUBBLE_MIN_DX = -120
_BUBBLE_MAX_DX = 280
_BUBBLE_MAX_DY = 220


def _find_quest_bubbles(task, image) -> list:
    found = []
    seen = set()
    # 已有的带气泡模板都继续用；城里专用的 quest_bubble_let_them_rest 不进共用名单。
    for template_id in _quest_bubble_template_ids(task):
        if template_id not in task.by_id:
            continue
        match = task._require(image, template_id)
        if match is None:
            continue
        key = (int(match.box.x), int(match.box.y))
        if key in seen:
            continue
        seen.add(key)
        found.append(match)
    return found



def _near_quest_bubble(match, bubble) -> bool:
    mx, my = match.box.center
    bx, by = bubble.box.center
    # 气泡多在旗帜右侧；贴在旗左边一点点时，中心差也会超过 40 像素。
    return _BUBBLE_MIN_DX <= (bx - mx) <= _BUBBLE_MAX_DX and abs(by - my) <= _BUBBLE_MAX_DY

def _live_stage_id_reader(task):
    reader = getattr(task, "_stage_id_reader", None)
    if reader is None:
        reader = make_stage_id_reader()
        task._stage_id_reader = reader
    return reader


def _pick_live_stage_flag(
    task, image, target_stage_id: str, own_template_id: str, *, reader=None
):
    """编号和旁边的任务对话圈都要对才点。夹具里没气泡的画面按规则不点，继续找。

    reader 不传时用共用的编号读取；5-A2 这类「编号在旗子正下方」的画面
    可以传一个把框底放宽的读取器。
    """
    bubbles = _find_quest_bubbles(task, image)
    if not bubbles:
        return None
    candidates = collect_flag_candidates(image, task.by_id, own_template_id)
    picked = pick_stage_flag(
        image,
        candidates,
        bubbles,
        target_stage_id,
        reader=reader if reader is not None else _live_stage_id_reader(task),
        is_near=_near_quest_bubble,
    )
    if picked is None:
        return None
    flag = replace(picked.flag, label=target_stage_id)
    blocked, why = reference_blocks_click(image, target_stage_id)
    if blocked:
        logger.info("实机对照夹具拦住点击：%s", why)
        return None
    return replace(picked, flag=flag)



def _click_3_20_near_bubble(task, image, clf, message: str):
    """旗帜没直接过阈值时，用旁边的任务对话圈辅助确认 3-20。只点旗帜，不点气泡。"""
    bubbles = _find_quest_bubbles(task, image)
    if not bubbles:
        return None
    best = None
    for template_id in _THREE_20_IDS:
        spec = task.by_id.get(template_id)
        if spec is None:
            continue
        match = find_template(image, spec, threshold=0.0, ocr=getattr(task, "ocr", None))
        if match is None:
            continue
        if best is None or match.score > best.score:
            best = match
    if best is None or best.score < _BUBBLE_HELP_SCORE:
        return None
    if not any(_near_quest_bubble(best, bubble) for bubble in bubbles):
        return None
    task.step_armed = True
    helped = (
        f"{message} 旗帜分 {best.score:.3f}，已用旁边的任务对话圈确认是 3-20。"
        "只点旗帜，不点对话圈。"
    )
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [best] + bubbles,
        best,
        helped,
    )


def _click_3_20(task, image, clf, message: str):
    clicked = _click_first(
        task,
        image,
        clf,
        _THREE_20_IDS,
        message,
        arm=True,
    )
    if clicked is not None:
        return clicked
    return _click_3_20_near_bubble(task, image, clf, message)


def _search_3_20_corner(task, image, clf, *, click_message: str, halt_reason: str) -> StepResult:
    """北赛拉姆地区找 3-20：先把北边拉到上沿，再把东边拉到右沿。看见旗帜再点，不猜坐标。"""
    clicked = _click_3_20(task, image, clf, click_message)
    if clicked is not None:
        _reset_beisa_search(task)
        return clicked
    if not _on_beisa_region_map(task, image, clf):
        return _halt(
            task,
            clf,
            clf.scene,
            halt_reason,
            "还不像在北赛拉姆地区图上，也没有匹配到 3-20。"
            "不会改点 3-23 或其他旗帜，也不会编造坐标。",
        )

    phase = getattr(task, "_beisa_phase", "up")
    if phase == "look":
        return _halt(
            task,
            clf,
            clf.scene,
            halt_reason,
            "已到达北赛拉姆地区右上角，仍然没有看到 3-20，已停止。"
            "不会改点 3-23 或其他旗帜，也不会编造坐标。",
        )

    signature = navigation._map_signature(image)
    previous = getattr(task, "_beisa_prev", None)
    swipes = int(getattr(task, "_beisa_swipes", 0))
    if signature is None:
        if swipes >= _BEISA_SWIPE_CAP:
            return _halt(
                task,
                clf,
                clf.scene,
                halt_reason,
                "寻找 3-20 时没法判断地区图有没有移动，已停止。"
                "不会改点 3-23 或其他旗帜，也不会编造坐标。",
            )
        task._beisa_swipes = swipes + 1
        action = _beisa_3_20_swipe(image, phase, task._beisa_swipes)
        action.message = "这一帧没法判断地区图有没有移动，不把它当成边界。" + action.message
        return _swipe_step(clf, action)

    moved = None if previous is None else navigation._map_moved(previous, signature)
    task._beisa_prev = signature
    if previous is not None and moved is False:
        if phase == "up":
            task._beisa_phase = "right"
            task._beisa_swipes = 1
            action = _beisa_3_20_swipe(image, "right", 1)
            action.message = (
                "地图已经到上边界（画面不再移动）。3-20 在右上角，"
                "接下来只把右边拉进画面（手指左滑），直到右边界。不再上下滑动。"
            )
            return _swipe_step(clf, action)
        task._beisa_phase = "look"
        return _halt(
            task,
            clf,
            clf.scene,
            halt_reason,
            "已到达北赛拉姆地区右上角，仍然没有看到 3-20，已停止。"
            "不会改点 3-23 或其他旗帜，也不会编造坐标。",
        )

    if swipes >= _BEISA_SWIPE_CAP:
        side = "上" if phase == "up" else "右"
        return _halt(
            task,
            clf,
            clf.scene,
            halt_reason,
            f"向{side}滑动已经达到安全次数，仍不能确认地图的{side}边界，已停止。"
            "不会改点 3-23 或其他旗帜，也不会编造坐标。",
        )
    task._beisa_swipes = swipes + 1
    action = _beisa_3_20_swipe(image, phase, task._beisa_swipes)
    return _swipe_step(clf, action)


def _beisa_3_20_swipe(image, phase: str, index: int) -> PlannedAction:
    if phase == "right":
        action = navigation._swipe(image, "east")
        action.message = (
            "已经到了地图上沿。3-20 在北赛拉姆地区右上角，接下来只把右边拉进画面（手指左滑），"
            f"直到右边界。第 {index} 次。不要再上下滑动，也不要点 3-23 或其他旗帜。"
        )
        return action
    action = navigation._swipe(image, "north")
    action.message = (
        "3-20 在北赛拉姆地区右上角。先把北边拉进画面（手指下滑），直到地图到达上边界。"
        "这一帧地图还在移动，继续向北，不同时左右滑动。"
        f"第 {index} 次向北。不要改点 3-23 或其他旗帜。"
    )
    return action


def _swipe_step(clf, action: PlannedAction) -> StepResult:
    return StepResult(
        scene=clf.scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=action,
        status="continue",
        message=action.message,
    )


def step_enter_3_20(task, image, clf):
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter")) is not None:
        return ADVANCE
    return _search_3_20_corner(
        task,
        image,
        clf,
        click_message="点击关卡 3-20 的旗帜（爪印旗、三星和「3-20」）。不要点旁边的对话气泡，也不要改点 3-23。",
        halt_reason="未找到 3-20",
    )


def step_return_3_20(task, image, clf):
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter")) is not None:
        return ADVANCE
    return _search_3_20_corner(
        task,
        image,
        clf,
        click_message="打完 3-23-2 后回到 3-20，再和青年对话交任务。点击 3-20 的旗帜，不要点气泡。",
        halt_reason="未能回到 3-20",
    )


def _enter_3_23_2(task, image, clf):
    chosen = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
    template_id = chosen.template_id if chosen is not None else "stage_enter_gold"
    entered = verbs.press_stage_enter(
        task,
        image,
        clf,
        clf.scene,
        template_id,
        "「深入探索」已选中。点中下部金色「进入」（约 y=1600）。不要点更下面的「扫荡」。",
    )
    if entered.action is not None and entered.action.kind == "click":
        task.step_armed = True
    return entered


def step_fight_3_23_2(task, image, clf):
    """3-23 深入探索：先点旗帜，再点星星选中节点，然后点「进入」。点星星不会自己开打。"""
    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD, Scene.STORY_DIALOG}:
        return ADVANCE
    on_select = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "stage_leave")) is not None
    if on_select:
        if task.node_selected:
            return _enter_3_23_2(task, image, clf)
        deep = "stage_3_23_deep"
        if deep not in task.by_id:
            return _halt(
                task,
                clf,
                scene,
                "深入探索裁切还没有",
                "「奇怪的魔物」要在 3-23 点「深入探索」的星星选中节点，再点「进入」。"
                "这张裁切还没有。不会只点四个字，也不会点树上的气泡或「扫荡」。",
            )
        match = task._require(image, deep)
        if match is None:
            return _halt(
                task,
                clf,
                scene,
                "未找到深入探索",
                "已在 3-23 选关页，但没有匹配到「深入探索」的星星。"
                "不要只点「深入探索」四个字，也不要点树上的气泡、「进入」或「扫荡」。",
            )
        task.node_selected = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击 3-23「深入探索」的星星（3-23-2）。这只会选中节点，不会自己开打。"
            "不要只点「深入探索」四个字，也不要点树上的气泡。选中后再点「进入」，不要点「扫荡」。",
        )
    flag = "stage_flag_3_23"
    if flag not in task.by_id:
        return _halt(
            task,
            clf,
            scene,
            "3-23 裁切还没有",
            "要去打 3-23-2（深入探索）。3-23 的旗帜裁切还没有。"
            "不会再点 3-20，也不会编造坐标，不会点「扫荡」。",
        )
    match = task._require(image, flag)
    if match is not None:
        task.node_selected = False
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "在北赛拉姆地区点击 3-23 的旗帜和编号。不要点 3-20，也不要点「扫荡」。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到 3-23",
        "没有匹配到 3-23。不会改点 3-20，也不会点「扫荡」。",
    )


# 7-5：找旗沿用北赛拉姆 3-20 已实机走通的做法（每帧重新认旗、旗帜分不够时用旁边的
# 任务对话圈辅助、按画面是否还在移动判断到边、只点旗帜不点气泡）。7-5 在地图中下，
# 只需要把右边拉进画面（手指左滑），所以只有一段，不先上下滑。
# 7-5-1 的星星。stage_2_20_basic 是讨伐食人花已实机用过的「初步探索」星星，作备用。
_SEVEN_5_BASIC_IDS = ("stage_node_basic", "stage_2_20_basic")
_SEVEN_5_SWIPE_CAP = 10
# 5-A7 只读编号文字：点击点定在编号中心正上方这么多像素（星星底座）。
_STAGE_ID_STAR_LIFT = 80
# 5-A7 只在地区图中段这一块里认字（1200 高），不整屏 OCR。
_STAGE_PATCH_TOP = 420
_STAGE_PATCH_BOTTOM = 1500
# 编号文字的匹配分散到多低都当有效，太低才是误读。
_STAGE_ID_TEXT_MIN_SCORE = 0.5


def _reset_7_5_search(task) -> None:
    task._nar75_prev = None
    task._nar75_swipes = 0


def _search_7_5(task, image, clf) -> StepResult:
    msg = (
        "在纳尔本地区点击 7-5 的旗帜和编号（爪印旗、星星和「7-5」）。"
        "不要点旁边的对话气泡，也不要点「扫荡」。"
    )
    flag_id = task.recipe.stage_flag_template or "stage_flag_2_11"
    picked = _pick_stage_by_bubble_then_id(task, image, flag_id, "7-5")
    if picked is not None:
        # 和 3-23 一样：点旗帜后进选关页，这一步还要接着选「初步探索」。
        match = picked.flag
        task.node_selected = False
        _reset_7_5_search(task)
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match] + list(picked.bubbles),
            match,
            f"{msg}{picked.reason}，旗帜分 {match.score:.3f}。"
            "只点旗帜，不点对话圈，也不要点其他旗子或「扫荡」。",
        )
    if not _on_beisa_region_map(task, image, clf):
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 7-5",
            "要去打 7-5-1（初步探索），但现在不像在纳尔本地区图上，也没有匹配到 7-5。"
            "不会改点其他旗帜，也不会编造坐标，不会点「扫荡」。",
        )
    signature = navigation._map_signature(image)
    previous = getattr(task, "_nar75_prev", None)
    swipes = int(getattr(task, "_nar75_swipes", 0))
    if signature is not None:
        moved = None if previous is None else navigation._map_moved(previous, signature)
        task._nar75_prev = signature
        if previous is not None and moved is False:
            return _halt(
                task,
                clf,
                clf.scene,
                "未找到 7-5",
                f"已经把纳尔本地区往右拉了 {swipes} 次，画面不再移动，仍然没有看到 7-5（7-5-1），"
                "已停止。不会改点其他旗帜，也不会编造坐标，不会点「扫荡」，不会点「初步探索」以外的节点。",
            )
    if swipes >= _SEVEN_5_SWIPE_CAP:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 7-5",
            f"向右拉了 {swipes} 次已经达到安全次数，仍然没有看到 7-5（7-5-1），已停止。"
            "不会继续无限滑动，也不会编造坐标，不会点「扫荡」，不会改点「初步探索」以外的节点。",
        )
    task._nar75_swipes = swipes + 1
    action = navigation._swipe(image, "east")
    action.message = (
        ("这一帧没法判断地区图有没有移动，不把它当成边界。" if signature is None else "")
        + "7-5 在纳尔本地区中下，还看不到。把右边拉进画面（手指左滑，屏幕内容往右），"
        f"滑完先找旗帜再点。第 {task._nar75_swipes} 次。不要点气泡或其他旗帜，也不要点「扫荡」。"
    )
    return _swipe_step(clf, action)


def step_fight_7_5_1(task, image, clf):
    """7-5-1：点 7-5 旗帜，再点「初步探索」的星星。

    点星星有两种已见过的结果：讨伐食人花那样直接开打；或 3-23-2 那样只是选中，
    还要点「进入」。两种都处理，绝不点「扫荡」。
    """
    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD, Scene.STORY_DIALOG}:
        return ADVANCE
    flag_id = task.recipe.stage_flag_template or "stage_flag_2_11"
    missing = [flag_id] if (_awaiting(task, flag_id) or flag_id not in task.by_id) else []
    if missing:
        return _halt(
            task,
            clf,
            scene,
            "7-5 裁切还没有",
            "「阻碍道路的家伙」要打纳尔本 7-5-1（初步探索）。"
            f"「{'、'.join(missing)}」裁切还没有。不会编造点击，也不会点「扫荡」。",
        )
    on_select = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "stage_leave")) is not None
    if on_select:
        if task.node_selected:
            chosen = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
            if chosen is None:
                return _wait(
                    task,
                    clf,
                    scene,
                    "等待开打或进入",
                    "已点过 7-5-1「初步探索」的星星。若直接开打就等战斗；"
                    "若出现「进入」再点「进入」。不要点「扫荡」。",
                )
            entered = verbs.press_stage_enter(
                task,
                image,
                clf,
                scene,
                chosen.template_id,
                "7-5「初步探索」已选中。点「进入」开战（7-5-1）。不要点更下面的「扫荡」。",
            )
            if entered.action is not None and entered.action.kind == "click":
                task.step_armed = True
            return entered
        node = verbs.best_of(task, image, _SEVEN_5_BASIC_IDS)
        if node is None:
            return _halt(
                task,
                clf,
                scene,
                "未找到初步探索",
                "已在 7-5 选关页，但没有匹配到「初步探索」的星星（7-5-1）。"
                "不会改点深入或完全探索，也不会点气泡、「进入」或「扫荡」。",
            )
        task.node_selected = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [node],
            node,
            "点击 7-5「初步探索」的星星（7-5-1）。若直接开打就进入战斗；若只是选中，再点「进入」。"
            "不要只点四个字，也不要点岛上的气泡或「扫荡」。",
        )
    if task.node_selected:
        # 点了星星后的过场帧：可能马上开打，不要回头再找旗帜。
        return _wait(
            task,
            clf,
            scene,
            "等待开打或进入",
            "已点过 7-5-1「初步探索」的星星，等战斗开始或「进入」出现。不要点「扫荡」。",
        )
    return _search_7_5(task, image, clf)


def step_fight_8_b4_basic(task, image, clf):
    if _awaiting(task, "stage_flag_8_b4") or "stage_flag_8_b4" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "8-B4 裁切还没有",
            "「受困的同伴」要清利特利尔大区 8-B4 的初步探索，不是深入或完全。"
            "关卡裁切还没有。不会编造点击，也不会点「扫荡」。",
        )
    return step_fight_stage(task, image, clf)


def step_fight_9_7_deep(task, image, clf):
    """9-7 的深入探索。不走「热情」的冒险者那条 9-7-1 初步探索。"""
    title = task._require(image, "stage_9_7_title") if "stage_9_7_title" in task.by_id else None
    on_stage = title is not None or clf.scene is Scene.STAGE_9_7
    if on_stage:
        if title is None:
            return _halt(
                task,
                clf,
                clf.scene,
                "不是 9-7",
                "这不是巡逻走廊 9-7。不会在这里点「进入」或「扫荡」。",
            )
        if task.node_selected:
            entered = verbs.press_stage_enter(
                task,
                image,
                clf,
                Scene.STAGE_9_7,
                "stage_enter_gold",
                "9-7 的「深入探索」已点过。点金色「进入」。"
                "不要点「初步探索」（那是 9-7-1），也不要点「扫荡」。",
            )
            if entered.action is not None and entered.action.kind == "click":
                task.step_armed = True
            return entered
        deep = task._require(image, "stage_node_deep") if "stage_node_deep" in task.by_id else None
        if deep is None:
            return _halt(
                task,
                clf,
                Scene.STAGE_9_7,
                "未找到深入探索",
                "9-7 上没有匹配到「深入探索」。不会改点左侧「初步探索」"
                "（那是 9-7-1，「热情」的冒险者），也不会点「扫荡」。",
            )
        center_x = deep.box.center[0]
        if center_x < image.shape[1] * 0.38:
            return _halt(
                task,
                clf,
                Scene.STAGE_9_7,
                "深入探索位置不对",
                "匹配到的「深入探索」太靠左，像是初步探索那一档。"
                "不会点它，也不会点「扫荡」。",
            )
        task.node_selected = True
        return task._click_result(
            Scene.STAGE_9_7,
            clf,
            list(clf.matches) + [deep],
            deep,
            "点击 9-7 的「深入探索」。不要点「初步探索」，也不要点「扫荡」。",
        )
    flag = task._require(image, "stage_flag_9_7") if "stage_flag_9_7" in task.by_id else None
    if flag is not None:
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [flag],
            flag,
            "在图兰顿沙漠地区点击 9-7。这条委托进深入探索，不是 9-7-1 初步探索。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到 9-7",
        "要去打 9-7 深入探索，但没有匹配到 9-7。不会改点其他旗帜，也不会点「扫荡」。",
    )


def step_battle(task, image, clf):
    scene = clf.scene
    if scene is Scene.BATTLE:
        return task._plan_battle(image, clf)
    if scene is Scene.VICTORY:
        task.battle_reward_seen = True
        # 这里不能置 step_armed：胜利页之后往往还有「获得物品」和战后剧情，
        # 提前切步会跳到 leave_stage，把「获得物品」晾在那儿。
        if not task.victory_counted:
            task.fights_done += 1
            task.victory_counted = True
        return task._plan_victory(image, clf)
    if scene is Scene.STAGE_EVENT:
        return verbs.confirm_dialog(
            task,
            image,
            clf,
            "stage_event_ok",
            "这是关卡事件，不把这一页当成战斗胜利。点「确定」，不要点「扫荡」。",
            Scene.STAGE_EVENT,
        )
    if scene is Scene.LOOT_REWARD:
        task.battle_reward_seen = True
        return verbs.dismiss_loot(
            task,
            image,
            clf,
            finishes_quest=False,
            message="领取战斗奖励，在「获得物品」上点击「触摸继续」。委托奖励还没到领取那一步。",
        )
    steps = task.recipe.steps
    nxt = task.step_index + 1
    if (
        nxt < len(steps)
        and steps[nxt] == "skip_story"
        and getattr(task, "battle_reward_seen", False)
        and (
            scene is Scene.STORY_DIALOG
            or verbs.best_of(task, image, ("skip_story", "skip_story_tight")) is not None
        )
    ):
        # 对话出现在战斗胜利并领取战斗奖励之后，这时才交给下一步去点「跳过剧情」。
        # 看见胜利或领奖页时不能提前点跳过。
        return ADVANCE
    required = getattr(task.recipe, "fights_required", 1) or 1
    fights_done = getattr(task, "fights_done", 0)
    back_on_stage = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "stage_leave")) is not None
    if required > 1 and fights_done < required and back_on_stage:
        # 要打多次（例如 5-A7-3 打三次）：每打完一次游戏会把选中重置回「初步探索」，
        # 所以每次点「进入」前都要先看箭头是不是还在「完全探索」上方。
        enter = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
        if enter is not None:
            if getattr(task.recipe, "stage_node", None) == "full":
                from src.tasks.sweep_2_11_3 import (
                    _FULL_NODE_STAR_LIFT,
                    _arrow_above,
                    match_full_node,
                )

                full = match_full_node(task.by_id.get("stage_node_full"), image)
                arrow = task._require(image, "stage_node_selected_arrow")
                if full is None:
                    return _wait(
                        task,
                        clf,
                        scene,
                        "等确认完全探索",
                        f"这一条要打 {required} 次，现在 {fights_done}/{required}。"
                        "这一帧没认出「完全探索」节点，先等一帧再确认选中态，不盲点「进入」。",
                    )
                if not _arrow_above(arrow, full):
                    # 选中被重置回初步探索：先点完全探索的星星，这一帧不点进入。
                    x, y = full.box.center[0], max(0, full.box.y - _FULL_NODE_STAR_LIFT)
                    action = PlannedAction(
                        kind="click",
                        label=full.label,
                        x=x,
                        y=y,
                        match=full,
                        message=(
                            f"这一条要打 {required} 次，现在 {fights_done}/{required}。"
                            "打完一次后箭头回到了「初步探索」，先点「完全探索」的星星（文字上方）"
                            "把选中切回去；下一帧箭头到它上方再点「进入」。不要点「扫荡」。"
                        ),
                    )
                    return StepResult(
                        scene=scene,
                        reason=clf.reason,
                        matches=list(clf.matches) + [full],
                        action=action,
                        status="continue",
                        message=action.brief(),
                    )
            task.victory_counted = False
            task.phase = Phase.IN_BATTLE
            return verbs.press_stage_enter(
                task,
                image,
                clf,
                scene,
                enter.template_id,
                f"这一条要打 {required} 次，现在 {fights_done}/{required}。"
                "箭头已在「完全探索」上，直接点「进入」。不要点「扫荡」，也不要改点别的探索。",
            )
    if fights_done >= required and back_on_stage:
        rest = task.recipe.steps[task.step_index + 1 :]
        if any(step != "claim" for step in rest):
            # 例如「奇怪的魔物」打完还要离开、回 3-20 交任务，不能在这里结束。
            return ADVANCE
        return _finish_without_claim(task, clf)
    if task.phase is Phase.IN_BATTLE and not back_on_stage:
        # 开场横幅没了之后画面常是 UNKNOWN，继续等「战斗胜利」，不要当未知页或大地图。
        return task._plan_battle(image, clf)
    return _wait(
        task,
        clf,
        scene,
        "等待战斗",
        "战斗还没结束。先等下一帧，不点「扫荡」，也不要点「完成」。",
        status="waiting_battle" if (scene is Scene.BATTLE or task.phase is Phase.IN_BATTLE) else "skip_unknown",
    )


def _finish_without_claim(task, clf):
    if getattr(task, "auto_sweep", False) and getattr(task, "sweep", None) is not None:
        return _finish_sweep_quest(task, clf)
    task.phase = Phase.DONE
    message = verbs.work_done_without_claim_message(task.recipe.name)
    return StepResult(
        scene=clf.scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=PlannedAction(
            kind="halt",
            label="先不领奖",
            message=message,
        ),
        status="done",
        message=message,
    )


def step_claim(task, image, clf):
    # 单条委托跑完先不点「完成」。六次都做完后用 --claim 一起领。
    if clf.scene is Scene.LOOT_REWARD:
        return verbs.dismiss_loot(
            task,
            image,
            clf,
            finishes_quest=False,
            message="领取战斗奖励，在「获得物品」上点击「触摸继续」，然后收工。不点「完成」。",
        )
    return _finish_without_claim(task, clf)



_SHOP_MARKERS = ("shop_leave", "shop_tab_gold", "shop_buy", "shop_buy_disabled")
_CITY_MARKERS = (
    "city_explore_label",
    "city_explore",
    "city_association",
    "city_world_map",
    "city_world_map_text",
    "city_world_map_text_alt",
)
# 浪人岬 5-A2：只整行横滑一次；点之前要求「旗号 + 气泡」都对上。
_A2_BUBBLE = "quest_bubble_5_a2"
_A2_MAX_SWIPES = 1
_A2_SWIPE_FROM = (9, 10)   # （行, 列）= y=9 那一行，最右列
_A2_SWIPE_TO = (9, 1)      # 同一行，第 1 列
_A2_ID_EXTRA = 20          # 读 5-A2 编号时把候选框底部多留的像素（编号在旗子正下方）


def _in_shop(task, image) -> bool:
    return verbs.best_of(task, image, _SHOP_MARKERS) is not None


def _in_city_map(task, image) -> bool:
    return verbs.best_of(task, image, _CITY_MARKERS) is not None


def step_enter_shop(task, image, clf):
    """浪人岬城里点「商店」建筑。不要点右上背包，也不要点商品。"""
    if _in_shop(task, image):
        return ADVANCE
    if _wrong_city(task, image, clf):
        return task._plan_open_world_map(image, clf, clf.scene, here=clf.scene.zh_name)
    name = navigation.confirmed_city_name(task, image, clf)
    place = task.recipe.location
    if name and place and name != place.name:
        return task._plan_open_world_map(image, clf, clf.scene, here=name)
    if "city_shop" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "商店裁切还没有",
            f"「{task.recipe.name}」要在「{_place_name(task)}」城里点「商店」，"
            "但这块招牌的模板还没有。不会改点右上背包，也不会猜建筑坐标。",
        )
    match = task._require(image, "city_shop")
    if match is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"在「{_place_name(task)}」城里点击「商店」建筑，进入后再和老板娘对话。"
            "不要点右上背包，也不要点「购买」。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到商店",
        f"「{_place_name(task)}」城里没有匹配到「商店」建筑。"
        "不会改点右上背包，也不会猜测建筑坐标。",
    )


def step_talk_metaya(task, image, clf):
    """商店里点老板娘梅塔娅的头像，不点气泡，也不点商品。"""
    if clf.scene is Scene.STORY_DIALOG or verbs.best_of(task, image, ("skip_story", "skip_story_tight")):
        return ADVANCE
    npc = task.recipe.npc_template or "npc_metaya"
    if _awaiting(task, npc) or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "梅塔娅裁切还没有",
            "要在商店里点老板娘「梅塔娅」的头像，这张裁切还没有。"
            "不会点旁边的对话气泡，也不会点「购买」或任何商品。",
        )
    match = task._require(image, npc)
    if match is not None:
        task.step_armed = True
        task._talk_prev_sig = None
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击商店老板娘「梅塔娅」的头像，不要点旁边的对话气泡，"
            "也不要点「购买」或任何商品。",
        )
    if _in_shop(task, image):
        # 刚进商店老板娘有一次性的缩放：等画面稳定再认脸，别一帧认不到就判失败。
        current = navigation._map_signature(image)
        previous = getattr(task, "_talk_prev_sig", None)
        if previous is None or current is None or navigation._map_moved(previous, current):
            task._talk_prev_sig = current
            return _wait(
                task,
                clf,
                clf.scene,
                "等画面稳定",
                "刚进商店老板娘还在缩放，等画面稳定再认脸。",
            )
        task._talk_prev_sig = None
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到梅塔娅",
            "已经在商店里，画面也稳定了，但没有匹配到「梅塔娅」的头像。"
            "不会点对话气泡，也不会点「购买」。",
        )
    # 点完「商店」到画面切进店里有一两帧延迟，别在这一帧判失败。
    task._talk_prev_sig = None
    return _wait(
        task,
        clf,
        clf.scene,
        "等进商店",
        "刚点了「商店」，画面还没切进去，等下一帧再找老板娘。",
    )


def step_leave_shop(task, image, clf):
    """对话结束后点商店左下「离开」回城。不要点「购买」。"""
    if _in_city_map(task, image) and not _in_shop(task, image):
        return ADVANCE
    if "shop_leave" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "商店离开裁切还没有",
            "对话完了，要点商店左下「离开」回城，但这块按钮的模板还没有。"
            "不会改点协会或选关的「离开」，也不会点「购买」。",
        )
    leave = task._require(image, "shop_leave")
    if leave is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [leave],
            leave,
            "对话完了。点商店左下「离开」回到城里。不要点「购买」。",
        )
    return _wait(
        task,
        clf,
        clf.scene,
        "等待离开商店",
        "还没回到城里，也还没看到商店左下「离开」。先等下一帧，不点「购买」。",
    )


def _a2_stage_id_reader(task):
    """5-A2 的编号印在旗子正下方，候选框常把字切掉一截：读之前把框底多留一点。

    只影响 5-A2 这条；其它关卡仍用共用读取器，读法不变。
    """
    from src.vision.stage_id import read_stage_id_from_match

    def _read(image_bgr, match):
        taller = replace(match, box=replace(match.box, h=match.box.h + _A2_ID_EXTRA))
        return read_stage_id_from_match(image_bgr, taller).stage_id

    return _read


def _a2_neighbours_on_right(task, image) -> tuple[bool, str]:
    """5-5 / 恶骸之狱 落在画面右半边时，5-A2 才是在左边画面外，值得横滑一次。"""
    width = image.shape[1]
    seen: list[str] = []
    for template_id, label in (("stage_flag_5_5", "5-5"), ("langren_evil_prison", "恶骸之狱")):
        if template_id not in task.by_id:
            continue
        match = task._require(image, template_id)
        if match is not None and match.box.center[0] >= width / 2:
            seen.append(label)
    if seen:
        return True, "、".join(seen) + "在画面右半边"
    return False, "5-5 和恶骸之狱都不在画面右半边"


_A2_PEAKS = 8              # 旗帜模板不设阈值，取分数最高的几个位置当候选
_A2_BUBBLE_REACH_X = 200   # 气泡找的范围：旗框右边再多留的像素
_A2_BUBBLE_REACH_Y = 80    # 气泡找的范围：旗框上边再多留的像素


def _a2_flag_peaks(task, image, flag_id):
    """旗帜模板在整屏上分数最高的几个位置（不设阈值），只用来定位去哪里读编号。"""
    import cv2
    from src.vision.types import Box

    best = find_template(image, task.by_id[flag_id], threshold=0.0, ocr=None)
    if best is None:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    tmpl = cv2.cvtColor(task.by_id[flag_id].image_bgr, cv2.COLOR_BGR2GRAY)
    tw = max(8, int(round(tmpl.shape[1] * best.scale / 2)))
    th = max(8, int(round(tmpl.shape[0] * best.scale / 2)))
    if tw >= half.shape[1] or th >= half.shape[0]:
        return [best]
    result = cv2.matchTemplate(
        half, cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED
    )
    peaks = []
    for _ in range(_A2_PEAKS):
        _lo, score, _lo_loc, loc = cv2.minMaxLoc(result)
        x, y = loc
        peaks.append(
            replace(best, box=Box(x * 2, y * 2, tw * 2, th * 2), score=float(score))
        )
        result[max(0, y - th // 2) : y + th // 2 + 1, max(0, x - tw // 2) : x + tw // 2 + 1] = -1.0
    return peaks


def _pick_a2_by_id_and_bubble(task, image, flag_id):
    """5-A2：读到编号「5-A2」，且旗旁边有任务气泡（按形状找），才算找到。

    旗帜模板只给候选位置，分数不挡任何事；读编号不用等气泡。
    """
    from src.tasks.stage_flag_pick import StageFlagPick
    from src.vision.bubble_shape import find_bubble_shapes
    from src.vision.types import Box, Match

    reader = _a2_stage_id_reader(task)
    for peak in _a2_flag_peaks(task, image, flag_id):
        if reader(image, peak) != "5-A2":
            continue
        box = peak.box
        roi = Box(
            box.x,
            max(0, box.y - _A2_BUBBLE_REACH_Y),
            box.w + _A2_BUBBLE_REACH_X,
            int(box.h * 0.6) + _A2_BUBBLE_REACH_Y,
        )
        bubbles = []
        for bubble_box in find_bubble_shapes(image, roi):
            cx, cy = bubble_box.center
            if cx >= box.x + box.w * 0.3 and cy <= box.y + box.h * 0.6:
                bubbles.append(
                    Match(
                        template_id="quest_bubble_shape",
                        label="任务气泡",
                        scene=None,
                        role="bubble",
                        box=bubble_box,
                        score=1.0,
                        scale=1.0,
                    )
                )
        if not bubbles:
            continue
        return StageFlagPick(
            flag=replace(peak, label="5-A2"),
            stage_id="5-A2",
            bubbles=tuple(bubbles),
            reason="读到编号 5-A2，旁边有任务气泡",
        )
    return None


def step_fight_5_a2(task, image, clf):
    """在浪人岬地区图上找 5-A2：共用找点（编号 + 旁边的任务对话圈）。

    找到就点，不划。找不到就直接整行横滑一次，划完再找，还找不到就停。
    """
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter")) is not None:
        return ADVANCE
    flag = task.recipe.stage_flag_template or "stage_flag_5_a2"
    if _awaiting(task, flag) or flag not in task.by_id:
        return _halt(task, clf, clf.scene, "关卡裁切还没有", _pending_stage_message(task))
    if getattr(task, "_a2_search_started", False) is not True:
        # 进入这一步时清零一次；之后不再清，免得「划完又清」变成连划。
        task.map_swipes = 0
        task._a2_search_started = True

    picked = _pick_a2_by_id_and_bubble(task, image, flag)
    if picked is not None:
        match = picked.flag
        task.map_swipes = 0
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match] + list(picked.bubbles),
            match,
            "点击关卡「5-A2」的旗帜和编号。"
            f"{picked.reason}，旗帜分 {match.score:.3f}。"
            "只点旗帜，不点旁边的对话气泡，不要点 5-A1、5-A3、5-A4、5-A5 或其他旗帜，也不要点「扫荡」。",
        )

    if _on_region_map(task, image):
        if getattr(task, "map_swipes", 0) >= _A2_MAX_SWIPES:
            return _halt(
                task,
                clf,
                clf.scene,
                "未找到 5-A2",
                "在浪人岬地区图上已经整行横滑过一次，画面里仍然没有「5-A2 旗帜 + 旁边的任务对话圈」。"
                "不再继续滑，也不会改点其他旗帜，不会点「扫荡」。",
            )
        task.map_swipes = getattr(task, "map_swipes", 0) + 1
        action = grid.grid_swipe(
            _A2_SWIPE_FROM,
            _A2_SWIPE_TO,
            image=image,
            label="整行向左滑动地图",
        )
        action.message = (
            "浪人岬地区图上没看到 5-A2，沿同一条横线整行往左滑一次"
            "（手指从右往左，内容往左移）。"
            "滑完按编号和旁边的任务对话圈再找一次，找到才点旗帜；"
            "不要点气泡，也不要点「扫荡」。只滑这一次。"
        )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=action.message,
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到 5-A2",
        "没有匹配到 5-A2，而且现在也不像在浪人岬地区图上。"
        "不会改点其他旗帜，也不会点「扫荡」。",
    )


# 莉安湖 2-9 / 追猎者巢穴 2-20：照 5-A2 的「编号 + 气泡」写法，独立实现，不动 5-A2 那几个函数。
_STAGE_ID_EXTRA_2X = 20      # 编号印在旗子正下方，候选框底多留一点
_TWO_9_MAX_SWIPES = 1        # 2-9：横划一次
_TWO_20_MAX_SWIPES = 2       # 2-20：横划两次，再下滑一次
_TWO_20_DOWN_FROM = (12, 5)  # 下滑 300：手指从下往上推 3 格，x 不变
_TWO_20_DOWN_TO = (9, 5)


def _pick_stage_by_id_only(task, image, target, *, star_lift: int | None = None):
    """只读编号文字找关卡（5-A7 用）：不用旗模板、不看气泡。

    读到 target 就把点击点定在编号正上方约 80 像素的星星底座；读不到返回 None。
    """
    from src.tasks.stage_flag_pick import StageFlagPick
    from src.vision.types import Box, Match

    ocr = getattr(task, "ocr", None)
    if ocr is None:
        return None
    # UI 挂的是 CardTitleOcr：它的 find_text 故意返回空（防整屏 OCR），
    # 这一小块要真认字，就直接用它的底层 RapidOCR。
    from src.vision.rapid_ocr import CardTitleOcr

    if isinstance(ocr, CardTitleOcr):
        ocr = ocr._provider
    lift = _STAGE_ID_STAR_LIFT if star_lift is None else star_lift
    # 只裁地图中间一块认字，不整屏；读到的框 y 要加回裁剪偏移。
    patch_top = _STAGE_PATCH_TOP
    patch = image[patch_top:_STAGE_PATCH_BOTTOM, :]
    if patch.size == 0:
        return None
    try:
        hits = ocr.find_text(patch, target)
    except Exception:  # OCR 异常当没读到，不乱点
        return None
    hits = [
        Match(
            template_id=hit.template_id,
            label=hit.label,
            scene=hit.scene,
            role=hit.role,
            box=Box(hit.box.x, hit.box.y + patch_top, hit.box.w, hit.box.h),
            score=hit.score,
            scale=hit.scale,
        )
        for hit in hits
    ]
    hits = [hit for hit in hits if hit.score >= _STAGE_ID_TEXT_MIN_SCORE]
    if not hits:
        return None
    best = max(hits, key=lambda item: item.score)
    centre = best.box.center
    box = Box(
        x=int(centre[0] - best.box.w * 0.5),
        y=max(0, int(centre[1] - lift - best.box.h * 0.5)),
        w=best.box.w,
        h=best.box.h,
    )
    flag = Match(
        template_id=str(best.template_id or "ocr:stage_id"),
        label=target,
        scene=None,
        role="click_target",
        box=box,
        score=best.score,
        scale=1.0,
    )
    return StageFlagPick(
        flag=flag,
        stage_id=target,
        bubbles=(),
        reason=f"OCR 读到编号 {target}（不用旗模板、不看气泡），点它正上方 {lift} 像素的星星底座",
    )


def _pick_stage_by_id_and_bubble(task, image, flag_id, target):
    """读到的编号等于 target，且旗子右上方按形状找得到任务气泡，才算找到。

    旗帜模板不设阈值，只给候选位置和点击坐标。
    """
    from src.tasks.stage_flag_pick import StageFlagPick
    from src.vision.bubble_shape import find_bubble_shapes
    from src.vision.stage_id import read_stage_id_from_match
    from src.vision.types import Box, Match

    def _read(image_bgr, match):
        taller = replace(match, box=replace(match.box, h=match.box.h + _STAGE_ID_EXTRA_2X))
        return read_stage_id_from_match(image_bgr, taller).stage_id

    for peak in _a2_flag_peaks(task, image, flag_id):
        if _read(image, peak) != target:
            continue
        box = peak.box
        roi = Box(
            box.x,
            max(0, box.y - _A2_BUBBLE_REACH_Y),
            box.w + _A2_BUBBLE_REACH_X,
            int(box.h * 0.6) + _A2_BUBBLE_REACH_Y,
        )
        bubbles = []
        for bubble_box in find_bubble_shapes(image, roi):
            cx, cy = bubble_box.center
            if cx >= box.x + box.w * 0.3 and cy <= box.y + box.h * 0.6:
                bubbles.append(
                    Match(
                        template_id="quest_bubble_shape",
                        label="任务气泡",
                        scene=None,
                        role="bubble",
                        box=bubble_box,
                        score=1.0,
                        scale=1.0,
                    )
                )
        if not bubbles:
            continue
        return StageFlagPick(
            flag=replace(peak, label=target),
            stage_id=target,
            bubbles=tuple(bubbles),
            reason=f"读到编号 {target}，旁边有任务气泡",
        )
    return None


def _pick_stage_by_bubble_then_id(task, image, flag_id, target):
    """先按形状找气泡，有气泡才读编号；编号等于 target 才算找到（4-2 用这个顺序）。

    旗帜模板不设阈值，只给候选位置和点击坐标。
    """
    from src.tasks.stage_flag_pick import StageFlagPick
    from src.vision.bubble_shape import find_bubble_shapes
    from src.vision.stage_id import read_stage_id_from_match
    from src.vision.types import Box, Match

    def _read(image_bgr, match):
        taller = replace(match, box=replace(match.box, h=match.box.h + _STAGE_ID_EXTRA_2X))
        return read_stage_id_from_match(image_bgr, taller).stage_id

    for peak in _a2_flag_peaks(task, image, flag_id):
        box = peak.box
        roi = Box(
            box.x,
            max(0, box.y - _A2_BUBBLE_REACH_Y),
            box.w + _A2_BUBBLE_REACH_X,
            int(box.h * 0.6) + _A2_BUBBLE_REACH_Y,
        )
        bubbles = []
        for bubble_box in find_bubble_shapes(image, roi):
            cx, cy = bubble_box.center
            if cx >= box.x + box.w * 0.3 and cy <= box.y + box.h * 0.6:
                bubbles.append(
                    Match(
                        template_id="quest_bubble_shape",
                        label="任务气泡",
                        scene=None,
                        role="bubble",
                        box=bubble_box,
                        score=1.0,
                        scale=1.0,
                    )
                )
        if not bubbles:
            continue
        if _read(image, peak) != target:
            continue
        return StageFlagPick(
            flag=replace(peak, label=target),
            stage_id=target,
            bubbles=tuple(bubbles),
            reason=f"读到编号 {target}，旁边有任务气泡",
        )
    return None


def _step_find_stage(
    task,
    image,
    clf,
    target,
    flag_id,
    max_swipes,
    down_swipe=None,
    label=None,
    read_after_all_swipes=False,
):
    """找 target（2-9 / 2-20）：编号 + 气泡都对上才点；没找到按既定次数划屏，划完再找。

    read_after_all_swipes=True 时（2-20）先把该划的划完，中间不读编号、不找气泡，全部划完才读一次。
    """
    label = label or target
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter")) is not None:
        return ADVANCE
    flag = task.recipe.stage_flag_template or flag_id
    if _awaiting(task, flag) or flag not in task.by_id:
        return _halt(task, clf, clf.scene, "关卡裁切还没有", _pending_stage_message(task))

    key = f"_find2_started_{target}"
    if getattr(task, key, False) is not True:
        task.map_swipes = 0
        setattr(task, key, True)

    down_done_key = f"_find2_down_{target}"
    swipes_left = getattr(task, "map_swipes", 0) < max_swipes
    down_pending = down_swipe is not None and getattr(task, down_done_key, False) is not True
    if read_after_all_swipes and (swipes_left or down_pending):
        picked = None          # 还没划完：先划，划完再读
    else:
        picked = _pick_stage_by_id_and_bubble(task, image, flag, target)
    if picked is not None:
        match = picked.flag
        task.map_swipes = 0
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match] + list(picked.bubbles),
            match,
            f"点击关卡「{label}」的旗帜和编号。{picked.reason}，旗帜分 {match.score:.3f}。"
            f"只点旗帜，不点旁边的对话气泡，不点其他编号的旗帜，也不点「扫荡」。",
        )

    if not _on_region_map(task, image):
        return _halt(
            task,
            clf,
            clf.scene,
            f"未找到 {label}",
            f"没有匹配到 {label}，而且现在也不像在地区图上。不会改点其他旗帜，也不会点「扫荡」。",
        )

    if getattr(task, "map_swipes", 0) < max_swipes:
        task.map_swipes = getattr(task, "map_swipes", 0) + 1
        action = grid.grid_swipe(
            _A2_SWIPE_FROM,
            _A2_SWIPE_TO,
            image=image,
            label="整行向左滑动地图",
        )
        action.message = (
            f"地区图上没看到 {label}，沿同一条横线整行往左滑一次"
            f"（第 {task.map_swipes}/{max_swipes} 次），滑完按编号和旁边的任务对话圈再找一次。"
            "不要点气泡，也不要点「扫荡」。"
        )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=action.message,
        )

    if down_swipe is not None and getattr(task, down_done_key, False) is not True:
        setattr(task, down_done_key, True)
        start, end = down_swipe
        action = grid.grid_swipe(start, end, image=image, label="向下滑动地图")
        action.message = (
            f"横划 {max_swipes} 次仍没看到 {label}，再把地图往下滑 300（手指从下往上推 3 格，x 不变），"
            "滑完按编号和旁边的任务对话圈再找一次。不要点气泡，也不要点「扫荡」。"
        )
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches),
            action=action,
            status="continue",
            message=action.message,
        )

    return _halt(
        task,
        clf,
        clf.scene,
        f"未找到 {label}",
        f"已经找过并滑过屏，画面里仍然没有「{label} 旗帜 + 编号 + 旁边的任务对话圈」。"
        "不再继续滑，也不会改点其他旗帜，不会点「扫荡」。",
    )


def step_fight_2_9(task, image, clf):
    """莉安湖地区图找 2-9：编号「2-9」+ 气泡都对上才点；没找到先横划一次，再找不到就停。"""
    return _step_find_stage(task, image, clf, "2-9", "stage_flag_2_9", _TWO_9_MAX_SWIPES)


def step_fight_2_20(task, image, clf):
    """追猎者巢穴找 2-20：先横划两次、再下滑 300，划完才读一次编号；读到 2-20 且旁边有气泡就点。"""
    return _step_find_stage(
        task,
        image,
        clf,
        "2-20",
        "stage_flag_2_20",
        _TWO_20_MAX_SWIPES,
        down_swipe=(_TWO_20_DOWN_FROM, _TWO_20_DOWN_TO),
        read_after_all_swipes=True,
    )


def step_enter_5_a2_basic(task, image, clf):
    """点 5-A2「初步探索」的星星。直接开打就进战斗；出现「进入」再点「进入」。不点扫荡。"""
    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD, Scene.STORY_DIALOG}:
        return ADVANCE
    if task.node_selected:
        gold = task._require(image, "stage_enter_gold") if "stage_enter_gold" in task.by_id else None
        enter_id = "stage_enter_gold" if gold is not None else "stage_enter"
        entered = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
        if entered is not None:
            result = verbs.press_stage_enter(
                task,
                image,
                clf,
                scene,
                enter_id,
                "5-A2 的「初步探索」已点过。点「进入」开战。不要点「扫荡」。",
            )
            if result.action is not None and result.action.kind == "click":
                task.step_armed = True
            return result
        return _wait(
            task,
            clf,
            scene,
            "等待进入或开打",
            "已经点过 5-A2「初步探索」的星星。若出现「进入」就点「进入」；"
            "若已经开打就等战斗。不要点「扫荡」。",
        )
    node = "stage_5_a2_basic"
    match = task._require(image, node) if node in task.by_id else None
    source = "5-A2「初步探索」的星星"
    if match is None and "stage_node_basic" in task.by_id:
        match = task._require(image, "stage_node_basic")
        source = "通用「初步探索」文字"
    if match is not None:
        task.node_selected = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"点击 {source}。不要只点别处，也不要点「扫荡」。"
            "若点星星后直接开打就进入战斗；若出现「进入」再点「进入」。",
        )
    if node not in task.by_id:
        return _halt(
            task,
            clf,
            scene,
            "初步探索裁切还没有",
            "要在 5-A2 点「初步探索」的星星。这张裁切还没有。"
            "不会点「扫荡」，也不会改点深入或完全探索。",
        )
    return _halt(
        task,
        clf,
        scene,
        "未找到初步探索",
        "已在 5-A2 选关页，但没有匹配到「初步探索」的星星。"
        "不会点「扫荡」，也不会改点深入或完全探索。",
    )




_FIVE_5_IDS = ("stage_flag_5_5",)
_FIVE_5_SWIPE_CAP = 20
_FLAG_CONFLICT_MARGIN = 0.03
_FLAG_CONFLICT_DIST = 80
_PRISON_ID = "langren_evil_prison"
# 5-5 紧挨在恶骸之狱右边，不能隔着半个屏幕（否则会把右侧的 5-9 当成 5-5）。
_PRISON_MAX_GAP = 160
_PRISON_VERT_TOL = 180
# 地区图短平移：大约划屏幕的 18%，避免一下把地标划出画面。
# 不要改成 _swipe / _light_swipe / _edge_to_center_swipe。
_TASTE_SWIPE_SPAN = 0.18


def _reset_5_5_search(task) -> None:
    task._taste_phase = "down"
    task._taste_prev = None
    task._taste_swipes = 0


def _short_region_swipe(image, direction: str) -> PlannedAction:
    """地区图短平移，手指滑动距离大约是屏幕的 18%。换换口味找 5-5、南赛拉姆找 4-2 都用这个，不要改成大划。"""
    height, width = image.shape[:2]
    mid_x, mid_y = width // 2, height // 2
    dx = max(80, int(width * _TASTE_SWIPE_SPAN))
    dy = max(80, int(height * _TASTE_SWIPE_SPAN))
    if direction == "east":
        # 手指左滑，屏幕内容往右。
        return PlannedAction(
            kind="swipe",
            label="向左短滑地图",
            x=mid_x + dx // 2,
            y=mid_y,
            x2=mid_x - dx // 2,
            y2=mid_y,
        )
    if direction == "south":
        # 手指上滑，屏幕内容往下。
        return PlannedAction(
            kind="swipe",
            label="向上短滑地图",
            x=mid_x,
            y=mid_y + dy // 2,
            x2=mid_x,
            y2=mid_y - dy // 2,
        )
    raise ValueError(direction)


# 8-B4 专用：仍从右边缘起手，但只短滑一段，避免一下把已经露出的 8-B4 划出画面。
# 不要改成 _right_to_left_edge_swipe（划到左边缘）、_light_swipe 或大划。
_B4_SWIPE_SPAN = 0.4


def _b4_short_swipe(image) -> PlannedAction:
    """手指从屏幕右边缘往左短滑，屏幕内容往右。只给「受困的同伴」找 8-B4 用。"""
    height, width = image.shape[:2]
    mid_y = height // 2
    edge_x = max(8, int(width * 0.04))
    span = max(80, int(width * _B4_SWIPE_SPAN))
    x1 = width - edge_x
    x2 = max(edge_x, x1 - span)
    return PlannedAction(
        kind="swipe",
        label="从右边缘向左短滑地图",
        x=x1,
        y=mid_y,
        x2=x2,
        y2=mid_y,
    )


def _find_evil_prison(task, image):
    """地区图上的「恶骸之狱」。只用来辅助确认 5-5 的位置，不要点这个入口。"""
    if _PRISON_ID not in getattr(task, "by_id", {}):
        return None
    return task._require(image, _PRISON_ID)


def _flag_right_of_prison(flag, prison) -> bool:
    """5-5 在恶骸之狱附近偏右或正下方。地标裁切很宽，不能用中心点或右边缘把紧挨着的旗判掉。"""
    # 远在地标右侧半个屏幕外的，才当成以前误认的 5-9。
    if flag.box.x - prison.box.x2 > _PRISON_MAX_GAP:
        return False
    # 明显在地标左边的是 5-9 / 5-8 / 5-7，不要点。
    if flag.box.x2 < prison.box.x - 30:
        return False
    # 允许略低于地标（实机 5-5 就在恶骸之狱右下方），但不能隔得很远。
    if flag.box.y > prison.box.y2 + 80:
        return False
    if flag.box.y2 < prison.box.y - 80:
        return False
    return True


def _overlapping_other_flag(task, image, match, own_id: str):
    """同一位置如果被另一面关卡旗（尤其是 5-A2）认得相当或更高，就不能当成目标旗。"""
    mx, my = match.box.center
    conflict = None
    for template_id, spec in task.by_id.items():
        if not template_id.startswith("stage_flag_") or template_id == own_id:
            continue
        other = find_template(image, spec, threshold=0.0, ocr=getattr(task, "ocr", None))
        if other is None:
            continue
        ox, oy = other.box.center
        if abs(ox - mx) > _FLAG_CONFLICT_DIST or abs(oy - my) > _FLAG_CONFLICT_DIST:
            continue
        if other.score >= match.score - _FLAG_CONFLICT_MARGIN:
            if conflict is None or other.score > conflict.score:
                conflict = other
    return conflict



_AUX_CERTAIN_MARGIN = 0.03


def _aux_allows_flag_click(
    flag,
    threshold: float,
    *,
    nearby_bubbles,
    other_bubbles,
    landmark_ok,
) -> tuple[bool, str]:
    """旁边有任务对话圈才允许点。没气泡就继续找。地标不能否决，也不再靠旗帜分凑合点击。"""
    if nearby_bubbles:
        return True, "旁边的任务对话圈已确认"
    return False, "这面旗旁边没有对应的任务对话圈，不点，继续找"


def _click_5_5(task, image, clf, message: str):
    """编号是 5-5、旁边有任务对话圈才点。地标只是辅助，不能否决。不点入口，不点气泡。"""
    if "stage_flag_5_5" not in task.by_id:
        return None
    picked = _pick_live_stage_flag(task, image, "5-5", "stage_flag_5_5")
    if picked is None:
        return None
    match = picked.flag
    prison = _find_evil_prison(task, image)
    landmark_ok = None if prison is None else _flag_right_of_prison(match, prison)
    extras, seen = list(picked.bubbles), ["任务对话圈"]
    if prison is not None and landmark_ok:
        extras.append(prison)
        seen.append("「恶骸之狱」")
    helped = (
        f"{message} {picked.reason}，已看到旁边的"
        + "和".join(seen)
        + f"作为辅助，旗帜分 {match.score:.3f}。"
        "只点旗帜，不点「恶骸之狱」，不点对话圈，也不点 5-8、5-A2、5-A5、5-9 或其他旗帜。"
    )
    task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match] + extras,
        match,
        helped,
    )


def _search_5_5_corner(task, image, clf) -> StepResult:
    """浪人岬地区找 5-5：在右下角偏左。先把南边拉到下沿，再把东边拉到右沿，每次只短滑。"""
    message = (
        "点击关卡 5-5 的旗帜和编号（爪印旗、三星和「5-5」）。"
        "编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。不要点「恶骸之狱」，不要点气泡，不要点 5-8、5-A2、5-A5 或 5-9，也不要点「扫荡」。"
    )
    clicked = _click_5_5(task, image, clf, message)
    if clicked is not None:
        _reset_5_5_search(task)
        return clicked

    on_map = clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    } or _on_region_map(task, image)
    if not on_map:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 5-5",
            "要去浪人岬 5-5 交「换换口味」，但现在不像在地区图上，也没有看到 5-5 旗帜。"
            "不会把 5-A2、5-A5 或其他旗帜当成 5-5，也不会编造坐标，不会点「扫荡」。",
        )

    phase = getattr(task, "_taste_phase", "down")
    if phase == "look":
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 5-5",
            "已到达浪人岬地区右下角，仍然没有看到 5-5 旗帜，已停止。"
            "不会把 5-A2、5-A5 或其他旗帜当成 5-5，也不会编造坐标，不会点气泡或「扫荡」。",
        )

    signature = navigation._map_signature(image)
    previous = getattr(task, "_taste_prev", None)
    swipes = int(getattr(task, "_taste_swipes", 0))
    if signature is None:
        if swipes >= _FIVE_5_SWIPE_CAP:
            return _halt(
                task,
                clf,
                clf.scene,
                "未找到 5-5",
                "没法判断地区图有没有移动，滑动已到安全次数，仍然没有看到 5-5 旗帜，已停止。"
                "不会继续无限滑动，也不会把 5-A2 或 5-A5 当成 5-5。",
            )
        task._taste_swipes = swipes + 1
        direction = "south" if phase == "down" else "east"
        action = _short_region_swipe(image, direction)
        action.message = (
            "这一帧没法判断浪人岬地区图有没有移动，不把它当成边界。"
            + _five_5_swipe_message(phase, task._taste_swipes)
        )
        return _swipe_step(clf, action)

    moved = None if previous is None else navigation._map_moved(previous, signature)
    task._taste_prev = signature
    if previous is not None and moved is False:
        if phase == "down":
            task._taste_phase = "right"
            task._taste_swipes = 1
            action = _short_region_swipe(image, "east")
            action.message = (
                "地图已经到下边界（画面不再移动）。5-5 在右下角偏左，"
                "接下来只把右边短距离拉进画面（手指左滑，屏幕内容往右），直到右边界。不再上下滑动。"
                "滑完编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。不要点这个入口，不要点 5-8、5-A2、5-A5 或 5-9，也不要点气泡或「扫荡」。"
            )
            return _swipe_step(clf, action)
        task._taste_phase = "look"
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 5-5",
            "已到达浪人岬地区右下角，画面不再移动，仍然没有看到 5-5 旗帜，已停止。"
            "不会把 5-A2、5-A5 或其他旗帜当成 5-5，也不会编造坐标，不会点气泡或「扫荡」。",
        )

    if swipes >= _FIVE_5_SWIPE_CAP:
        side = "下" if phase == "down" else "右"
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 5-5",
            f"向{side}滑动已经达到安全次数，仍不能确认地图的{side}边界，也还没看到 5-5 旗帜，已停止。"
            "不会继续无限滑动，也不会把 5-A2 或 5-A5 当成 5-5。",
        )
    task._taste_swipes = swipes + 1
    direction = "south" if phase == "down" else "east"
    action = _short_region_swipe(image, direction)
    action.message = _five_5_swipe_message(phase, task._taste_swipes)
    return _swipe_step(clf, action)


def _five_5_swipe_message(phase: str, index: int) -> str:
    if phase == "right":
        return (
            "已经到了地图下沿。5-5 在右下角偏左，接下来只把右边短距离拉进画面（手指左滑，屏幕内容往右），"
            f"直到右边界。第 {index} 次。滑完编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。"
            "不要点这个入口，不要点 5-A2、5-A5 或 5-9，也不要点气泡或「扫荡」。"
        )
    return (
        "5-5 在浪人岬地区右下角偏左，还看不到 5-5 旗帜。"
        "先把南边短距离拉进画面（手指上滑，屏幕内容往下），"
        f"第 {index} 次。滑完编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。"
        "不要点 5-A2、5-A5、5-9、气泡或「扫荡」。"
    )


def step_fight_5_5(task, image, clf):
    """换换口味：在浪人岬地区点 5-5 旗帜，再去选关页点奇怪的蝙蝠。

    5-A5 曾被认成 5-A2 并被当成 5-5 点进去。编号和旁边的任务对话圈都要对才点。
    找旗时先往南再往东短滑，看画面还动不动判断到边。
    """
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "npc_strange_bat")) is not None:
        return ADVANCE
    if _awaiting(task, "stage_flag_5_5") or "stage_flag_5_5" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "关卡裁切还没有",
            "「换换口味」要进浪人岬 5-5。5-5 旗帜裁切还没有。不会改点 5-A2 或 5-A5，也不会点「扫荡」。",
        )
    return _search_5_5_corner(task, image, clf)



# 4-7：气泡附近裁一块读编号再点星星底座，不再依赖旗模板 / 结晶矿洞。
_FOUR_7_BUBBLE_REACH_X = 150
_FOUR_7_CROP_H = 300

_CRYSTAL_CAVE_ID = "nan_seram_crystal_cave"
# 4-7 在结晶矿洞正上方偏左，不能隔到右边去点 4-6。
_CAVE_MAX_GAP = 160
_CAVE_HORIZ_LEFT = 40
_CAVE_HORIZ_RIGHT = 20


def _find_crystal_cave(task, image):
    """地区图上的「结晶矿洞」。只用来确认 4-7 的位置，不要点这个入口。"""
    if _CRYSTAL_CAVE_ID not in getattr(task, "by_id", {}):
        return None
    return task._require(image, _CRYSTAL_CAVE_ID)


def _flag_above_cave(flag, cave) -> bool:
    """4-7 必须在结晶矿洞的上方，并且大致落在矿洞的水平范围内。"""
    fx, fy = flag.box.center
    _cx, cy = cave.box.center
    if fy >= cy:
        return False
    if fx < cave.box.x - _CAVE_HORIZ_LEFT or fx > cave.box.x2 + _CAVE_HORIZ_RIGHT:
        return False
    gap = cave.box.y - flag.box.y2
    if gap < -30:
        return False
    if gap > _CAVE_MAX_GAP:
        return False
    return True


def _click_4_7(task, image, clf, message: str):
    """用气泡 + 编号找 4-7：气泡附近的小框里读编号，读到「4-7」才点它上方的星星底座。

    不依赖 4-7 旗模板和「结晶矿洞」（都会漂/会挡）。只在气泡附近的小框 OCR，不整屏。
    """
    from src.tasks.sweep_2_11_3 import _FULL_NODE_STAR_LIFT  # noqa: F401  (保留同族常量参考)
    from src.vision.bubble_shape import find_bubble_shapes
    from src.vision.rapid_ocr import CardTitleOcr
    from src.vision.stage_id import read_stage_id
    from src.vision.types import Box

    _ABORT = object()          # 认字引擎不可用/出错：整函数返回 None
    bubbles = find_bubble_shapes(image)
    if not bubbles:
        return None
    finder = getattr(task, "ocr", None)
    if isinstance(finder, CardTitleOcr):
        # UI 挂的包装 find_text 故意返回空；这一小块要真认字，用它的底层引擎。
        finder = finder._provider

    def _after_read(box, read):
        """读到「4-7」之后的处理：返回 StepResult / None（这个气泡跳过） / _ABORT。"""
        if finder is None:
            return _ABORT
        crop = image[box.y : box.y + box.h, box.x : box.x + box.w]
        if crop.size == 0:
            return None
        try:
            hits = finder.find_text(crop, "4-7")
        except Exception:  # 认字出错就当没看到，不乱点
            return _ABORT
        hits = [hit for hit in hits if hit.score >= _STAGE_ID_TEXT_MIN_SCORE]
        if not hits:
            return None
        best = max(hits, key=lambda item: item.score)
        centre = best.box.center
        x = box.x + int(centre[0])
        y = max(0, box.y + int(centre[1]) - _STAGE_ID_STAR_LIFT)
        action = PlannedAction(
            kind="click",
            label="4-7",
            x=x,
            y=y,
            match=best,
            message=(
                f"{message} 已用任务气泡找到 4-7，并在气泡下方读到编号「4-7」（{read.raw_texts}），"
                f"点它正上方 {_STAGE_ID_STAR_LIFT} 像素的星星底座。"
                "不点气泡，不点 4-6 或其他旗帜，也不点「扫荡」。"
            ),
        )
        task.step_armed = True
        return StepResult(
            scene=clf.scene,
            reason=clf.reason,
            matches=list(clf.matches) + [best],
            action=action,
            status="continue",
            message=action.brief(),
        )

    def _box_of(bubble):
        return Box(
            x=max(0, int(bubble.x) - _FOUR_7_BUBBLE_REACH_X),
            y=max(0, int(bubble.y) + int(bubble.h * 0.2)),
            w=int(bubble.w) + _FOUR_7_BUBBLE_REACH_X * 2,
            h=_FOUR_7_CROP_H,
        )

    # 第一遍只读一次（不加边、不放大）：别的 NPC 气泡读不出编号时不再跑整套重读。
    for bubble in bubbles:
        box = _box_of(bubble)
        read = read_stage_id(image, box, enable_reread=False)
        if read.stage_id != "4-7":
            continue
        result = _after_read(box, read)
        if result is _ABORT:
            return None
        if result is not None:
            return result

    # 第一遍都没读到「4-7」：再照原样来一遍，这次保留重读。
    for bubble in bubbles:
        box = _box_of(bubble)
        read = read_stage_id(image, box)
        if read.stage_id != "4-7":
            continue
        result = _after_read(box, read)
        if result is _ABORT:
            return None
        if result is not None:
            return result
    return None


def step_find_4_7(task, image, clf):
    """地震防范改造：在南赛拉姆地区用气泡 + 编号找到 4-7。

    不再依赖 4-7 旗模板和「结晶矿洞」；只看任务气泡与编号文字，找不到就停、不滑动。
    """
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "npc_dama")) is not None:
        return ADVANCE
    message = (
        "点击关卡 4-7 的星星底座（编号「4-7」正上方）。"
        "先用任务气泡定位，再读气泡下方的编号；"
        "不要点「结晶矿洞」，不要点气泡，不要点右边的 4-6，也不要点「扫荡」。"
    )
    clicked = _click_4_7(task, image, clf, message)
    if clicked is not None:
        return clicked
    on_map = clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    } or _on_region_map(task, image)
    if not on_map:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 4-7",
            "要去南赛拉姆 4-7 做「地震防范改造」，但现在不像在地区图上，也没有读到编号「4-7」。"
            "不会把 4-6 或其他旗帜当成 4-7，也不会编造坐标或滑动，不会点「扫荡」。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到 4-7",
        "这一屏的气泡附近没有读到编号「4-7」，已停止。"
        "不看旗模板、不自己滑动，也不会把 4-6 当成 4-7，不会点气泡或「扫荡」。",
    )


_UNDERGROUND_RUINS_ID = "nan_seram_underground_ruins"
# 4-2 在地下遗迹左边、略偏下，不能点到下方的 4-1、更左边的 4-3 或中间的 4-Z。
# 数值按用户地区图放大到 1080 宽后的间距，留了余量。
_RUINS_HORIZ_MIN = -40
_RUINS_HORIZ_MAX = 175
_RUINS_VERT_MIN = -50
_RUINS_VERT_MAX = 120
_FOUR_2_SWIPE_CAP = 20
_FOUR_2_PRE_SWIPES = 3                      # 先划三次（两次横划，第 3 次手指从下往上推 900）
_FOUR_2_DOWN_FROM = (14, 5)                 # 第三次：手指从下往上推 900，(550,1450)
_FOUR_2_DOWN_TO = (5, 5)                    #           → (550,550)


def _reset_4_2_search(task) -> None:
    task._repair_phase = "right"
    task._repair_prev = None
    task._repair_swipes = 0


def _find_underground_ruins(task, image):
    """地区图上的「地下遗迹」。只用来确认 4-2 的位置，不要点这个入口。"""
    if _UNDERGROUND_RUINS_ID not in getattr(task, "by_id", {}):
        return None
    return task._require(image, _UNDERGROUND_RUINS_ID)


def _flag_left_of_ruins(flag, ruins) -> bool:
    """4-2 在地下遗迹附近偏左或左下。地标裁切很宽，不能用左边缘把紧挨着的旗判掉。"""
    # 明显在遗迹右边的，不要当成 4-2。
    if flag.box.x >= ruins.box.x2 - 10:
        return False
    # 明显在遗迹更左边远处的是 4-3。
    if flag.box.x2 < ruins.box.x - _RUINS_HORIZ_MAX:
        return False
    # 明显在遗迹更下方的是 4-1。
    if flag.box.y >= ruins.box.y2 + 80:
        return False
    if flag.box.y2 < ruins.box.y - 80:
        return False
    return True


def _click_4_2(task, image, clf, message: str):
    """编号是 4-2、旁边有任务对话圈才点。不点遗迹，不点气泡。"""
    if "stage_flag_4_2" not in task.by_id:
        return None
    picked = _pick_stage_by_bubble_then_id(task, image, "stage_flag_4_2", "4-2")
    if picked is None:
        return None
    match = picked.flag
    extras = list(picked.bubbles)
    helped = (
        f"{message} {picked.reason}，看到旁边的任务对话圈，旗帜分 {match.score:.3f}。"
        "只点旗帜，不点对话圈，也不点 4-1、4-3、4-Z 或其他旗帜。"
    )
    task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match] + extras,
        match,
        helped,
    )


def _pan_east_for_4_2(task, image, clf) -> StepResult:
    """4-2 在南赛拉姆最右边。看不见 4-2 时，往右短滑（手指左滑），靠画面还动不动判断到边。"""
    phase = getattr(task, "_repair_phase", "right")
    if phase == "look":
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 4-2",
            "已到达南赛拉姆地区右边界，仍然没有看到 4-2 旗帜，已停止。"
            "不会把 4-1、4-3 或 4-Z 当成 4-2，也不会编造坐标，不会点气泡、地下遗迹或「扫荡」。",
        )

    signature = navigation._map_signature(image)
    previous = getattr(task, "_repair_prev", None)
    swipes = int(getattr(task, "_repair_swipes", 0))
    if signature is None:
        if swipes >= _FOUR_2_SWIPE_CAP:
            return _halt(
                task,
                clf,
                clf.scene,
                "未找到 4-2",
                "寻找 4-2 时没法判断地区图有没有移动，滑动已到安全次数，已停止。"
                "不会把 4-1、4-3 或 4-Z 当成 4-2，也不会编造坐标。",
            )
        task._repair_swipes = swipes + 1
        action = _short_region_swipe(image, "east")
        action.message = (
            "这一帧没法判断南赛拉姆地区图有没有移动，不把它当成边界。"
            "4-2 在最右边、地下遗迹左边，把右边短距离拉进画面（手指左滑）。"
            f"第 {task._repair_swipes} 次。不要点地下遗迹、4-1、4-3、4-Z、气泡或「扫荡」。"
        )
        return _swipe_step(clf, action)

    moved = None if previous is None else navigation._map_moved(previous, signature)
    task._repair_prev = signature
    if previous is not None and moved is False:
        task._repair_phase = "look"
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 4-2",
            "已到达南赛拉姆地区右边界，画面不再移动，仍然没有看到 4-2 旗帜，已停止。"
            "不会把 4-1、4-3 或 4-Z 当成 4-2，也不会编造坐标，不会点气泡、地下遗迹或「扫荡」。",
        )

    if swipes >= _FOUR_2_SWIPE_CAP:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 4-2",
            "向右滑动已经达到安全次数，仍不能确认地图的右边界，也还没看到带对话圈的 4-2，已停止。"
            "不会继续无限滑动，也不会把 4-1、4-3 或 4-Z 当成 4-2。",
        )
    task._repair_swipes = swipes + 1
    action = _short_region_swipe(image, "east")
    action.message = (
        "4-2 在南赛拉姆地区最右边、地下遗迹左边，还看不到 4-2 旗帜。"
        "往右短滑，把右边拉进画面（手指左滑）。"
        f"第 {task._repair_swipes} 次。滑完编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。"
        "不要点这个入口，不要点 4-1、4-3 或 4-Z，也不要点气泡或「扫荡」。"
    )
    return _swipe_step(clf, action)


def step_find_4_2(task, image, clf):
    """在南赛拉姆地区点 4-2 旗帜，再去选关页与维修工人对话。

    4-2 在地区图最右边一带：先整行向左划两次、再手指从上往下滑 300，
    三次中间不识别；划完才按「编号 + 旁边的任务对话圈」找一次，找不到就停。
    """
    quest = getattr(getattr(task, "recipe", None), "name", None) or "收集维修材料"
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "npc_repair_worker")) is not None:
        return ADVANCE
    if _awaiting(task, "stage_flag_4_2") or "stage_flag_4_2" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "关卡裁切还没有",
            f"「{quest}」要进南赛拉姆 4-2。4-2 旗帜裁切还没有。不会改点 4-1、4-3 或 4-Z，也不会点「扫荡」。",
        )

    swipes = int(getattr(task, "_repair_swipes", 0))
    if swipes < _FOUR_2_PRE_SWIPES:
        if swipes < _FOUR_2_PRE_SWIPES - 1:
            action = grid.grid_swipe(_A2_SWIPE_FROM, _A2_SWIPE_TO, image=image)
            action.message = (
                "4-2 在南赛拉姆地区图最右边：先沿整条横线往左滑，把右边拉进画面"
                f"（第 {swipes + 1}/{_FOUR_2_PRE_SWIPES} 次）。这几次中间不读编号、不找气泡。"
                "不要点 4-1、4-3、4-Z、气泡或「扫荡」。"
            )
        else:
            action = grid.grid_swipe(_FOUR_2_DOWN_FROM, _FOUR_2_DOWN_TO, image=image)
            action.message = (
                "第三次：手指从下往上推 900（x 不变），把下方的 4-2 拉上来。"
                f"（第 {swipes + 1}/{_FOUR_2_PRE_SWIPES} 次）划完才读编号、找气泡。"
                "不要点 4-1、4-3、4-Z、气泡或「扫荡」。"
            )
        task._repair_swipes = swipes + 1
        return _swipe_step(clf, action)

    message = (
        "点击关卡 4-2 的旗帜和编号（爪印旗、三星和「4-2」）。"
        "编号和旁边的任务对话圈都要对才点。"
        "不要点「地下遗迹」，不要点气泡，不要点 4-1、4-3 或 4-Z，也不要点「扫荡」。"
    )
    clicked = _click_4_2(task, image, clf, message)
    if clicked is not None:
        _reset_4_2_search(task)
        return clicked
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到 4-2",
        "三次划屏之后，画面里仍然没有「4-2 旗帜 + 编号 + 旁边的任务对话圈」，已停止。"
        "不会把 4-1、4-3 或 4-Z 当成 4-2，也不会再继续滑，不会点气泡、地下遗迹或「扫荡」。",
    )


_SWEET_CAVE_ID = "stage_map_sweet_cave"
# 1-3 在甜蜜幻窟上方偏左。数值按用户地区图放大到 1080 宽后的间距，留了余量。
_SWEET_GAP_MIN = -40
_SWEET_GAP_MAX = 150
_SWEET_HORIZ_LEFT = 30
_SWEET_HORIZ_RIGHT = 20


def _find_sweet_cave(task, image):
    """地区图上的「甜蜜幻窟」。只用来确认 1-3 的位置，不要点这个入口。"""
    if _SWEET_CAVE_ID not in getattr(task, "by_id", {}):
        return None
    return task._require(image, _SWEET_CAVE_ID)


def _flag_above_sweet_cave(flag, cave) -> bool:
    """1-3 必须在甜蜜幻窟的上方偏左，不能偏到右边去点 1-4，也不能点到左边的 1-2。"""
    fx, fy = flag.box.center
    cx, cy = cave.box.center
    if fy >= cy:
        return False
    if fx < cave.box.x - _SWEET_HORIZ_LEFT or fx > cx + _SWEET_HORIZ_RIGHT:
        return False
    gap = cave.box.y - flag.box.y2
    if gap < _SWEET_GAP_MIN or gap > _SWEET_GAP_MAX:
        return False
    return True


def _click_1_3(task, image, clf, message: str):
    """只有同时看到「甜蜜幻窟」、它上方偏左的 1-3 旗帜、以及旁边的任务对话圈时才点旗帜。

    不要点帐篷本身，不要点左边的 1-2、右边的 1-4 或其他 1-1，不要点气泡，也不要点「扫荡」。
    看不见甜蜜幻窟时，即使旗帜分很高也不点。
    """
    cave = _find_sweet_cave(task, image)
    if cave is None:
        return None
    bubbles = _find_quest_bubbles(task, image)
    if not bubbles:
        return None
    match = None
    if "stage_flag_1_3" in task.by_id:
        match = task._require(image, "stage_flag_1_3")
    if match is None and "stage_flag_1_3" in task.by_id:
        raw = find_template(
            image,
            task.by_id["stage_flag_1_3"],
            threshold=0.0,
            ocr=getattr(task, "ocr", None),
        )
        if raw is not None and raw.score >= _BUBBLE_HELP_SCORE:
            match = raw
    if match is None:
        return None
    if not _flag_above_sweet_cave(match, cave):
        logger.info(
            "看到「甜蜜幻窟」@%s，但 1-3 候选@%s 分 %.3f 不在它上方偏左，不点，避免把 1-2 或 1-4 当成 1-3。",
            cave.box.center,
            match.box.center,
            match.score,
        )
        return None
    if not any(_near_quest_bubble(match, bubble) for bubble in bubbles):
        return None
    conflict = _overlapping_other_flag(task, image, match, "stage_flag_1_3")
    if conflict is not None:
        logger.info(
            "1-3 候选和「%s」重叠（1-3=%.3f，冲突=%.3f），不点，避免把 1-2、1-4 或其他旗当成 1-3。",
            conflict.template_id,
            match.score,
            conflict.score,
        )
        return None
    task.step_armed = True
    helped = (
        f"{message} 已看到下方「甜蜜幻窟」（分 {cave.score:.3f}），"
        f"旗帜在它上方偏左，分 {match.score:.3f}，并用旁边的任务对话圈确认是 1-3。"
        "只点旗帜，不点「甜蜜幻窟」，不点对话圈，也不点 1-2、1-4 或其他旗帜。"
    )
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [cave, match] + bubbles,
        match,
        helped,
    )


def step_find_1_3(task, image, clf):
    """史莱姆入侵：在莉莉托斯地区点 1-3 旗帜，再去选关页与青年对话两次后战斗。

    1-3 在甜蜜幻窟上面，进入地区后无需滑动就能看到。
    默认视角下如果同时看不到甜蜜幻窟和带对话圈的 1-3，就停下，不编造滑动方向。
    不改「喳喳布林入侵」原来点 1-3 的方式。
    """
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "npc_slime_youth")) is not None:
        return ADVANCE
    if _awaiting(task, "stage_flag_1_3") or "stage_flag_1_3" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "关卡裁切还没有",
            "「史莱姆入侵」要进莉莉托斯 1-3。1-3 旗帜裁切还没有。不会改点 1-2 或 1-4，也不会点「扫荡」。",
        )
    if _awaiting(task, _SWEET_CAVE_ID) or _SWEET_CAVE_ID not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "地标裁切还没有",
            "「史莱姆入侵」要先认出「甜蜜幻窟」，再点它上面的 1-3。这个地标裁切还没有。不会猜测点击。",
        )
    message = (
        "点击关卡 1-3 的旗帜和编号（爪印旗、三星和「1-3」）。"
        "必须先看到「甜蜜幻窟」，再点它上面带任务对话圈的 1-3 旗帜。"
        "不要点「甜蜜幻窟」，不要点气泡，不要点左边的 1-2、右边的 1-4 或其他 1-1，也不要点「扫荡」。"
    )
    clicked = _click_1_3(task, image, clf, message)
    if clicked is not None:
        return clicked
    on_map = clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    } or _on_region_map(task, image) or _find_sweet_cave(task, image) is not None
    if not on_map:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 1-3",
            "要去莉莉托斯 1-3 做「史莱姆入侵」，但现在不像在地区图上，也没有同时看到「甜蜜幻窟」和它上面带对话圈的 1-3。"
            "不会把 1-2、1-4 或其他旗帜当成 1-3，也不会编造坐标或滑动，不会点「扫荡」。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到 1-3",
        "莉莉托斯地区默认视角下，仍然没有同时看到「甜蜜幻窟」和它上面带任务对话圈的 1-3，已停止。"
        "这条进入后无需滑动就能看到，不会自己编滑动方向，也不会把 1-2 或 1-4 当成 1-3，不会点帐篷、气泡或「扫荡」。",
    )



_TAVERN_MARKERS = ("tavern_title", "tavern_leave", "npc_one_eyed_hunter")
_WAGON_HOUSE_ID = "lianhu_wagon_house"
_WAGON_HORIZ_LEFT = 180
_WAGON_HORIZ_RIGHT = 30
_WAGON_GAP_MIN = -20
_WAGON_GAP_MAX = 250
_SPRING_SWIPE_CAP = 3
_SPRING_BUBBLE_IDS = ("quest_bubble_map", "quest_bubble", "quest_bubble_2_11")


def _in_tavern(task, image) -> bool:
    if "tavern_title" in getattr(task, "by_id", {}) and task._require(image, "tavern_title") is not None:
        return True
    hunter = "npc_one_eyed_hunter" in getattr(task, "by_id", {}) and task._require(image, "npc_one_eyed_hunter") is not None
    leave = "tavern_leave" in getattr(task, "by_id", {}) and task._require(image, "tavern_leave") is not None
    return bool(hunter and leave)


def step_enter_tavern(task, image, clf):
    """莉安湖城里点「酒馆」。不要点商店、协会、探险、兑换或气泡。"""
    if _in_tavern(task, image):
        return ADVANCE
    if _wrong_city(task, image, clf):
        return task._plan_open_world_map(image, clf, clf.scene, here=clf.scene.zh_name)
    name = navigation.confirmed_city_name(task, image, clf)
    place = task.recipe.location
    if name and place and name != place.name:
        return task._plan_open_world_map(image, clf, clf.scene, here=name)
    if "city_tavern" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "酒馆裁切还没有",
            f"「{task.recipe.name}」要在「{_place_name(task)}」城里点「酒馆」，"
            "但这块招牌的模板还没有。不会改点「商店」或「探险」，也不会猜建筑坐标。",
        )
    match = task._require(image, "city_tavern")
    if match is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            f"在「{_place_name(task)}」城里点击「酒馆」建筑，进入后再和独眼猎人对话。"
            "不要点旁边的气泡，也不要点「商店」「协会」「探险」或「兑换」。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到酒馆",
        f"「{_place_name(task)}」城里没有匹配到「酒馆」建筑。"
        "不会改点「商店」或「探险」，也不会猜测建筑坐标。",
    )


def step_talk_hunter(task, image, clf):
    """酒馆里点独眼猎人的头像，不点气泡，也不点驯养师、兑换或抽蛋。"""
    if clf.scene is Scene.STORY_DIALOG or verbs.best_of(task, image, ("skip_story", "skip_story_tight")):
        return ADVANCE
    npc = "npc_one_eyed_hunter"
    if _awaiting(task, npc) or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "独眼猎人裁切还没有",
            "要在酒馆里点「独眼猎人」的头像，这张裁切还没有。"
            "不会点「驯养师」，也不会点对话气泡、「兑换」或「抽蛋」。",
        )
    match = task._require(image, npc)
    if match is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击酒馆里「独眼猎人 / 强壮的雇佣猎人」的头像，不要点旁边的对话气泡，"
            "也不要点「驯养师」「兑换」「抽蛋」或「离开」。",
        )
    if _in_tavern(task, image):
        return _wait(
            task,
            clf,
            clf.scene,
            "等待独眼猎人",
            "已经在酒馆里，但这帧还没匹配到「独眼猎人」的头像。"
            "先等下一帧，不点「驯养师」，也不点气泡、「兑换」或「抽蛋」。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到独眼猎人",
        "要在酒馆里点「独眼猎人」的头像，但现在既不像在酒馆，也没有匹配到这张脸。"
        "不会点「驯养师」，也不会点对话气泡、「兑换」或「抽蛋」。",
    )


def step_leave_tavern(task, image, clf):
    """对话结束后点酒馆左下「离开」回城。不要点兑换或抽蛋。"""
    if _in_city_map(task, image) and not _in_tavern(task, image):
        return ADVANCE
    if "tavern_leave" not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "酒馆离开裁切还没有",
            "对话完了，要点酒馆左下「离开」回城，但这块按钮的模板还没有。"
            "不会改点协会或选关的「离开」，也不会点「兑换」或「抽蛋」。",
        )
    if not _in_tavern(task, image):
        return _wait(
            task,
            clf,
            clf.scene,
            "等待离开酒馆",
            "还没回到城里，也还没确认在酒馆里。先等下一帧，不点「兑换」或「抽蛋」。",
        )
    leave = task._require(image, "tavern_leave")
    if leave is not None:
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [leave],
            leave,
            "对话完了。点酒馆左下「离开」回到城里。不要点「兑换」或「抽蛋」。",
        )
    return _wait(
        task,
        clf,
        clf.scene,
        "等待离开酒馆",
        "还在酒馆里，但这帧没看到左下「离开」。先等下一帧，不点「兑换」或「抽蛋」。",
    )


def step_skip_in_battle(task, image, clf):
    """「温泉治疗」进战斗后再跳过一次剧情。看不到就等，已经胜利就进入下一步。

    只在已经进入战斗时才把这一步算完成。前面和温泉对话后的跳过若还没结束，
    可以先点掉，但不把战斗中的这一步提前结束。
    """
    in_battle = clf.scene is Scene.BATTLE or getattr(task, "phase", None) is Phase.IN_BATTLE
    match = verbs.best_of(task, image, ("skip_story", "skip_story_tight"))
    if match is not None or clf.scene is Scene.STORY_DIALOG:
        if in_battle:
            task.step_armed = True
        return verbs.skip_story(
            task,
            image,
            clf,
            "战斗中出现剧情了。点击右上角「跳过剧情」。这场大约 10 秒后会出现，只针对这条委托。",
        )
    if clf.scene in {Scene.VICTORY, Scene.LOOT_REWARD}:
        return ADVANCE
    return _wait(
        task,
        clf,
        clf.scene,
        "等待战斗中的剧情",
        "已经要进战斗或正在战斗，还没看到右上「跳过剧情」。先等，不点「扫荡」，也不要点「完成」。"
        "这场大约 10 秒后会再跳过一次，只针对这条委托。",
        status="waiting_battle" if in_battle else "skip_unknown",
    )


def _find_wagon_house(task, image):
    if _WAGON_HOUSE_ID not in getattr(task, "by_id", {}):
        return None
    return task._require(image, _WAGON_HOUSE_ID)


def _flag_below_wagon_house(match, house) -> bool:
    fx, fy = match.box.center
    hx, hy = house.box.center
    if fx < house.box.x - _WAGON_HORIZ_LEFT or fx > hx + _WAGON_HORIZ_RIGHT:
        return False
    gap = match.box.y - house.box.y2
    if gap < _WAGON_GAP_MIN or gap > _WAGON_GAP_MAX:
        return False
    return fy > hy


def _find_spring_bubbles(task, image) -> list:
    found = []
    seen = set()
    # 先用共用气泡，再用这条委托自己的 2-11 气泡。不改共用名单。
    for template_id in _SPRING_BUBBLE_IDS:
        if template_id not in getattr(task, "by_id", {}):
            continue
        match = task._require(image, template_id)
        if match is None:
            continue
        key = (int(match.box.center[0]) // 8, int(match.box.center[1]) // 8)
        if key in seen:
            continue
        seen.add(key)
        found.append(match)
    return found


def _click_2_11(task, image, clf, message: str):
    """编号是 2-11、旁边有任务气泡才点（形状气泡 + OCR 读编号）。不点气泡。"""
    if "stage_flag_2_11" not in task.by_id:
        return None
    picked = _pick_stage_by_bubble_then_id(task, image, "stage_flag_2_11", "2-11")
    if picked is None:
        return None
    match = picked.flag
    extras = list(picked.bubbles)
    helped = (
        f"{message} {picked.reason}，旗帜分 {match.score:.3f}。"
        "只点旗帜，不点对话圈，也不点 2-10、2-12、2-5 或 2-6。"
    )
    task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match] + extras,
        match,
        helped,
    )


def _reset_2_11_search(task) -> None:
    task.map_swipes = 0
    task._pan_key = None
    task._spring_prev = None


def step_find_2_11(task, image, clf):
    """在莉安湖地区图上找 2-11。看不见就从左边缘划到中间。

    旗帜对上阈值才点。对话圈是第一辅助，小屋是第二辅助，不确定时用来校验。
    """
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter", "npc_hot_spring")) is not None:
        _reset_2_11_search(task)
        return ADVANCE
    flag = task.recipe.stage_flag_template or "stage_flag_2_11"
    if _awaiting(task, flag) or flag not in task.by_id:
        return _halt(task, clf, clf.scene, "关卡裁切还没有", "「温泉治疗」的 2-11 旗帜裁切还没有，不会编造坐标去点。")
    message = (
        "点击关卡 2-11 的旗帜和编号（爪印旗、三星和「2-11」）。"
        "编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。"
        "不要点小屋，不要点气泡，不要点 2-10、2-12、2-5 或 2-6，也不要点「扫荡」。"
    )
    clicked = _click_2_11(task, image, clf, message)
    if clicked is not None:
        _reset_2_11_search(task)
        return clicked
    on_map = clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    } or _on_region_map(task, image) or _find_wagon_house(task, image) is not None
    if not on_map:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 2-11",
            "要去莉安湖 2-11 做「温泉治疗」，但现在不像在地区图上，也没有看到 2-11 旗帜。"
            "不会把 2-10、2-12 或其他旗帜当成 2-11，也不会编造坐标，不会点「扫荡」。",
        )

    swipes = int(getattr(task, "map_swipes", 0) or 0)
    signature = navigation._map_signature(image)
    previous = getattr(task, "_spring_prev", None)
    if previous is not None and not navigation._map_moved(previous, signature):
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 2-11",
            "已经从边缘划到中间，画面不再移动，仍然没有看到 2-11 旗帜，已停止。"
            "不会改用轻轻划或大划，也不会把 2-10、2-12 当成 2-11，不会点气泡或「扫荡」。",
        )
    if swipes >= _SPRING_SWIPE_CAP:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 2-11",
            "已经从左边缘向中间滑过几次，仍然没有看到 2-11 旗帜，已停止。"
            "不会继续大划，也不会编造坐标，不会点「扫荡」。",
        )
    task.map_swipes = swipes + 1
    task._spring_prev = signature
    action = navigation._edge_to_center_swipe(image, "east")
    action.message = (
        f"莉安湖地区还看不到 2-11。按住右边缘划到中间（屏幕内容往左），"
        f"不要大划。第 {task.map_swipes}/{_SPRING_SWIPE_CAP} 次。"
        "编号和旁边气泡都对上才点旗帜，不要点气泡或「扫荡」。"
    )
    return _swipe_step(clf, action)


# 南赛拉姆「保证商路畅通」：4-C1 左边小屋只给这条找 4-21 用。
# 进入探索后不用滑动；默认视角看不到就停。不要改共用气泡名单。
_C1_HOUSE_ID = "nan_seram_c1_house"
_ROAD_NAN_BUBBLE_IDS = _QUEST_BUBBLE_IDS + ("quest_bubble_4_21",)
# 4-21 在小屋右上方。旗中心必须高于小屋顶，并且在小屋右缘附近以右，
# 这样才能排除正上方的 4-22，以及右边但更靠下的 4-C1。
_C1_HOUSE_RIGHT_SLACK = 20


def _find_c1_house(task, image):
    if _C1_HOUSE_ID not in task.by_id:
        return None
    return task._require(image, _C1_HOUSE_ID)


def _find_4_21_bubbles(task, image):
    found = []
    seen = set()
    for template_id in _ROAD_NAN_BUBBLE_IDS:
        if template_id not in task.by_id:
            continue
        match = task._require(image, template_id)
        if match is None:
            continue
        key = match.box.center
        if key in seen:
            continue
        seen.add(key)
        found.append(match)
    return found


def _flag_above_right_of_c1_house(flag, house) -> bool:
    fx, fy = flag.box.center
    if fy >= house.box.y:
        return False
    if fx <= house.box.x2 - _C1_HOUSE_RIGHT_SLACK:
        return False
    return True


def _click_4_21(task, image, clf, message: str):
    """编号是 4-21、旁边有任务气泡才点（形状气泡 + OCR 读编号）。不点气泡。"""
    flag_id = task.recipe.stage_flag_template or "stage_flag_4_21"
    if flag_id not in task.by_id:
        return None
    picked = _pick_stage_by_bubble_then_id(task, image, flag_id, "4-21")
    if picked is None:
        return None
    match = picked.flag
    extras = list(picked.bubbles)
    task.step_armed = True
    helped = (
        f"{message} {picked.reason}，旗帜分 {match.score:.3f}。"
        "只点旗帜，不点对话圈，也不点 4-22、4-23、4-C1、底部「矿洞」「回程」或「探索队」。"
    )
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match] + extras,
        match,
        helped,
    )


def step_talk_mejita(task, image, clf):
    """在南赛拉姆商店点梅姬塔的头像。不点气泡，也不点购买或底部按钮。"""
    if clf.scene is Scene.STORY_DIALOG:
        return ADVANCE
    npc = task.recipe.npc_template or "npc_mejita"
    if _awaiting(task, npc) or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "梅姬塔裁切还没有",
            "「保证商路畅通」（南赛拉姆）要在商店里点「梅姬塔 / 商店的老板娘」的头像。"
            "这张裁切还没有。不会猜一张脸，也不要点「购买全部」「购买」「离开」「时装」「兑换」或「氪金」。",
        )
    match = task._require(image, npc)
    if match is not None:
        task.step_armed = True
        task._talk_prev_sig = None
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "在商店点击「梅姬塔」的头像，不要点气泡，也不要点「购买全部」「购买」「离开」「时装」「兑换」或「氪金」。",
        )
    if _in_shop(task, image):
        # 刚进商店老板娘有一次性的缩放：等画面稳定再认脸，别一帧认不到就判失败。
        current = navigation._map_signature(image)
        previous = getattr(task, "_talk_prev_sig", None)
        if previous is None or current is None or navigation._map_moved(previous, current):
            task._talk_prev_sig = current
            return _wait(
                task,
                clf,
                clf.scene,
                "等画面稳定",
                "刚进商店老板娘还在缩放，等画面稳定再认脸。",
            )
        task._talk_prev_sig = None
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到梅姬塔",
            "已经在商店里，画面也稳定了，但没有匹配到「梅姬塔 / 商店的老板娘」的头像。"
            "不会点「购买全部」「购买」「离开」「时装」「兑换」或「氪金」，也不会点底部名字牌。",
        )
    # 点完「商店」到画面切进店里有一两帧延迟，别在这一帧判失败。
    task._talk_prev_sig = None
    return _wait(
        task,
        clf,
        clf.scene,
        "等进商店",
        "刚点了「商店」，画面还没切进去，等下一帧再找老板娘。",
    )


def step_find_4_21(task, image, clf):
    """在南赛拉姆地区图上找 4-21。先横划 1000→600、再下滑 600，然后才找旗帜。"""
    if verbs.best_of(
        task,
        image,
        ("stage_enter_gold", "stage_enter", "stage_4_21_basic", "stage_2_20_basic"),
    ) is not None:
        return ADVANCE
    flag = task.recipe.stage_flag_template or "stage_flag_4_21"
    if _awaiting(task, flag) or flag not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "4-21 旗帜裁切还没有",
            "「保证商路畅通」（南赛拉姆）要在南赛拉姆地区右下点 4-21 旗帜。"
            "这张裁切还没有。不会猜位置，也不会滑动。",
        )
    swipes = int(getattr(task, "_find_4_21_swipes", 0) or 0)
    if swipes == 0:
        task._find_4_21_swipes = 1
        return _swipe_step(
            clf,
            PlannedAction(
                kind="swipe",
                label="向左划地图找 4-21",
                x=1000,
                y=960,
                x2=600,
                y2=960,
                message="默认视角看不到 4-21：先手指向左划一下（1000→600），把右边拉进画面。",
            ),
        )
    if swipes == 1:
        task._find_4_21_swipes = 2
        return _swipe_step(
            clf,
            PlannedAction(
                kind="swipe",
                label="向下划地图找 4-21",
                x=540,
                y=1300,
                x2=540,
                y2=700,
                message="再向下划一下（手指 1300→700），然后把下面一段拉进画面，再找 4-21。",
            ),
        )
    clicked = _click_4_21(
        task,
        image,
        clf,
        "在南赛拉姆地区右下点击 4-21 旗帜。",
    )
    if clicked is not None:
        return clicked
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到 4-21",
        "已横划 1000→600、下滑 600，仍没看到带任务气泡的 4-21，停下，不再多划。"
        "编号是 4-21、旁边有任务气泡才点旗帜。"
        "不要点气泡、4-22、4-23、4-C1，也不要点底部「矿洞」「回程」「探索队」或「扫荡」。",
    )


def step_talk_lilitos_shopkeeper(task, image, clf):
    """在王城莉莉托斯商店点「王城商店老板娘」的头像。不点气泡，也不点购买或底部按钮。"""
    if clf.scene is Scene.STORY_DIALOG:
        return ADVANCE
    npc = task.recipe.npc_template or "npc_mejita"
    if _awaiting(task, npc) or npc not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "老板娘裁切还没有",
            "「保证商路畅通」（王城莉莉托斯）要在商店里点「王城商店老板娘」的头像。"
            "这张裁切还没有（待补图）。不会猜一张脸，也不要点「购买全部」「购买」「离开」"
            "「时装」「兑换」或「氪金」，更不要点底部名字牌。",
        )
    match = task._require(image, npc)
    if match is not None:
        task.step_armed = True
        task._talk_prev_sig = None
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match],
            match,
            "在商店点击「王城商店老板娘」的头像，不要点气泡，也不要点「购买全部」「购买」"
            "「离开」「时装」「兑换」或「氪金」。",
        )
    if _in_shop(task, image):
        # 刚进商店老板娘有一次性的缩放：等画面稳定再认脸，别一帧认不到就判失败。
        current = navigation._map_signature(image)
        previous = getattr(task, "_talk_prev_sig", None)
        if previous is None or current is None or navigation._map_moved(previous, current):
            task._talk_prev_sig = current
            return _wait(
                task,
                clf,
                clf.scene,
                "等画面稳定",
                "刚进商店老板娘还在缩放，等画面稳定再认脸。",
            )
        task._talk_prev_sig = None
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到老板娘",
            "已经在商店里，画面也稳定了，但没有匹配到「王城商店老板娘」的头像。"
            "不会点「购买全部」「购买」「离开」「时装」「兑换」或「氪金」，也不会点底部名字牌。",
        )
    # 点完「商店」到画面切进店里有一两帧延迟，别在这一帧判失败。
    task._talk_prev_sig = None
    return _wait(
        task,
        clf,
        clf.scene,
        "等进商店",
        "刚点了「商店」，画面还没切进去，等下一帧再找老板娘。",
    )


_1_19_SWIPE_ROWS = 27      # （行, 列）网格里的取点位置，只用来算滑动的起止 y
_FIND_1_19_BANNER = ("stage_enter_gold", "stage_enter", "stage_node_basic")
# 1-19 没有单独裁旗：借 2-11 那张给候选位置，编号和气泡另外校验。
_REQUIRED_1_19_FLAG = "stage_flag_2_11"


def step_find_1_19(task, image, clf):
    """在王城莉莉托斯地区图上找 1-19：进图先手指向上滑 600 像素看最下面，再匹配旗帜。"""
    if verbs.best_of(task, image, _FIND_1_19_BANNER) is not None:
        return ADVANCE
    flag = task.recipe.stage_flag_template or _REQUIRED_1_19_FLAG
    if _awaiting(task, flag) or flag not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "1-19 旗帜裁切还没有",
            "「保证商路畅通」（王城莉莉托斯）要在王城地区图点 1-19 的初步探索，不是深入或完全。"
            "关卡裁切还没有（待补图）。不会滑动去猜位置，也不会点「扫荡」或其他关卡。",
        )
    picked = _pick_stage_by_bubble_then_id(task, image, flag, "1-19")
    if picked is not None:
        match = picked.flag
        task.step_armed = True
        return task._click_result(
            clf.scene,
            clf,
            list(clf.matches) + [match] + list(picked.bubbles),
            match,
            f"点击关卡「1-19」的旗帜。{picked.reason}，旗帜分 {match.score:.3f}。"
            "只点旗帜，不点对话圈，也不要点 1-2、1-3、1-4、底部「回程」「矿洞」「探索队」或「扫荡」。",
        )
    if getattr(task, "map_swipes", 0) >= 1:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 1-19",
            "「保证商路畅通」（王城莉莉托斯）已向下看过一次，仍然没有 1-19 旗帜。"
            "不会再多滑，也不会点 1-2、1-3、1-4 或「扫荡」。",
        )
    task.map_swipes = getattr(task, "map_swipes", 0) + 1
    height, width = image.shape[:2]
    x = width // 2
    action = PlannedAction(
        kind="swipe",
        label="向下看 600 像素",
        x=x,
        y=int(round(height * 1300 / 1920)),
        x2=x,
        y2=int(round(height * 700 / 1920)),
        message=(
            "进图后先往下看：手指从下往上划 600 像素（y 从 1300 到 700，y2 < y1），"
            "让视野露出地图最下面，再找 1-19 旗帜。不要左右横划，也不要划反方向。"
            "不要点「扫荡」或 1-2、1-3、1-4。"
        ),
    )
    return StepResult(
        scene=clf.scene,
        reason=clf.reason,
        matches=list(clf.matches),
        action=action,
        status="continue",
        message=action.message,
    )


def step_travel_langren(task, image, clf):
    """纳尔本接完 → 先去南赛拉姆刷一次地区图视角，再回浪人岬。走路交给公共寻路。"""
    task.travel_place = LANGREN
    if not task.step_armed:
        # 先在同一个城去一次南赛拉姆「探险→回程」，把地区图视角刷回默认，再出发去浪人岬。
        task.refresh_view_place = NAN_SERAM
        task.refresh_view_explored = False
        task.step_armed = True
    if task.refresh_view_place is None and (
        navigation.in_city(task, image) and navigation.city_is_target(task, image, clf)
    ):
        return ADVANCE
    return _wait(
        task,
        clf,
        clf.scene,
        "正在前往浪人岬",
        "目标已切成浪人岬，正在按公共寻路走过去（大地图、地区页签、城内入口都由导航负责）。"
        "这一步不自己点「回程」「大地图」或城名，也不点「扫荡」。",
    )


def step_travel_home(task, image, clf):
    """5-A7 打完 → 回纳尔本。目标还给配方地点，同样交给公共寻路。"""
    task.travel_place = None
    # 连打时 phase 停在 IN_BATTLE：导航见它就直接返回 None，必须拨回 GO_STAGE 才会走图。
    task.phase = Phase.GO_STAGE
    if navigation.in_city(task, image) and navigation.city_is_target(task, image, clf):
        return ADVANCE
    return _wait(
        task,
        clf,
        clf.scene,
        "正在返回纳尔本",
        "目标已切回纳尔本，正在按公共寻路走回去。这一步不自己点「回程」「大地图」或城名，"
        "也不点「扫荡」。",
    )


def step_find_5_a7(task, image, clf):
    """纳尔本 → 浪人岬地区图上找 5-A7：只看编号，不找气泡、不滑动。"""
    if verbs.best_of(task, image, ("stage_enter_gold", "stage_enter")) is not None:
        return ADVANCE
    picked = _pick_stage_by_id_only(task, image, "5-A7")
    if picked is None:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 5-A7",
            "这一屏没有读到编号「5-A7」的旗子。这一条不看气泡，也不会滑动去猜位置，"
            "不会点 5-A2 或别的关卡，也不会点「扫荡」。",
        )
    match = picked.flag
    task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match],
        match,
        f"点击关卡「5-A7」的旗帜。{picked.reason}，旗帜分 {match.score:.3f}。"
        "只点旗帜，不点 5-A2 或别的关卡，也不要点「扫荡」。",
    )


def step_enter_5_a7_full(task, image, clf):
    """5-A7 选关页：确认箭头压在「完全探索」上，再点「进入」。不点「扫荡」。

    照扫荡 2-11-3 已走通的做法：点文字上方 45 像素的星星，用橙色双箭头核对选中态。
    """
    from src.tasks.sweep_2_11_3 import _FULL_NODE_STAR_LIFT, _arrow_above, match_full_node

    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD, Scene.STORY_DIALOG}:
        return ADVANCE
    full = match_full_node(task.by_id.get("stage_node_full"), image)
    if full is None:
        return _wait(
            task,
            clf,
            scene,
            "等确认完全探索",
            "这一帧没认出「完全探索」节点，先等一帧确认选中态，不盲点「进入」。",
        )
    arrow = task._require(image, "stage_node_selected_arrow")
    if _arrow_above(arrow, full):
        enter = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
        if enter is None:
            return _wait(
                task,
                clf,
                scene,
                "等待进入",
                "箭头已在「完全探索」上，但还没出现「进入」。先等下一帧，不点「扫荡」。",
            )
        task.node_selected = True
        return verbs.press_stage_enter(
            task,
            image,
            clf,
            scene,
            enter.template_id,
            "5-A7「完全探索」已选中（橙色箭头就在它上方），点「进入」开打。不要点「扫荡」。",
        )
    # 箭头还在别的节点上：点「完全探索」的星星（文字上方 45 像素），点文字游戏不响应。
    x, y = full.box.center[0], max(0, full.box.y - _FULL_NODE_STAR_LIFT)
    task.node_selected = True
    task.step_armed = True
    action = PlannedAction(
        kind="click",
        label=full.label,
        x=x,
        y=y,
        match=full,
        message=(
            "箭头不在「完全探索」上，先点它的星星（文字上方）选中 5-A7-3。"
            "不点「初步探索」「深入探索」，也不要点「进入」或「扫荡」。"
        ),
    )
    return StepResult(
        scene=scene,
        reason=clf.reason,
        matches=list(clf.matches) + [full],
        action=action,
        status="continue",
        message=action.brief(),
    )


def step_enter_1_19_basic(task, image, clf):
    """1-19 选关页：点「初步探索」的星星；出现「进入」再点「进入」。不点「扫荡」。"""
    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD, Scene.STORY_DIALOG}:
        return ADVANCE
    enter = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
    if enter is not None:
        task.step_armed = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [enter],
            enter,
            "已选中 1-19「初步探索」，点击「进入」。不要点「扫荡」，也不要点深入或完全探索。",
        )
    if getattr(task, "node_selected", False):
        return None
    match = verbs.best_of(task, image, ("stage_node_basic", "stage_node_basic_09"))
    if match is not None:
        task.node_selected = True
        task.step_armed = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击 1-19「初步探索」的星星。不要点气泡或「扫荡」。"
            "战斗自己开始就进入战斗；出现「进入」再点「进入」。不要改点深入或完全探索。",
        )
    return _halt(
        task,
        clf,
        clf.scene,
        "未找到初步探索",
        "已在 1-19 选关页，但没有匹配到「初步探索」的星星。不会点「扫荡」，也不会改点深入或完全探索。",
    )


def step_enter_4_21_basic(task, image, clf):
    """在 4-21 选关页点「初步探索」的星星。战斗自己开始就进入战斗，出现「进入」再点「进入」。不要点「扫荡」。"""
    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD, Scene.STORY_DIALOG}:
        return ADVANCE
    enter = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
    if enter is not None:
        task.step_armed = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [enter],
            enter,
            "已选中 4-21「初步探索」，点击「进入」。不要点「扫荡」，也不要点深入或完全探索。",
        )
    if getattr(task, "node_selected", False):
        return None
    node_ids = ("stage_4_21_basic", "stage_2_20_basic", "stage_node_basic")
    match = verbs.best_of(task, image, node_ids)
    if match is not None:
        task.node_selected = True
        task.step_armed = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击 4-21「初步探索」的星星。不要点气泡或「扫荡」。"
            "战斗自己开始就进入战斗；出现「进入」再点「进入」。不要改点深入或完全探索。",
        )
    return _halt(
        task,
        clf,
        scene,
        "未找到初步探索",
        "已在 4-21 选关页，但没有匹配到「初步探索」的星星。"
        "不会点「扫荡」，也不会改点深入或完全探索。",
    )



_B4_TOWER_ID = "litril_b4_tower"
_B4_FLAG_ID = "stage_flag_8_b4"
_B4_BUBBLE_ID = "quest_bubble_8_b4"
_B4_TOWER_MAX_BELOW = 220
_B4_TOWER_MAX_RIGHT_GAP = 80


def _reset_8_b4_search(task) -> None:
    task._b4_swiped = False


def _find_8_b4_tower(task, image):
    """地区图上 8-B4 左上方的木瞭望塔。只用来确认位置，不要点这座塔。"""
    if _B4_TOWER_ID not in getattr(task, "by_id", {}):
        return None
    return task._require(image, _B4_TOWER_ID)


def _flag_below_tower(flag, tower) -> bool:
    """真 8-B4 在木瞭望塔下方、稍偏右，并且离得不远。"""
    fx, fy = flag.box.center
    if fy <= tower.box.y2 - 30:
        return False
    if flag.box.y < tower.box.y:
        return False
    if fx < tower.box.x - 20:
        return False
    gap = flag.box.x - tower.box.x2
    if gap > _B4_TOWER_MAX_RIGHT_GAP:
        return False
    if flag.box.y - tower.box.y2 > _B4_TOWER_MAX_BELOW:
        return False
    return True


def _find_8_b4_bubbles(task, image) -> list:
    """先用已有共用气泡，再试这条委托自己的 8-B4 气泡。不改共用名单。"""
    found = list(_find_quest_bubbles(task, image))
    seen = {(int(item.box.x), int(item.box.y)) for item in found}
    if _B4_BUBBLE_ID in getattr(task, "by_id", {}):
        match = task._require(image, _B4_BUBBLE_ID)
        if match is not None:
            key = (int(match.box.x), int(match.box.y))
            if key not in seen:
                found.append(match)
    return found


def _click_8_b4(task, image, clf, message: str):
    """编号是 8-B4、旁边有任务对话圈才点。地标只是辅助，不能否决。不点瞭望塔，不点气泡。"""
    if _B4_FLAG_ID not in task.by_id:
        return None
    picked = _pick_live_stage_flag(task, image, "8-B4", _B4_FLAG_ID)
    if picked is None:
        return None
    match = picked.flag
    tower = _find_8_b4_tower(task, image)
    landmark_ok = None if tower is None else _flag_below_tower(match, tower)
    extras, seen = list(picked.bubbles), ["任务对话圈"]
    if tower is not None and landmark_ok:
        extras.append(tower)
        seen.append("木瞭望塔")
    helped = (
        f"{message} {picked.reason}，已看到旁边的"
        + "和".join(seen)
        + f"作为辅助，旗帜分 {match.score:.3f}。"
        "只点旗帜，不点瞭望塔，不点对话圈，也不点 8-D5、8-D4、8-C1、8-C2 或其他旗帜。"
        "不要点底部「矿洞」「回程」或「探索队」，也不要点「扫荡」。"
    )
    task.step_armed = True
    return task._click_result(
        clf.scene,
        clf,
        list(clf.matches) + [match] + extras,
        match,
        helped,
    )


def step_find_8_b4(task, image, clf):
    """在利特利尔大区地区图上找 8-B4。看不见就从右边缘往左短滑一下，只划一次，还没有就停。不要划到左边缘。"""
    if verbs.best_of(
        task,
        image,
        ("stage_enter_gold", "stage_enter", "stage_8_b4_basic", "stage_2_20_basic"),
    ) is not None:
        return ADVANCE
    flag = task.recipe.stage_flag_template or _B4_FLAG_ID
    if _awaiting(task, flag) or flag not in task.by_id:
        return _halt(
            task,
            clf,
            clf.scene,
            "8-B4 旗帜裁切还没有",
            "「受困的同伴」要在利特利尔大区点 8-B4 的初步探索，不是深入或完全。"
            "关卡裁切还没有。不会编造点击，也不会点「扫荡」。",
        )
    message = (
        "点击关卡 8-B4 的旗帜和编号（爪印旗、三星和「8-B4」）。"
        "编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。"
        "不要点瞭望塔，不要点气泡，不要点 8-D5、8-D4、8-C1 或 8-C2，"
        "也不要点底部「矿洞」「回程」「探索队」或「扫荡」。"
    )
    clicked = _click_8_b4(task, image, clf, message)
    if clicked is not None:
        _reset_8_b4_search(task)
        return clicked

    on_map = clf.scene in {
        Scene.STAGE_MAP,
        Scene.STAGE_DESERT,
        Scene.STAGE_1_3,
        Scene.STAGE_9_7,
    } or _on_region_map(task, image)
    if not on_map:
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 8-B4",
            "「受困的同伴」要去利特利尔大区 8-B4 打初步探索，不是深入或完全。"
            "现在不像在地区图上，也没有看到 8-B4 旗帜。"
            "不会改点 8-D5、8-D4、8-C1 或 8-C2，也不会编造坐标，不会点「扫荡」。",
        )

    if getattr(task, "_b4_swiped", False):
        return _halt(
            task,
            clf,
            clf.scene,
            "未找到 8-B4",
            "已经从右边缘往左短滑过一次，仍然没有看到 8-B4 旗帜，已停止。"
            "不会再划，不会改点 8-D5、8-D4、8-C1、8-C2，也不会编造坐标，不会点气泡、瞭望塔、"
            "底部「矿洞」「回程」「探索队」或「扫荡」。",
        )

    task._b4_swiped = True
    action = _b4_short_swipe(image)
    action.message = (
        "在利特利尔大区还没看到 8-B4 旗帜。"
        "往右轻轻短滑一下：手指从屏幕右边缘往左滑一段，不要划到左边缘，屏幕内容往右。只划这一次，不会再划，也不划到地图边界。"
        "不要用从中间划到边缘，也不要从左边缘划到中间，更不要用大划。"
        "滑完编号和旁边的任务对话圈都要对才点，缺一个继续找。地标只是辅助，不能否决已经对上编号和气泡的旗。"
        "不要点瞭望塔、气泡、8-D5、8-D4、8-C1、8-C2，也不要点底部「矿洞」「回程」「探索队」或「扫荡」。"
    )
    return _swipe_step(clf, action)


def step_enter_8_b4_basic(task, image, clf):
    """在 8-B4 选关页点「初步探索」的星星。战斗自己开始就进入战斗，出现「进入」再点「进入」。不要点「扫荡」。"""
    scene = clf.scene
    if scene in {Scene.BATTLE, Scene.VICTORY, Scene.LOOT_REWARD}:
        return ADVANCE
    enter = verbs.best_of(task, image, ("stage_enter_gold", "stage_enter"))
    if enter is not None:
        task.step_armed = True
        return verbs.press_stage_enter(
            task,
            image,
            clf,
            scene,
            enter.template_id,
            "已选中 8-B4「初步探索」，点击「进入」。不要点「扫荡」，也不要点深入或完全探索。",
        )
    if getattr(task, "node_selected", False):
        return None
    node_ids = ("stage_8_b4_basic", "stage_2_20_basic", "stage_node_basic")
    match = verbs.best_of(task, image, node_ids)
    if match is not None:
        task.node_selected = True
        task.step_armed = True
        return task._click_result(
            scene,
            clf,
            list(clf.matches) + [match],
            match,
            "点击 8-B4「初步探索」的星星。不要点气泡或「扫荡」。"
            "战斗自己开始就进入战斗；出现「进入」再点「进入」。不要改点深入或完全探索。",
        )
    return _halt(
        task,
        clf,
        scene,
        "未找到初步探索",
        "已在 8-B4 选关页，但没有匹配到「初步探索」的星星。"
        "不会点「扫荡」，也不会改点深入或完全探索。",
    )


_HANDLERS = {
    "check_item": step_check_item,
    "accept_board": step_accept_board,
    "leave_association": step_leave_association,
    "reenter_association": step_reenter_association,
    "talk_dashu": step_talk_dashu,
    "talk_youth": step_talk_youth,
    "talk_on_stage": step_talk_on_stage,
    "talk_task_npc": step_talk_task_npc,
    "city_talk": step_city_talk,
    "skip_story": step_skip_story,
    "leave_stage": step_leave_stage,
    "explore": step_explore,
    "fight_stage": step_fight_stage,
    "enter_basic_starts_battle": step_enter_basic_starts_battle,
    "enter_3_20": step_enter_3_20,
    "return_3_20": step_return_3_20,
    "fight_3_23_2": step_fight_3_23_2,
    "fight_7_5_1": step_fight_7_5_1,
    "fight_8_b4_basic": step_fight_8_b4_basic,
    "find_8_b4": step_find_8_b4,
    "enter_8_b4_basic": step_enter_8_b4_basic,
    "fight_9_7_deep": step_fight_9_7_deep,
    "battle": step_battle,
    "claim": step_claim,
    "pending": step_pending,
    "enter_shop": step_enter_shop,
    "talk_metaya": step_talk_metaya,
    "leave_shop": step_leave_shop,
    "fight_5_a2": step_fight_5_a2,
    "fight_2_9": step_fight_2_9,
    "fight_2_20": step_fight_2_20,
    "enter_5_a2_basic": step_enter_5_a2_basic,
    "talk_lilitos_shopkeeper": step_talk_lilitos_shopkeeper,
    "find_1_19": step_find_1_19,
    "enter_1_19_basic": step_enter_1_19_basic,
    "travel_langren": step_travel_langren,
    "travel_home": step_travel_home,
    "find_5_a7": step_find_5_a7,
    "enter_5_a7_full": step_enter_5_a7_full,
    "fight_5_5": step_fight_5_5,
    "find_4_7": step_find_4_7,
    "find_4_2": step_find_4_2,
    "find_1_3": step_find_1_3,
    "enter_tavern": step_enter_tavern,
    "talk_hunter": step_talk_hunter,
    "leave_tavern": step_leave_tavern,
    "find_2_11": step_find_2_11,
    "skip_in_battle": step_skip_in_battle,
    "talk_mejita": step_talk_mejita,
    "find_4_21": step_find_4_21,
    "enter_4_21_basic": step_enter_4_21_basic,
}
