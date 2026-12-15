"""桌面 UI 展示用的任务清单。

只列出已经写进脚本且可跑的委托；「冒险小队寻求支援」仍是 pending，不展示。
同名「保证商路畅通」按地点拆成南赛拉姆和浪人岬两条。
"""

from __future__ import annotations

from dataclasses import dataclass

from src.tasks.daily_sweep import recipes_in_sweep_order
from src.tasks.recipes import ALL_RECIPES, CommissionRecipe, CommissionTier
from src.tasks.shop_buy import SHOP_ITEMS

SHOP_TASK_ID = "shop"
PUDDING_TICKET_TASK_ID = "pudding_ticket"
SERAM_STAR_COIN_TASK_ID = "seram_star_coin"
SWEEP_2_11_3_TASK_ID = "sweep_2_11_3"
WEEKLY_CRYSTAL_MINE = "weekly_crystal_mine"
WEEKLY_FOREST_CASTLE = "weekly_forest_castle"
WEEKLY_CHALLENGE = "weekly_challenge"
EGG_HATCH_TASK_ID = "egg_hatch"
EGG_HATCH_PUDDING_TASK_ID = "egg_hatch_pudding"
EVENT_DOUBLE_MINE = "event_double_mine"
EVENT_DOUBLE_SLIME = "event_double_slime"

SHOP_GOODS: tuple[str, ...] = tuple(item.name for item in SHOP_ITEMS)

TIER_LABELS = {
    CommissionTier.HIGH: "高级",
    CommissionTier.MEDIUM: "中级",
    CommissionTier.LOW: "低级",
}


@dataclass(frozen=True)
class CatalogItem:
    """界面上的一条可勾选任务。"""

    task_id: str
    name: str
    kind: str  # shop / commission / weekly
    place: str = ""
    tier: str = ""  # 高级 / 中级 / 低级，仅委托
    goods: tuple[str, ...] = ()
    implemented: bool = True
    note: str = ""


def display_place(recipe: CommissionRecipe) -> str:
    """地点显示名。王城在界面里写全称；浪人岬保持「岬」，不要写成屿或岑。"""
    place = recipe.location
    if place is None:
        return ""
    if place.id == "lilitos":
        return "王城莉莉托斯"
    return place.name


def is_runnable_commission(recipe: CommissionRecipe) -> bool:
    """已经写进脚本、可以跑的委托。pending 的不进界面。"""
    return recipe.flow != "pending"


def runnable_commissions() -> tuple[CommissionRecipe, ...]:
    """按高 / 中 / 低，同档内按图号顺序（低级里南赛拉姆先于浪人岬）。"""
    items: list[CommissionRecipe] = []
    for tier in CommissionTier:
        for recipe in recipes_in_sweep_order(tier):
            if is_runnable_commission(recipe):
                items.append(recipe)
    return tuple(items)


def shop_item() -> CatalogItem:
    return CatalogItem(
        task_id=SHOP_TASK_ID,
        name="购买商品",
        kind="shop",
        place="任意一座城的金币商店",
        goods=SHOP_GOODS,
        implemented=True,
        note="对应 --live --shop。不会点「购买全部」「兑换」「时装」「氪金」。",
    )


def pudding_item() -> CatalogItem:
    return CatalogItem(
        task_id=PUDDING_TICKET_TASK_ID,
        name="兑换布丁挑战券",
        kind="pudding",
        place="图3 北赛拉姆 3-B",
        goods=("布丁挑战券",),
        implemented=True,
        note=(
            "北赛拉姆地区图点 3-B（默认视角可见，不滑动）→ 右下「兑换」→ "
            "「物品兑换」前 4 行各点「兑换」→「确定」→ 关掉「获得物品」。"
            "0/1 或没弹窗的行跳过。不点「进入」「战阵」「扫荡」「打造」。"
        ),
    )


def seram_star_coin_item() -> CatalogItem:
    return CatalogItem(
        task_id=SERAM_STAR_COIN_TASK_ID,
        name="购买赛拉姆之星硬币",
        kind="seram_star_coin",
        place="图3 北赛拉姆 赛拉姆之星",
        goods=("赛拉姆之星硬币",),
        implemented=True,
        note=(
            "北赛拉姆地区图划到最右点「赛拉姆之星」→ 右下带「+」的硬币按钮 → "
            "列表「购买」→「是」→ 关「获得物品」→ 重复到买空 → 右上返回 → 左下「离开」。"
            "金币不够不另外处理。不点「兑换」。"
        ),
    )


def challenge_item() -> CatalogItem:
    """日常挑战赛：内部 id 仍叫 weekly_challenge，用户已有的勾选和选城不会丢。"""
    return CatalogItem(
        task_id=WEEKLY_CHALLENGE,
        name="挑战赛",
        kind="daily",
        place="所选城的协会（城可在本项里选）",
        implemented=True,
        note=(
            "去所选城的协会→点左下「挑战赛」→点「开始匹配」打一轮，自动战斗，结算点「触摸继续」；"
            "连点 3 次「开始匹配」都进不去就点「离开」并退出协会。"
            "可选城：王城莉莉托斯 / 莉安湖 / 北赛拉姆 / 南赛拉姆 / 浪人岬。"
            "不点「徽章兑换」「战阵登记」「排行榜」「?」「扫荡」「兑换」「战阵」。"
        ),
    )


def egg_hatch_item() -> CatalogItem:
    return CatalogItem(
        task_id=EGG_HATCH_TASK_ID,
        name="自助孵蛋",
        kind="egg_hatch",
        place="任意一座城的农场 · 培育室",
        implemented=True,
        note=(
            "在任意城点「农场」→「培育室」；先点一次「派遣」（弹框点「是」）。"
            "点空巢放蛋：先白色（只看第一张卡），白色没了用绿色（跳过 3 种禁用蛋），满屏往右划；"
            "没空巢或白绿都用完后点「农场」回牧场、「出门」回城。"
            "不点「装填」「收取」「抽蛋」「扫荡」「兑换」「战阵」。"
        ),
    )


def egg_hatch_pudding_item() -> CatalogItem:
    return CatalogItem(
        task_id=EGG_HATCH_PUDDING_TASK_ID,
        name="孵布丁史莱姆",
        kind="egg_hatch_pudding",
        place="任意一座城的农场 · 培育室",
        implemented=True,
        note=(
            "进培育室不点「派遣」；选蛋页点绿色筛选，只放绿框的布丁史莱姆蛋；"
            "选蛋页没有这种蛋就直接收尾回城。孵好后请手动去培育所收取。"
            "不点「装填」「收取」「抽蛋」「扫荡」「兑换」「战阵」。"
            "和「自助孵蛋」互斥：同一时间只能勾一个。"
        ),
    )


def sweep_2_11_3_item() -> CatalogItem:
    return CatalogItem(
        task_id=SWEEP_2_11_3_TASK_ID,
        name="扫荡 2-11-3",
        kind="sweep_2_11_3",
        place="图2 莉安湖 2-11-3",
        implemented=True,
        note=(
            "莉安湖 2-11 选关页选中「完全探索」（2-11-3）后点「扫荡」，"
            "处理战斗/事件与「获得物品」再回选关页。次数在下方输入框里调，默认 10 次。"
            "不点「进入」「战阵」「下一关卡」「兑换」。"
        ),
    )


def weekly_items() -> tuple[CatalogItem, ...]:
    return (
        CatalogItem(
            task_id=WEEKLY_CRYSTAL_MINE,
            name="结晶矿洞",
            kind="weekly",
            implemented=True,
            note="每周可独立启用。没有难度、次数或队伍设置。流程：大地图长按南赛拉姆→城里「探险」→地区图长按「结晶矿洞」→矿坑 1~6 层，小怪点「驱逐」、矿物点「开采」，第 6 层打完停。",
        ),
        CatalogItem(
            task_id=WEEKLY_FOREST_CASTLE,
            name="林中古堡",
            kind="weekly",
            implemented=True,
            note=(
                "回浪人岬地区，横向划两次、再下划一次后长按「林中古堡」进入；"
                "本层找怪→「驱赶」→领奖，没有怪就下划换层，最后点「离开」。"
                "不点「打造」「兑换」「战阵」「扫荡」。"
            ),
        ),
    )


def event_items() -> tuple[CatalogItem, ...]:
    """活动：和日常、周常并列的一类，限时/常驻活动放这里。"""
    return (
        CatalogItem(
            task_id=EVENT_DOUBLE_MINE,
            name="双倍矿洞",
            kind="event",
            implemented=True,
            note=(
                "回莉莉托斯地区，点底部「矿洞」进洞；划到第 10 层，"
                "按蓝、绿、黄、红的顺序点矿并「开采」，红打完再回到蓝，一直循环。"
                "不点「扫荡」「兑换」「战阵」「购买」。"
            ),
        ),
        CatalogItem(
            task_id=EVENT_DOUBLE_SLIME,
            name="双倍粘液",
            kind="event",
            implemented=True,
            note=(
                "回北赛拉姆地区，点 3-B 进选关页；点双倍关再点「进入」，自动战斗，"
                "胜利/领奖点一下继续，反复刷。连续 2 次进不去就停。"
                "不点「战阵」「扫荡」「兑换」「购买」。"
            ),
        ),
    )


def commission_item(recipe: CommissionRecipe) -> CatalogItem:
    return CatalogItem(
        task_id=recipe.quest_id,
        name=recipe.name,
        kind="commission",
        place=display_place(recipe),
        tier=TIER_LABELS[recipe.tier],
        implemented=True,
    )


def commission_groups() -> list[tuple[str, tuple[CatalogItem, ...]]]:
    """按高级、中级、低级分组，便于界面扩展后续任务。"""
    groups: list[tuple[str, tuple[CatalogItem, ...]]] = []
    for tier in CommissionTier:
        rows = tuple(
            commission_item(recipe)
            for recipe in recipes_in_sweep_order(tier)
            if is_runnable_commission(recipe)
        )
        groups.append((TIER_LABELS[tier], rows))
    return groups


def all_catalog_items() -> tuple[CatalogItem, ...]:
    commissions = tuple(commission_item(recipe) for recipe in runnable_commissions())
    return (
        shop_item(),
        pudding_item(),
        seram_star_coin_item(),
        challenge_item(),
        sweep_2_11_3_item(),
        egg_hatch_item(),
        egg_hatch_pudding_item(),
    ) + commissions + weekly_items() + event_items()


def default_checked_ids() -> list[str]:
    """默认勾选已可跑的日常（含购买商品）和两个周常；两个孵蛋项默认都不勾。"""
    return [
        item.task_id
        for item in all_catalog_items()
        if item.task_id not in {EGG_HATCH_TASK_ID, EGG_HATCH_PUDDING_TASK_ID}
    ]


def catalog_by_id() -> dict[str, CatalogItem]:
    return {item.task_id: item for item in all_catalog_items()}


def pending_commission_names() -> frozenset[str]:
    return frozenset(recipe.name for recipe in ALL_RECIPES if recipe.flow == "pending")
