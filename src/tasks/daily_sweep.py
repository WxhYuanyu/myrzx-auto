"""每日委托按高 / 中 / 低三档扫城。

从图1开始，一个地区一个地区看：先把所有高级做完，再从头扫一遍做中级，
最后再从头扫一遍做低级。一天最多 6 次；单条做完先不点「完成」。

可选的 allowed_ids 只给桌面 UI 勾选过滤用。命令行直接 --live 不传这个参数，
行为与原来完全一致，仍扫全部已收录且可跑的委托。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src import config
from src.tasks.locations import (
    BEI_SERAM,
    LANGREN,
    LIANHU,
    LILITOS,
    LITRILE,
    MapPlace,
    NAN_SERAM,
    NAR,
    SAINT_CASARE,
    TURANDON,
)
from src.tasks.recipes import ALL_RECIPES, CommissionRecipe, CommissionTier

# 图6 暂定为圣卡萨雷斯：它是克里斯汀里还没在表上出现的那座城。若编号不对，改这里即可。
MAP_PLACES: tuple[tuple[int, MapPlace], ...] = (
    (1, LILITOS),
    (2, LIANHU),
    (3, BEI_SERAM),
    (4, NAN_SERAM),
    (5, LANGREN),
    (6, SAINT_CASARE),
    (7, NAR),
    (8, LITRILE),
    (9, TURANDON),
)

_PLACE_CHAPTER: dict[str, int] = {place.id: chapter for chapter, place in MAP_PLACES}
_PLACE_BY_ID: dict[str, MapPlace] = {place.id: place for _, place in MAP_PLACES}


def chapter_of(place: MapPlace | None) -> int | None:
    if place is None:
        return None
    return _PLACE_CHAPTER.get(place.id)


def map_label(chapter: int, place: MapPlace) -> str:
    # 王城莉莉托斯在表里常写成莉莉托斯。
    short = "莉莉托斯" if place.id == "lilitos" else place.name
    return f"图{chapter} {short}"


def _is_allowed(recipe: CommissionRecipe, allowed_ids: frozenset[str] | None) -> bool:
    """allowed_ids 为 None 表示不过滤（命令行默认）。"""
    if allowed_ids is None:
        return True
    return recipe.quest_id in allowed_ids


def recipes_in_sweep_order(
    tier: CommissionTier,
    allowed_ids: frozenset[str] | None = None,
) -> tuple[CommissionRecipe, ...]:
    """某一档里，按图号从1到9，同一张图保持表中顺序。

    传入 allowed_ids 时只保留勾选的委托。不传则与原来一样，包含该档全部已登记项。
    """
    grouped: dict[int, list[CommissionRecipe]] = {}
    for recipe in ALL_RECIPES:
        if recipe.tier is not tier:
            continue
        if not _is_allowed(recipe, allowed_ids):
            continue
        chapter = chapter_of(recipe.location)
        if chapter is None:
            continue
        grouped.setdefault(chapter, []).append(recipe)
    ordered: list[CommissionRecipe] = []
    for chapter, _place in MAP_PLACES:
        ordered.extend(grouped.get(chapter, ()))
    return tuple(ordered)


def places_for_tier(
    tier: CommissionTier,
    allowed_ids: frozenset[str] | None = None,
) -> tuple[tuple[int, MapPlace], ...]:
    """这一档需要查看的地区，仍按图1到图9，没有该档委托的图会跳过。"""
    wanted = {
        recipe.location.id
        for recipe in recipes_in_sweep_order(tier, allowed_ids=allowed_ids)
        if recipe.location
    }
    return tuple((chapter, place) for chapter, place in MAP_PLACES if place.id in wanted)


def sweep_plan_text() -> str:
    lines = [
        "每日委托按高 / 中 / 低三档扫城（原先叫优先 / 次级 / 最后）。",
        "从图1开始一个地区一个地区看：先做完所有高级，再从头扫中级，最后再扫低级。",
        f"一天最多 {config.DAILY_COMMISSION_CAP} 次；单条做完先不点「完成」，六次后用 --live --claim 一起领。",
        "「热情的冒险者」仍只打 9-7-1 三次，不用表里的 9-17-1。",
        "图6 暂按圣卡萨雷斯（表里还没有委托）；若编号不对，告诉我即可。",
        "",
    ]
    for tier in CommissionTier:
        lines.append(f"【{tier.zh_name}级】")
        current_chapter: int | None = None
        for recipe in recipes_in_sweep_order(tier):
            chapter = chapter_of(recipe.location)
            if chapter is None or recipe.location is None:
                continue
            if chapter != current_chapter:
                lines.append(f"  {map_label(chapter, recipe.location)}")
                current_chapter = chapter
            extra = f"：{recipe.stage_label}" if recipe.stage_label else ""
            pending = "（流程还没走查）" if recipe.flow == "pending" else ""
            lines.append(f"    - {recipe.name}{extra}{pending}")
        if current_chapter is None:
            lines.append("  （这一档还没有委托）")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def first_recipe_for_sweep(
    allowed_ids: frozenset[str] | None = None,
) -> CommissionRecipe:
    if allowed_ids is None:
        high = recipes_in_sweep_order(CommissionTier.HIGH)
        if not high:
            raise RuntimeError("没有高级委托，无法开始扫城。")
        return high[0]
    for tier in CommissionTier:
        ordered = recipes_in_sweep_order(tier, allowed_ids=allowed_ids)
        if ordered:
            return ordered[0]
    raise RuntimeError("已勾选的委托里没有可扫的项目。")


@dataclass
class SweepState:
    """当前扫到哪一档、哪一张图、已经做完几条。"""

    tier: CommissionTier = CommissionTier.HIGH
    place_id: str = LILITOS.id
    completed: int = 0
    # 接取之后才失败的条数：游戏里接了就算用掉一次，所以它也要算进上限。
    failed_after_accept: int = 0
    # 这一档里已经在今天做过的 quest_id，避免同一条反复接。
    finished_ids: set[str] = field(default_factory=set)
    # 真正占了每日次数、活已经干完的委托（不含 skip）。给 UI 标「待领取」。
    done_ids: list[str] = field(default_factory=list)
    # 中途失败、已经跳过不再重试的委托。接取后失败也占一次每日次数，给 UI 标「失败」。
    failed_ids: set[str] = field(default_factory=set)
    # None 表示不过滤，与命令行 --live 默认行为一致。
    allowed_ids: frozenset[str] | None = None
    # 今天已经看过委托板的城（看过就等于知道这城有没有货）。
    inspected_places: set[str] = field(default_factory=set)
    # 看板时顺手记下的「更低档、且用户勾选过」的 quest_id，按城分组。
    spotted_by_place: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def start(cls, allowed_ids: frozenset[str] | None = None) -> "SweepState":
        first = first_recipe_for_sweep(allowed_ids=allowed_ids)
        place_id = first.location.id if first.location is not None else LILITOS.id
        return cls(tier=first.tier, place_id=place_id, allowed_ids=allowed_ids)

    @property
    def place(self) -> MapPlace:
        return _PLACE_BY_ID[self.place_id]

    def travel_recipe(self) -> CommissionRecipe:
        """去当前地区用的配方：优先挑这一档、这一图里还没做的第一条。"""
        for recipe in recipes_in_sweep_order(self.tier, allowed_ids=self.allowed_ids):
            if recipe.location is not None and recipe.location.id == self.place_id:
                if recipe.quest_id not in self.finished_ids:
                    return recipe
        for recipe in recipes_in_sweep_order(self.tier, allowed_ids=self.allowed_ids):
            if recipe.location is not None and recipe.location.id == self.place_id:
                return recipe
        return first_recipe_for_sweep(allowed_ids=self.allowed_ids)

    def candidates_here(self) -> tuple[CommissionRecipe, ...]:
        return tuple(
            recipe
            for recipe in recipes_in_sweep_order(self.tier, allowed_ids=self.allowed_ids)
            if recipe.location is not None
            and recipe.location.id == self.place_id
            and recipe.quest_id not in self.finished_ids
        )

    def lower_tier_recipes_here(self) -> tuple[CommissionRecipe, ...]:
        """当前城、比当前档更低、用户勾选过、还没做完的委托。"""
        wanted = int(self.tier)
        found: list[CommissionRecipe] = []
        for tier in CommissionTier:
            if int(tier) <= wanted:
                continue
            for recipe in recipes_in_sweep_order(tier, allowed_ids=self.allowed_ids):
                if recipe.location is None or recipe.location.id != self.place_id:
                    continue
                if recipe.quest_id in self.finished_ids:
                    continue
                found.append(recipe)
        return tuple(found)

    def record_board_scan(self, place_id: str, spotted_quest_ids) -> None:
        """记下「这座城看过板了」，以及板上有哪些更低档的勾选委托。空也算看过。"""
        self.inspected_places.add(place_id)
        bucket = self.spotted_by_place.setdefault(place_id, set())
        bucket.update(str(quest_id) for quest_id in spotted_quest_ids)

    def place_worth_visiting(self, tier: CommissionTier, place_id: str) -> bool:
        """这一档还要不要专门跑一趟这座城：没看过就直接去；看过则只在记过有货时去。"""
        if place_id not in self.inspected_places:
            return True
        spotted = self.spotted_by_place.get(place_id, set())
        for recipe in recipes_in_sweep_order(tier, allowed_ids=self.allowed_ids):
            if recipe.location is None or recipe.location.id != place_id:
                continue
            if recipe.quest_id in self.finished_ids:
                continue
            if recipe.quest_id in spotted:
                return True
        return False

    def advance_place_or_tier(self) -> bool:
        """当前图这一档看完了。还有值得去的下一站则返回 True；三档都扫完返回 False。

        看过板、又没记到这一档有货的城直接跳过，不再专门跑一趟。
        """
        places = places_for_tier(self.tier, allowed_ids=self.allowed_ids)
        ids = [place.id for _, place in places]
        try:
            index = ids.index(self.place_id)
        except ValueError:
            index = -1
        for place_id in ids[index + 1 :]:
            if self.place_worth_visiting(self.tier, place_id):
                self.place_id = place_id
                return True
        tier = self.tier
        while tier is not CommissionTier.LOW:
            tier = CommissionTier(int(tier) + 1)
            self.tier = tier
            for place_id in [place.id for _, place in places_for_tier(tier, allowed_ids=self.allowed_ids)]:
                if self.place_worth_visiting(tier, place_id):
                    self.place_id = place_id
                    return True
        return False

    def mark_done(self, recipe: CommissionRecipe) -> None:
        self.finished_ids.add(recipe.quest_id)
        if recipe.quest_id not in self.done_ids:
            self.done_ids.append(recipe.quest_id)
        self.completed += 1

    def skip(self, recipe: CommissionRecipe) -> None:
        """这条今天做不了（例如背包里没有所需物品），不算占用每日次数。"""
        self.finished_ids.add(recipe.quest_id)

    def fail(self, recipe: CommissionRecipe, accepted: bool = False) -> None:
        """这条跑到一半失败（找不到小孩、缺按钮、卡住）。

        接取后失败也占一次每日次数（accepted=True），也不再选中它。
        """
        self.finished_ids.add(recipe.quest_id)
        self.failed_ids.add(recipe.quest_id)
        if accepted:
            self.failed_after_accept += 1

    def cap_reached(self) -> bool:
        return self.completed + self.failed_after_accept >= config.DAILY_COMMISSION_CAP
