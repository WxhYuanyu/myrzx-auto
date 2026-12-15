"""日常「购买赛拉姆之星硬币」：图 3 北赛拉姆的赛拉姆之星里把硬币买空。

流程（只做这些）：
  北赛拉姆地区图 → 划到最右 → 点「赛拉姆之星」→ 点右下带「+」的硬币按钮
  → 列表里点「购买」→「是」→ 关「获得物品」→ 重复到买空
  → 右上返回 → 左下「离开」→ 回到地区图结束。金币不够不另外处理。
"""

from __future__ import annotations

from src.tasks import navigation, verbs
from src.tasks.base import PlannedAction, StepResult
from src.tasks.pudding_ticket import PuddingTicketTask
from src.tasks.shop_buy import ShopBuyTask
from src.vision.classify import classify_scene
from src.vision.types import Scene

_CONFIRM_TEMPLATES = ("shop_confirm_title", "shop_confirm_prompt", "shop_yes")


class SeramStarCoinTask(PuddingTicketTask):
    """复用 PuddingTicketTask 的导航工具，只重写购买硬币的主流程。"""

    name = "seram_star_coin"

    def __init__(self, ocr=None, specs=None) -> None:
        super().__init__(ocr=ocr, specs=specs)
        self.recipe.name = "购买赛拉姆之星硬币"
        self.recipe.quest_id = "seram_star_coin"
        self.bought_out = False     # 列表里已认到买空
        self.bought = 0             # 点过几次「购买」
        self.map_swipes = 0         # 地区图上划了几次（最多 2 次）

    def plan(self, image_bgr) -> StepResult:
        clf = classify_scene(image_bgr, self._scene_specs)
        for match in clf.matches:
            self._match_cache.setdefault(match.template_id, match)

        # 1. 「获得物品」
        loot = self._require(image_bgr, "loot_title")
        if clf.scene is Scene.LOOT_REWARD or loot is not None:
            return verbs.dismiss_loot(
                self,
                image_bgr,
                clf,
                finishes_quest=False,
                message="关掉购买后的「获得物品」，继续买赛拉姆之星硬币。不点「完成」。",
            )

        # 2. 确认框
        if any(self._require(image_bgr, tid) is not None for tid in _CONFIRM_TEMPLATES):
            yes = self._require(image_bgr, "shop_yes")
            return self._click_result(
                clf.scene,
                clf,
                self._with(clf, yes),
                yes,
                "确认购买赛拉姆之星硬币，点「是」。",
            )

        # 3. 硬币购买列表
        item = self._require(image_bgr, "seram_star_coin_item")
        if item is not None:
            buy = self._require(image_bgr, "shop_buy")
            disabled = self._require(image_bgr, "shop_buy_disabled")
            if not ShopBuyTask._is_sold_out(self, buy, disabled):
                self.bought += 1
                return self._click_result(
                    clf.scene,
                    clf,
                    self._with(clf, item, buy, disabled),
                    buy,
                    "点「赛拉姆之星硬币」这一行的「购买」，继续买直到买空。不点「购买全部」。",
                )
            self.bought_out = True
            message = "买空了，点列表右上角返回箭头回赛拉姆之星大厅。"
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(
                    kind="click", label="点击", x=986, y=515, message=message
                ),
                status="continue",
                message=message,
            )

        # 4. 赛拉姆之星大厅
        if self._require(image_bgr, "seram_star_hall_title") is not None:
            if not self.bought_out:
                message = "点大厅右下角带「+」的硬币按钮，打开购买列表；不点「兑换」。"
                point = (970, 1795)
            else:
                message = "硬币已买完，点大厅左下角「离开」回北赛拉姆地区图。"
                point = (100, 1810)
            return StepResult(
                scene=clf.scene,
                reason=clf.reason,
                matches=list(clf.matches),
                action=PlannedAction(
                    kind="click", label="点击", x=point[0], y=point[1], message=message
                ),
                status="continue",
                message=message,
            )

        # 5. 地区图
        if self._in_region(image_bgr):
            if self.bought_out:
                return StepResult(
                    scene=clf.scene,
                    reason=clf.reason,
                    matches=list(clf.matches),
                    action=None,
                    status="done",
                    message=self._done_message(),
                )
            if self._require(image_bgr, "seram_star_map_name") is not None:
                message = "点地图上的「赛拉姆之星」→。"
                return StepResult(
                    scene=clf.scene,
                    reason=clf.reason,
                    matches=list(clf.matches),
                    action=PlannedAction(
                        kind="click", label="点击", x=850, y=880, message=message
                    ),
                    status="continue",
                    message=message,
                )
            if self.map_swipes < 2:
                self.map_swipes += 1
                message = "地区图上没看到「赛拉姆之星」，把地图往左划一屏继续找。"
                return StepResult(
                    scene=clf.scene,
                    reason=clf.reason,
                    matches=list(clf.matches),
                    action=PlannedAction(
                        kind="swipe",
                        label="划动",
                        x=1000,
                        y=960,
                        x2=100,
                        y2=960,
                        message=message,
                    ),
                    status="continue",
                    message=message,
                )
            return self._halt(
                clf,
                "地区图已经划了 2 次，还是没认到「赛拉姆之星」，停下。",
            )

        # 6. 其余交给公共导航；没有动作再看城里「探险」
        step = navigation.step(self, image_bgr, clf)
        if step is not None:
            return step
        return self._plan_after_navigation(image_bgr, clf)

    def _done_message(self) -> str:
        return "赛拉姆之星硬币已买完，已离开赛拉姆之星回到北赛拉姆地区图。"
