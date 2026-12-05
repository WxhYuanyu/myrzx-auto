"""看到「跳过剧情」时，不能把接取流程跳过，对话后的跳过也要能继续离开协会。"""

from __future__ import annotations

from src.tasks.daily_commission import DailyCommissionTask, Phase
from src.tasks.priority_flows import _TALK_STEPS, arm_visible_skip_story
from src.tasks.recipes import ALL_RECIPES, get_recipe
from src.vision.templates import templates_by_id


def _with_skip(image, templates):
    frame = image.copy()
    skip = templates_by_id(templates)["skip_story"].image_bgr
    height, width = skip.shape[:2]
    frame[16 : 16 + height, frame.shape[1] - width - 12 : frame.shape[1] - 12] = skip
    return frame


def _poison(templates, step: str, *, armed: bool = False) -> DailyCommissionTask:
    task = DailyCommissionTask(specs=templates, recipe=get_recipe("处理毒桶"))
    task.saw_continent = True
    task.pending_city = "莉安湖"
    task.step_index = task.recipe.steps.index(step)
    task.phase = Phase.ACCEPT if step == "accept_board" else Phase.GO_STAGE
    task.step_armed = armed
    return task


def test_every_written_quest_opens_the_board_before_looking_for_its_card():
    for recipe in ALL_RECIPES:
        if not recipe.flow or not recipe.steps:
            continue
        assert "accept_board" in recipe.steps, recipe.name
        assert recipe.steps[0] in {"accept_board", "check_item"}, recipe.name
        if recipe.steps[0] == "check_item":
            assert recipe.steps[1] == "accept_board", recipe.name


def test_seeing_skip_during_accept_does_not_leave_accept_board(walkthrough, templates):
    """协会室内就算看到跳过，也不能直接跳到第一条「跳过剧情」、开始找后面的任务。"""
    image = _with_skip(walkthrough["wt_association"], templates)
    task = _poison(templates, "accept_board")
    result = task.plan(image)
    assert task.recipe.steps[task.step_index] == "accept_board"
    assert task.phase is Phase.ACCEPT
    assert result.action is not None
    assert result.action.label in {"跳过剧情", "委托"}
    first_skip = task.recipe.steps.index("skip_story")
    assert task.step_index != first_skip


def test_skip_after_talk_dashu_arms_the_following_skip_step(walkthrough, templates):
    image = _with_skip(walkthrough["wt_association"], templates)
    task = _poison(templates, "talk_dashu", armed=True)
    result = task.plan(image)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "跳过剧情"
    assert task.recipe.steps[task.step_index] == "skip_story"
    assert task.step_index == task.recipe.steps.index("talk_dashu") + 1
    assert task.step_armed is True
    assert task.phase is Phase.GO_STAGE


def test_after_association_skip_leaves_the_room_instead_of_waiting(walkthrough, templates):
    task = _poison(templates, "skip_story", armed=True)
    result = task.plan(walkthrough["wt_association"])
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "离开"
    assert task.recipe.steps[task.step_index] == "leave_association"


def test_later_talk_skip_does_not_jump_back_to_the_first_skip(walkthrough, templates):
    """处理毒桶有两次跳过：关卡上对话后的跳过不能回到协会那一次。"""
    image = _with_skip(walkthrough["wt_association"], templates)
    task = _poison(templates, "talk_youth")
    result = task.plan(image)
    first_skip = task.recipe.steps.index("skip_story")
    assert result.action is not None
    assert result.action.label == "跳过剧情"
    assert task.recipe.steps[task.step_index] == "skip_story"
    assert task.step_index == task.recipe.steps.index("talk_youth") + 1
    assert task.step_index != first_skip
    assert task.step_armed is True



def _recipe(name: str, location: str | None = None):
    matches = [r for r in ALL_RECIPES if r.name == name]
    if location:
        matches = [r for r in matches if r.location is not None and r.location.name == location]
    assert matches, (name, location)
    return matches[0]


def _talk_skip_sites():
    sites = []
    for recipe in ALL_RECIPES:
        if not recipe.flow or not recipe.steps:
            continue
        loc = recipe.location.name if recipe.location is not None else ""
        steps = recipe.steps
        for index, step in enumerate(steps[:-1]):
            if step in _TALK_STEPS and steps[index + 1] == "skip_story":
                sites.append((recipe.name, loc, index, step))
    return sites


def test_every_talk_then_skip_is_armed_on_the_matching_skip():
    """所有「对话后紧跟跳过」的委托都走同一套逻辑，不能再跳回第一条跳过。"""
    sites = _talk_skip_sites()
    assert sites, "至少应有对话后跳过的委托"
    for name, loc, index, step in sites:
        recipe = _recipe(name, loc or None)
        task = DailyCommissionTask(specs=[], recipe=recipe)
        task.step_index = index
        task.phase = Phase.GO_STAGE
        task.step_armed = True
        arm_visible_skip_story(task)
        assert task.recipe.steps[task.step_index] == "skip_story", (name, loc, step, index)
        assert task.step_index == index + 1, (name, loc, step, index, task.step_index)
        assert task.step_armed is True, (name, loc, step)


def test_post_battle_skip_is_armed_after_rewards():
    for name, loc in (
        ("保护维修工", "南赛拉姆"),
        ("受困的同伴", "利特利尔大区"),
        ("温泉治疗", "莉安湖"),
    ):
        recipe = _recipe(name, loc)
        battle_at = recipe.steps.index("battle")
        assert recipe.steps[battle_at + 1] == "skip_story", (name, loc)
        task = DailyCommissionTask(specs=[], recipe=recipe)
        task.step_index = battle_at
        task.phase = Phase.GO_STAGE
        task.battle_reward_seen = True
        arm_visible_skip_story(task)
        assert task.step_index == battle_at + 1, name
        assert task.recipe.steps[task.step_index] == "skip_story", name
        assert task.step_armed is True, name


def test_post_battle_skip_does_not_arm_before_rewards():
    recipe = _recipe("保护维修工", "南赛拉姆")
    battle_at = recipe.steps.index("battle")
    task = DailyCommissionTask(specs=[], recipe=recipe)
    task.step_index = battle_at
    task.phase = Phase.GO_STAGE
    task.battle_reward_seen = False
    arm_visible_skip_story(task)
    assert task.step_index == battle_at
    assert task.step_armed is False


def test_plan_arms_post_battle_skip_when_rewards_already_taken(walkthrough, templates):
    image = _with_skip(walkthrough["wt_association"], templates)
    recipe = _recipe("保护维修工", "南赛拉姆")
    task = DailyCommissionTask(specs=templates, recipe=recipe)
    task.saw_continent = True
    task.step_index = recipe.steps.index("battle")
    task.phase = Phase.GO_STAGE
    task.battle_reward_seen = True
    result = task.plan(image)
    assert result.action is not None
    assert result.action.kind == "click"
    assert result.action.label == "跳过剧情"
    assert task.recipe.steps[task.step_index] == "skip_story"
    assert task.step_index == recipe.steps.index("battle") + 1
    assert task.step_armed is True
