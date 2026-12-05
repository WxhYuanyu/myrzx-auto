"""任务点选旗的纯判定核心（5a）：编号对 + 旁边有任务对话气泡才点。

旗子模板只用来找候选位置和点击坐标，不再是点击门槛（不看过阈值）。
本模块不接任何现有任务步骤、不接 live；编号读取由调用方注入。
只依赖 vision 层，不 import priority_flows（后者将来反向 import 本模块）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from src.vision.match import find_template
from src.vision.stage_id import read_stage_id_from_match
from src.vision.templates import TemplateSpec
from src.vision.types import Match

logger = logging.getLogger("myrzx.task.stage_flag_pick")

# 给一张整帧 BGR 图和一个候选旗 Match，返回读到的编号；读不到返回 None。
StageIdReader = Callable[[np.ndarray, Match], str | None]

FLAG_PREFIX = "stage_flag_"
# 两个候选中心横、纵向距离都 ≤ 40 像素就算同一面旗。
CANDIDATE_DEDUP_DIST = 40


def stage_flag_click_ok(
    target_stage_id: str,
    read_id: str | None,
    nearby_bubbles: Sequence[Match],
) -> tuple[bool, str]:
    """纯判定：编号与气泡都对上才点。不看旗子分数、不看地标。"""
    if not nearby_bubbles:
        return False, "这面旗旁边没有对应的任务对话圈，不点，继续找"
    if read_id is None:
        return False, "旗子上读不到编号，不点，继续找"
    if read_id != target_stage_id:
        return False, f"读到的编号是 {read_id}，不是 {target_stage_id}，不点，继续找"
    return True, f"编号 {target_stage_id} 和旁边的任务对话圈都对上"


@dataclass(frozen=True)
class StageFlagPick:
    flag: Match                 # 要点的旗子（点击坐标用它的 box）
    stage_id: str               # 读到并对上的编号
    bubbles: tuple[Match, ...]  # 它旁边的气泡
    reason: str


def _same_candidate(a: Match, b: Match) -> bool:
    ax, ay = a.box.center
    bx, by = b.box.center
    return abs(ax - bx) <= CANDIDATE_DEDUP_DIST and abs(ay - by) <= CANDIDATE_DEDUP_DIST


def collect_flag_candidates(
    image_bgr: np.ndarray,
    by_id: Mapping[str, TemplateSpec],
    own_template_id: str,
) -> list[Match]:
    """收集候选旗：目标模板自己的最佳位置排第一，其余旗模板按分数降序。

    全部用 threshold=0.0、ocr=None 取最佳位置，不做分数过滤，避免 OCR 文字
    命中混进候选。按 CANDIDATE_DEDUP_DIST 去重，先出现的优先保留。
    """
    ordered: list[Match] = []
    if own_template_id in by_id:
        own = find_template(image_bgr, by_id[own_template_id], threshold=0.0, ocr=None)
        if own is not None:
            ordered.append(own)

    others: list[Match] = []
    for template_id, spec in by_id.items():
        if not template_id.startswith(FLAG_PREFIX) or template_id == own_template_id:
            continue
        match = find_template(image_bgr, spec, threshold=0.0, ocr=None)
        if match is not None:
            others.append(match)
    others.sort(key=lambda m: m.score, reverse=True)
    ordered.extend(others)

    unique: list[Match] = []
    for match in ordered:
        if any(_same_candidate(match, kept) for kept in unique):
            continue
        unique.append(match)
    return unique


def pick_stage_flag(
    image_bgr: np.ndarray,
    candidates: Sequence[Match],
    bubbles: Sequence[Match],
    target_stage_id: str,
    *,
    reader: StageIdReader | None,
    is_near: Callable[[Match, Match], bool],
) -> StageFlagPick | None:
    """逐个候选判定：旁边无气泡就跳过（且不调用 reader 省 OCR）；编号对上才点。"""
    if reader is None:
        logger.info("没有注入编号读取，无法确认旗子编号，不点")
        return None

    for candidate in candidates:
        nearby = [bubble for bubble in bubbles if is_near(candidate, bubble)]
        if not nearby:
            continue
        read_id = reader(image_bgr, candidate)
        ok, reason = stage_flag_click_ok(target_stage_id, read_id, nearby)
        if ok:
            return StageFlagPick(
                flag=candidate,
                stage_id=read_id,
                bubbles=tuple(nearby),
                reason=reason,
            )
        cx, cy = candidate.box.center
        logger.info("候选旗中心 (%d, %d) 不点：%s", cx, cy, reason)
    return None


def make_stage_id_reader(
    detector: Callable[[np.ndarray], list[tuple[str, float]]] | None = None,
) -> StageIdReader:
    """把 read_stage_id_from_match 包成 StageIdReader；不创建引擎、不顶层调用。"""

    def _read(image_bgr: np.ndarray, match: Match) -> str | None:
        return read_stage_id_from_match(image_bgr, match, detector=detector).stage_id

    return _read
