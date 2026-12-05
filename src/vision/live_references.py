"""实机对照夹具：程序运行时加载 assets/reference/live 里的截图。

这些图属于应用程序资源，不只给 pytest 用。
编号和气泡仍然是点击的硬条件；夹具用来再挡一次已知的误点画面，
例如把 5-8 认成 5-5 的那一帧。
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src import config

logger = logging.getLogger("myrzx.vision.live_references")

REFERENCE_DIR = config.ASSETS_DIR / "reference" / "live"
MANIFEST_PATH = REFERENCE_DIR / "manifest.json"

# 整帧对照要很高才算同一画面，避免把只是同一地区、稍后出现气泡的视角挡住。
SCENE_MATCH_THRESHOLD = 0.92
_SCENE_WIDTH = 270
_SCENE_HEIGHT = 480


def _downscale(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.resize(image_bgr, (_SCENE_WIDTH, _SCENE_HEIGHT), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def load_reference_entries() -> tuple[dict, ...]:
    if not MANIFEST_PATH.is_file():
        logger.warning("找不到实机对照清单：%s", MANIFEST_PATH)
        return ()
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = []
    for raw in data.get("frames", []):
        path = REFERENCE_DIR / raw["file"]
        if not path.is_file():
            logger.warning("对照夹具缺失：%s", path)
            continue
        entries.append({**raw, "path": path})
    return tuple(entries)


def _scene_score(image_bgr: np.ndarray, ref_bgr: np.ndarray) -> float:
    a = _downscale(image_bgr)
    b = _downscale(ref_bgr)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    result = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)
    return float(result[0, 0])


def reference_blocks_click(image_bgr: np.ndarray, target_stage_id: str) -> tuple[bool, str]:
    """当前画面若与「这个目标不应点击」的实机夹具高度一致，就拦住点击。

    只使用 expect=no_click 且 target_stage_id 对得上的条目。
    某一天没接任务所以没有气泡的地区图，不能当成以后永远不点。
    """
    for entry in load_reference_entries():
        if entry.get("expect") != "no_click":
            continue
        if entry.get("target_stage_id") != target_stage_id:
            continue
        ref = cv2.imread(str(entry["path"]))
        if ref is None:
            continue
        score = _scene_score(image_bgr, ref)
        if score >= SCENE_MATCH_THRESHOLD:
            reason = entry.get("reason") or f"对照夹具 {entry['file']}"
            why = f"{reason}（对照分 {score:.3f}）"
            logger.info("实机对照夹具拦住点击：%s", why)
            return True, why
    return False, ""
