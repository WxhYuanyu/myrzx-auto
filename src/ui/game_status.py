"""模拟器在线检查（ADB device）。可注入依赖，便于单测。

「在线」定义为：能找到 adb，并且有状态为 device 的设备。
不截图、不点击游戏。窗口标题仅作可选辅助信息。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from src import config


@dataclass(frozen=True)
class GameStatus:
    online: bool
    label: str
    detail: str
    serial: str | None = None

    def to_dict(self) -> dict:
        return {
            "online": self.online,
            "label": self.label,
            "detail": self.detail,
            "serial": self.serial,
        }


OFFLINE_HINT = "请先打开模拟器（MuMu 等）并进入游戏，再点一键开始。"
# 界面探测时的扫描上限：端口数少一点、单端口超时短一点，别把窗口卡住。
PROBE_SCAN_MAX_PORTS = 12
PROBE_SCAN_TIMEOUT = 1.0


def probe_emulator_online(
    *,
    find_adb: Callable[[], str] | None = None,
    list_devices: Callable[[str], dict[str, str]] | None = None,
    try_connect: Callable[[str, str], None] | None = None,
    preferred_serial: str | None = None,
    scan_devices: Callable[[str], dict[str, str]] | None = None,
) -> GameStatus:
    """检查模拟器 ADB 是否在线。

    find_adb / list_devices / try_connect 可注入。
    try_connect(adb_path, serial) 在首选端口还不是 device 时可选尝试连接。
    scan_devices(adb_path) 可选：常见端口都不在线时自动扫描本机端口；
    不传就不扫描（单测注入假 adb 时不会去碰真机）。
    """
    preferred = preferred_serial or config.ADB_SERIAL
    find = find_adb
    list_fn = list_devices
    connect_fn = try_connect

    if find is None or list_fn is None or connect_fn is None:
        from src.adb_io import find_adb_path, list_adb_devices, _run_adb

        if find is None:
            find = find_adb_path
        if list_fn is None:
            list_fn = list_adb_devices
        if connect_fn is None:

            def connect_fn(adb_path: str, serial: str) -> None:
                # 短超时，避免卡死窗口轮询线程。
                _run_adb(adb_path, ["connect", serial], timeout=3.0)

    assert find is not None and list_fn is not None

    try:
        adb_path = find()
    except Exception as exc:  # noqa: BLE001 - 状态探测不应抛到 UI
        return GameStatus(
            online=False,
            label="模拟器未连接",
            detail=f"找不到 adb：{exc}。{OFFLINE_HINT}",
        )

    try:
        devices = list_fn(adb_path)
    except Exception as exc:  # noqa: BLE001
        return GameStatus(
            online=False,
            label="模拟器未连接",
            detail=f"adb devices 失败：{exc}。{OFFLINE_HINT}",
        )

    if devices.get(preferred) == "device":
        return GameStatus(
            online=True,
            label="模拟器在线",
            detail=f"已连接 {preferred}。可以开始跑任务。",
            serial=preferred,
        )

    # 首选端口还不在线时，短超时试连一次，再查设备列表。
    if connect_fn is not None:
        try:
            connect_fn(adb_path, preferred)
            devices = list_fn(adb_path)
        except Exception:  # noqa: BLE001
            pass

    if devices.get(preferred) == "device":
        return GameStatus(
            online=True,
            label="模拟器在线",
            detail=f"已连接 {preferred}。可以开始跑任务。",
            serial=preferred,
        )

    for serial, state in devices.items():
        if state == "device":
            return GameStatus(
                online=True,
                label="模拟器在线",
                detail=f"已连接 {serial}。可以开始跑任务。",
                serial=serial,
            )

    # 常见端口都没中：自动扫描本机监听端口，其他模拟器不用用户自己填端口。
    if scan_devices is not None:
        try:
            scanned = scan_devices(adb_path)
        except Exception:  # noqa: BLE001 - 扫描失败不该顶掉已有的离线结论
            scanned = {}
        for serial, state in scanned.items():
            if state == "device":
                return GameStatus(
                    online=True,
                    label="模拟器在线",
                    detail=f"已自动连上 {serial}。可以开始跑任务。",
                    serial=serial,
                )

    listed = "、".join(f"{s}={st}" for s, st in devices.items()) if devices else "无"
    return GameStatus(
        online=False,
        label="模拟器未连接",
        detail=f"当前没有可用的 ADB 设备（{listed}）。{OFFLINE_HINT}",
    )


def probe_emulator_auto() -> GameStatus:
    """真实环境用：常见端口都不在线时自动扫描本机监听端口。

    界面轮询不能卡太久，扫描的端口数和单端口超时都比实机连接收得紧。
    """
    from src.adb_io import scan_adb_devices

    def scan(adb_path: str) -> dict[str, str]:
        return scan_adb_devices(
            adb_path,
            max_ports=PROBE_SCAN_MAX_PORTS,
            connect_timeout=PROBE_SCAN_TIMEOUT,
        )

    return probe_emulator_online(scan_devices=scan)


def online_status_for_tests(
    *,
    online: bool = True,
    serial: str = "127.0.0.1:16384",
) -> GameStatus:
    """单测用固定结果。"""
    if online:
        return GameStatus(
            online=True,
            label="模拟器在线",
            detail=f"已连接 {serial}。可以开始跑任务。",
            serial=serial,
        )
    return GameStatus(
        online=False,
        label="模拟器未连接",
        detail=OFFLINE_HINT,
        serial=None,
    )
