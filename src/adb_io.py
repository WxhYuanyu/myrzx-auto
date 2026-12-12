"""MuMu / Android ADB 截图和点击。

窗口 PostMessage 经常到不了模拟器里的游戏，所以 --live 默认走 ADB：
用 screencap 取 1080×1920 画面，再用 input tap 按同一套坐标点击。
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from shutil import which

import cv2
import numpy as np

from src import config

logger = logging.getLogger("myrzx.adb")

# 滑到终点后按住不动的时间（毫秒）：等惯性速度掉下去再抬手，避免松手太快冲过头。
HOLD_MS = 400
# 从起点移动到终点分几步发 MOVE，避免一格跳过去。
SWIPE_MOVE_STEPS = 8


class AdbError(RuntimeError):
    """找不到 adb、设备不在线，或截图/点击失败。"""


@dataclass
class AdbDevice:
    adb_path: str
    serial: str

    def run(
        self,
        args: list[str],
        *,
        timeout: float = 20.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.adb_path, "-s", self.serial, *args]
        logger.debug("adb: %s", " ".join(cmd))
        try:
            completed = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                creationflags=_no_window_flag(),
            )
        except FileNotFoundError as exc:
            raise AdbError(f"找不到 adb：{self.adb_path}") from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"adb 超时：{' '.join(args)}") from exc
        if check and completed.returncode != 0:
            err = (completed.stderr or completed.stdout or "").strip()
            raise AdbError(f"adb {' '.join(args)} 失败：{err or completed.returncode}")
        return completed


    def run_bytes(
        self,
        args: list[str],
        *,
        timeout: float = 20.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        """和 run() 一样，但不加 text=True：拿原始字节（exec-out 读 PNG 用）。"""
        cmd = [self.adb_path, "-s", self.serial, *args]
        logger.debug("adb: %s", " ".join(cmd))
        try:
            completed = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                timeout=timeout,
                creationflags=_no_window_flag(),
            )
        except FileNotFoundError as exc:
            raise AdbError(f"找不到 adb：{self.adb_path}") from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"adb 超时：{' '.join(args)}") from exc
        if check and completed.returncode != 0:
            raw = completed.stderr or completed.stdout or b""
            err = raw.decode("utf-8", errors="replace").strip()
            raise AdbError(f"adb {' '.join(args)} 失败：{err or completed.returncode}")
        return completed


def _no_window_flag() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


ADB_PATH_HINT = (
    "找不到 adb。请确认已安装 MuMu 模拟器，"
    "或在程序同级的 data\\adb_path.txt 中填写 adb.exe 的完整路径。"
)
# 用户手填路径：程序同级 data/adb_path.txt，第一条非空、非 # 注释行。
ADB_PATH_FILE = "adb_path.txt"

# MuMu 安装目录里 adb.exe 的几种相对位置（注册表探测与盘符探测共用）。
_ADB_RELATIVE_CANDIDATES = (
    Path("nx_main") / "adb.exe",
    Path("shell") / "adb.exe",
    Path("adb.exe"),
)


def _clean_path_line(text: str) -> str:
    """去掉首尾空白和成对的引号。"""
    value = text.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value


def _adb_from_env() -> str | None:
    raw = (os.environ.get("MYRZX_ADB_PATH") or "").strip()
    if not raw:
        return None
    path = Path(_clean_path_line(raw))
    return str(path) if path.is_file() else None


def _adb_from_data_file() -> str | None:
    """data/adb_path.txt：第一条非空、非注释行就是 adb.exe 的完整路径。"""
    try:
        text = (Path(config.DATA_DIR) / ADB_PATH_FILE).read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        path = Path(_clean_path_line(line))
        return str(path) if path.is_file() else None
    return None


def _existing(paths) -> str | None:
    for raw in paths:
        try:
            path = Path(raw)
            if path.is_file():
                return str(path)
        except (OSError, ValueError):
            continue
    return None


def _adb_from_registry() -> str | None:
    """Windows 注册表：找 DisplayName 含 MuMu 的卸载项，从安装目录推 adb.exe。"""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except Exception:  # noqa: BLE001 - 没有注册表就跳过
        return None

    roots = (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER)
    subkeys = (
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
        r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
    )
    found: list[str] = []
    for root in roots:
        for subkey in subkeys:
            try:
                with winreg.OpenKey(root, subkey) as parent:
                    count = winreg.QueryInfoKey(parent)[0]
                    for index in range(count):
                        try:
                            name = winreg.EnumKey(parent, index)
                            with winreg.OpenKey(parent, name) as entry:
                                display = _registry_value(entry, "DisplayName", winreg)
                                if not display or "mumu" not in str(display).lower():
                                    continue
                                for value_name in ("InstallLocation", "DisplayIcon"):
                                    raw = _registry_value(entry, value_name, winreg)
                                    found.extend(_adb_paths_near(raw))
                        except OSError:
                            continue
            except OSError:
                continue
    return _existing(found)


def _registry_value(key, name: str, winreg) -> str | None:
    try:
        value, _kind = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    text = str(value).strip()
    return text or None


def _adb_paths_near(raw: str | None) -> list[str]:
    """从一个安装位置（目录或 exe 路径）出发，列出可能存在的 adb.exe。"""
    if not raw:
        return []
    text = _clean_path_line(str(raw).split(",")[0])
    if not text:
        return []
    base = Path(text)
    if base.suffix:            # DisplayIcon 可能指向 exe
        base = base.parent
    out: list[str] = []
    for root in (base, base.parent):
        for relative in _ADB_RELATIVE_CANDIDATES:
            out.append(str(root / relative))
    return out


def _adb_from_drive_scan() -> str | None:
    """常见盘符 C~Z：MuMu 12 的几种默认安装位置。"""
    if sys.platform != "win32":
        return None
    patterns = (
        Path("Program Files") / "Netease" / "MuMu Player 12" / "nx_main" / "adb.exe",
        Path("Program Files") / "Netease" / "MuMuPlayer-12.0" / "shell" / "adb.exe",
        Path("Netease") / "MuMu Player 12" / "nx_main" / "adb.exe",
        Path("MuMu Player 12") / "nx_main" / "adb.exe",
    )
    for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
        root = Path(f"{letter}:\\")
        try:
            if not root.exists():
                continue
        except OSError:
            continue
        found = _existing(str(root / pattern) for pattern in patterns)
        if found:
            return found
    return None


def find_adb_path() -> str:
    """按「环境变量 → data/adb_path.txt → 配置 → 注册表 → 盘符 → PATH」找 adb.exe。"""
    for probe in (_adb_from_env, _adb_from_data_file):
        found = probe()
        if found:
            return found

    found = _existing((config.ADB_PATH, *config.ADB_CANDIDATE_PATHS))
    if found:
        return found

    for probe in (_adb_from_registry, _adb_from_drive_scan):
        found = probe()
        if found:
            return found

    found = which("adb")
    if found:
        return found
    raise AdbError(ADB_PATH_HINT)


def _run_adb(
    adb_path: str,
    args: list[str],
    *,
    timeout: float = 20.0,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [adb_path, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_no_window_flag(),
        )
    except FileNotFoundError as exc:
        raise AdbError(f"找不到 adb：{adb_path}") from exc
    except subprocess.TimeoutExpired as exc:
        raise AdbError(f"adb 超时：{' '.join(args)}") from exc


def list_adb_devices(adb_path: str) -> dict[str, str]:
    completed = _run_adb(adb_path, ["devices"])
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "").strip()
        raise AdbError(f"adb devices 失败：{err or completed.returncode}")
    devices: dict[str, str] = {}
    for line in (completed.stdout or "").splitlines():
        line = line.strip()
        if not line or line.startswith("List of"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            devices[parts[0]] = parts[1]
    return devices


def connect_adb(serial: str | None = None) -> AdbDevice:
    """优先连接 127.0.0.1:16384，不行再试备选端口。"""
    adb_path = find_adb_path()
    preferred: list[str] = []
    for item in (serial, config.ADB_SERIAL, *config.ADB_SERIAL_FALLBACKS):
        if item and item not in preferred:
            preferred.append(item)

    devices = list_adb_devices(adb_path)
    for item in preferred:
        if devices.get(item) == "device":
            logger.info("使用已在线的 ADB 设备 %s", item)
            return AdbDevice(adb_path, item)

    for item in preferred:
        _run_adb(adb_path, ["connect", item], timeout=10.0)

    devices = list_adb_devices(adb_path)
    for item in preferred:
        if devices.get(item) == "device":
            logger.info("已连接 ADB 设备 %s", item)
            return AdbDevice(adb_path, item)

    for item, state in devices.items():
        if state == "device":
            logger.info("改用已在线的 ADB 设备 %s", item)
            return AdbDevice(adb_path, item)

    raise AdbError(
        "没有可用的 ADB 设备。请确认 MuMu 已打开，默认端口是 127.0.0.1:16384。"
        + (f" 当前：{devices}" if devices else "")
    )


class AdbFrameSource:
    """通过 adb exec-out 直接读 PNG 字节流，在内存里解码成 BGR 图。"""

    def __init__(self, device: AdbDevice, *, remote: str | None = None) -> None:
        # remote 只为兼容旧调用保留：exec-out 不再写模拟器文件、也不用它。
        self.device = device
        self.remote = remote or config.ADB_SCREENCAP_REMOTE

    def grab(self) -> np.ndarray:
        started = time.monotonic()
        completed = self.device.run_bytes(["exec-out", "screencap", "-p"])
        raw = completed.stdout or b""
        captured = time.monotonic()
        if len(raw) < 100:
            raise AdbError("adb 截图失败：exec-out 返回为空。")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None and b"\r\n" in raw:
            # 少数 adb/系统组合会把 PNG 的换行改成 \r\n，去掉再解一次。
            image = cv2.imdecode(np.frombuffer(raw.replace(b"\r\n", b"\n"), np.uint8), cv2.IMREAD_COLOR)
        decoded = time.monotonic()
        if image is None:
            raise AdbError("adb 截图失败：exec-out 返回的数据不是有效 PNG。")
        logger.info(
            "截图耗时 %.2f 秒（screencap %.2f / 解码 %.2f）",
            decoded - started,
            captured - started,
            decoded - captured,
        )
        return image


class AdbClicker:
    """按设备像素坐标发送 input tap / swipe。"""

    def __init__(self, device: AdbDevice) -> None:
        self.device = device

    def click(
        self,
        x: int,
        y: int,
        *,
        hwnd: int | None = None,
        hold_ms: int | None = None,
    ) -> None:
        # 进入地区时短促的 input tap 可能被忽略，改用同点滑动来按住一小会。
        if hold_ms and int(hold_ms) > 0:
            self.device.run(
                [
                    "shell",
                    "input",
                    "swipe",
                    str(int(x)),
                    str(int(y)),
                    str(int(x)),
                    str(int(y)),
                    str(int(hold_ms)),
                ]
            )
            logger.info("adb 稍微按住 (%d, %d) %d毫秒", int(x), int(y), int(hold_ms))
            return
        self.device.run(["shell", "input", "tap", str(int(x)), str(int(y))])
        logger.info("adb 点击 (%d, %d)", int(x), int(y))

    def swipe(
        self,
        x: int,
        y: int,
        x2: int,
        y2: int,
        duration_ms: int = 400,
    ) -> None:
        """滑动：按下 → 分步 MOVE 到终点（历时 duration_ms）→ 按住 HOLD_MS → 抬手。

        到终点后先按住不动再松手，避免 input swipe 到点即抬手带来的惯性冲过头。
        用 input motionevent 的 DOWN/MOVE/UP，不是把 input swipe 的 duration 加长。
        """
        ix, iy, ix2, iy2 = int(x), int(y), int(x2), int(y2)
        self.device.run(["shell", "input", "motionevent", "DOWN", str(ix), str(iy)])
        step_delay = (int(duration_ms) / 1000.0) / max(1, SWIPE_MOVE_STEPS)
        for step in range(1, SWIPE_MOVE_STEPS + 1):
            mx = int(round(ix + (ix2 - ix) * step / SWIPE_MOVE_STEPS))
            my = int(round(iy + (iy2 - iy) * step / SWIPE_MOVE_STEPS))
            self.device.run(["shell", "input", "motionevent", "MOVE", str(mx), str(my)])
            time.sleep(step_delay)
        time.sleep(HOLD_MS / 1000.0)  # 到终点后按住不动，等惯性速度掉下去
        self.device.run(["shell", "input", "motionevent", "UP", str(ix2), str(iy2)])
        logger.info(
            "adb 滑动 (%d, %d) → (%d, %d)，移动 %dms，终点按住 %dms 后松手",
            ix,
            iy,
            ix2,
            iy2,
            int(duration_ms),
            HOLD_MS,
        )
