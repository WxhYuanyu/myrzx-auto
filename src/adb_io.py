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
    "找不到 adb。请确认已安装模拟器（MuMu、雷电、夜神、蓝叠、逍遥等），"
    "或在程序同级的 data\\adb_path.txt 中填写 adb.exe 的完整路径。"
)
# 用户手填路径：程序同级 data/adb_path.txt，第一条非空、非 # 注释行。
ADB_PATH_FILE = "adb_path.txt"

# MuMu 安装目录里 adb.exe 的几种相对位置（注册表探测与盘符探测共用）。
# 除了 MuMu 的 nx_main / shell，也覆盖夜神的 bin\nox_adb.exe、蓝叠的 HD-Adb.exe。
_ADB_RELATIVE_CANDIDATES = (
    Path("nx_main") / "adb.exe",
    Path("shell") / "adb.exe",
    Path("bin") / "nox_adb.exe",
    Path("HD-Adb.exe"),
    Path("adb.exe"),
)

# 注册表里认这些模拟器名：MuMu 之外还有雷电、夜神、蓝叠、逍遥。
_EMULATOR_KEYWORDS = (
    "mumu",
    "ldplayer",
    "雷电",
    "nox",
    "夜神",
    "bluestacks",
    "蓝叠",
    "memu",
    "逍遥",
)


def _is_emulator_name(display: str) -> bool:
    """卸载项名字里带任意一个模拟器关键字就算。"""
    text = str(display).lower()
    return any(keyword in text for keyword in _EMULATOR_KEYWORDS)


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
                                if not display or not _is_emulator_name(display):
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
    """常见盘符 C~Z：MuMu 12 以及雷电、夜神、蓝叠、逍遥的默认安装位置。"""
    if sys.platform != "win32":
        return None
    patterns = (
        Path("Program Files") / "Netease" / "MuMu Player 12" / "nx_main" / "adb.exe",
        Path("Program Files") / "Netease" / "MuMuPlayer-12.0" / "shell" / "adb.exe",
        Path("Netease") / "MuMu Player 12" / "nx_main" / "adb.exe",
        Path("MuMu Player 12") / "nx_main" / "adb.exe",
        # 雷电
        Path("LDPlayer") / "LDPlayer9" / "adb.exe",
        Path("Program Files") / "LDPlayer" / "LDPlayer9" / "adb.exe",
        Path("ChangZhi") / "LDPlayer9" / "adb.exe",
        # 夜神
        Path("Program Files") / "Nox" / "bin" / "nox_adb.exe",
        Path("Nox") / "bin" / "nox_adb.exe",
        # 蓝叠
        Path("Program Files") / "BlueStacks_nxt" / "HD-Adb.exe",
        Path("BlueStacks_nxt") / "HD-Adb.exe",
        # 逍遥
        Path("Program Files") / "Microvirt" / "MEmu" / "adb.exe",
        Path("Microvirt") / "MEmu" / "adb.exe",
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


# 常见模拟器的 adb 端口：自动扫描时先试这些，再试本机其它正在监听的端口。
COMMON_EMULATOR_PORTS = (16384, 5555, 7555, 62001, 21503, 16416, 16448)
# 一次扫描最多试多少个端口，避免在无关端口上耗太久。
MAX_SCAN_PORTS = 40
# 扫描时单个端口的 adb connect 超时（秒）。
SCAN_CONNECT_TIMEOUT = 1.5
# 每连几个端口就回头看一眼设备列表，扫到就提前收工。
SCAN_CHECK_EVERY = 6


def _decode_netstat(raw: bytes) -> str:
    """netstat 在中文 Windows 上是 GBK，不能按 utf-8 硬解。"""
    for encoding in ("utf-8", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _listening_ports() -> list[int]:
    """本机正在监听的 TCP 端口（netstat -ano）。拿不到就返回空列表。"""
    if sys.platform != "win32":
        return []
    try:
        completed = subprocess.run(
            ["netstat", "-ano"],
            check=False,
            capture_output=True,      # 拿字节自己解，避免中文系统 GBK 解码炸掉
            timeout=15.0,
            creationflags=_no_window_flag(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    text = _decode_netstat(completed.stdout or b"")
    ports: list[int] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[0].upper() != "TCP":
            continue
        if "LISTENING" not in parts[3].upper():
            continue
        local = parts[1]
        if ":" not in local:
            continue
        try:
            port = int(local.rsplit(":", 1)[1])
        except ValueError:
            continue
        if 1024 <= port <= 65535 and port not in ports:
            ports.append(port)
    return ports


def scan_port_order(listening_ports: list[int] | None = None) -> list[int]:
    """要试的端口顺序：常见端口在前，本机监听端口在后，去重。"""
    ports = list(COMMON_EMULATOR_PORTS)
    listening = _listening_ports() if listening_ports is None else list(listening_ports)
    for port in listening:
        if port not in ports:
            ports.append(port)
    return ports


def _has_online(devices: dict[str, str]) -> bool:
    return any(state == "device" for state in devices.values())


def scan_adb_devices(
    adb_path: str,
    *,
    ports: list[int] | None = None,
    listening_ports: list[int] | None = None,
    max_ports: int = MAX_SCAN_PORTS,
    connect_timeout: float = SCAN_CONNECT_TIMEOUT,
) -> dict[str, str]:
    """自动找模拟器：常见端口 + 本机监听端口逐个 adb connect，扫到 device 就停。

    端口不用用户知道：模拟器的 adb 一定在本机开着监听端口，扫出来连上即可。
    max_ports / connect_timeout 用来给界面轮询留时间上限：扫不到就早点收工。
    """
    devices = list_adb_devices(adb_path)
    if _has_online(devices):
        return devices
    order = ports if ports is not None else scan_port_order(listening_ports)
    tried = 0
    for port in order[:max_ports]:
        try:
            _run_adb(adb_path, ["connect", f"127.0.0.1:{port}"], timeout=connect_timeout)
        except AdbError:
            continue
        tried += 1
        if tried % SCAN_CHECK_EVERY == 0:
            devices = list_adb_devices(adb_path)
            if _has_online(devices):
                return devices
    return list_adb_devices(adb_path)


def connect_adb(serial: str | None = None) -> AdbDevice:
    """优先连接 127.0.0.1:16384，再试备选端口；都不行就自动扫描本机端口。"""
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

    # 常见端口都没中：自动扫描本机监听端口，其他模拟器的端口不用用户自己填。
    devices = scan_adb_devices(adb_path)
    for item, state in devices.items():
        if state == "device":
            logger.info("自动扫描到 ADB 设备 %s", item)
            return AdbDevice(adb_path, item)

    raise AdbError(
        "没有可用的 ADB 设备。请确认模拟器（MuMu 等）已打开并进入游戏；"
        "程序已自动试过常见端口和本机监听端口。"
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
