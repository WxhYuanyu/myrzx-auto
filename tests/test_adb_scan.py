"""自动识别模拟器：端口扫描、adb.exe 探测扩展、状态探测兜底。全部用假 adb，不连真机。"""

from __future__ import annotations

import subprocess

import pytest

from src import adb_io, config
from src.adb_io import (
    AdbDevice,
    _listening_ports,
    connect_adb,
    scan_adb_devices,
    scan_port_order,
)
from src.ui.game_status import probe_emulator_online

NETSTAT_SAMPLE = """
Active Connections

  Proto  Local Address          Foreign Address        State           PID
  TCP    127.0.0.1:16384        0.0.0.0:0              LISTENING       1234
  TCP    0.0.0.0:5555           0.0.0.0:0              LISTENING       2345
  TCP    127.0.0.1:62001        127.0.0.1:50000        ESTABLISHED     3456
  TCP    [::1]:21503            [::]:0                 LISTENING       4567
  TCP    127.0.0.1:16384        0.0.0.0:0              LISTENING       1234
  TCP    127.0.0.1:80           0.0.0.0:0              LISTENING       5678
  UDP    0.0.0.0:5353           *:*                                    6789
"""


def _fake_netstat(monkeypatch, text: str, encoding: str = "utf-8") -> None:
    monkeypatch.setattr(adb_io.sys, "platform", "win32")
    monkeypatch.setattr(
        adb_io.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args, returncode=0, stdout=text.encode(encoding), stderr=b""
        ),
    )


# ---------- 本机监听端口 ----------
def test_listening_ports_only_tcp_listening(monkeypatch):
    _fake_netstat(monkeypatch, NETSTAT_SAMPLE)

    ports = _listening_ports()

    # 16384 去重；ESTABLISHED、UDP、80（<1024）都不算。
    assert ports == [16384, 5555, 21503]


def test_listening_ports_empty_when_netstat_missing(monkeypatch):
    monkeypatch.setattr(adb_io.sys, "platform", "win32")

    def boom(*args, **kwargs):
        raise OSError("netstat 不存在")

    monkeypatch.setattr(adb_io.subprocess, "run", boom)

    assert _listening_ports() == []


def test_listening_ports_handles_gbk_output(monkeypatch):
    """中文 Windows 的 netstat 是 GBK，按 utf-8 硬解会炸；端口照样要能读出来。"""
    _fake_netstat(monkeypatch, NETSTAT_SAMPLE.replace("Active Connections", "活动连接"), "gbk")

    assert _listening_ports() == [16384, 5555, 21503]


def test_scan_port_order_common_first_then_listening():
    order = scan_port_order([16384, 40000, 40001])

    # 常见端口在前，16384 不重复，本机监听端口跟在后面。
    assert order[: len(adb_io.COMMON_EMULATOR_PORTS)] == list(adb_io.COMMON_EMULATOR_PORTS)
    assert order.count(16384) == 1
    assert order[-2:] == [40000, 40001]


# ---------- 扫描设备 ----------
def test_scan_returns_immediately_when_already_online(monkeypatch):
    connects: list[list[str]] = []
    monkeypatch.setattr(
        adb_io, "list_adb_devices", lambda _path: {"127.0.0.1:16384": "device"}
    )
    monkeypatch.setattr(
        adb_io, "_run_adb", lambda path, args, **kw: connects.append(list(args))
    )

    devices = scan_adb_devices("/fake/adb", ports=[1, 2, 3])

    assert devices == {"127.0.0.1:16384": "device"}
    assert connects == [], "已经在线就不该再 connect"


def test_scan_connects_ports_until_device_found(monkeypatch):
    connects: list[str] = []
    calls = {"n": 0}

    def fake_run(path, args, **kwargs):
        connects.append(args[-1])
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    def fake_list(_path):
        calls["n"] += 1
        # 第一次（扫描前）空；连过端口之后再查才有设备。
        return {} if calls["n"] == 1 else {"127.0.0.1:62001": "device"}

    monkeypatch.setattr(adb_io, "_run_adb", fake_run)
    monkeypatch.setattr(adb_io, "list_adb_devices", fake_list)

    devices = scan_adb_devices("/fake/adb", ports=[5555, 62001])

    assert connects == ["127.0.0.1:5555", "127.0.0.1:62001"]
    assert devices == {"127.0.0.1:62001": "device"}


def test_scan_stops_early_after_check_interval(monkeypatch):
    connects: list[str] = []

    def fake_run(path, args, **kwargs):
        connects.append(args[-1])
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    def fake_list(_path):
        # 扫描前的第一次查询为空，之后一旦查询就有设备。
        return {} if not connects else {"127.0.0.1:21503": "device"}

    monkeypatch.setattr(adb_io, "_run_adb", fake_run)
    monkeypatch.setattr(adb_io, "list_adb_devices", fake_list)

    devices = scan_adb_devices("/fake/adb", ports=list(range(20000, 20030)))

    assert len(connects) == adb_io.SCAN_CHECK_EVERY, "扫到设备就该提前收工"
    assert devices == {"127.0.0.1:21503": "device"}


def test_scan_caps_port_count(monkeypatch):
    connects: list[str] = []

    def fake_run(path, args, **kwargs):
        connects.append(args[-1])
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(adb_io, "_run_adb", fake_run)
    monkeypatch.setattr(adb_io, "list_adb_devices", lambda _path: {})

    scan_adb_devices("/fake/adb", ports=list(range(30000, 30100)))

    assert len(connects) == adb_io.MAX_SCAN_PORTS


def test_scan_survives_connect_timeout(monkeypatch):
    def fake_run(path, args, **kwargs):
        if args[-1].endswith(":5555"):
            raise adb_io.AdbError("adb 超时")
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(adb_io, "_run_adb", fake_run)
    monkeypatch.setattr(adb_io, "list_adb_devices", lambda _path: {})

    # 某个端口超时不中断整轮扫描。
    assert scan_adb_devices("/fake/adb", ports=[5555, 62001]) == {}


# ---------- connect_adb 兜底 ----------
def test_connect_prefers_known_port_without_scanning(monkeypatch):
    monkeypatch.setattr(adb_io, "find_adb_path", lambda: "/fake/adb")
    monkeypatch.setattr(
        adb_io, "list_adb_devices", lambda _path: {config.ADB_SERIAL: "device"}
    )

    def boom(_path, **kwargs):
        raise AssertionError("首选端口在线时不该扫描")

    monkeypatch.setattr(adb_io, "scan_adb_devices", boom)

    device = connect_adb()

    assert isinstance(device, AdbDevice)
    assert device.serial == config.ADB_SERIAL


def test_connect_falls_back_to_scan(monkeypatch):
    monkeypatch.setattr(adb_io, "find_adb_path", lambda: "/fake/adb")
    monkeypatch.setattr(adb_io, "list_adb_devices", lambda _path: {})
    monkeypatch.setattr(
        adb_io,
        "_run_adb",
        lambda path, args, **kw: subprocess.CompletedProcess(
            args=args, returncode=0, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(
        adb_io, "scan_adb_devices", lambda path, **kw: {"127.0.0.1:62001": "device"}
    )

    device = connect_adb()

    assert device.serial == "127.0.0.1:62001"


def test_connect_raises_when_nothing_found(monkeypatch):
    monkeypatch.setattr(adb_io, "find_adb_path", lambda: "/fake/adb")
    monkeypatch.setattr(adb_io, "list_adb_devices", lambda _path: {})
    monkeypatch.setattr(
        adb_io,
        "_run_adb",
        lambda path, args, **kw: subprocess.CompletedProcess(
            args=args, returncode=0, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(adb_io, "scan_adb_devices", lambda path, **kw: {})

    with pytest.raises(adb_io.AdbError) as exc:
        connect_adb()

    assert "模拟器" in str(exc.value)


# ---------- 注册表识别其他模拟器 ----------
@pytest.mark.parametrize(
    "name",
    ["MuMu Player 12", "LDPlayer9", "雷电模拟器", "Nox Player", "夜神模拟器", "BlueStacks 5", "逍遥模拟器"],
)
def test_is_emulator_name(name):
    assert adb_io._is_emulator_name(name)


def test_is_emulator_name_rejects_others():
    assert not adb_io._is_emulator_name("Some Random App")


# ---------- 界面状态探测 ----------
def test_probe_uses_scan_when_nothing_online():
    status = probe_emulator_online(
        find_adb=lambda: "/fake/adb",
        list_devices=lambda _path: {},
        try_connect=lambda _adb, _serial: None,
        scan_devices=lambda _path: {"127.0.0.1:21503": "device"},
    )

    assert status.online is True
    assert status.serial == "127.0.0.1:21503"


def test_probe_without_scan_stays_offline():
    status = probe_emulator_online(
        find_adb=lambda: "/fake/adb",
        list_devices=lambda _path: {},
        try_connect=lambda _adb, _serial: None,
    )

    assert status.online is False
    assert "MuMu" in status.detail


def test_probe_survives_scan_failure():
    def boom(_path):
        raise RuntimeError("扫描炸了")

    status = probe_emulator_online(
        find_adb=lambda: "/fake/adb",
        list_devices=lambda _path: {},
        try_connect=lambda _adb, _serial: None,
        scan_devices=boom,
    )

    assert status.online is False
