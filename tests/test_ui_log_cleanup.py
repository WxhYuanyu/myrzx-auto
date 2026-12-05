"""运行日志页「清理日志」：只在临时目录造假文件，不碰项目里的真日志。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ui import log_cleanup


@pytest.fixture
def data(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    for name in ("20261101-000001", "20261102-000002", "20261103-000003", "20261104-000004", "20261105-000005"):
        run = d / "replay" / name
        run.mkdir(parents=True)
        (run / "step.png").write_bytes(b"x" * 100)
        (run / "step.json").write_text("{}", encoding="utf-8")
    (d / "ui_run.log").write_bytes(b"hello log\n" * 10)
    for name in ("find-2-11-live", "find-5-5-live"):
        f = d / name
        f.mkdir()
        (f / "a.png").write_bytes(b"y" * 50)
    # 不该被碰的东西
    (d / "ui_preferences.json").write_text("{}", encoding="utf-8")
    (d / "find-other").mkdir()
    (d / "find-other" / "keep.txt").write_text("k", encoding="utf-8")
    (d / "tmp").mkdir()
    (d / "tmp" / "keep.txt").write_text("k", encoding="utf-8")
    fx = tmp_path / "tests" / "fixtures"
    fx.mkdir(parents=True)
    (fx / "keep.png").write_bytes(b"z")
    return d


def _untouched(data: Path) -> bool:
    return (
        (data / "ui_preferences.json").is_file()
        and (data / "find-other" / "keep.txt").is_file()
        and (data / "tmp" / "keep.txt").is_file()
        and (data.parent / "tests" / "fixtures" / "keep.png").is_file()
    )


def _replays(data: Path) -> list[str]:
    return sorted(p.name for p in (data / "replay").iterdir())


def test_scan_sizes(data: Path):
    info = log_cleanup.scan(data)
    assert info["replay"]["count"] == 5
    assert info["replay"]["bytes"] == 5 * (100 + 2)
    assert info["ui_run"]["bytes"] == len("hello log\n") * 10
    assert info["find_live"]["count"] == 2
    assert info["find_live"]["bytes"] == 100


def test_scan_empty_dir(tmp_path: Path):
    info = log_cleanup.scan(tmp_path / "nothing")
    assert all(v["count"] == 0 and v["bytes"] == 0 for v in info.values())


def test_replay_all_only_touches_replay(data: Path):
    res = log_cleanup.clean(["replay"], keep_recent=None, data_dir=data)
    assert res["ok"] is True
    assert _replays(data) == []
    assert (data / "ui_run.log").read_text(encoding="utf-8") != ""
    assert (data / "find-2-11-live" / "a.png").is_file()
    assert (data / "find-5-5-live" / "a.png").is_file()
    assert _untouched(data)
    assert res["info"]["replay"]["bytes"] == 0


def test_replay_keep_recent_n(data: Path):
    res = log_cleanup.clean(["replay"], keep_recent=3, data_dir=data)
    assert res["ok"] is True
    assert _replays(data) == ["20261103-000003", "20261104-000004", "20261105-000005"]
    assert res["removed"]["replay"] == 2
    assert _untouched(data)


def test_replay_keep_more_than_exist(data: Path):
    log_cleanup.clean(["replay"], keep_recent=99, data_dir=data)
    assert len(_replays(data)) == 5


def test_ui_run_only_touches_log(data: Path):
    res = log_cleanup.clean(["ui_run"], data_dir=data)
    assert res["ok"] is True
    assert (data / "ui_run.log").read_text(encoding="utf-8") == ""
    assert len(_replays(data)) == 5
    assert (data / "find-2-11-live" / "a.png").is_file()
    assert _untouched(data)
    assert res["info"]["ui_run"]["bytes"] == 0


def test_ui_run_log_open_by_handler_can_be_cleared(data: Path):
    import logging

    fh = logging.FileHandler(data / "ui_run.log", encoding="utf-8")
    try:
        res = log_cleanup.clean(["ui_run"], data_dir=data)
        assert res["ok"] is True
    finally:
        fh.close()
    assert (data / "ui_run.log").read_text(encoding="utf-8") == ""


def test_find_live_only_touches_find_live(data: Path):
    res = log_cleanup.clean(["find_live"], data_dir=data)
    assert res["ok"] is True
    assert not (data / "find-2-11-live").exists()
    assert not (data / "find-5-5-live").exists()
    assert (data / "find-other" / "keep.txt").is_file()
    assert len(_replays(data)) == 5
    assert (data / "ui_run.log").read_text(encoding="utf-8") != ""
    assert _untouched(data)


def test_multiple_categories(data: Path):
    res = log_cleanup.clean(["replay", "ui_run", "find_live"], keep_recent=1, data_dir=data)
    assert res["ok"] is True
    assert _replays(data) == ["20261105-000005"]
    assert (data / "ui_run.log").read_text(encoding="utf-8") == ""
    assert not (data / "find-2-11-live").exists()
    assert _untouched(data)


def test_refuses_while_running(data: Path):
    res = log_cleanup.clean(["replay", "ui_run", "find_live"], running=True, data_dir=data)
    assert res["ok"] is False
    assert "正在跑" in res["error"]
    assert len(_replays(data)) == 5
    assert (data / "ui_run.log").read_text(encoding="utf-8") != ""
    assert (data / "find-2-11-live" / "a.png").is_file()


def test_nothing_selected_or_unknown_category(data: Path):
    assert log_cleanup.clean([], data_dir=data)["ok"] is False
    res = log_cleanup.clean(["tmp", "../tests"], data_dir=data)
    assert res["ok"] is False
    assert _untouched(data)
    assert len(_replays(data)) == 5


def test_api_refuses_while_running(data: Path, monkeypatch):
    from src.ui.app import UiApi
    from src.ui.session import RunStatus

    monkeypatch.setattr(log_cleanup, "DATA_DIR", data)

    class FakeSession:
        run_status = RunStatus.RUNNING

    api = UiApi(FakeSession())  # type: ignore[arg-type]
    res = api.run_cleanup(["replay"], None)
    assert res["ok"] is False
    assert len(_replays(data)) == 5

    FakeSession.run_status = RunStatus.IDLE
    res = api.run_cleanup(["replay"], 2)
    assert res["ok"] is True
    assert len(_replays(data)) == 2