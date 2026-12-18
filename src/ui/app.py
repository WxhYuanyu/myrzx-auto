"""用 pywebview 打开桌面窗口。业务逻辑在 session 里，这里只负责窗口和桥接。"""

from __future__ import annotations

from pathlib import Path

from src.ui import log_cleanup
from src.ui.session import RunStatus, UiSession

from src import config

ASSETS = config.ASSETS_DIR / "ui"
INDEX = ASSETS / "index.html"


class UiApi:
    """暴露给页面的接口。方法必须尽快返回，开始/暂停走后台线程。"""

    def __init__(self, session: UiSession) -> None:
        self.session = session

    def get_state(self) -> dict:
        return self.session.snapshot()

    def set_checked(self, task_id: str, checked: bool) -> dict:
        self.session.set_checked(str(task_id), bool(checked))
        return self.session.snapshot()

    def set_sweep_2_11_3_count(self, count: int) -> dict:
        return self.session.set_sweep_2_11_3_count(count)

    def set_challenge_city(self, city: str) -> dict:
        return self.session.set_challenge_city(str(city))

    def set_explore_team(self, team: str, map_name: str) -> dict:
        return self.session.set_explore_team(str(team), str(map_name))

    def set_explore_mode(self, mode: str) -> dict:
        return self.session.set_explore_mode(str(mode))

    def set_explore_custom_team(self, team: str, option: str) -> dict:
        return self.session.set_explore_custom_team(str(team), str(option))

    def set_explore_custom_rounds(self, rounds: int) -> dict:
        return self.session.set_explore_custom_rounds(rounds)

    def start_explore_team(self) -> dict:
        # 探索队页自己的开关：只派三支小队，不扫城、不领奖。
        self.session.start_explore_team(background=True)
        return self.session.snapshot()

    def set_all_commissions_checked(self, checked: bool) -> dict:
        self.session.set_all_commissions_checked(bool(checked))
        return self.session.snapshot()

    def start(self) -> dict:
        # 后台线程跑，避免冻结窗口。
        self.session.start(background=True)
        return self.session.snapshot()

    def start_egg_hatch(self) -> dict:
        # 孵蛋页自己的开关：只跑自助孵蛋，不跑领奖。
        self.session.start_egg_hatch(background=True)
        return self.session.snapshot()

    def start_event(self) -> dict:
        # 活动页自己的开关：只跑已勾选的活动，不跑扫城和领奖。
        self.session.start_event(background=True)
        return self.session.snapshot()

    def pause(self) -> dict:
        self.session.pause()
        return self.session.snapshot()

    def stop(self) -> dict:
        # 直接停：不留在「已暂停」，回到待机。
        self.session.stop()
        return self.session.snapshot()

    def get_cleanup_info(self) -> dict:
        """清理日志：每类当前的个数和占用大小。"""
        return log_cleanup.scan()

    def run_cleanup(self, categories, keep_recent=None) -> dict:
        """清理日志：删除所选类别。程序正在跑日常时拒绝。"""
        return log_cleanup.clean(
            categories,
            keep_recent=keep_recent,
            running=self.session.run_status is RunStatus.RUNNING,
        )


def run_ui(session: UiSession | None = None) -> int:
    if not INDEX.is_file():
        print(f"找不到界面文件：{INDEX}")
        return 2
    try:
        import webview
    except ImportError:
        print("打开桌面窗口需要安装 pywebview。请在项目虚拟环境里执行：")
        print("  .\\.venv\\Scripts\\python.exe -m pip install pywebview")
        print("然后再运行：")
        print("  .\\.venv\\Scripts\\python.exe main.py --ui")
        return 2

    api = UiApi(session or UiSession())
    webview.create_window(
        "牧羊人之心 · 日常助手",
        url=str(INDEX),
        js_api=api,
        width=1280,
        height=800,
        min_size=(960, 640),
        background_color="#F4F1F9",
    )
    webview.start()
    return 0
