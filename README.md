# 牧羊人之心自动化助手

牧羊人之心自动化助手，跑在 Windows + MuMu 12 模拟器上。

只看画面、通过 MuMu 的 ADB 截图和点击，不读游戏内存，也不绕过反作弊。认图用多尺度模板匹配，需要认字的地方（关卡编号、弹窗提示）只裁一小块用 RapidOCR 识别，不整屏 OCR。

## 能做什么

- **每日委托**：按高 / 中 / 低三档扫城，从图1起一个地区一个地区做，一天最多 6 次（接取后中途失败的也算一次）。自动回大地图、进城、接取、走到关卡、对话、战斗、跳过剧情。接满 6 次后一起打开任务卷轴领奖。今日接取已达上限时会自动停下。
- **购买商品**：在任意一座城的金币商店把目标商品买空。
- **兑换布丁挑战券**
- **扫荡 2-11-3**：可设置次数。
- **周常**：结晶矿洞、林中古堡、挑战赛（在界面里选第 1–5 地区的哪座城打，打到剩余次数用完再离开协会）。
- **自助孵蛋**：支持勾选随「一键开始」一起跑，也可以在界面的「孵蛋」页单独开始。从任意城进农场的培育室，先派遣一次，再往空巢里放蛋：先白色、白色用完再用绿色，跳过三种不放的蛋。没有空巢或蛋用完后回城。
- **孵布丁史莱姆**：在「孵蛋」页和自助孵蛋互斥勾选，同样支持随「一键开始」或单独启动。进培育室不点「派遣」，选蛋页点绿色筛选，只放绿框的布丁史莱姆蛋（按颜色匹配，不会误放同轮廓的异色蛋）；没有这种蛋就直接回城。孵好后请手动去培育所收取。

找关卡靠任务气泡加关卡编号，不靠会飘动的旗子；跨城、回城走公共寻路。不会点「扫荡」（扫荡 2-11-3 除外）、「兑换」（兑换布丁挑战券除外）、「战阵」「打造」「购买全部」。

完整的扫城顺序可以用 `python main.py --list-quests` 查看。

## 运行前提

- Windows 10/11 64 位。
- MuMu 12 模拟器，游戏分辨率请设成**竖屏 1080×1920**（模板和坐标都是按此分辨率标定的，换成别的分辨率可能认不出图、点不准）。
- ADB 默认连 `127.0.0.1:16384`，程序会自动探测 MuMu 12 的 `adb.exe`（注册表和各盘符默认安装目录都会找）。装在冷门路径时，在程序同级的 `data\adb_path.txt` 里写一行 `adb.exe` 的完整路径即可。

## 安装与启动

### 方式一：绿色版（推荐，免装 Python）

1. 到 [Releases](https://github.com/WxhYuanyu/myrzx-auto/releases) 下载最新版的 `myrzx-auto-win64.zip` 并解压。
2. 启动 MuMu 12 模拟器并进入《牧羊人之心》。
3. 打开解压后的「牧羊人之心自动化助手」文件夹，双击 `牧羊人之心自动化助手.exe` 启动桌面界面（首次运行如遇 Windows SmartScreen 提示，点「更多信息 → 仍要运行」）。
4. 在界面勾选要做的日常、周常或孵蛋后点「一键开始」，随时可暂停、查看或清理日志。

### 方式二：源码运行（开发者 / 需要命令行）

需要 Python 3.11+。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-windows.txt
pip install -r requirements-ocr.txt
```

`requirements-ocr.txt` 里写了 OpenCV 只保留 headless 版本的注意事项，装完 OCR 后如果 `import cv2` 出错照那里处理。

**桌面界面**：双击 `打开界面.vbs`（不弹出黑色命令行窗口），也可以运行 `python main.py --ui`。

**命令行**：

```bash
python main.py --live                      # 按高 / 中 / 低扫城做每日委托
python main.py --live --claim              # 6 次做完后一起领奖
python main.py --live --shop               # 金币商店买空目标商品
python main.py --live --quest 处理毒桶      # 只做一条委托
python main.py --live --quest 保证商路畅通 --location 浪人岬   # 同名委托要写地点
python main.py --live --quest 仇恨会令我成长 --phase GO_STAGE  # 已接取，从走关卡接着跑
python main.py --dry-run [图片或文件夹]     # 只识别和规划路径，不点击
python main.py --list-windows              # 列出 MuMu 窗口标题和类名
```

默认 ADB 地址可以在 `src/config.py` 里改。更多命令见 [docs/commands.md](docs/commands.md)，委托流程细节见 [docs/daily_commission_flow.md](docs/daily_commission_flow.md)。

## 项目结构

```
main.py                        # 命令行入口
打开界面.vbs                    # 双击启动桌面界面（无命令行窗口）
src/config.py                  # ADB 地址、阈值、次数上限等配置
src/adb_io.py                  # ADB 截图和点击
src/live.py                    # 实机循环：截图、规划、点击、重试、卡住判断
src/ui/                        # 桌面界面（pywebview）
src/vision/                    # 模板匹配、场景识别、气泡检测、关卡编号 OCR
src/tasks/daily_commission.py  # 每日委托扫城
src/tasks/recipes.py           # 每条委托一份短配方
src/tasks/verbs.py             # 接取、离开、点脸、跳过、卷轴、完成、领奖等共用动作
src/tasks/navigation.py        # 大地图 / 城市之间的公共寻路
src/tasks/priority_flows.py    # 各条委托的找关卡等专用步骤
src/tasks/shop_buy.py          # 购买商品
src/tasks/pudding_ticket.py    # 兑换布丁挑战券
src/tasks/sweep_2_11_3.py      # 扫荡 2-11-3
src/tasks/weekly_castle.py     # 周常：林中古堡
src/tasks/weekly_crystal_mine.py  # 周常：结晶矿洞
src/tasks/weekly_challenge.py  # 周常：挑战赛
src/tasks/egg_hatch.py         # 自助孵蛋
assets/templates/              # 截图裁切的模板 + manifest.json
docs/                          # 命令和流程文档
```

## 免责声明

- **免费、开源**：个人学习 Python、图像识别、OCR 与界面自动化的作品，不收任何费用。
- **只看画面、模拟点击**：不读取、不修改游戏内存和游戏文件。
- **风险自负**：自动化工具可能违反游戏或平台的服务条款，账号被限制、封禁或奖励被回收，由使用者自行承担。
- **非官方**：和《牧羊人之心》的开发商、发行商及平台没有任何关系。
- **禁止营利**：不接受代练、卖脚本、付费代挂等任何营利用途。

## AI 代码声明

本项目的代码主要由 AI 编写。作者负责提出需求、在模拟器上实机测试和验收。使用前请自行判断风险。
