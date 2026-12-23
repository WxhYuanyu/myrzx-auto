# AGENTS.md — 给 AI 编码助手的项目说明

本文件帮助 AI 编码助手（Codex、Cursor、Claude Code 等）快速理解本项目。开始改代码前请先读完。

## 1. 项目是什么
「牧羊人之心自动化助手」：在 Windows 上通过 MuMu 12 模拟器自动完成手游《牧羊人之心》的日常、周常、活动和孵蛋等任务。
- 只看画面：用 ADB 截图和点击/滑动，不读游戏内存。
- 识别靠多尺度模板匹配（OpenCV）。文字识别（RapidOCR）只用在确实需要读字的地方，例如关卡编号、委托卡片标题。
- 界面是 pywebview 桌面窗口，前端在 assets/ui/。

### 运行环境
- Windows 10/11 64 位，Python 3.11+，MuMu 12。
- 游戏分辨率必须是竖屏 1080×1920，所有模板和坐标都按它标定。
- ADB 默认连 127.0.0.1:16384；常见端口都不在线时会自动扫描本机监听端口逐个 adb connect（端口不用用户填）。adb.exe 会自动找 MuMu、雷电、夜神、蓝叠、逍遥，找不到可在 data\adb_path.txt 写完整路径。配置在 src/config.py。

### 安装与启动（源码）
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements-windows.txt
    .venv\Scripts\python.exe -m pip install -r requirements-ocr.txt
- 桌面界面：双击「打开界面.vbs」，或运行 .venv\Scripts\python.exe main.py --ui。
- 只识别、不点击：main.py --dry-run [图片或文件夹]。
- 带 --live 的命令会真的操作模拟器。没有用户明确要求，不要运行 --live，也不要操作模拟器；实机测试由用户自己做。
- 更多命令见 docs/commands.md，委托流程见 docs/daily_commission_flow.md。

## 2. 目录结构
    main.py                 命令行入口；--ui 打开桌面界面
    src/config.py           路径、ADB、阈值、超时等配置
    src/adb_io.py           ADB 连接、截图、点击、滑动
    src/live.py             实机主循环 run_live：截图 → task.plan → 执行动作 → 卡住判断
    src/vision/             识别：templates.py（读 manifest）、match.py（find_template，支持 roi）、
                            classify.py（classify_scene 判页面）、ocr.py / rapid_ocr.py、stage_id.py、bubble*.py
    src/tasks/              各任务规划逻辑（每个任务实现 plan(image) -> StepResult）
      base.py               PlannedAction、StepResult、TaskBase
      navigation.py         公共寻路 navigation.step
      verbs.py              共用动作（关「获得物品」、跳过剧情、离开牧场等）
      daily_commission.py   每日委托主流程，很多新日常继承它
      shop_buy.py / pudding_ticket.py / seram_star_coin.py / sweep_2_11_3.py
      weekly_*.py           周常；event_double_*.py 活动；egg_hatch.py 孵蛋；explore_team.py 探索队
      locations.py          地点表、坐标换算 scale_point
    src/ui/                 catalog.py（任务清单）、session.py（勾选、一键开始顺序、各任务 run_*）、
                            app.py、preferences.py、today_status.py、log_cleanup.py、game_status.py
    src/diagnostics/replay.py  回放记录 ReplayRecorder
    assets/templates/       模板 PNG + manifest.json
    assets/ui/              界面前端 app.js / index.html / style.css
    tests/                  测试和截图夹具
    data/                   运行时数据（日志、回放、偏好、当日状态），不上传，不要手动改
    tmp/                    本地临时文件，不上传

## 3. 核心通用流程：直接复用，不要另写一套
- 跨城、回城、从别的画面回到目标地区：navigation.step(task, image, clf)。返回 StepResult 表示这一步由寻路处理；返回 None 表示已在目标区域，交给任务自己。任务开始时不论在哪个画面都整套交给它，不要自己写点「回程」「大地图」或地名的步骤。
- 是否在城里 / 目标城：navigation.in_city、navigation.city_is_target。
- 判断当前页面：classify_scene，基于场景标记模板，不用文字识别。
- 找模板：任务里的 self._require(image, template_id)（同帧缓存），底层 find_template。
- 关「获得物品」：verbs.dismiss_loot。离开牧场：verbs.leave_ranch（TaskBase 已统一处理）。
- 跳过剧情、对话、领奖等：verbs.py 现有函数。
- 商店一行是否买空：ShopBuyTask._is_sold_out。
- 画面是否稳定：navigation._map_signature + navigation._map_moved，用法见 explore_team.py 的 _gate。
- 战斗是自动的：DailyCommissionTask._plan_battle 等「战斗胜利」或超时，期间只点「跳过剧情」。

任务结构：plan(image_bgr) 每帧调用一次，返回 StepResult（action 的 kind 为 click / swipe / wait / halt；status 为 continue / done / halt_missing 等），由 run_live 执行。
可继承：DailyCommissionTask（_require、_click_result、_plan_region_to_place 等）；PuddingTicketTask（已设北赛拉姆，提供 _plan_after_navigation、_in_region、_halt）。

## 4. 新增一个日常任务的步骤（范例：购买赛拉姆之星硬币）
1. 先和需求方确认流程，再截图、裁模板，模板审核通过后再写代码。
2. 任务类：新建 src/tasks/<名字>.py，继承现有类（例 SeramStarCoinTask(PuddingTicketTask)）。plan 按「先处理叠加页 → 本任务画面 → 最后交给寻路」写：获得物品 → 确认框 → 购买列表 → 大厅 → 地区图 → 其余 navigation.step，返回 None 时 _plan_after_navigation。
3. 模板：PNG 放 assets/templates/，在 manifest.json 登记。
4. 清单：src/ui/catalog.py 加任务 id 常量和 xxx_item()，加入 all_catalog_items()；默认勾选看 default_checked_ids()。
5. session.py：TaskExecutor 和 LiveTaskExecutor 各加 run_xxx（照 run_seram_star_coin：连 ADB → 建任务 → ReplayRecorder → run_live → 成功删回放）；_run_sequence_body 按需求方定的位置加入；_run_one 按 kind 分发；snapshot() 带上这一项；没有单独领奖步骤的任务加进 mark_work_done 的「干完即完成」集合。
6. 前端：index.html 加卡片和首页状态行；app.js 加默认数据和 renderXxx，并在 render 里调用。
7. 测试：只跑点名的测试文件，不跑 pytest 全集；today_status 和偏好指向临时目录。

## 5. 模板约定
- 从模拟器或回放的实机截图裁，放 assets/templates/，在 manifest.json 的 templates 数组登记。
- 裁精细：只留不变的部分，背景尽量少，数字、动画、飘动的旗子不要裁进去。
- 模板主要用来判断是哪个画面；点击优先用固定坐标。
- manifest 字段：id、file、label、source、crop [x0,y0,x1,y1]（像素）、scene、role（scene_marker / click_target 参与判场景，其余不参与）、threshold（默认 0.75）、scales、roi（相对比例 0~1）、notes。
- 刚进 NPC 所在画面时人物有一次呼吸式缩放，必须等画面稳定再认。
- 找关卡不要依赖旗子模板，看气泡和编号。

## 6. 开发约定
- 坐标基于 1080×1920，尺寸不同用 scale_point 换算。
- 「上滑/下滑/左划/右划」指屏幕内容移动的方向，和手指方向相反；写滑动时写清手指起止坐标。
- 文字识别只在真正要读字时裁一小块认一次，不要传进判场景或每次找图标。
- 只实现需求方明确提出的规则，不自行增加条件、防护逻辑或额外测试。
- 测试不得改写或删除真实的 data\ui_today_status.json 和 data\ui_preferences.json：
  monkeypatch today_status._path 到 tmp_path；UiSession(preferences_path=tmp_path/...)；tests/conftest.py 已把回放目录指到临时目录。
- 不要为了测试去点「扫荡」「兑换」「战阵」「购买」，任务本身需要时除外。
- 不要运行 --live 或操作模拟器；上传 GitHub 只在用户明确要求时进行。

## 7. 调试
- 运行日志：data\ui_run.log；界面「运行日志」页也能看每一步。
- 回放：data\replay\<时间戳>\，每步一对 step-XXXX.png / .json。成功删除，失败、暂停保留。
- 「运行日志」页的「清理日志」可删回放和日志。
