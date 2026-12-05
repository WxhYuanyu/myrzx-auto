@echo off
REM 从项目根启动界面。优先 pythonw（不留黑窗），否则退回 python。
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" main.py --ui
  exit /b 0
)
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" main.py --ui
  exit /b %ERRORLEVEL%
)
echo 找不到 .venv\Scripts\pythonw.exe 或 python.exe。
echo 请先在项目目录创建虚拟环境并安装依赖。
pause
exit /b 1
