# 一键出包：把 myrzx-auto-main 打成带图标、含新版 msvcp140.dll 的绿色版 exe，并压成可上传 Releases 的 zip。
# 用法：powershell -ExecutionPolicy Bypass -File E:\myrzx-auto\myrzx-auto-main\tools\build_exe.ps1
param(
    [string]$BuildRoot = "E:\myrzx-auto\_build_exe",
    [string]$AppName = "牧羊人之心自动化助手"
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$SourceRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = Join-Path $SourceRoot ".venv\Scripts\python.exe"
$ZipPath = Join-Path $BuildRoot ("{0}-win64.zip" -f $AppName)

Write-Host "源码根目录：$SourceRoot"
Write-Host "构建目录  ：$BuildRoot"

if (-not (Test-Path $Python)) {
    throw "找不到虚拟环境 Python：$Python"
}

# ---- 1. 同步干净副本 -------------------------------------------------------
if (Test-Path $BuildRoot) {
    Write-Host "清空旧构建目录…"
    Remove-Item -LiteralPath $BuildRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $BuildRoot -Force | Out-Null

Copy-Item -LiteralPath (Join-Path $SourceRoot "main.py") -Destination $BuildRoot -Force
Copy-Item -LiteralPath (Join-Path $SourceRoot "src") -Destination $BuildRoot -Recurse -Force
Copy-Item -LiteralPath (Join-Path $SourceRoot "assets") -Destination $BuildRoot -Recurse -Force
Write-Host "已复制 main.py、src、assets"

# ---- 2. 生成多尺寸 .ico ----------------------------------------------------
$LogoPath = Join-Path $BuildRoot "assets\ui\logo.png"
$IconPath = Join-Path $BuildRoot "app.ico"
if (-not (Test-Path $LogoPath)) {
    throw "找不到图标源文件：$LogoPath"
}
& $Python -c @"
import sys
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
img = Image.open(src).convert('RGBA')
img.save(dst, format='ICO', sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
print('ico ok:', dst)
"@ $LogoPath $IconPath
if ($LASTEXITCODE -ne 0) { throw "生成 .ico 失败" }
Write-Host "已生成图标：$IconPath"

# ---- 3. PyInstaller 打包 ---------------------------------------------------
Push-Location $BuildRoot
try {
    # 原生命令往 stderr 写日志是常态，别让 Stop 把它当成终止错误。
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Python -m PyInstaller `
        --noconfirm --clean --onedir --noconsole `
        --name $AppName `
        --icon "app.ico" `
        --add-data "assets;assets" `
        --collect-data rapidocr_onnxruntime `
        --collect-data webview `
        --hidden-import rapidocr_onnxruntime `
        --hidden-import clr `
        main.py 2>&1 | Out-Host
    $pyiCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($pyiCode -ne 0) { throw "PyInstaller 打包失败，退出码 $pyiCode" }
}
finally {
    Pop-Location
}

$DistDir = Join-Path $BuildRoot ("dist\{0}" -f $AppName)
$ExePath = Join-Path $DistDir ("{0}.exe" -f $AppName)
if (-not (Test-Path $ExePath)) {
    throw "打包结束但没找到 exe：$ExePath"
}
Write-Host "已生成：$ExePath"

# ---- 4. 替换新版 msvcp140.dll ---------------------------------------------
$SystemDll = Join-Path $env:SystemRoot "System32\msvcp140.dll"
$TargetDll = Join-Path $DistDir "_internal\msvcp140.dll"
if (Test-Path $SystemDll) {
    if (-not (Test-Path (Split-Path -Parent $TargetDll))) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $TargetDll) -Force | Out-Null
    }
    Copy-Item -LiteralPath $SystemDll -Destination $TargetDll -Force
    $ver = (Get-Item $TargetDll).VersionInfo.FileVersion
    Write-Host ("已替换 msvcp140.dll，版本：{0}" -f $ver)
}
else {
    Write-Warning "系统里没有 $SystemDll，跳过替换。"
}

# ---- 5. 压成干净 zip（顶层只有 AppName/ 一层） -----------------------------
if (Test-Path $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
& $Python -c @"
import os, sys, zipfile
dist_dir, zip_path, top = sys.argv[1], sys.argv[2], sys.argv[3]
root = os.path.dirname(dist_dir)
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for base, dirs, files in os.walk(dist_dir):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(base, name)
            rel = os.path.relpath(full, root)
            zf.write(full, rel)
print('zip ok:', zip_path, os.path.getsize(zip_path) // (1024 * 1024), 'MB')
"@ $DistDir $ZipPath $AppName
if ($LASTEXITCODE -ne 0) { throw "压缩 zip 失败" }

# ---- 6. 汇总 ---------------------------------------------------------------
$distSize = (Get-ChildItem -LiteralPath $DistDir -Recurse -File |
    Measure-Object -Property Length -Sum).Sum
$zipSize = (Get-Item -LiteralPath $ZipPath).Length
Write-Host ""
Write-Host "==== 出包完成 ===="
Write-Host ("绿色目录：{0}  {1:N1} MB" -f $DistDir, ($distSize / 1MB))
Write-Host ("压缩包  ：{0}  {1:N1} MB" -f $ZipPath, ($zipSize / 1MB))
