' 双击打开桌面界面，不弹黑色命令行窗口。
' 工作目录固定为脚本所在的项目根目录。
Option Explicit
Dim fso, sh, root, pythonw, python, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = root
pythonw = root & "\.venv\Scripts\pythonw.exe"
python = root & "\.venv\Scripts\python.exe"
If fso.FileExists(pythonw) Then
  cmd = """" & pythonw & """ main.py --ui"
  sh.Run cmd, 0, False
ElseIf fso.FileExists(python) Then
  cmd = """" & python & """ main.py --ui"
  sh.Run cmd, 1, False
Else
  MsgBox "找不到 .venv\Scripts\pythonw.exe 或 python.exe。" & vbCrLf & _
         "请先在项目目录创建虚拟环境并安装依赖。", 16, "牧羊人之心日常助手"
End If
