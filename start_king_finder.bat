@echo off
setlocal
cd /d "%~dp0"

set "PY_CMD="
where python >nul 2>nul && set "PY_CMD=python"
if not defined PY_CMD (
    where py >nul 2>nul && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    echo [Error] 未检测到 Python 3，请先安装 Python 3.9+ 并勾选 "Add Python to PATH"。
    pause
    exit /b 1
)

%PY_CMD% -c "import numpy, onnxruntime" >nul 2>nul
if errorlevel 1 (
    echo [Setup] 首次运行，正在自动安装轻量依赖 numpy 与 onnxruntime（约 35 MB，无需 PyTorch）...
    %PY_CMD% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Error] 依赖安装失败，请手动运行: pip install -r requirements.txt
        pause
        exit /b 1
    )
)

echo [Start] 正在启动 Generals.io 实时找王本机服务 (http://127.0.0.1:8768) ...
%PY_CMD% -u "%~dp0server\live_server.py" %*
pause
