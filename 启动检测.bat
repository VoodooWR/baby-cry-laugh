@echo off
chcp 65001 >nul
echo ================================
echo   婴儿哭笑检测器 - 一键启动
echo ================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    echo 下载: https://www.python.org/downloads/
    pause
    exit /b
)

if not exist "venv" (
    echo 正在创建虚拟环境...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo 正在安装依赖...
pip install -r requirements.txt -q

echo.
echo 启动检测...
python realtime_detect_lite.py --model cry_detect_e2e_sim.onnx
pause