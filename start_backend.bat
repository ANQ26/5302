@echo off
echo ========================================
echo  环境噪声污染监测系统 - 后端服务
echo ========================================
echo.

cd /d "%~dp0backend"

if not exist "venv" (
    echo 创建虚拟环境...
    python -m venv venv
)

echo 激活虚拟环境...
call venv\Scripts\activate.bat

echo 安装依赖...
pip install -r requirements.txt -q

echo.
echo 启动后端服务 (http://localhost:5000)
echo 按 Ctrl+C 停止服务
echo.

python app.py
