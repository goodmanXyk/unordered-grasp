@echo off
rem Fusion service launcher / Fusion 服务启动入口
chcp 65001 >nul
setlocal EnableExtensions
title 智能抓取演示 - detect.py
cd /d "%~dp0"

rem ============================================================
rem   已按展厅电脑配置好：C:\Users\admin\miniconda3\envs\sam3
rem   如果换电脑 / 换环境，只需修改下面 CONDA_PY 一行即可。
rem ============================================================
set "CONDA_PY=C:\Users\admin\miniconda3\envs\sam3\python.exe"
set "CONDA_ENV_NAME=sam3"

rem ==== 查找 Python 解释器 ====
set "PYEXE="
if exist "venv\Scripts\python.exe" set "PYEXE=venv\Scripts\python.exe"
if not defined PYEXE if exist ".venv\Scripts\python.exe" set "PYEXE=.venv\Scripts\python.exe"
if not defined PYEXE if defined CONDA_PY if exist "%CONDA_PY%" set "PYEXE=%CONDA_PY%"

rem ---- 通过 conda env list 自动找到环境路径 ----
if not defined PYEXE if defined CONDA_ENV_NAME (
    for /f "eol=# tokens=1,2" %%a in ('conda env list 2^>nul') do (
        if /i "%%a"=="%CONDA_ENV_NAME%" if exist "%%b\python.exe" set "PYEXE=%%b\python.exe"
    )
)

rem ---- 常见 conda 安装目录兜底查找 ----
if not defined PYEXE if defined CONDA_ENV_NAME (
    for %%r in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\Miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\anaconda3" "C:\miniconda3" "C:\anaconda3") do (
        if exist "%%~r\envs\%CONDA_ENV_NAME%\python.exe" set "PYEXE=%%~r\envs\%CONDA_ENV_NAME%\python.exe"
    )
)

if not defined PYEXE set "PYEXE=python"

echo ============================================
echo   智能抓取演示程序
echo ============================================
echo   使用的 Python: %PYEXE%
echo   项目目录: %CD%
echo ============================================
echo.

if not exist "%PYEXE%" (
    echo [错误] 找不到 Python 解释器：%PYEXE%
    echo.
    echo 请用记事本打开 start_detect.bat，把 CONDA_PY 改成
    echo 展厅电脑上 PyCharm 里 python.exe 的完整路径。
    echo.
    if defined CONDA_ENV_NAME (
        echo 当前填写的环境名是：%CONDA_ENV_NAME%
        echo 可用环境列表如下（也可在展厅电脑上运行 conda env list 查看）：
        conda env list 2>nul
    )
    echo.
    echo 按任意键退出...
    pause >nul
    endlocal
    exit /b 1
)

"%PYEXE%" detect.py
set "EXITCODE=%ERRORLEVEL%"

echo.
echo ============================================
if "%EXITCODE%"=="0" (
    echo   程序已正常退出（服务已关闭）。
) else (
    echo   [错误] detect.py 运行异常，退出码: %EXITCODE%
    echo   请检查上方日志，或确认：
    echo   1. 本目录下有 detect.py 及 Run.py、sam3.pt、templates 等文件
    echo   2. 用的 Python 环境里安装了 flask/torch/open3d/pyrealsense2 等依赖
    echo   3. 上面“使用的 Python”是不是 PyCharm 里配置的那个环境
)
echo ============================================
pause
endlocal
