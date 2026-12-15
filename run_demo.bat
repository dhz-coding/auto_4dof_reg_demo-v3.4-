@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
"D:\Anaconda-2026\anaconda\envs\Lidar\python.exe" "reg_4dof_demo.py"
if errorlevel 1 pause
