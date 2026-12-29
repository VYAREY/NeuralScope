@echo off
cd /d "%~dp0app"
where py >nul 2>nul
if errorlevel 1 (python train.py) else (py -3 train.py)
if errorlevel 1 pause
