@echo off
cd /d "%~dp0"
venv\Scripts\python sampler.py %*
pause
