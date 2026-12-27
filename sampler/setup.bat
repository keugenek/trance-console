@echo off
cd /d "%~dp0"
where git >nul 2>nul || (echo Please install Git first: https://git-scm.com/download/win & pause & exit /b 1)
where py >nul 2>nul || (echo Please install Python 3.12 first: https://www.python.org/downloads/ & pause & exit /b 1)
if not exist _src git clone --depth 1 https://github.com/Stability-AI/stable-audio-3 _src || (pause & exit /b 1)
if not exist sa3 xcopy /e /i /q _src\optimized\tflite sa3
if not exist venv py -3 -m venv venv || (pause & exit /b 1)
venv\Scripts\python -m pip install -q --upgrade pip
venv\Scripts\python -m pip install -r sa3\requirements.txt scipy transformers || (pause & exit /b 1)
venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu || (pause & exit /b 1)
echo.
echo Setup finished. Double-click start.bat. The first run downloads about 4 GB of models.
pause
