@echo off
title ScriptMorph AI Studio
echo ===================================================
echo   Starting ScriptMorph AI Handwriting Font Studio
echo ===================================================
echo Installing dependencies if needed...
python -m pip install -r requirements.txt
echo.
echo Starting web server on http://localhost:5000 ...
python app.py
pause
