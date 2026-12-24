@echo off
title CherryLeaf Launcher

cd /d "%~dp0"

echo =====================================
echo       CHERRY LEAF APPLICATION
echo =====================================

echo Starting FastAPI...
start "CherryLeaf API" cmd /k "call venv\Scripts\activate.bat && uvicorn api.main:app --reload"

timeout /t 3 /nobreak >nul

echo Starting Streamlit...
start "CherryLeaf Dashboard" cmd /k "call venv\Scripts\activate.bat && streamlit run src/dashboard.py"

exit
