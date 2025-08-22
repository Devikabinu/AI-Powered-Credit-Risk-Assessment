@echo off
echo Starting Credit Risk Assessment System...
echo.

:: Set the working directory to the script's directory
cd /d "%~dp0"

:: Create models directory if it doesn't exist
if not exist "models" (
    echo Creating models directory...
    mkdir models
)

echo [1/2] Starting FastAPI backend...
start "" cmd /k "cd /d "%~dp0" && python -m uvicorn app.main:app --reload"

timeout /t 3 /nobreak >nul

echo [2/2] Starting Streamlit frontend...
start "" cmd /k "cd /d "%~dp0" && streamlit run streamlit_app.py"

echo.
echo Application started successfully!
echo - Backend API: http://localhost:8000
echo - API Docs:    http://localhost:8000/docs
echo - Frontend:    http://localhost:8501
echo.
pause
