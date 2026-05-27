@echo off
cd /d "d:\All Projects\University Ml Project"
echo Installing dependencies...
python -m pip install -r requirements.txt --quiet
echo.
echo Starting FastAPI server...
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
