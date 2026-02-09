@echo off
echo Starting Parkinson's Disease Detection System...
echo.
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Starting Flask server...
python app.py
pause

