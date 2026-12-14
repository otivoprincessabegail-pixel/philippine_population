@echo off
 title Philippine Population Dashboard
 echo Installing required packages...
 python -m pip install -r requirements.txt
 echo.
 echo Starting the dashboard...
 python -m streamlit run app.py
 pause
