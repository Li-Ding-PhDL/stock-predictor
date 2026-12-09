@echo off
cd /d "C:\Users\Q\Desktop\stock-predictor-main\stock-predictor-main"
python daily_push.py
type logs\push_schedule.log | findstr /C:"Start daily" /C:"Done daily" /C:"OK"
