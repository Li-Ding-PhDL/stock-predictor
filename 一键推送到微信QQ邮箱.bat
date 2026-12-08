@echo off
chcp 65001 >nul
cd /d "C:\Users\Q\Desktop\stock-predictor-main\stock-predictor-main"
echo [%date% %time%] 开始刷新自选并推送每日可买清单与2019~2026排位到微信(QQ邮箱提醒)...
python stock_predictor.py --my-rules --global-scope mine --price-start 20190101 --rules-md reports/每日可买清单_最新.md --rules-html 每日可买清单.html --push auto
python stock_predictor.py --price-pos --global-scope mine --price-start 20190101 --price-md reports/2019_2026排位指针_最新.md --push auto
python stock_predictor.py --price-freq --global-scope mine --freq-md reports/6年股价频率表_最新.md --push auto
echo [%date% %time%] 推送完成！
