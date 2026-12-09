# -*- coding: utf-8 -*-
"""每日定时 & 一键推送到 QQ 邮箱 / 微信（「QQ邮箱提醒」）。"""
import datetime as dt
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE, "logs")
LOG_FILE = os.path.join(LOG_DIR, "push_schedule.log")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE, "reports"), exist_ok=True)

COMMANDS = [
    [
        sys.executable, "stock_predictor.py",
        "--my-rules", "--global-scope", "mine", "--price-start", "20190101",
        "--rules-md", "reports/每日可买清单_最新.md",
        "--rules-html", "每日可买清单.html",
        "--push", "auto",
    ],
    [
        sys.executable, "stock_predictor.py",
        "--price-pos", "--global-scope", "mine", "--price-start", "20190101",
        "--price-md", "reports/2019_2026排位指针_最新.md",
        "--push", "auto",
    ],
    [
        sys.executable, "stock_predictor.py",
        "--price-freq", "--global-scope", "mine",
        "--freq-md", "reports/6年股价频率表_最新.md",
        "--push", "auto",
    ],
]

# Avoid console windows when launched via pythonw.exe on Windows
CF = getattr(subprocess, "CREATE_NO_WINDOW", 0)

with open(LOG_FILE, "a", encoding="utf-8") as logf:
    logf.write(f"\n[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ===== Start daily QQ mail push =====\n")
    for idx, cmd in enumerate(COMMANDS, 1):
        # Ensure subprocess uses console python.exe even if parent is pythonw.exe
        if cmd[0].lower().endswith("pythonw.exe"):
            cmd = [cmd[0][:-11] + "python.exe"] + cmd[1:]
        res = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=CF)
        logf.write(f"--- step {idx} exit={res.returncode} ---\n")
        for ln in (res.stdout or "").splitlines():
            if any(k in ln for k in ("推送结果", "已写入", "每日专属买点清单", "股价历史排位指针", "频率分布表")):
                logf.write(ln + "\n")
        if res.stderr:
            logf.write("[stderr] " + res.stderr[-400:] + "\n")
    logf.write(f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ===== Done daily QQ mail push =====\n")
