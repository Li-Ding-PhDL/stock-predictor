# -*- coding: utf-8 -*-
"""每日定时 & 一键推送到 QQ 邮箱 / 微信（「QQ邮箱提醒」）。
默认仅在周一至周五（非A股法定休市日）的白天推送时段（08:45~15:45）发送；
如需在周末或夜间手动强制测试，请传参数 `--force`。
"""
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
        "--update-data", "--incremental", "--global-scope", "mine",
    ],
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
    [
        sys.executable, "dragon_push.py",
        "--push", "auto",
    ],
]

# Avoid console windows when launched via pythonw.exe on Windows
CF = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _is_cn_holiday_today(day_str: str) -> bool:
    """若本地/akshare 交易日历已涵盖今日且今日不在交易日历中，则判定为法定休市日。"""
    try:
        sys.path.insert(0, BASE)
        import stock_predictor as s
        cal = s._load_trade_calendar() or []
        if len(cal) >= 100:
            norm = sorted({str(d)[:10] for d in cal if str(d)[:10]})
            if norm[0] <= day_str <= norm[-1]:
                return day_str not in set(norm)
    except Exception:
        pass
    return False


def _is_allowed_push_window(now: dt.datetime = None, force: bool = False, check_calendar: bool = True):
    """返回 (allowed: bool, reason: str)：仅周一至周五 08:45~15:45 且非A股休市日允许定时推送。"""
    if force:
        return True, "manual_force"
    cur = now or dt.datetime.now()
    if cur.weekday() >= 5:
        return False, f"非工作日(周{['一','二','三','四','五','六','日'][cur.weekday()]} {cur.strftime('%Y-%m-%d')}) 跳过推送"
    hhmm = cur.strftime("%H:%M")
    if not ("08:45" <= hhmm <= "15:45"):
        return False, f"非白天盘中时段({hhmm} 不在 08:45~15:45) 跳过推送"
    if check_calendar and _is_cn_holiday_today(cur.strftime("%Y-%m-%d")):
        return False, f"A股法定节假日休市({cur.strftime('%Y-%m-%d')}) 跳过推送"
    return True, "ok"


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    force = "--force" in args
    allowed, reason = _is_allowed_push_window(force=force, check_calendar=True)
    with open(LOG_FILE, "a", encoding="utf-8") as logf:
        now_s = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not allowed:
            logf.write(f"\n[{now_s}] ===== [SKIP] {reason} =====\n")
            print(f"[SKIP] {reason}")
            return 0
        logf.write(f"\n[{now_s}] ===== Start daily QQ mail push ({reason}) =====\n")
        for idx, cmd in enumerate(COMMANDS, 1):
            # Ensure subprocess uses console python.exe even if parent is pythonw.exe
            if cmd[0].lower().endswith("pythonw.exe"):
                cmd = [cmd[0][:-11] + "python.exe"] + cmd[1:]
            res = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=CF)
            logf.write(f"--- step {idx} exit={res.returncode} ---\n")
            for ln in (res.stdout or "").splitlines():
                if any(k in ln for k in ("推送结果", "已写入", "每日专属买点清单", "股价历史排位指针", "频率分布表", "龙头战法观察")):
                    logf.write(ln + "\n")
            if res.stderr:
                logf.write("[stderr] " + res.stderr[-400:] + "\n")
        logf.write(f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ===== Done daily QQ mail push =====\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
