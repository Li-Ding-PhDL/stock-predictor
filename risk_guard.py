# -*- coding: utf-8 -*-
"""模块7+8：仓位公式、连亏/回撤熔断；读取 data/trades.csv（交易日志）。仅用标准库。"""
from __future__ import annotations
import csv, datetime as dt, os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
JOURNAL = os.path.join(BASE, "data", "trades.csv")
COLUMNS = ["buy_date", "code", "name", "shares", "buy_price", "buy_reason", "sentiment_score",
           "gate_ok", "sell_date", "sell_price", "fees", "pnl", "followed_vwap", "slippage_pct", "mood_tag"]
HOLIDAYS = {"2027-01-01"}   # 其余休市日请按交易所公告补充

RISK_PCT, CAP_PCT = 0.015, 0.10          # 单笔风险预算、单票上限
LOSS_STREAK, COOLDOWN = 3, 3             # 连亏笔数、停手交易日
DAY_LOSS_PCT, DD_PCT, DD_COOLDOWN = 0.03, 0.08, 10

def position_size(equity: float, price: float, code: str, coef: float) -> dict:
    """price 用最高可接受买入价。压力亏损：主板15%、创业/科创25%（含当日买在+5%后跌停）。"""
    if coef <= 0 or price <= 0:
        return {"shares": 0, "note": "情绪系数为0，不开仓"}
    stress = 0.25 if code.startswith(("30", "68")) else 0.15
    budget = min(equity * RISK_PCT / stress, equity * CAP_PCT) * coef
    shares = int(budget / price // 100) * 100
    if code.startswith("68") and shares < 200:      # 科创板最低200股
        shares = 0
    note = ("一手超出额度，放弃" if shares == 0 else
            "仅1手，无法分两次卖出" if shares == 100 else "可分两段卖出")
    return {"shares": shares, "budget": round(budget), "note": note}

def init_journal() -> None:
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    if not os.path.exists(JOURNAL):
        with open(JOURNAL, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(COLUMNS)

def add_trading_days(d: dt.date, n: int) -> dt.date:
    while n > 0:
        d += dt.timedelta(days=1)
        if d.weekday() < 5 and d.isoformat() not in HOLIDAYS:
            n -= 1
    return d

def circuit_breaker(equity: float, today: dt.date | None = None, path: str = JOURNAL) -> dict:
    """equity=当前总资产。只统计已平仓记录；回撤按已实现盈亏曲线。日期格式 YYYY-MM-DD。"""
    today = today or dt.date.today()
    if not os.path.exists(path):
        return {"blocked": False, "reason": "无交易日志（熔断未生效）"}
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("sell_date") and r.get("pnl")]
    rows.sort(key=lambda r: r["sell_date"])
    until, why = None, ""
    def block(d, reason):
        nonlocal until, why
        if until is None or d > until:
            until, why = d, reason
    streak, daily = 0, {}
    cum = equity - sum(float(r["pnl"]) for r in rows)   # 反推期初权益
    peak = cum
    for r in rows:
        d, pnl = dt.date.fromisoformat(r["sell_date"]), float(r["pnl"])
        streak = streak + 1 if pnl < 0 else 0
        if streak >= LOSS_STREAK:
            block(add_trading_days(d, COOLDOWN), f"连续亏损{streak}笔")
            streak = 0
        daily[d] = daily.get(d, 0) + pnl
        if daily[d] <= -equity * DAY_LOSS_PCT:
            block(add_trading_days(d, 1), "单日亏损超3%")
        cum += pnl
        peak = max(peak, cum)
        if peak - cum >= peak * DD_PCT:
            block(add_trading_days(d, DD_COOLDOWN), "回撤超8%")
            peak = cum
    if until and today <= until:
        return {"blocked": True, "reason": f"{why}，停手至 {until}（含）"}
    return {"blocked": False, "reason": "正常"}

if __name__ == "__main__":
    init_journal()
    eq = float(sys.argv[1]) if len(sys.argv) > 1 else 100000.0
    print(circuit_breaker(eq))
