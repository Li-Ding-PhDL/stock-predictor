# -*- coding: utf-8 -*-
"""模块4：09:26 运行，读取昨晚 state/plan.json，对候选与持仓做集合竞价过滤。
用法: python auction_filter.py [--dry-run]     阈值为未经回测的初值。"""
from __future__ import annotations
import csv, datetime as dt, json, os, sys
import risk_guard
from sentiment_plus import _quotes

BASE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(BASE, "state", "plan.json")

def classify(gap: float, amt: float, y_amt: float, zbc: int) -> str:
    """gap=竞价涨幅%，amt=竞价成交额(元)，y_amt=昨日成交额(元)。"""
    ratio = amt / y_amt * 100 if y_amt > 0 else 0
    if gap <= -5:
        return "核按钮·放弃"
    if gap > 5:
        return "高开过大·不追"
    if ratio > 15:
        return "竞价过热·放弃"
    if zbc >= 2 and 2 <= gap <= 5 and ratio >= 5 and amt >= 3e7:
        return "弱转强·可观察"
    if 0 <= gap <= 5 and ratio >= 3 and amt >= 2e7:
        return "合格·可观察"
    return "不及预期·放弃"

def main(argv=None) -> int:
    dry = "--dry-run" in (argv if argv is not None else sys.argv[1:])
    now = dt.datetime.now()
    plan = {}
    if os.path.exists(PLAN):
        with open(PLAN, encoding="utf-8") as f:
            plan = json.load(f)
    with open(os.path.join(BASE, "watch_config.json"), encoding="utf-8") as f:
        holds = [str(c) for c in json.load(f).get("codes", [])]
    cands = plan.get("candidates", [])
    pday = dt.datetime.strptime(plan.get("date", "20000101"), "%Y%m%d").date()
    if risk_guard.add_trading_days(pday, 1) != now.date():      # 计划过期不得使用
        cands, plan["coef"] = [], 0
    q = _quotes(list(dict.fromkeys([c["code"] for c in cands] + holds)))
    today = now.strftime("%Y%m%d")
    cb = risk_guard.circuit_breaker(plan.get("equity", 100000.0), now.date())
    coef = plan.get("coef", 0)
    plain_gate = "**❌ 今天不开新仓（管住手）**" if (coef <= 0 or cb["blocked"]) else "**✅ 今天允许小仓试错**"
    tbl_rows = []
    rows = []
    for c in cands:
        p = q.get(c["code"])
        if not p or not p[30].startswith(today) or float(p[5] or 0) <= 0:
            tbl_rows.append(f"| 候选 | **{c['code']} {c['name']}** | - | - | ⚠️ 没拿到当日竞价，先别买 |")
            continue
        gap = (float(p[5]) / float(p[4]) - 1) * 100
        amt = float(p[37] or 0) * 1e4
        tag = classify(gap, amt, c["amt_yi"] * 1e8, c["zbc"])
        size = risk_guard.position_size(plan.get("equity", 100000.0), float(p[4]) * 1.05,
                                        c["code"], 0 if cb["blocked"] else coef)
        plain_act = (
            f"**小仓可看**（最多 {size['shares']} 股）"
            if ("可观察" in tag and size["shares"] > 0)
            else f"**❌ 不买**（{tag}）"
        )
        tbl_rows.append(f"| 候选 | **{c['code']} {c['name']}** | {gap:+.2f}% | {amt/1e4:.0f}万 | {plain_act} |")
        rows.append([today, c["code"], round(gap, 2), round(amt), c["amt_yi"], c["zbc"], tag])
    for code in holds:
        p = q.get(code)
        if p and p[30].startswith(today) and float(p[5] or 0) > 0:
            gap = (float(p[5]) / float(p[4]) - 1) * 100
            amt = float(p[37] or 0) * 1e4
            if gap <= -3:
                act = "**🛑 赶紧准备卖**（开盘太弱 ≤-3%，别扛！）"
            elif gap >= 3:
                act = "**💰 准备先卖一半**（冲高别贪，盯黄线！）"
            else:
                act = "**👀 盯分时黄线**（破黄线就卖，站稳拿一下）"
            tbl_rows.append(f"| 持仓 | **{code} {p[1]}** | {gap:+.2f}% | {amt/1e4:.0f}万 | {act} |")
    lines = [
        f"## ⏱ 09:26 早盘竞价大白话指令（{now:%Y-%m-%d}）",
        "| 项目 | 大白话结论 |",
        "|---|---|",
        f"| **新买票** | {plain_gate}（情绪系数 {coef}，熔断：{cb['reason']}） |",
        "| **操作总表** | 下表直接告诉你每只该 **买 / 不买 / 卖** |",
        "",
        "| 类型 | 股票 | 开盘涨跌 | 竞价金额 | 大白话操作建议 |",
        "|---|---|---:|---:|---|",
        *(tbl_rows or ["| - | 暂无候选或持仓 | - | - | 安心观望 |"]),
        "",
        "> 提示：规则仅供纪律辅助，不构成投资建议。",
    ]
    body = "\n".join(lines)
    print(body)
    if rows:
        path = os.path.join(BASE, "data", "auction_log.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)
    if not dry:
        import qq_mailer
        print(qq_mailer.send_push(f"⏱ 竞价过滤 {now:%m-%d %H:%M}", body, only_first=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
