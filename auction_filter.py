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
    lines, rows = [f"情绪系数 {plan.get('coef', 0)} ｜ 熔断：{cb['reason']}"], []
    for c in cands:
        p = q.get(c["code"])
        if not p or not p[30].startswith(today) or float(p[5] or 0) <= 0:
            lines.append(f"{c['code']} {c['name']}：数据存疑(无当日竞价)")
            continue
        gap = (float(p[5]) / float(p[4]) - 1) * 100
        amt = float(p[37] or 0) * 1e4
        tag = classify(gap, amt, c["amt_yi"] * 1e8, c["zbc"])
        size = risk_guard.position_size(plan.get("equity", 100000.0), float(p[4]) * 1.05,
                                        c["code"], 0 if cb["blocked"] else plan.get("coef", 0))
        lines.append(f"{c['code']} {c['name']}：高开{gap:+.2f}% 竞价额{amt/1e4:.0f}万 → {tag}"
                     f" ｜ 上限{size['shares']}股（{size['note']}）")
        rows.append([today, c["code"], round(gap, 2), round(amt), c["amt_yi"], c["zbc"], tag])
    for code in holds:
        p = q.get(code)
        if p and p[30].startswith(today) and float(p[5] or 0) > 0:
            gap = (float(p[5]) / float(p[4]) - 1) * 100
            lines.append(f"[持仓] {code} {p[1]}：竞价{gap:+.2f}%" + ("（弱于-3%，按止损预案处理）" if gap <= -3 else ""))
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
