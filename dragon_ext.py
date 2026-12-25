# -*- coding: utf-8 -*-
"""dragon_push 的扩展层：计算情绪综合分，并在晚间写出 state/plan.json 供竞价脚本使用。"""
from __future__ import annotations
import datetime as dt, json, os
import sentiment_plus, risk_guard

BASE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(BASE, "state", "plan.json")

def enrich(fetch_pool, trade_date, zt_pool, zt_tc, dt_tc, zb_tc, zb_rate, max_lbc, top3, evening):
    """fetch_pool 即 dragon_push._em_pool（原样调用，不修改）。dt_tc 为 None 表示存疑。返回报告行。"""
    now = dt.datetime.now()
    if trade_date != now.strftime("%Y%m%d") or now.strftime("%H:%M") < "15:05":
        return ["> ⏳ 非当日收盘口径：上面的情绪档位仅供参考，不据此开仓。"]
    day = dt.datetime.strptime(trade_date, "%Y%m%d").date()
    values = {"zt": zt_tc or None, "dt": dt_tc, "zb_rate": zb_rate if zb_tc > 0 else None}
    try:
        for i in range(1, 15):
            d = (day - dt.timedelta(days=i)).strftime("%Y%m%d")
            _, prev = fetch_pool("getTopicZTPool", d, sort="lbc:desc", page_size=200)
            if prev:
                values.update(sentiment_plus.yesterday_stats(prev, {str(x.get("c")) for x in zt_pool}))
                break
    except Exception as exc:
        print(f"⚠️ 昨日涨停指标获取失败: {exc}")
    values["turnover_ratio"] = sentiment_plus.turnover_ratio(trade_date)
    r = sentiment_plus.score(values, max_lbc)
    try:
        with open(os.path.join(BASE, "watch_config.json"), encoding="utf-8") as f:
            equity = float(json.load(f).get("equity", 100000.0))
    except Exception:
        equity = 100000.0
    cb = risk_guard.circuit_breaker(equity, day)
    if evening:
        os.makedirs(os.path.dirname(PLAN), exist_ok=True)
        with open(PLAN, "w", encoding="utf-8") as f:
            json.dump({"date": trade_date, "coef": r["coef"], "equity": equity,
                       "candidates": [{k: c[k] for k in ("code", "name", "amt_yi", "zbc", "price")} for c in top3]},
                      f, ensure_ascii=False, indent=2)
    miss = f"（缺失：{','.join(r['missing'])}）" if r["missing"] else ""
    return [f"> **情绪综合分**：{r['score']} ｜ **{r['label']}** ｜ 仓位系数 {r['coef']}{miss}",
            f"> **熔断状态**：{cb['reason']}"]
