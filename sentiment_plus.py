# -*- coding: utf-8 -*-
"""模块2+6：0~100 情绪综合分、仓位系数、跌停数据容错。仅用标准库。
所有阈值/权重为未经回测的初值。"""
from __future__ import annotations
import csv, json, os, urllib.request
from typing import List, Optional

BASE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(BASE, "data", "market_turnover.csv")
UA = {"User-Agent": "Mozilla/5.0"}

# name: (权重, 得0分时的值, 得1分时的值)
FACTORS = {
    "zt": (0.15, 20, 90), "dt": (0.15, 40, 3), "zb_rate": (0.10, 50, 15),
    "premium": (0.20, -3, 5), "promote": (0.15, 10, 50),
    "nuke": (0.15, 10, 0), "turnover_ratio": (0.10, 0.8, 1.2),
}

def _get(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=8).read().decode("gbk", "ignore")

def _sym(c: str) -> str:
    return ("sh" if c.startswith("6") else "sz") + c

def _quotes(codes: List[str]) -> dict:
    out = {}
    for i in range(0, len(codes), 50):
        raw = _get("http://qt.gtimg.cn/q=" + ",".join(map(_sym, codes[i:i+50])))
        for ln in raw.split(";"):
            p = ln.split("~")
            if len(p) > 38:
                out[p[2]] = p
    return out

def sina_limit_down() -> Optional[int]:
    """备用源：新浪按涨跌幅升序翻页统计跌停家数（近似，不区分 ST 历史口径）。失败返回 None。"""
    url = ("http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           "Market_Center.getHQNodeData?page={}&num=80&sort=changepercent&asc=1&node=hs_a")
    n = 0
    try:
        for page in range(1, 8):
            rows = json.loads(_get(url.format(page)))
            if not rows:
                return None if page == 1 else n
            for r in rows:
                if float(r.get("trade") or 0) <= 0:      # 停牌
                    continue
                code, pct = str(r["code"]), float(r["changepercent"])
                lim = -19.8 if code.startswith(("30", "68")) else -9.8
                if pct <= lim:
                    n += 1
            if float(rows[-1]["changepercent"]) > -9.8:
                return n
        return n
    except Exception:
        return None

def guard_dt(em_dt: int):
    """东财返回 0 时用新浪复核。返回 (跌停数或None, 来源说明)。"""
    if em_dt > 0:
        return em_dt, "东财"
    alt = sina_limit_down()
    if alt is None:
        return None, "数据存疑(东财返回0且备用源失败)"
    return alt, "新浪备用"

def yesterday_stats(prev_pool: List[dict], today_codes: set) -> dict:
    """昨日涨停股今日表现：溢价率、连板晋级率、核按钮比例。须在当日收盘后运行。"""
    pool = [x for x in prev_pool if str(x.get("c", ""))[:1] in "036"
            and "ST" not in str(x.get("n", "")).upper()]
    q = _quotes([str(x["c"]) for x in pool])
    pcts, gaps = [], []
    for p in q.values():
        prev, opn = float(p[4] or 0), float(p[5] or 0)
        if prev > 0 and opn > 0:
            pcts.append(float(p[32] or 0))
            gaps.append((opn / prev - 1) * 100)
    multi = [str(x["c"]) for x in pool if int(x.get("lbc") or 1) >= 2]
    return {
        "premium": sum(pcts) / len(pcts) if pcts else None,
        "promote": sum(c in today_codes for c in multi) / len(multi) * 100 if len(multi) >= 5 else None,
        "nuke": sum(g <= -7 for g in gaps) / len(gaps) * 100 if gaps else None,
    }

def turnover_ratio(day: str) -> Optional[float]:
    """沪深成交额 / 前5日均值。历史不足5日返回 None。须收盘后运行。"""
    try:
        raw = _get("http://qt.gtimg.cn/q=sh000001,sz399001")
        amt = sum(float(s.split("~")[37]) for s in raw.split(";") if len(s.split("~")) > 37)
    except Exception:
        return None
    hist = {}
    if os.path.exists(HIST):
        with open(HIST, encoding="utf-8") as f:
            hist = {r[0]: float(r[1]) for r in csv.reader(f) if r}
    past = [hist[d] for d in sorted(hist) if d < day][-5:]
    hist[day] = amt
    os.makedirs(os.path.dirname(HIST), exist_ok=True)
    with open(HIST, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(sorted(hist.items()))
    return amt / (sum(past) / len(past)) if len(past) == 5 else None

def score(values: dict, max_lbc: int) -> dict:
    """values 缺失项给 None。返回 score(0~100或None)、coef(仓位系数)、label、missing。"""
    total = got = 0.0
    missing = []
    for k, (w, lo, hi) in FACTORS.items():
        v = values.get(k)
        if v is None:
            missing.append(k)
            continue
        total += w * min(1.0, max(0.0, (v - lo) / (hi - lo)))
        got += w
    zt, dt, zbr = values.get("zt"), values.get("dt"), values.get("zb_rate")
    s = round(total / got * 100, 1) if got else None
    if zt is None or dt is None or zbr is None or got < 0.699:
        return {"score": s, "coef": 0.0, "label": "数据存疑·不开新仓", "missing": missing}
    if dt >= 30 or zt < 30 or zbr >= 40 or zt < dt:
        coef, label = 0.0, "冰点否决·不开新仓"
    elif zt >= 85 or max_lbc >= 6 or s >= 85:
        coef, label = 0.0, "过热否决·只卖不买"
    elif s < 35:
        coef, label = 0.0, "弱势·空仓观察"
    elif s < 50:
        coef, label = 0.5, "修复·半额试错"
    elif s < 70:
        coef, label = 1.0, "发酵·标准额度"
    else:
        coef, label = 0.75, "偏热·降额"
    return {"score": s, "coef": coef, "label": label, "missing": missing}
