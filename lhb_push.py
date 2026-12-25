# -*- coding: utf-8 -*-
"""龙虎榜晚间推送：存档全部上榜股与席位，给出“次日可准备”清单。
在 dragon_push.py --evening 之后运行。用法: python lhb_push.py [--dry-run]
筛选阈值未经回测。"""
from __future__ import annotations
import csv, datetime as dt, json, os, sys, urllib.parse, urllib.request
import risk_guard
import dragon_push

BASE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(BASE, "state", "plan.json")
LHB_DIR = os.path.join(BASE, "data", "lhb")
API = "https://datacenter-web.eastmoney.com/api/data/v1/get"

def fetch(report: str, day: str) -> list:
    """day=YYYY-MM-DD。分页取全部；请求失败直接抛异常，避免把失败当成无数据。"""
    rows, page = [], 1
    while page <= 20:
        q = urllib.parse.urlencode({"reportName": report, "columns": "ALL", "source": "WEB",
                                    "client": "WEB", "pageSize": 500, "pageNumber": page,
                                    "filter": f"(TRADE_DATE='{day}')"})
        req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "Mozilla/5.0"})
        res = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8")).get("result")
        if not res:
            break
        rows += res.get("data") or []
        if page >= int(res.get("pages") or 1):
            break
        page += 1
    return rows

def save(name: str, rows: list) -> None:
    if not rows:
        return
    os.makedirs(LHB_DIR, exist_ok=True)
    with open(os.path.join(LHB_DIR, name), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def select(lhb: list, buys: list, zt_pool: list, limit: int = 5) -> list:
    zt = {str(x.get("c")): x for x in zt_pool}
    best = {}
    for r in lhb:      # 同一股票多条时，优先取单日口径（不含“连续”）
        code = str(r.get("SECURITY_CODE"))
        if code not in best or "连续" in str(best[code].get("EXPLANATION")):
            best[code] = r
    out = []
    for code, r in best.items():
        name = str(r.get("SECURITY_NAME_ABBR") or "")
        z = zt.get(code)
        if not z or code[:1] not in "036" or "ST" in name.upper() or "退" in name:
            continue
        if "连续" in str(r.get("EXPLANATION")):
            continue
        amt = float(r.get("ACCUM_AMOUNT") or 0)
        net = float(r.get("BILLBOARD_NET_AMT") or 0)
        hs = float(r.get("TURNOVERRATE") or 0)
        lbc = int(z.get("lbc") or 1)
        if not (lbc <= 2 and amt >= 2e8 and 3 <= hs <= 25 and net > 0 and net / amt >= 0.03):
            continue
        seats = [b for b in buys if str(b.get("SECURITY_CODE")) == code]
        top = max((float(b.get("NET") or 0) for b in seats), default=0)
        if top / amt > 0.10:          # 单一席位占比过高，防次日集中兑现
            continue
        out.append({"code": code, "name": name, "lbc": lbc, "price": float(r.get("CLOSE_PRICE") or 0),
                    "amt_yi": amt / 1e8, "zbc": int(z.get("zbc") or 0), "net_wan": net / 1e4,
                    "ratio": net / amt * 100,
                    "inst": any("机构专用" in str(b.get("OPERATEDEPT_NAME")) for b in seats)})
    out.sort(key=lambda x: x["ratio"], reverse=True)
    return out[:limit]

def build(day: dt.date) -> tuple:
    d8, d10 = day.strftime("%Y%m%d"), day.isoformat()
    lhb = fetch("RPT_DAILYBILLBOARD_DETAILSNEW", d10)
    if not lhb:
        return f"龙虎榜 {d10}：暂无数据", "今日无龙虎榜数据（休市或尚未发布），不生成买入清单。"
    buys = fetch("RPT_BILLBOARD_DAILYDETAILSBUY", d10)
    save(f"{d8}_list.csv", lhb)
    save(f"{d8}_buy.csv", buys)
    save(f"{d8}_sell.csv", fetch("RPT_BILLBOARD_DAILYDETAILSSELL", d10))
    _, zt_pool = dragon_push._em_pool("getTopicZTPool", d8, sort="lbc:desc", page_size=200)
    picks = select(lhb, buys, zt_pool)

    plan = {}
    if os.path.exists(PLAN):
        with open(PLAN, encoding="utf-8") as f:
            plan = json.load(f)
    fresh = plan.get("date") == d8
    equity = plan.get("equity", 100000.0)
    coef = plan.get("coef", 0) if fresh else 0
    cb = risk_guard.circuit_breaker(equity, day)
    why = ("当日情绪分未生成" if not fresh else cb["reason"] if cb["blocked"]
           else "情绪门禁不通过" if coef <= 0 else "")

    ready_rows, watch_rows = [], []
    for c in picks:
        size = risk_guard.position_size(equity, c["price"] * 1.05, c["code"], 0 if why else coef)
        inst_tag = "是" if c["inst"] else "否"
        if size["shares"] > 0:
            ready_rows.append(
                f"| **{c['code']} {c['name']}** | {c['lbc']}板 | {c['price']:.2f} | {c['net_wan']:.0f}万 ({c['ratio']:.1f}%) | "
                f"{inst_tag} | **等明早竞价确认买** | 最高 {c['price']*1.05:.2f} / 最多 {size['shares']} 股 / 跌破 {c['price']*0.955:.2f} 卖 |"
            )
        else:
            watch_rows.append(
                f"| **{c['code']} {c['name']}** | {c['lbc']}板 | {c['price']:.2f} | {c['net_wan']:.0f}万 ({c['ratio']:.1f}%) | "
                f"{inst_tag} | **❌ 不买** | {why or size['note']} |"
            )
    summary_plain = (
        f"**✅ 明天有 {len(ready_rows)} 只可以盯竞价买**"
        if ready_rows
        else f"**❌ 明天 1 只都别买**（原因：{why or '没有符合条件的票'}）"
    )
    body = [
        f"## 🐲 龙虎榜大白话总结（{d10}）",
        "| 项目 | 大白话结论 |",
        "|---|---|",
        f"| **明天能不能买** | {summary_plain} |",
        f"| **数据存档** | 今日共抓到 {len(lhb)} 条上榜记录，已自动存档 |",
        "",
        "### 次日龙虎榜观察表",
        "| 股票 | 连板 | 收盘价 | 净买额(占比) | 机构 | 买不买 | 原因 / 买卖价位 |",
        "|---|---:|---:|---:|---|---|---|",
        *(ready_rows + watch_rows if (ready_rows or watch_rows) else ["| 暂无符合条件股票 | - | - | - | - | ❌ 不买 | - |"]),
        "",
        "> 筛选规则未经回测，仅作纪律参考，不构成投资建议。",
    ]

    if fresh and ready_rows:          # 写回计划，供 09:26 竞价过滤
        have = {c["code"] for c in plan.get("candidates", [])}
        plan.setdefault("candidates", []).extend(
            {k: c[k] for k in ("code", "name", "amt_yi", "zbc", "price")} for c in picks if c["code"] not in have)
        with open(PLAN, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)
    return f"🐲 龙虎榜 {d10}：可准备 {len(ready_rows)} 只", "\n".join(body)

def main(argv=None) -> int:
    dry = "--dry-run" in (argv if argv is not None else sys.argv[1:])
    try:
        title, body = build(dt.date.today())
    except Exception as exc:
        title, body = "龙虎榜数据异常", f"抓取失败：{exc}\n数据存疑，不生成买入清单。"
    print(title, body, sep="\n")
    if not dry:
        import qq_mailer
        print(qq_mailer.send_push(title, body, only_first=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
