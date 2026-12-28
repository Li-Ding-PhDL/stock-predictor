# -*- coding: utf-8 -*-
"""每日盘后验证脚本：验证上一个交易日晚间 Top 3 如果今天都买会如何。

严格按真实 A 股 T+1 可成交口径计算（绝不制造“一字涨停也能买到”的虚假收益）：
  1. 是否能买进：检查是否全天一字涨停（open==low==涨停价）、是否开盘 >+5%（按纪律不追）；
  2. 是否在分时均线（黄线 VWAP）以下：基于腾讯当日分钟线逐分钟计算累计 VWAP，
     判定开盘/盘中是否给出「黄线下方买点」，并同时给出「开盘买」与「黄线下买」两种对比盈亏；
  3. 交易成本：模拟扣除双边约 0.15%（佣金+印花税+过户费近似）；
  4. 自动追加到 data/top3_verify_log.csv，长期沉淀真实样本外胜率与盈亏！

用法：
  python verify_top3.py               # 验证最近一个历史 Top 3 并推送 HTML 表格
  python verify_top3.py --dry-run     # 仅打印与落盘 CSV，不发邮件
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import requests

BASE = os.path.dirname(os.path.abspath(__file__))
HIST_DIR = os.path.join(BASE, "state", "top3_history")
LOG_CSV = os.path.join(BASE, "data", "top3_verify_log.csv")
HEADERS = {"User-Agent": "Mozilla/5.0"}
FEE_PCT = 0.15  # 估算双边成本(%)


def _sym(code: str) -> str:
    c = str(code).strip()
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("4", "8")):
        return f"bj{c}"
    return f"sz{c}"


def _limit_up_price(code: str, prev_close: float) -> float:
    ratio = 1.20 if str(code).startswith(("300", "301", "688")) else 1.10
    return round(prev_close * ratio + 1e-9, 2)


def _fetch_quote(code: str) -> Optional[dict]:
    sym = _sym(code)
    r = requests.get(f"http://qt.gtimg.cn/q={sym}", headers=HEADERS, timeout=8)
    r.encoding = "gbk"
    m = re.search(r'"([^"]+)"', r.text)
    if not m:
        return None
    p = m.group(1).split("~")
    if len(p) < 40:
        return None
    try:
        price = float(p[3] or 0)
        prev = float(p[4] or 0)
        opn = float(p[5] or 0)
        high = float(p[33] or 0)
        low = float(p[34] or 0)
        pct = float(p[32] or 0)
        vwap = float(p[51]) if len(p) > 51 and p[51].strip() else price
        date_s = str(p[30] or "")[:8]
    except ValueError:
        return None
    return {
        "code": code,
        "name": p[1],
        "date": date_s,
        "price": price,
        "prev": prev,
        "open": opn,
        "high": high,
        "low": low,
        "pct": pct,
        "vwap": vwap,
    }


def _fetch_minute_vwap_info(code: str, open_px: float) -> dict:
    """拉取腾讯当日分钟线，计算累计黄线(VWAP)，判定开盘与盘中是否处于黄线下方。"""
    sym = _sym(code)
    try:
        r = requests.get(
            f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={sym}",
            headers=HEADERS,
            timeout=8,
        ).json()
        mins = ((r.get("data") or {}).get(sym) or {}).get("data", {}).get("data") or []
    except Exception:
        return {"below_count": 0, "first_below_px": None, "first_below_tm": "", "end_vwap": None}

    below_count = 0
    first_below_px = None
    first_below_tm = ""
    end_vwap = None
    for row in mins:
        parts = str(row).split()
        if len(parts) < 4:
            continue
        tm = parts[0]
        try:
            px = float(parts[1])
            cum_vol_shou = float(parts[2])
            cum_amt = float(parts[3])
        except ValueError:
            continue
        if cum_vol_shou <= 0 or cum_amt <= 0:
            continue
        vwap = cum_amt / (cum_vol_shou * 100.0)
        end_vwap = vwap
        # 剔除集合竞价后 09:30~14:55 盘中观察是否在黄线以下
        if "0930" <= tm <= "1455" and px < vwap:
            below_count += 1
            if first_below_px is None:
                first_below_px = px
                first_below_tm = f"{tm[:2]}:{tm[2:]}"
    return {
        "below_count": below_count,
        "first_below_px": first_below_px,
        "first_below_tm": first_below_tm,
        "end_vwap": end_vwap,
    }


def _find_prev_history(today_str: str) -> Optional[dict]:
    os.makedirs(HIST_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(HIST_DIR, "*.json")), reverse=True)
    for fp in files:
        bn = os.path.splitext(os.path.basename(fp))[0]
        if len(bn) == 8 and bn.isdigit() and bn < today_str:
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return None


def _append_csv(rows: List[list]) -> None:
    os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)
    is_new = not os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow([
                "verify_date", "plan_date", "code", "name", "prev_close",
                "open", "open_pct", "close", "vwap", "can_buy",
                "below_vwap_mins", "below_buy_px", "pnl_open_net_pct", "pnl_vwap_net_pct",
            ])
        w.writerows(rows)


def build_verify_report(today_str: Optional[str] = None) -> Tuple[str, str]:
    cur_str = today_str or dt.date.today().strftime("%Y%m%d")
    hist = _find_prev_history(cur_str)
    if not hist or not hist.get("picks"):
        return f"📊 Top3 盘后验证 [{cur_str}]：暂无昨日记录", "未找到上一个交易日的 Top 3 历史存档（将于今晚 20:30 起自动记录）。"

    plan_date = hist["date"]
    picks = hist["picks"][:3]
    tbl_rows = []
    csv_rows = []
    buyable_open_pnls = []
    buyable_vwap_pnls = []
    cant_buy_cnt = 0
    over_5_cnt = 0
    hit_stop_cnt = 0

    for item in picks:
        code = str(item["code"])
        q = _fetch_quote(code)
        if not q or q["open"] <= 0 or q["prev"] <= 0:
            tbl_rows.append(f"| **{code} {item.get('name','')}** | {item.get('price',0):.2f} | - | ⚠️ 数据缺失 | - | - | - |")
            continue

        lu = _limit_up_price(code, q["prev"])
        open_pct = (q["open"] / q["prev"] - 1.0) * 100.0
        min_info = _fetch_minute_vwap_info(code, q["open"])
        vwap = min_info["end_vwap"] or q["vwap"]
        is_yizi = (q["open"] >= lu - 0.01) and (q["low"] >= lu - 0.01)

        if is_yizi:
            can_buy = "❌ 买不到(全天一字板)"
            cant_buy_cnt += 1
            open_buyable = False
        elif open_pct > 5.0:
            can_buy = f"⚠️ 高开不追({open_pct:+.1f}%)"
            over_5_cnt += 1
            open_buyable = False
        else:
            can_buy = "✅ 可买进"
            open_buyable = True

        # 盈亏测算（今日浮盈亏，未卖出假设；扣双边成本 0.15% 近似）
        pnl_open = (q["price"] / q["open"] - 1.0) * 100.0 - FEE_PCT
        below_px = min_info["first_below_px"]
        if below_px is not None and not is_yizi:
            pnl_vwap = (q["price"] / below_px - 1.0) * 100.0 - FEE_PCT
            vwap_str = f"是({min_info['below_count']}分钟，首破 {min_info['first_below_tm']} @{below_px:.2f})"
            if open_buyable or below_px < lu - 0.01:
                buyable_vwap_pnls.append(pnl_vwap)
        else:
            pnl_vwap = None
            vwap_str = "否(全天黄线上)"

        if open_buyable:
            buyable_open_pnls.append(pnl_open)

        stop_px = q["open"] * 0.955
        if open_buyable and q["low"] <= stop_px:
            hit_stop_cnt += 1
            stop_tag = " / 盘中破止损"
        else:
            stop_tag = ""

        pnl_show = (
            f"开盘买 **{pnl_open:+.2f}%**"
            + (f"<br/>黄线下 **{pnl_vwap:+.2f}%**" if pnl_vwap is not None else "")
            if not is_yizi
            else "无法成交"
        )
        # Markdown 单行表格兼容（不用 <br/>，改用 / ）
        pnl_show_md = (
            f"开盘 `{pnl_open:+.2f}%`"
            + (f" / 均线下 `{pnl_vwap:+.2f}%`" if pnl_vwap is not None else "")
            if not is_yizi
            else "买不到(0%)"
        )

        tbl_rows.append(
            f"| **{code} {q['name']}** | {q['prev']:.2f} | {q['open']:.2f} ({open_pct:+.2f}%) | "
            f"{can_buy}{stop_tag} | {vwap_str} | {q['price']:.2f} ({q['pct']:+.2f}%) | {pnl_show_md} |"
        )
        csv_rows.append([
            q["date"] or cur_str, plan_date, code, q["name"], f"{q['prev']:.2f}",
            f"{q['open']:.2f}", f"{open_pct:.2f}", f"{q['price']:.2f}", f"{vwap:.3f}",
            can_buy, min_info["below_count"], f"{below_px:.2f}" if below_px else "",
            f"{pnl_open:.2f}" if open_buyable else "", f"{pnl_vwap:.2f}" if pnl_vwap is not None else "",
        ])

    avg_open = (sum(buyable_open_pnls) / len(buyable_open_pnls)) if buyable_open_pnls else None
    avg_vwap = (sum(buyable_vwap_pnls) / len(buyable_vwap_pnls)) if buyable_vwap_pnls else None
    avg_open_s = f"**{avg_open:+.2f}%**" if avg_open is not None else "无可买成交"
    avg_vwap_s = f"**{avg_vwap:+.2f}%**" if avg_vwap is not None else "未破黄线"

    p_fmt = f"{plan_date[:4]}-{plan_date[4:6]}-{plan_date[6:8]}"
    c_fmt = f"{cur_str[:4]}-{cur_str[4:6]}-{cur_str[6:8]}"
    title = f"📊 Top3 盘后验证 [{p_fmt}→{c_fmt}] 可买{len(buyable_open_pnls)}只 | 均亏盈 {avg_open:+.2f}%" if avg_open is not None else f"📊 Top3 盘后验证 [{p_fmt}→{c_fmt}] 均未满足买入"

    lines = [
        f"## 📊 昨日 Top 3 真实可成交验证（{p_fmt} 推荐 → {c_fmt} 实盘检验）",
        "| 项目 | 大白话结论 |",
        "|---|---|",
        f"| **能买到几只** | 规则可买 **`{len(buyable_open_pnls)}`** 只 ｜ 全天一字买不到 **`{cant_buy_cnt}`** 只 ｜ 高开超+5%不追 **`{over_5_cnt}`** 只 |",
        f"| **开盘买平均浮盈亏** | {avg_open_s}（已扣估算双边费用 0.15%，T+1 当天卖不掉） |",
        f"| **等黄线下再买平均** | {avg_vwap_s}（对比开盘直接追，看看等均线下方买有没有更划算） |",
        f"| **昨日情绪档位** | {hist.get('regime', '未知')} ｜ 盘中触及 -4.5% 止损：`{hit_stop_cnt}` 只 |",
        "",
        "### 逐只验证明细表",
        "| 股票 | 前收 | 今开(涨跌) | 能否买进 | 是否在黄线(均线)以下 | 今日收盘(涨跌) | 模拟浮盈亏(扣费) |",
        "|---|---:|---:|---|---|---:|---|",
        *tbl_rows,
        "",
        "> 说明：本表为 T+1 当日收盘模拟浮动盈亏（实际次日开盘才能卖出），用于长期检验策略胜率，已存档至 `data/top3_verify_log.csv`。不构成投资建议。",
    ]
    if csv_rows:
        _append_csv(csv_rows)
    return title, "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="昨日 Top 3 盘后验证（考虑能否买进与分时均线）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印与写 CSV，不发邮件")
    parser.add_argument("--date", default=None, help="指定验证日期 YYYYMMDD（默认今日）")
    args = parser.parse_args(argv)

    title, body = build_verify_report(args.date)
    print(title)
    print(body)
    if not args.dry_run:
        sys.path.insert(0, BASE)
        import qq_mailer
        print("推送结果:", qq_mailer.send_push(title, body))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
