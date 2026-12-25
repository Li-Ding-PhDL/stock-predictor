# -*- coding: utf-8 -*-
"""盘中分时黄线（VWAP）提醒与行情快照归档（VPS 轻量单次脚本，由 cron 每分钟触发）。

核心规则（落地用户 2026-12-25 确定的黄线分批止盈纪律）：
  1. 早盘 09:30~10:00 急拉远离分时黄线（现价涨 >= +3.5% 且 高于黄线 >= +1.5%，且未封死涨停）
     -> 提醒：可先抛一半锁住利润！
  2. 冲高后跌破分时黄线（今日最高曾 >= 黄线 * 1.01，现价 < 黄线 * 0.995）
     -> 提醒：跌破黄线，注意防守清掉剩下一半！
  3. 日内大波动提醒（|涨跌幅| >= 5%）。
  4. 每次运行自动将实时价格/黄线/成交额追加到 data/YYYYMMDD.csv，方便后续回测！
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import urllib.request
from typing import Dict, List

import yellow_confirm

BASE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(BASE, "watch_config.json")
STATE_DIR = os.path.join(BASE, "state")
DATA_DIR = os.path.join(BASE, "data")


def _format_sym(code: str) -> str:
    c = str(code).strip()
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("4", "8")):
        return f"bj{c}"
    return f"sz{c}"


def _fetch_quotes(codes: List[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    if not codes:
        return out
    q = ",".join(_format_sym(c) for c in codes)
    req = urllib.request.Request(f"http://qt.gtimg.cn/q={q}", headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=8).read().decode("gbk", errors="ignore")
    for ln in raw.splitlines():
        m = re.match(r'^v_([a-z]{2}\d{6})="(.*)";$', ln.strip())
        if not m:
            continue
        p = m.group(2).split("~")
        if len(p) < 40:
            continue
        try:
            code = p[2]
            name = p[1]
            price = float(p[3] or 0)
            prev_close = float(p[4] or 0)
            vol_shou = float(p[6] or 0)
            pct = float(p[32] or 0)
            high = float(p[33] or 0)
            low = float(p[34] or 0)
            amt_wan = float(p[37] or 0)
            turnover = float(p[38] or 0)
            # 腾讯字段51本身就是均价；若为空则用 成交额(元)/成交量(股) 计算
            vwap_raw = p[51].strip() if len(p) > 51 else ""
            if vwap_raw:
                vwap = float(vwap_raw)
            elif vol_shou > 0 and amt_wan > 0:
                vwap = (amt_wan * 10000.0) / (vol_shou * 100.0)
            else:
                vwap = price
        except ValueError:
            continue
        out[code] = {
            "code": code,
            "name": name,
            "price": price,
            "prev_close": prev_close,
            "pct": pct,
            "high": high,
            "low": low,
            "amt_yi": amt_wan / 10000.0,
            "turnover": turnover,
            "vwap": round(vwap, 3),
        }
    return out


def _in_trade_session(now: dt.datetime) -> bool:
    if now.weekday() >= 5:
        return False
    hm = now.strftime("%H:%M")
    return ("09:30" <= hm <= "11:32") or ("13:00" <= hm <= "15:02")


def _load_config() -> dict:
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_state(day_str: str) -> dict:
    os.makedirs(STATE_DIR, exist_ok=True)
    path = os.path.join(STATE_DIR, f"alerts_{day_str}.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_state(day_str: str, state: dict) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    path = os.path.join(STATE_DIR, f"alerts_{day_str}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _append_snapshot(day_str: str, ts_str: str, quotes: Dict[str, dict]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{day_str}.csv")
    is_new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["time", "code", "name", "price", "vwap", "pct", "high", "low", "amt_yi", "turnover"])
        for q in quotes.values():
            w.writerow([ts_str, q["code"], q["name"], q["price"], q["vwap"], q["pct"], q["high"], q["low"], round(q["amt_yi"], 3), q["turnover"]])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="盘中分时黄线（VWAP）提醒")
    parser.add_argument("--force", action="store_true", help="忽略交易时段限制立即执行一次")
    parser.add_argument("--dry-run", action="store_true", help="仅打印，不发邮件")
    args = parser.parse_args(argv)

    now = dt.datetime.now()
    if not args.force and not _in_trade_session(now):
        return 0

    cfg = _load_config()
    codes = [str(x).strip() for x in cfg.get("codes", []) if str(x).strip()]
    if not codes:
        return 0

    day_str = now.strftime("%Y%m%d")
    hm = now.strftime("%H:%M")
    ts_str = now.strftime("%Y-%m-%d %H:%M:%S")
    quotes = _fetch_quotes(codes)
    if not quotes:
        return 0

    _append_snapshot(day_str, ts_str, quotes)
    state = _load_state(day_str)

    spike_pct = float(cfg.get("morning_spike_pct", 3.5))
    above_vwap_pct = float(cfg.get("above_vwap_pct", 1.5))
    break_vwap_pct = float(cfg.get("break_vwap_pct", 0.5))
    big_move_pct = float(cfg.get("big_move_pct", 5.0))

    alerts: List[str] = []
    for code, q in quotes.items():
        if q["price"] <= 0 or q["vwap"] <= 0:
            continue
        dev_vwap = (q["price"] - q["vwap"]) / q["vwap"] * 100.0
        high_vs_vwap = (q["high"] - q["vwap"]) / q["vwap"] * 100.0
        label = f"{q['code']} {q['name']}"

        # 1) 早盘 09:30~10:00 急拉远离黄线（先抛一半）
        k1 = f"{code}:morning_spike"
        if ("09:30" <= hm <= "10:00") and q["pct"] >= spike_pct and dev_vwap >= above_vwap_pct and q["pct"] < 9.5:
            if k1 not in state:
                state[k1] = ts_str
                alerts.append(
                    f"🟡 [早盘黄线上方急拉] {label}\n"
                    f"   现价 {q['price']:.2f}（{q['pct']:+.2f}%），分时黄线 {q['vwap']:.3f}（高于黄线 {dev_vwap:+.2f}%）\n"
                    f"   建议：若封不住板或开始滞涨，可先抛一半锁利！"
                )

        # 2) 跌破黄线：时间确认 + 反抽不过（逻辑见 yellow_confirm.py）
        sig = yellow_confirm.update(state.setdefault(f"{code}:vw", {}), hm, q["price"], q["vwap"], break_vwap_pct)
        if sig:
            head = "🟠 [破黄线·预警]" if sig == "warn" else "🔻 [破黄线·确认]"
            advice = "先别急，观察能否站回。" if sig == "warn" else "反抽不过或持续不回，按纪律清掉可卖部分（注意 T+1）。"
            alerts.append(
                f"{head} {label}（{yellow_confirm.phase(hm)}）\n"
                f"   现价 {q['price']:.2f}（{q['pct']:+.2f}%），黄线 {q['vwap']:.3f}（{dev_vwap:+.2f}%）\n"
                f"   建议：{advice}"
            )

        # 2b) 成本硬止损（watch_config.json 的 costs 字段）
        cost = float(cfg.get("costs", {}).get(code, 0))
        k5 = f"{code}:hard_stop"
        if yellow_confirm.hard_stop(q["price"], cost) and k5 not in state:
            state[k5] = ts_str
            alerts.append(f"🛑 [触及硬止损] {label} 现价 {q['price']:.2f}，成本 {cost:.3f}（{(q['price'] / cost - 1) * 100:+.2f}%）")


        # 3) 大波动预警（涨/跌 >= 5%）
        k3 = f"{code}:big_up"
        k4 = f"{code}:big_dn"
        if q["pct"] >= big_move_pct and k3 not in state:
            state[k3] = ts_str
            alerts.append(
                f"🚀 [盘中大涨 +{q['pct']:.2f}%] {label} 现价 {q['price']:.2f} / 黄线 {q['vwap']:.3f} / 成交 {q['amt_yi']:.2f}亿"
            )
        elif q["pct"] <= -big_move_pct and k4 not in state:
            state[k4] = ts_str
            alerts.append(
                f"⚠️ [盘中大跌 {q['pct']:.2f}%] {label} 现价 {q['price']:.2f} / 黄线 {q['vwap']:.3f} / 成交 {q['amt_yi']:.2f}亿"
            )

    if alerts:
        title = f"🔔 盘中黄线提醒 [{now.strftime('%m-%d %H:%M')}] ({len(alerts)}条)"
        body = (
            f"触发时间：{ts_str}\n"
            f"监控股票：{', '.join(codes)}\n\n"
            + "\n\n".join(alerts)
            + "\n\n（注：仅按预设分时黄线规则提醒，不构成投资建议；修改监控列表请编辑 /opt/stock-watch/watch_config.json）"
        )
        print(title)
        print(body)
        if not args.dry_run:
            sys.path.insert(0, BASE)
            import qq_mailer
            # 默认仅发给主号，避免把个人持仓提醒发给同学
            only_first = bool(cfg.get("only_primary_qq", True))
            res = qq_mailer.send_push(title, body, only_first=only_first)
            print("推送结果:", res)
    elif args.force:
        print(f"[{ts_str}] 已抓取 {len(quotes)} 只并写入快照，暂无新告警触发。")
        for q in quotes.values():
            print(f"  {q['code']} {q['name']}: 现价 {q['price']:.2f} ({q['pct']:+.2f}%) | 黄线 {q['vwap']:.3f} | 成交 {q['amt_yi']:.2f}亿")
    _save_state(day_str, state)  # 确认状态须每分钟落盘
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
