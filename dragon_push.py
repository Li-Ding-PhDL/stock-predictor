# -*- coding: utf-8 -*-
"""龙头战法观察推送（安全版：先看情绪周期 + 仅观察 1~2 板活跃启动 + 自身低位池放量异动）。

设计原则（保本优先、盈利为辅）：
  1. 情绪周期优先：拉取涨停数 / 跌停数 / 炸板数 / 最高连板，退潮冰点期明确提示防守禁追高；
  2. 高位风向标（≥3板）：仅作情绪观察，绝不推荐追高接力（防 A 股 T+1 核按钮）；
  3. 1~2 板活跃启动候选：剔除 ST/退市/北交所，要求成交额 >= 2 亿且换手率 3%~25%，按板块共振 + 成交额排序；
  4. 自选低位池放量启动：从 `reports/2019_2026排位指针_最新.md` 读取历史排位 <=15% 的自选股，
     通过腾讯实时行情筛选出「今日成交额 >= 1 亿 且 (涨幅 >= 1.5% 或 换手 >= 4%)」的活跃股，告别死水行情；
  5. 严格风控提示：试错仓位上限 <= 10%~20%，跌破 -4%~-5% 或次日不及预期果断止损，绝不补仓死扛。

用法：
  python dragon_push.py                 # 自动读取 .push_config.json / PUSH_SPEC 并推送
  python dragon_push.py --dry-run       # 仅生成 reports/龙头战法观察_最新.md 并打印，不发邮件
  python dragon_push.py --push auto     # 显式指定推送通道
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
from collections import Counter
from typing import Dict, List, Tuple

import requests

import dragon_ext
import sentiment_plus

BASE = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE, "reports")
RANK_MD = os.path.join(REPORTS_DIR, "2019_2026排位指针_最新.md")
OUT_MD = os.path.join(REPORTS_DIR, "龙头战法观察_最新.md")
EM_UT = "7eea3edcaed734bea9cbfc24409ed989"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _em_pool(endpoint: str, date_str: str, sort: str = "lbc:desc", page_size: int = 100, retries: int = 2) -> Tuple[int, List[dict]]:
    """拉取东方财富涨停/跌停/炸板池，返回 (总数, 列表)，带轻量重试防偶发超时。"""
    params = {
        "ut": EM_UT,
        "dpt": "wz.ztzt",
        "Pageindex": "0",
        "pagesize": str(page_size),
        "date": date_str,
    }
    if sort:
        params["sort"] = sort
    last_exc = None
    for _ in range(max(1, retries)):
        try:
            r = requests.get(
                f"https://push2ex.eastmoney.com/{endpoint}",
                params=params,
                headers=HEADERS,
                timeout=8,
            )
            r.raise_for_status()
            data = (r.json() or {}).get("data") or {}
            pool = data.get("pool") or []
            tc = int(data.get("tc") if data.get("tc") is not None else len(pool))
            return tc, pool
        except Exception as exc:
            last_exc = exc
    if last_exc:
        raise last_exc
    return 0, []


def _latest_pool_date(today: dt.date | None = None) -> Tuple[str, int, List[dict]]:
    """从今日往前最多回溯 10 个自然日，找到最近有涨停池数据的交易日。
    防回退保护：若 state/plan.json 已记录更近的交易日，偶发超时时禁止静默退回更老的日期。"""
    import json, time
    cur = today or dt.date.today()
    min_known_date = ""
    plan_path = os.path.join(BASE, "state", "plan.json")
    if os.path.exists(plan_path):
        try:
            with open(plan_path, "r", encoding="utf-8") as f:
                min_known_date = str(json.load(f).get("date") or "").strip()
        except Exception:
            pass
    for delta in range(10):
        d = (cur - dt.timedelta(days=delta)).strftime("%Y%m%d")
        if min_known_date and d < min_known_date:
            # 再强重试一次已知最新交易日，避免偶发网络抖动回退到更旧的日期
            try:
                tc2, pool2 = _em_pool("getTopicZTPool", min_known_date, sort="lbc:desc", page_size=120, retries=3)
                if tc2 > 0 or pool2:
                    return min_known_date, tc2, pool2
            except Exception:
                pass
            return min_known_date, 0, []
        try:
            tc, pool = _em_pool("getTopicZTPool", d, sort="lbc:desc", page_size=120, retries=3)
            if tc > 0 or pool:
                return d, tc, pool
        except Exception:
            time.sleep(0.5)
            continue
    return cur.strftime("%Y%m%d"), 0, []


def _format_sym(code: str) -> str:
    c = str(code).strip()
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("4", "8")):
        return f"bj{c}"
    return f"sz{c}"


def _fetch_tencent_quotes(codes: List[str]) -> Dict[str, dict]:
    """批量拉取腾讯实时行情（每批 50 只）。"""
    out: Dict[str, dict] = {}
    clean = [c for c in codes if len(c) == 6 and c.isdigit()]
    for i in range(0, len(clean), 50):
        batch = clean[i : i + 50]
        q = ",".join(_format_sym(c) for c in batch)
        try:
            r = requests.get(f"http://qt.gtimg.cn/q={q}", headers=HEADERS, timeout=8)
            r.encoding = "gbk"
            for ln in r.text.splitlines():
                m = re.match(r'^v_([a-z]{2}\d{6})="(.*)";$', ln.strip())
                if not m:
                    continue
                parts = m.group(2).split("~")
                if len(parts) < 40:
                    continue
                code = parts[2]
                try:
                    price = float(parts[3] or 0)
                    pct = float(parts[32] or 0)
                    # parts[37] = 成交额(万元)
                    amount_wan = float(parts[37] or 0)
                    turnover = float(parts[38] or 0)
                    high = float(parts[33] or 0)
                    low = float(parts[34] or 0)
                except ValueError:
                    continue
                out[code] = {
                    "code": code,
                    "name": parts[1],
                    "price": price,
                    "pct": pct,
                    "amount_yi": amount_wan / 10000.0,
                    "turnover": turnover,
                    "high": high,
                    "low": low,
                }
        except Exception:
            continue
    return out


def _load_low_zone_watchlist(max_pct: float = 15.0) -> Dict[str, Tuple[str, float]]:
    """从 reports/2019_2026排位指针_最新.md 解析历史排位 <= max_pct 的自选股。"""
    result: Dict[str, Tuple[str, float]] = {}
    if not os.path.exists(RANK_MD):
        return result
    pat = re.compile(r"^\|\s*(\d{6})\s+([^|]+?)\s*\|\s*[\d.]+\s*\|\s*\*\*([\d.]+)%\*\*\s*\|")
    with open(RANK_MD, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            m = pat.match(ln.strip())
            if not m:
                continue
            code, name, rank_s = m.group(1), m.group(2).strip(), m.group(3)
            try:
                rank_v = float(rank_s)
            except ValueError:
                continue
            if rank_v <= max_pct and "ST" not in name.upper() and "退" not in name:
                result[code] = (name, rank_v)
    return result


def _judge_sentiment(zt_tc: int, dt_tc: int, zb_tc: int, max_lbc: int) -> Tuple[str, str, float]:
    """返回 (情绪档位, 纪律建议, 炸板率%)。"""
    zb_rate = (zb_tc / (zt_tc + zb_tc) * 100.0) if (zt_tc + zb_tc) > 0 else 0.0
    if zt_tc == 0 and dt_tc == 0:
        return "⚪ 数据暂缺", "请结合盘面自行核验，严守保本。", zb_rate
    if dt_tc >= 30 or zt_tc < 30 or zb_rate >= 40.0 or zt_tc < dt_tc:
        return (
            "🧊 冰点/退潮防守",
            "禁止高位追板！仅作观察，若试错严格 <=10% 小仓且低吸分歧。",
            zb_rate,
        )
    if zt_tc >= 85 or max_lbc >= 6:
        return (
            "🔥 高潮/防分歧",
            "情绪偏热易一致转分歧，只卖不追，谨防次日核按钮。",
            zb_rate,
        )
    return (
        "🌤 回暖/发酵试错",
        "情绪尚可，仅关注 1~2 板主线前排分歧低吸，单票 <=10%~20%。",
        zb_rate,
    )


def _is_clean_a_share(code: str, name: str) -> bool:
    """剔除 ST / 退市 / 北交所，避免极端流动性风险。"""
    if not code or code.startswith(("4", "8", "9")):
        return False
    up = str(name or "").upper()
    if "ST" in up or "退" in up:
        return False
    return True


def _pick_top3(low_boards: List[dict], fallback_pool: List[dict]) -> List[dict]:
    """按客观量化打分筛选次日重点观察 Top 3（优先 1~2 板主线共振活跃股，防僵尸与高位接力）。"""
    def _score(r: dict) -> float:
        lbc_bonus = 25.0 if r["lbc"] == 2 else (20.0 if r["lbc"] == 1 else 5.0)
        amt_bonus = min(r["amt_yi"], 20.0) * 1.2
        hs_bonus = 8.0 if 6.0 <= r["hs"] <= 18.0 else 2.0
        zbc_penalty = min(r["zbc"], 6) * 2.5
        return r["sec_cnt"] * 22.0 + lbc_bonus + amt_bonus + hs_bonus - zbc_penalty

    scored = sorted(low_boards, key=_score, reverse=True)
    # 尽量避免 3 只全挤在同一行业（最多同行业取 2 只，保留观察多样性）
    chosen: List[dict] = []
    sec_used: Counter = Counter()
    for r in scored:
        if len(chosen) >= 3:
            break
        if sec_used[r["hy"]] >= 2 and len(scored) > 3:
            continue
        chosen.append({**r, "score": round(_score(r), 1), "tag": "主线活跃启动"})
        sec_used[r["hy"]] += 1

    if len(chosen) < 3:
        used_codes = {x["code"] for x in chosen}
        rest = sorted(
            [x for x in fallback_pool if x["code"] not in used_codes],
            key=lambda r: (r["sec_cnt"], r["amt_yi"]),
            reverse=True,
        )
        for r in rest:
            if len(chosen) >= 3:
                break
            chosen.append({**r, "score": round(_score(r), 1), "tag": "备选观察"})
    return chosen


def build_report(today: dt.date | None = None, evening: bool = False) -> Tuple[str, str]:
    """生成 (邮件标题, Markdown 正文)。"""
    trade_date, zt_tc, zt_pool = _latest_pool_date(today)
    dt_tc = 0
    zb_tc = 0
    try:
        dt_tc, _ = _em_pool("getTopicDTPool", trade_date, sort="lbc:desc", page_size=5)
    except Exception:
        pass
    try:
        zb_tc, _ = _em_pool("getTopicZBPool", trade_date, sort="lbc:desc", page_size=5)
    except Exception:
        pass

    board_counts = Counter()
    sector_counts = Counter()
    max_lbc = 0
    for x in zt_pool:
        lbc = int(x.get("lbc") or 1)
        max_lbc = max(max_lbc, lbc)
        board_counts[lbc] += 1
        hy = str(x.get("hybk") or "未分类").strip()
        if hy:
            sector_counts[hy] += 1

    dt_real, dt_src = sentiment_plus.guard_dt(dt_tc)
    dt_tc = dt_real if dt_real is not None else 0
    regime, advice, zb_rate = _judge_sentiment(zt_tc, dt_tc, zb_tc, max_lbc)
    if dt_real is None:
        regime, advice = "⚪ 数据存疑", dt_src + "，不开新仓。"
    pretty_date = f"{trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:8]}"
    now_hm = dt.datetime.now().strftime("%H:%M")
    mode_label = "🌙 盘后复盘·明日Top3" if evening else "🐉 龙头战法观察"
    title = f"{mode_label} [{pretty_date} {now_hm}] {regime} (涨停{zt_tc}/跌停{dt_tc if dt_real is not None else '存疑'})"

    # 栏目 A：1~2 板活跃启动候选（成交额 >= 2 亿、换手 3%~25%）
    low_boards = []
    high_boards = []
    clean_all_low = []
    for x in zt_pool:
        code = str(x.get("c") or "")
        name = str(x.get("n") or "")
        if not _is_clean_a_share(code, name):
            continue
        lbc = int(x.get("lbc") or 1)
        price = float(x.get("p") or 0) / 1000.0
        amt_yi = float(x.get("amount") or 0) / 1e8
        hs = float(x.get("hs") or 0)
        zbc = int(x.get("zbc") or 0)
        hy = str(x.get("hybk") or "").strip() or "其他"
        item = {
            "code": code,
            "name": name,
            "lbc": lbc,
            "price": price,
            "amt_yi": amt_yi,
            "hs": hs,
            "zbc": zbc,
            "hy": hy,
            "sec_cnt": sector_counts.get(hy, 1),
        }
        if lbc >= 3:
            high_boards.append(item)
        else:
            clean_all_low.append(item)
            if amt_yi >= 2.0 and 3.0 <= hs <= 25.0:
                low_boards.append(item)

    # 按 板块共振家数 desc, 连板数 desc, 成交额 desc 排序
    low_boards.sort(key=lambda r: (r["sec_cnt"], r["lbc"], r["amt_yi"]), reverse=True)
    high_boards.sort(key=lambda r: (r["lbc"], r["amt_yi"]), reverse=True)
    top3 = _pick_top3(low_boards, clean_all_low)
    extra = dragon_ext.enrich(_em_pool, trade_date, zt_pool, zt_tc, dt_real, zb_tc, zb_rate, max_lbc, top3, evening)
    if evening and top3:
        try:
            import json as _json
            _hdir = os.path.join(BASE, "state", "top3_history")
            os.makedirs(_hdir, exist_ok=True)
            with open(os.path.join(_hdir, f"{trade_date}.json"), "w", encoding="utf-8") as _hf:
                _json.dump({"date": trade_date, "regime": regime, "picks": top3}, _hf, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # 栏目 C：自身低位池（历史排位 <=15%）今日放量异动活跃股
    low_watch = _load_low_zone_watchlist(max_pct=15.0)
    live_quotes = _fetch_tencent_quotes(list(low_watch.keys())) if low_watch else {}
    low_active = []
    for code, (wname, rank_pct) in low_watch.items():
        q = live_quotes.get(code)
        if not q or q["price"] <= 0:
            continue
        if q["amount_yi"] >= 1.0 and (q["pct"] >= 1.5 or q["turnover"] >= 4.0):
            low_active.append({
                "code": code,
                "name": q["name"] or wname,
                "rank_pct": rank_pct,
                "price": q["price"],
                "pct": q["pct"],
                "amt_yi": q["amount_yi"],
                "hs": q["turnover"],
            })
    low_active.sort(key=lambda r: (r["pct"], r["amt_yi"]), reverse=True)

    top_sectors = "、".join(f"{k}({v})" for k, v in sector_counts.most_common(5)) or "无"
    tier_str = " / ".join(f"{k}板:{board_counts[k]}" for k in sorted(board_counts.keys(), reverse=True)) or "无"

    header_tag = "晚间盘后复盘 · 明日重点观察 Top 3" if evening else "安全版"
    can_buy_plain = (
        "**❌ 别买（管住手）** — 今天市场太冷/数据存疑，先空仓看戏！"
        if ("冰点" in regime or "存疑" in regime)
        else (
            "**⚠️ 别追了（有赚先卖）** — 今天涨得太猛，明天容易跳水！"
            if "高潮" in regime
            else "**✅ 可以小仓买一点** — 最多只拿总资金的 10%~20% 试错！"
        )
    )
    sell_plain = "早盘 9:30–10:00 冲高离黄线远了**先卖一半**；跌破黄线两三分钟站不回来**全卖**；亏到 -4%~-5% **立刻止损别扛**！"

    lines = [
        f"## {mode_label}（{header_tag} · {pretty_date} {now_hm}）",
        "| 项目 | 大白话结论 |",
        "|---|---|",
        f"| **今天能不能买** | {can_buy_plain} |",
        f"| **手里有票怎么卖** | {sell_plain} |",
        f"| **市场天气** | {regime}（涨停 {zt_tc} / 跌停 {dt_tc if dt_real is not None else '存疑'} / 炸板 {zb_tc}，炸板率 {zb_rate:.1f}%） |",
        "",
        "### 🎯 明日重点观察 3 只核心股（表格速览）",
    ]
    if top3:
        try:
            import ml_risk_scorer
            ml_map = ml_risk_scorer.load_scores()
            missing = [r["code"] for r in top3 if r["code"] not in ml_map]
            if missing:
                fresh_scores = ml_risk_scorer.score_codes(missing)
                ml_map.update(fresh_scores)
                ml_risk_scorer.save_scores(ml_map)
        except Exception:
            ml_map = {}
        lines.append("| 排名 | 股票 | 今天状态 | 明天买不买 | 超过多少钱别追 | 跌破多少钱赶紧卖 | ML排雷灯 |")
        lines.append("|---:|---|---|---|---:|---:|---|")
        buy_word = "先别买（只看）" if ("冰点" in regime or "存疑" in regime or "高潮" in regime) else "小仓观察"
        for i, r in enumerate(top3, 1):
            stop_px = r["price"] * 0.955
            high_open_cap = r["price"] * 1.05
            ml_light = (ml_map.get(r["code"]) or {}).get("light") or "⚪ 待云端打分"
            lines.append(
                f"| {i} | **{r['code']} {r['name']}** | {r['lbc']}板 · {r['hy']}({r['sec_cnt']}只) · {r['amt_yi']:.1f}亿 / 换手{r['hs']:.1f}% | "
                f"{buy_word} | **{high_open_cap:.2f}** (+5%) | **{stop_px:.2f}** (-4.5%) | {ml_light} |"
            )
    else:
        lines.append("- 今日暂无符合条件的干净涨停标的。")

    lines += [
        "",
        "### 一、今日短线情绪仪表盘",
        f"- **涨停**：`{zt_tc}` 只 ｜ **跌停**：`{dt_tc if dt_real is not None else '存疑'}` 只 ｜ **炸板**：`{zb_tc}` 只（炸板率 **`{zb_rate:.1f}%`**）",
        f"- **最高连板**：`{max_lbc}` 板 ｜ **梯队**：{tier_str}",
        f"- **主线共振板块**：{top_sectors}",
        "",
        "### 二、1~2 板活跃启动观察（成交≥2亿、换手3%~25%，防僵尸股）",
    ]
    if low_boards:
        lines.append("| 代码/名称 | 连板 | 行业(涨停数) | 现价 | 成交额(亿) | 换手% | 炸板 |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for r in low_boards[:8]:
            lines.append(
                f"| {r['code']} {r['name']} | {r['lbc']}板 | {r['hy']}({r['sec_cnt']}) | "
                f"{r['price']:.2f} | {r['amt_yi']:.2f} | {r['hs']:.1f}% | {r['zbc']} |"
            )
    else:
        lines.append("- 今日暂无符合「1~2板 + 成交≥2亿 + 换手3%~25%」的启动标的（宁缺毋滥）。")

    lines += [
        "",
        "### 三、高位连板风向标（≥3板 · 仅观察情绪，禁止追高）",
    ]
    if high_boards:
        lines.append("| 代码/名称 | 连板 | 行业 | 现价 | 成交额(亿) | 换手% |")
        lines.append("|---|---:|---|---:|---:|---:|")
        for r in high_boards[:6]:
            lines.append(
                f"| {r['code']} {r['name']} | {r['lbc']}板 | {r['hy']} | "
                f"{r['price']:.2f} | {r['amt_yi']:.2f} | {r['hs']:.1f}% |"
            )
    else:
        lines.append("- 今日无 ≥3 板高位股。")

    lines += [
        "",
        "### 四、你的低位池（历史≤15%）放量活跃启动股",
    ]
    if low_active:
        lines.append("| 代码/名称 | 历史排位 | 现价 | 今日涨跌% | 成交额(亿) | 换手% |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for r in low_active[:10]:
            lines.append(
                f"| {r['code']} {r['name']} | {r['rank_pct']:.1f}% | {r['price']:.2f} | "
                f"{r['pct']:+.2f}% | {r['amt_yi']:.2f} | {r['hs']:.1f}% |"
            )
    else:
        lines.append("- 今日自选低位池（≤15%）暂无「成交≥1亿 且 (涨幅≥1.5% 或 换手≥4%)」的活跃启动股。")

    lines += [
        "",
        "### 五、保本铁律（小仓试错纪律）",
        "1. **分仓隔离**：龙头/活跃试错仓位严格控制在总资产 **`10%~20%`** 以内，绝不重仓单票；",
        "2. **不追一致高开**：开盘高开 >5% 或已 ≥3 连板的票不追，只看分歧承接；",
        "3. **快止损**：买入后次日不及预期，或跌破 **`-4%~-5%`** 果断认错离场，**严禁越跌越补仓**；",
        "4. **风险提示**：本推送全部来自公开行情数据自动筛选，仅作研究观察，**不构成投资建议、盈亏自负**。",
    ]
    lines[1:1] = extra
    return title, "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="龙头战法观察推送（安全版）")
    parser.add_argument("--dry-run", action="store_true", help="仅生成报告并打印，不发送推送")
    parser.add_argument("--evening", action="store_true", help="晚间盘后复盘模式（突出次日重点观察 Top 3）")
    parser.add_argument("--push", default="auto", help="推送目标（默认 auto 读取 .push_config.json / PUSH_SPEC）")
    parser.add_argument("--out", default=OUT_MD, help="输出 Markdown 文件路径")
    args = parser.parse_args(argv)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    title, body = build_report(evening=args.evening)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"已写入 {args.out}")
    print(body)

    if args.dry_run:
        print("推送结果: [dry-run] 已跳过发送")
        return 0

    sys.path.insert(0, BASE)
    try:
        import stock_predictor as sp
        res = sp._push_message(args.push, title, body)
    except ImportError:
        import qq_mailer
        res = qq_mailer.send_push(title, body, spec=args.push)
    print(f"推送结果: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
