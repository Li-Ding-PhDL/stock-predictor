# -*- coding: utf-8 -*-
"""云端轻量化机器学习排雷器（零本地电脑依赖，2028 毕业后仍可在 GitHub Actions 自动运行）。

定位：
  - 不强行猜「明天哪只必涨」，而是用时间序列无前视偏差的特征估算：
    1) crash_prob：未来 3 个交易日最大回撤 <= -4.5% 的概率（排雷优先）；
    2) up_prob：未来 3 个交易日收盘 > 今日收盘 的概率；
  - 数据全部来自腾讯公开前复权日线 API（fqkline），不依赖本地 data_cache / 个人电脑。
  - 若环境未安装 scikit-learn，自动优雅降级为纯统计规则基线，确保永不报错崩溃。

用法：
  python ml_risk_scorer.py                    # 自动读取今日涨停池 1~2 板活跃股打分并写入 state/ml_scores.json
  python ml_risk_scorer.py 002212 002439      # 对指定股票代码打分并打印表格
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import requests

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(BASE, "state", "ml_scores.json")
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _sym(code: str) -> str:
    c = str(code).strip()
    if c.startswith(("6", "9")):
        return f"sh{c}"
    if c.startswith(("4", "8")):
        return f"bj{c}"
    return f"sz{c}"


def fetch_klines(code: str, count: int = 240) -> List[Tuple[str, float, float, float, float, float]]:
    """拉取腾讯前复权日线: (date, open, close, high, low, volume)。"""
    sym = _sym(code)
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{count},qfq"
    r = requests.get(url, headers=HEADERS, timeout=8)
    r.raise_for_status()
    node = ((r.json() or {}).get("data") or {}).get(sym) or {}
    rows = node.get("qfqday") or node.get("day") or []
    out = []
    for x in rows:
        if len(x) < 6:
            continue
        try:
            out.append((str(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])))
        except (TypeError, ValueError):
            continue
    return out


def _feat_row(ks: List[Tuple[str, float, float, float, float, float]], i: int) -> List[float] | None:
    if i < 20:
        return None
    _, o, c, h, l, v = ks[i]
    _, _, c1, _, _, _ = ks[i - 1]
    _, _, c5, _, _, _ = ks[i - 5]
    _, _, c20, _, _, _ = ks[i - 20]
    if min(c, c1, c5, c20, h) <= 0:
        return None
    ret_1 = (c / c1) - 1.0
    ret_5 = (c / c5) - 1.0
    ret_20 = (c / c20) - 1.0
    avg_v5 = sum(ks[j][5] for j in range(i - 5, i)) / 5.0
    vol_ratio = (v / avg_v5) if avg_v5 > 0 else 1.0
    amp = (h - l) / c1
    upper_shadow = (h - max(o, c)) / h
    closes_20 = [ks[j][2] for j in range(i - 19, i + 1)]
    hi20, lo20 = max(closes_20), min(closes_20)
    pos_20 = (c - lo20) / (hi20 - lo20) if hi20 > lo20 else 0.5
    # 近期涨幅波动（10日标准差近似）
    rets = [(ks[j][2] / ks[j - 1][2] - 1.0) for j in range(i - 9, i + 1) if ks[j - 1][2] > 0]
    mu = sum(rets) / len(rets) if rets else 0.0
    vol10 = math.sqrt(sum((x - mu) ** 2 for x in rets) / max(1, len(rets)))
    return [ret_1, ret_5, ret_20, min(vol_ratio, 8.0), amp, upper_shadow, pos_20, vol10]


def score_one(code: str) -> dict:
    """用单只股票自身时间序列切分训练轻量 LogisticRegression（无未来函数）。"""
    ks = fetch_klines(code, count=240)
    if len(ks) < 80:
        return {"code": code, "light": "⚪ 数据不足", "crash_prob": None, "up_prob": None, "oos_acc": None, "method": "none"}

    xs, y_crash, y_up = [], [], []
    for i in range(20, len(ks) - 3):
        f = _feat_row(ks, i)
        if f is None:
            continue
        c_now = ks[i][2]
        fut_lows = min(ks[i + k][4] for k in range(1, 4))
        fut_close = ks[i + 3][2]
        xs.append(f)
        y_crash.append(1 if (fut_lows / c_now - 1.0) <= -0.045 else 0)
        y_up.append(1 if fut_close > c_now else 0)

    x_now = _feat_row(ks, len(ks) - 1)
    if len(xs) < 50 or x_now is None:
        return {"code": code, "light": "⚪ 数据不足", "crash_prob": None, "up_prob": None, "oos_acc": None, "method": "none"}

    # 尝试使用 scikit-learn 轻量正则化逻辑回归
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        split = int(len(xs) * 0.75)
        sc = StandardScaler()
        X_tr = sc.fit_transform(xs[:split])
        X_te = sc.transform(xs[split:])
        X_cur = sc.transform([x_now])

        # 排雷模型：预测未来3日最大回撤 <= -4.5%
        if len(set(y_crash[:split])) < 2:
            crash_prob = sum(y_crash) / len(y_crash)
            oos_acc = None
        else:
            m_c = LogisticRegression(C=0.5, max_iter=300)
            m_c.fit(X_tr, y_crash[:split])
            preds = m_c.predict(X_te)
            oos_acc = round(sum(1 for a, b in zip(preds, y_crash[split:]) if a == b) / max(1, len(preds)) * 100.0, 1)
            # 用全量再拟合一次输出当前样本外预测
            m_c_full = LogisticRegression(C=0.5, max_iter=300).fit(sc.fit_transform(xs), y_crash)
            crash_prob = float(m_c_full.predict_proba(sc.transform([x_now]))[0][1])

        # 辅助参考：未来3日收涨概率
        if len(set(y_up)) < 2:
            up_prob = sum(y_up) / len(y_up)
        else:
            m_u = LogisticRegression(C=0.5, max_iter=300).fit(sc.fit_transform(xs), y_up)
            up_prob = float(m_u.predict_proba(sc.transform([x_now]))[0][1])
        method = "logreg_ts"
    except ImportError:
        # 优雅降级：无 sklearn 时用历史相似波动频率估算
        crash_prob = sum(y_crash[-60:]) / max(1, len(y_crash[-60:]))
        up_prob = sum(y_up[-60:]) / max(1, len(y_up[-60:]))
        oos_acc = None
        method = "hist_freq"

    cp = round(crash_prob * 100.0, 1)
    up = round(up_prob * 100.0, 1)
    if cp >= 55.0:
        light = f"🔴 高危(回撤概率{cp:.0f}%)"
    elif cp >= 38.0:
        light = f"🟡 中性(回撤概率{cp:.0f}%)"
    else:
        light = f"🟢 低危(回撤概率{cp:.0f}%)"

    return {
        "code": code,
        "date": ks[-1][0],
        "light": light,
        "crash_prob": cp,
        "up_prob": up,
        "oos_acc": oos_acc,
        "method": method,
    }


def score_codes(codes: List[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for c in dict.fromkeys(str(x).strip() for x in codes if len(str(x).strip()) == 6):
        try:
            out[c] = score_one(c)
        except Exception as exc:
            out[c] = {"code": c, "light": "⚪ 抓取失败", "crash_prob": None, "up_prob": None, "err": str(exc)[:60]}
    return out


def save_scores(scores: Dict[str, dict], out_path: str = OUT_JSON) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    payload = {
        "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scores": scores,
        "note": "仅作排雷参考（未来3日<= -4.5%回撤概率），未经全市场样本外回测验证前不构成买卖依据。",
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_scores(path: str = OUT_JSON) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return dict((json.load(f) or {}).get("scores") or {})
    except Exception:
        return {}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        codes = args
    else:
        # 自动从 dragon_push 的 Top 3 与 1~2 板活跃池取代码
        sys.path.insert(0, BASE)
        import dragon_push
        trade_date, _, zt_pool = dragon_push._latest_pool_date()
        codes = [str(x.get("c") or "") for x in zt_pool if int(x.get("lbc") or 1) <= 2][:20]
        if not codes:
            codes = ["002212", "002439", "603906"]
    scores = score_codes(codes)
    save_scores(scores)
    print(f"已打分 {len(scores)} 只并写入 {OUT_JSON}")
    for c, s in scores.items():
        print(f"  {c}: {s['light']} | 3日涨概率={s.get('up_prob')}% | 样本外准度={s.get('oos_acc')}% ({s.get('method')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
