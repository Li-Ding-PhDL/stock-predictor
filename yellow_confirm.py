# -*- coding: utf-8 -*-
"""模块5：跌破黄线的时间确认状态机 + 成本硬止损。仅用标准库。"""
from __future__ import annotations
from typing import Optional

BARS = {"早盘脉冲": 3, "午盘趋势": 3, "尾盘承接": 2}

def phase(hm: str) -> str:
    return "早盘脉冲" if hm <= "10:00" else "午盘趋势" if hm < "14:30" else "尾盘承接"

def update(st: dict, hm: str, price: float, vwap: float, break_pct: float = 0.5) -> Optional[str]:
    """每分钟调用一次，st 为单只股票的持久化字典。返回 None / 'warn' / 'confirm'。"""
    if st.get("last") == hm:
        return None
    st["last"] = hm
    dev = (price - vwap) / vwap * 100
    if dev >= 0:                                   # 站回黄线，全部复位
        st.update(below=0, deep=False, broken=0, bounced=False)
        return None
    st["below"] = st.get("below", 0) + 1
    st["deep"] = st.get("deep", False) or dev <= -break_pct
    if not st.get("broken"):
        if st["below"] >= BARS[phase(hm)] and st["deep"]:
            st["broken"], st["low"] = 1, dev
            return "warn"
        return None
    st["broken"] += 1
    if dev >= st["low"] + 0.3 and dev >= -0.4:     # 出现反抽但仍在线下
        st["bounced"] = True
    st["low"] = min(st["low"], dev)
    failed = st.get("bounced") and dev <= -break_pct
    if (failed or st["broken"] > 8) and not st.get("done"):
        st["done"] = True
        return "confirm"
    return None

def hard_stop(price: float, cost: float, pct: float = 5.0) -> bool:
    return cost > 0 and price <= cost * (1 - pct / 100)
