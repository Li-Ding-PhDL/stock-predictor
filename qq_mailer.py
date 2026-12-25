# -*- coding: utf-8 -*-
"""轻量级 QQ 邮箱 SMTP 推送工具（纯标准库，低内存 VPS 专用）。"""
from __future__ import annotations

import json
import os
import smtplib
from email.header import Header
from email.mime.text import MIMEText

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = os.path.join(BASE, ".push_config.json")


def _send_one_qqmail(spec: str, title: str, text: str) -> str:
    parts = spec.split(":", 2)
    if len(parts) != 3 or parts[0].lower() != "qqmail":
        return f"跳过非qqmail通道: {spec[:20]}"
    qq, auth_code = parts[1].strip(), parts[2].strip()
    sender = f"{qq}@qq.com"
    msg = MIMEText(text, "plain", "utf-8")
    msg["From"] = sender
    msg["To"] = sender
    msg["Subject"] = Header(title, "utf-8")
    with smtplib.SMTP_SSL("smtp.qq.com", 465, timeout=15) as srv:
        srv.login(sender, auth_code)
        srv.sendmail(sender, [sender], msg.as_string())
    return f"smtp(smtp.qq.com): OK -> {sender}"


def send_push(title: str, text: str, spec: str = "auto", only_first: bool = False) -> str:
    resolved = spec
    if not resolved or resolved == "auto":
        resolved = os.environ.get("PUSH_SPEC", "").strip()
    if (not resolved or resolved == "auto") and os.path.exists(DEFAULT_CFG):
        try:
            with open(DEFAULT_CFG, "r", encoding="utf-8") as f:
                resolved = str(json.load(f).get("push_spec") or "").strip()
        except Exception:
            resolved = ""
    targets = [t.strip() for t in resolved.replace("\n", ";").split(";") if t.strip()]
    if only_first and targets:
        targets = targets[:1]
    if not targets:
        return "空推送目标（请检查 .push_config.json）"
    results = []
    for i, t in enumerate(targets, 1):
        try:
            results.append(f"[{i}/{len(targets)}]{_send_one_qqmail(t, title, text)}")
        except Exception as exc:
            results.append(f"[{i}/{len(targets)}]ERR: {str(exc)[:100]}")
    return " | ".join(results)
