# -*- coding: utf-8 -*-
"""轻量级 QQ 邮箱 SMTP 推送工具（纯标准库，低内存 VPS 专用）。

特性：自动将 Markdown（标题、引用、加粗、行内代码、表格）渲染为手机端清爽整齐的 HTML 表格邮件
（multipart/alternative 同时携带纯文本备用），在 QQ 邮箱与微信「QQ邮箱提醒」中都能整齐展示。
"""
from __future__ import annotations

import html
import json
import os
import re
import smtplib
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = os.path.join(BASE, ".push_config.json")


def _inline_md(s: str) -> str:
    esc = html.escape(s)
    esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(
        r"`([^`]+)`",
        r'<code style="background:#f1f5f9;padding:1px 4px;border-radius:3px;font-family:Consolas,monospace;font-size:12px;">\1</code>',
        esc,
    )
    # 简明语义着色：红涨/买警，绿跌，橙提醒
    esc = re.sub(r"(\+\d+(?:\.\d+)?%)", r'<span style="color:#c81e1e;font-weight:600;">\1</span>', esc)
    esc = re.sub(r"(-\d+(?:\.\d+)?%)", r'<span style="color:#0f766e;font-weight:600;">\1</span>', esc)
    return esc


def _is_sep_row(line: str) -> bool:
    parts = [p.strip() for p in line.strip().strip("|").split("|")]
    return bool(parts) and all(re.match(r"^:?-{2,}:?$", p) for p in parts)


def _render_table(rows: List[str]) -> str:
    if len(rows) < 2:
        return ""
    headers = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body_rows = rows[2:] if _is_sep_row(rows[1]) else rows[1:]
    th_html = "".join(
        f'<th style="background:#1b365d;color:#ffffff;padding:7px 8px;text-align:left;font-size:12px;border:1px solid #1b365d;white-space:nowrap;">{_inline_md(h)}</th>'
        for h in headers
    )
    tr_html = []
    for i, r in enumerate(body_rows):
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        while len(cells) < len(headers):
            cells.append("")
        bg = "#f8fafc" if i % 2 == 1 else "#ffffff"
        tds = "".join(
            f'<td style="background:{bg};padding:6px 8px;font-size:12px;color:#1e293b;border-bottom:1px solid #e2e8f0;line-height:1.45;vertical-align:top;">{_inline_md(c)}</td>'
            for c in cells[: len(headers)]
        )
        tr_html.append(f"<tr>{tds}</tr>")
    return (
        '<div style="overflow-x:auto;margin:8px 0 12px 0;">'
        '<table style="border-collapse:collapse;width:100%;font-family:-apple-system,BlinkMacSystemFont,\'Microsoft YaHei\',sans-serif;">'
        f"<thead><tr>{th_html}</tr></thead><tbody>{''.join(tr_html)}</tbody></table></div>"
    )


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        st = ln.strip()
        if not st:
            i += 1
            continue
        # 表格块
        if st.startswith("|") and "|" in st[1:]:
            t_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_rows.append(lines[i])
                i += 1
            if len(t_rows) >= 2:
                out.append(_render_table(t_rows))
                continue
            for r in t_rows:
                out.append(f'<p style="margin:4px 0;font-size:13px;">{_inline_md(r)}</p>')
            continue
        # 标题
        if st.startswith("### "):
            out.append(
                f'<h3 style="margin:14px 0 6px 0;font-size:14px;color:#1b365d;border-left:3px solid #1b365d;padding-left:8px;">{_inline_md(st[4:])}</h3>'
            )
        elif st.startswith("## "):
            out.append(
                f'<h2 style="margin:6px 0 10px 0;font-size:16px;color:#0f172a;border-bottom:2px solid #1b365d;padding-bottom:6px;">{_inline_md(st[3:])}</h2>'
            )
        elif st.startswith("# "):
            out.append(f'<h1 style="margin:4px 0 10px 0;font-size:18px;color:#0f172a;">{_inline_md(st[2:])}</h1>')
        # 引用提示块
        elif st.startswith("> "):
            quotes = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                quotes.append(_inline_md(lines[i].strip()[2:]))
                i += 1
            out.append(
                '<div style="background:#eff6ff;border-left:4px solid #1b365d;padding:8px 12px;margin:8px 0;font-size:13px;color:#1e293b;line-height:1.55;">'
                + "<br/>".join(quotes)
                + "</div>"
            )
            continue
        # 无序/有序列表
        elif st.startswith("- ") or re.match(r"^\d+\.\s+", st):
            out.append(f'<p style="margin:3px 0 3px 10px;font-size:13px;color:#334155;line-height:1.5;">{_inline_md(st)}</p>')
        else:
            out.append(f'<p style="margin:4px 0;font-size:13px;color:#334155;line-height:1.55;">{_inline_md(st)}</p>')
        i += 1
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8"></head>'
        '<body style="margin:0;padding:12px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,\'Microsoft YaHei\',sans-serif;">'
        '<div style="max-width:680px;margin:0 auto;background:#ffffff;border-radius:8px;padding:14px 16px;box-shadow:0 1px 3px rgba(15,23,42,0.08);">'
        + "\n".join(out)
        + "</div></body></html>"
    )


def _send_one_qqmail(spec: str, title: str, text: str) -> str:
    parts = spec.split(":", 2)
    if len(parts) != 3 or parts[0].lower() != "qqmail":
        return f"跳过非qqmail通道: {spec[:20]}"
    qq, auth_code = parts[1].strip(), parts[2].strip()
    sender = f"{qq}@qq.com"
    msg = MIMEMultipart("alternative")
    msg["From"] = sender
    msg["To"] = sender
    msg["Subject"] = Header(title, "utf-8")
    msg.attach(MIMEText(text, "plain", "utf-8"))
    msg.attach(MIMEText(md_to_html(text), "html", "utf-8"))
    with smtplib.SMTP_SSL("smtp.qq.com", 465, timeout=15) as srv:
        srv.login(sender, auth_code)
        srv.sendmail(sender, [sender], msg.as_string())
    return f"smtp(smtp.qq.com): OK -> {sender}"


def send_push(title: str, text: str, spec: str = "auto", only_first: bool = False) -> str:
    resolved = str(spec or "").strip()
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
