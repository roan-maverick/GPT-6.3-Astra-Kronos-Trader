# Edited manually.
"""Telegram alerts. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (see README)."""

from __future__ import annotations

import json
import os
import urllib.request


class Telegram:
    def __init__(self, token: str | None = None, chat_id: str | None = None):
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")

    @property
    def configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.configured:
            return False
        body = json.dumps({"chat_id": self.chat_id, "text": text[:4000], "disable_web_page_preview": True}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{self.token}/sendMessage", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read()).get("ok", False)
        except Exception as err:  # alerts must never stop the trading loop
            print(f"telegram: {err}")
            return False


def format_signal(signal) -> str:
    fc, plan, a = signal.forecast, signal.plan, signal.astra
    lines = [f"{fc.symbol} {fc.interval} | {signal.action}"]
    if plan:
        lines += [f"Entry {plan.entry:.6g}  Stop {plan.stop:.6g}  Target {plan.target:.6g} ({plan.target_r:.1f}R)",
                  f"Kronos: P(up) {fc.p_up:.0%}, target first {plan.p_target:.0%}, EV {plan.ev_r_net:+.2f}R, {fc.regime}"]
    if a:
        lines += [f"GPT-6.3 Astra: {a.decision} ({a.confidence}) size x{a.size_multiplier:.2f}", a.thesis]
    lines.append("Paper trading. Not financial advice.")
    return "\n".join(lines)


def format_event(event: dict, symbol: str) -> str:
    if event["type"] == "OPEN":
        return (f"{symbol} OPEN {event['side']} {event['qty']:.6g} @ {event['entry']:.6g}\n"
                f"Stop {event['stop']:.6g}  Target {event['target']:.6g}  [paper]")
    return (f"{symbol} CLOSE {event['side']} @ {event['exit']:.6g} ({event['exit_reason']})\n"
            f"P&L {event['pnl']:+.2f}  {event['r_multiple']:+.2f}R  [paper]")
