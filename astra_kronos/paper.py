# Edited manually.
"""Paper trading account, persisted as JSON. Uses the same fills as the backtester."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .execution import check_exit, entry_fill, time_exit_fill, trade_pnl
from .risk import position_size
from .strategy import TradePlan


@dataclass
class Position:
    side: str
    qty: float
    entry: float
    stop: float
    target: float
    opened_at: str
    bars_left: int
    confidence: int
    source: str
    thesis: str = ""


@dataclass
class PaperAccount:
    equity: float = 10_000.0
    initial_equity: float = 10_000.0
    risk_pct: float = 1.0
    max_leverage: float = 3.0
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    position: Position | None = None
    pending: dict | None = None          # plan to open at the next candle's open
    trades: list = field(default_factory=list)
    last_bar: str | None = None

    # ---- persistence -------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, **defaults) -> "PaperAccount":
        path = Path(path)
        if not path.exists():
            return cls(**defaults)
        data = json.loads(path.read_text())
        pos = data.pop("position", None)
        acct = cls(**data)
        acct.position = Position(**pos) if pos else None
        return acct

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    # ---- trading -----------------------------------------------------------------------------
    def queue(self, plan: TradePlan, thesis: str = "") -> None:
        """Remember a plan; it fills at the open of the next candle."""
        self.pending = {**plan.to_dict(), "thesis": thesis}

    def on_bar(self, ts: str, o: float, h: float, l: float, c: float) -> list[dict]:
        """Process one closed candle. Returns events (OPEN, CLOSE)."""
        if self.last_bar is not None and ts <= self.last_bar:
            return []
        self.last_bar = ts
        events: list[dict] = []
        if self.pending and self.position is None:
            p = self.pending
            entry = entry_fill(p["side"], o, self.slippage_bps)
            d = 1 if p["side"] == "LONG" else -1
            if (entry - p["stop"]) * d > 0 and (p["target"] - entry) * d > 0:
                qty = position_size(self.equity, self.risk_pct * p.get("size_multiplier", 1.0), entry, p["stop"])
                qty = min(qty, self.equity * self.max_leverage / entry)
                if qty > 0:
                    self.position = Position(p["side"], qty, entry, p["stop"], p["target"], ts, int(p["horizon_bars"]),
                                             int(p["confidence"]), p.get("source", ""), p.get("thesis", ""))
                    events.append({"type": "OPEN", "time": ts, **asdict(self.position)})
            self.pending = None
        pos = self.position
        if pos is not None:
            hit = check_exit(pos.side, pos.stop, pos.target, o, h, l, self.slippage_bps)
            pos.bars_left -= 1
            if hit is None and pos.bars_left <= 0:
                hit = ("TIME", time_exit_fill(pos.side, c, self.slippage_bps))
            if hit:
                reason, fill = hit
                pnl, fees = trade_pnl(pos.side, pos.qty, pos.entry, fill, self.fee_bps)
                self.equity += pnl
                trade = {**asdict(pos), "exit": fill, "exit_time": ts, "exit_reason": reason, "pnl": pnl, "fees": fees,
                         "r_multiple": pnl / (pos.qty * abs(pos.entry - pos.stop))}
                self.trades.append(trade)
                self.position = None
                events.append({"type": "CLOSE", **trade})
        return events

    def mark(self, price: float) -> float:
        if not self.position:
            return self.equity
        d = 1 if self.position.side == "LONG" else -1
        return self.equity + (price - self.position.entry) * d * self.position.qty

    def summary(self, price: float | None = None) -> dict:
        pos = self.position
        return {
            "equity": self.mark(price) if price else self.equity,
            "realized_equity": self.equity,
            "net_pnl": self.equity - self.initial_equity,
            "trades": len(self.trades),
            "wins": sum(t["pnl"] > 0 for t in self.trades),
            "position_text": f"{pos.side} {pos.qty:.6g} @ {pos.entry:.6g} (stop {pos.stop:.6g}, target {pos.target:.6g})" if pos else "none",
        }
