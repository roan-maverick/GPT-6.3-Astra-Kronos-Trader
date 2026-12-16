# Edited manually.
"""Bar-by-bar fills shared by the backtester and the paper trader, so both behave alike.

Conservative conventions:
* entries fill at the next candle's open plus slippage
* if a candle touches both stop and target, the stop wins
* if a candle opens beyond the stop, the fill is at that open (gap risk is real)
"""

from __future__ import annotations

from .forecast import LONG


def entry_fill(side: str, next_open: float, slippage_bps: float) -> float:
    d = 1.0 if side == LONG else -1.0
    return next_open * (1 + d * slippage_bps / 1e4)


def check_exit(side: str, stop: float, target: float, o: float, h: float, l: float,
               slippage_bps: float) -> tuple[str, float] | None:
    """Return (reason, fill price) if this candle closes the position, else None."""
    slip = slippage_bps / 1e4
    if side == LONG:
        if o <= stop:
            return "STOP", o * (1 - slip)
        if l <= stop:
            return "STOP", stop * (1 - slip)
        if o >= target:
            return "TARGET", o
        if h >= target:
            return "TARGET", target
    else:
        if o >= stop:
            return "STOP", o * (1 + slip)
        if h >= stop:
            return "STOP", stop * (1 + slip)
        if o <= target:
            return "TARGET", o
        if l <= target:
            return "TARGET", target
    return None


def time_exit_fill(side: str, close: float, slippage_bps: float) -> float:
    d = 1.0 if side == LONG else -1.0
    return close * (1 - d * slippage_bps / 1e4)


def trade_pnl(side: str, qty: float, entry: float, exit_price: float, fee_bps: float) -> tuple[float, float]:
    """Net P&L and fees for a round trip."""
    d = 1.0 if side == LONG else -1.0
    fees = (entry + exit_price) * qty * fee_bps / 1e4
    return (exit_price - entry) * d * qty - fees, fees
