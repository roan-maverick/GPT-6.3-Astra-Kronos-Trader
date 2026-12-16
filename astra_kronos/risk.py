# Edited manually.
"""Risk rules that no model can override.

GPT-6.3 Astra may approve, shrink, tighten or reject a trade. It may not flip the side,
widen the stop, set a target closer than 1R, or size up. Position size is always
computed here, in code, from the final stop.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .forecast import LONG
from .strategy import TradePlan

MIN_STOP_ATR = 0.5
MIN_TARGET_R = 1.0
MAX_TARGET_R = 6.0


def position_size(equity: float, risk_pct: float, entry: float, stop: float, step: float | None = None) -> float:
    """Units to buy or sell so that a stop-out loses `risk_pct` percent of equity."""
    risk = abs(entry - stop)
    if risk <= 0 or equity <= 0:
        return 0.0
    qty = equity * risk_pct / 100.0 / risk
    if step:
        qty = math.floor(qty / step) * step
    return max(qty, 0.0)


def apply_astra(plan: TradePlan, decision, atr: float) -> tuple[TradePlan | None, list]:
    """Merge GPT-6.3 Astra's review into the quant plan, enforcing the hard limits."""
    notes: list = []
    if decision.decision not in (plan.side,):
        notes.append(f"Astra decided {decision.decision}: no trade")
        return None, notes
    d = 1.0 if plan.side == LONG else -1.0
    stop, target = plan.stop, plan.target

    if decision.stop is not None:
        s = float(decision.stop)
        correct_side = (plan.entry - s) * d > 0
        tighter = abs(plan.entry - s) <= abs(plan.entry - plan.stop)
        far_enough = abs(plan.entry - s) >= MIN_STOP_ATR * atr
        if correct_side and tighter and far_enough:
            stop = s
        else:
            notes.append(f"Astra stop {s:.6g} rejected (must be tighter than {plan.stop:.6g} and at least {MIN_STOP_ATR} ATR away)")

    risk = abs(plan.entry - stop)
    if decision.target is not None:
        t = float(decision.target)
        r = (t - plan.entry) * d / risk
        if MIN_TARGET_R <= r <= MAX_TARGET_R:
            target = t
        else:
            notes.append(f"Astra target {t:.6g} rejected ({r:.2f}R; allowed {MIN_TARGET_R}R to {MAX_TARGET_R}R)")

    mult = decision.size_multiplier
    mult = 1.0 if mult is None else max(0.0, min(1.0, float(mult)))
    if mult == 0:
        notes.append("Astra set size to 0: no trade")
        return None, notes
    final = replace(
        plan, stop=stop, target=target, risk_per_unit=risk, target_r=abs(target - plan.entry) / risk,
        size_multiplier=mult, confidence=int(decision.confidence), source="kronos+astra",
        notes=[*plan.notes, *notes],
    )
    return final, notes
