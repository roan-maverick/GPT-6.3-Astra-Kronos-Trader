# Edited manually.
"""One decision, end to end: candles -> Kronos futures -> statistics -> quant candidate
-> GPT-6.3 Astra review -> risk rules -> final plan."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .astra import AstraClient, AstraDecision, AstraError
from .forecast import BracketConfig, Forecast, RegimeConfig, analyze, astra_packet
from .risk import apply_astra
from .strategy import PolicyConfig, PolicyDecision, TradePlan, quant_policy


@dataclass
class Signal:
    forecast: Forecast
    policy: PolicyDecision
    plan: TradePlan | None
    astra: AstraDecision | None = None
    packet: dict | None = None
    notes: list = field(default_factory=list)

    @property
    def action(self) -> str:
        return self.plan.side if self.plan else "FLAT"

    def summary(self) -> dict:
        fc = self.forecast
        out = {
            "symbol": fc.symbol, "interval": fc.interval, "as_of": fc.as_of, "engine": fc.engine,
            "paths": fc.n_paths, "horizon": fc.horizon, "last_close": fc.last_close,
            "p_up": fc.p_up, "regime": fc.regime, "median_return_pct": fc.median_return_pct,
            "quant_action": self.policy.action, "quant_reasons": self.policy.reasons,
            "action": self.action, "plan": self.plan.to_dict() if self.plan else None, "notes": self.notes,
        }
        if self.astra:
            out["astra"] = self.astra.to_dict()
        return out


def evaluate(
    history: pd.DataFrame,
    paths: np.ndarray,
    *,
    symbol: str,
    interval: str,
    engine_name: str,
    bracket: BracketConfig | None = None,
    regime_cfg: RegimeConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    astra: AstraClient | None = None,
    blind: bool = False,
    rules: dict | None = None,
    always_ask_astra: bool = False,
) -> Signal:
    fc = analyze(history, paths, symbol=symbol, interval=interval, engine=engine_name,
                 bracket=bracket, regime_cfg=regime_cfg)
    policy = quant_policy(fc, policy_cfg)
    signal = Signal(forecast=fc, policy=policy, plan=policy.plan)
    if astra is None or not astra.configured:
        return signal
    if policy.plan is None and not always_ask_astra:
        return signal  # nothing to review: Astra is only paid for when there is a candidate

    packet = astra_packet(fc, history, policy.candidate_dict(), blind=blind, rules=rules)
    signal.packet = packet
    try:
        decision = astra.decide(packet).unscale(100.0 / fc.last_close if blind else 1.0)
    except AstraError as err:
        signal.plan = None
        signal.notes.append(f"Astra unavailable ({err}); standing aside")
        return signal
    signal.astra = decision
    if policy.plan is None:
        signal.notes.append("no quant candidate; Astra commentary only")
        return signal
    final, notes = apply_astra(policy.plan, decision, fc.atr)
    signal.plan = final
    signal.notes.extend(notes)
    return signal
