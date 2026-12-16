# Edited manually.
"""The quant layer: turn a forecast into at most one trade candidate.

Rules, in order:
1. Pick the side with the higher expected value (net of costs).
2. Its direction must be backed by enough paths (P(up) or P(down) >= min_direction_prob).
3. The regime must agree (TRENDING_UP for longs, TRENDING_DOWN for shorts) unless disabled.
4. VOLATILE regimes are skipped.
5. The net expected value must be at least `min_ev_r`.

GPT-6.3 Astra only ever reviews a candidate that passed these rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .forecast import LONG, SHORT, TRENDING_DOWN, TRENDING_UP, VOLATILE, Forecast

FLAT = "FLAT"


@dataclass
class PolicyConfig:
    min_ev_r: float = 0.15
    min_direction_prob: float = 0.58
    require_trend_regime: bool = True
    allow_long: bool = True
    allow_short: bool = True


@dataclass
class TradePlan:
    side: str
    entry: float
    stop: float
    target: float
    risk_per_unit: float
    target_r: float
    p_target: float
    p_stop: float
    ev_r_net: float
    direction_prob: float
    confidence: int
    horizon_bars: int
    size_multiplier: float = 1.0
    source: str = "kronos"
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PolicyDecision:
    action: str
    plan: TradePlan | None
    reasons: list

    def candidate_dict(self) -> dict | None:
        if not self.plan:
            return None
        p = self.plan
        return {"side": p.side, "entry": p.entry, "stop": p.stop, "target": p.target, "target_r": p.target_r,
                "p_target_first": p.p_target, "p_stop_first": p.p_stop, "ev_r_net": p.ev_r_net,
                "direction_prob": p.direction_prob, "quant_confidence": p.confidence}


def quant_policy(fc: Forecast, cfg: PolicyConfig | None = None) -> PolicyDecision:
    cfg = cfg or PolicyConfig()
    sides = [s for s, ok in ((LONG, cfg.allow_long), (SHORT, cfg.allow_short)) if ok]
    if not sides:
        return PolicyDecision(FLAT, None, ["no direction allowed"])
    side = max(sides, key=lambda s: fc.outlook(s).ev_r_net)
    o = fc.outlook(side)
    p_dir = fc.p_up if side == LONG else fc.p_down
    reasons = []
    if fc.regime == VOLATILE:
        reasons.append(f"regime VOLATILE (forecast vol {fc.vol_ratio:.2f}x realized)")
    if cfg.require_trend_regime and fc.regime != (TRENDING_UP if side == LONG else TRENDING_DOWN):
        reasons.append(f"regime {fc.regime} does not support {side}")
    if p_dir < cfg.min_direction_prob:
        reasons.append(f"only {p_dir:.0%} of paths agree with {side}")
    if o.ev_r_net < cfg.min_ev_r:
        reasons.append(f"expected value {o.ev_r_net:+.2f}R is below {cfg.min_ev_r:+.2f}R")
    if reasons:
        return PolicyDecision(FLAT, None, reasons)

    edge = o.p_target / (o.p_target + o.p_stop) if (o.p_target + o.p_stop) > 0 else 0.5
    confidence = int(round(100 * min(1.0, 0.5 * p_dir + 0.5 * edge)))
    plan = TradePlan(
        side=side, entry=o.entry, stop=o.stop, target=o.target, risk_per_unit=o.risk, target_r=o.target_r,
        p_target=o.p_target, p_stop=o.p_stop, ev_r_net=o.ev_r_net, direction_prob=p_dir,
        confidence=confidence, horizon_bars=fc.horizon,
    )
    return PolicyDecision(side, plan, [
        f"{p_dir:.0%} of {fc.n_paths} paths point {side}",
        f"target first in {o.p_target:.0%} of paths, stop first in {o.p_stop:.0%}",
        f"expected value {o.ev_r_net:+.2f}R after costs",
        f"regime {fc.regime}",
    ])
