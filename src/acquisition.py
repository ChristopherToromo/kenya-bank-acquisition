"""Steps 6-7 - Turn look-alike scores into an acquisition plan.

The model learns what current account holders look like. A prospect (someone who has never
had an account) with a high score looks like a holder, so is more likely to open one if
approached. How many actually convert also depends on the channel, which is set by an
assumed conversion factor per channel. The pilot design at the end is how a bank would
measure those factors instead of assuming them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from src import config

NO_CONTACT = "Don't contact"


def channel_values(p, digital_ready, value=config.VALUE_PER_ACCOUNT_KES, channels=None) -> pd.DataFrame:
    """Expected profit (KES) per prospect for every channel; digital only if digital-ready."""
    channels = channels or config.CHANNELS
    p = np.asarray(p, dtype=float)
    out = {NO_CONTACT: np.zeros_like(p)}
    for name, c in channels.items():
        ev = c["factor"] * p * value - c["cost"]
        if name.startswith("Digital"):
            ev = np.where(np.asarray(digital_ready, dtype=bool), ev, -np.inf)
        out[name] = ev
    return pd.DataFrame(out)


def best_channel(p, digital_ready, value=config.VALUE_PER_ACCOUNT_KES, channels=None) -> pd.DataFrame:
    """Pick the channel with the highest expected profit (or no contact) for each prospect."""
    channels = channels or config.CHANNELS
    ev = channel_values(p, digital_ready, value, channels)
    choice = ev.idxmax(axis=1)
    factor = choice.map({k: v["factor"] for k, v in channels.items()}).fillna(0.0)
    cost = choice.map({k: v["cost"] for k, v in channels.items()}).fillna(0.0)
    return pd.DataFrame({"channel": choice, "expected_accounts": factor.to_numpy() * np.asarray(p),
                         "cost": cost.to_numpy(), "expected_profit": ev.max(axis=1).to_numpy()})


def break_even_score(channel: str, value=config.VALUE_PER_ACCOUNT_KES, channels=None) -> float:
    c = (channels or config.CHANNELS)[channel]
    return c["cost"] / (c["factor"] * value)


def campaign_plan(plan: pd.DataFrame, weight) -> pd.DataFrame:
    """National totals by channel, scaled with survey weights (adults, not respondents)."""
    d = plan.assign(w=np.asarray(weight))
    g = d.groupby("channel")
    t = pd.DataFrame({
        "prospects": g["w"].sum(),
        "expected_accounts": g.apply(lambda x: (x.expected_accounts * x.w).sum(), include_groups=False),
        "spend_kes": g.apply(lambda x: (x.cost * x.w).sum(), include_groups=False),
    })
    t["cost_per_account_kes"] = t["spend_kes"] / t["expected_accounts"].replace(0, np.nan)
    t["profit_kes"] = t["expected_accounts"] * config.VALUE_PER_ACCOUNT_KES - t["spend_kes"]
    order = [NO_CONTACT] + list(config.CHANNELS)
    return t.reindex([o for o in order if o in t.index])


def pilot_sample_size(treated_rate: float, control_rate: float = config.ORGANIC_MONTHLY_OPENING,
                      alpha=config.PILOT_ALPHA, power=config.PILOT_POWER) -> int:
    """Prospects needed per arm to detect the uplift of a contacted group over a hold-out group."""
    if treated_rate <= control_rate:
        return -1
    es = proportion_effectsize(treated_rate, control_rate)
    return int(np.ceil(NormalIndPower().solve_power(effect_size=es, alpha=alpha, power=power, ratio=1.0)))
