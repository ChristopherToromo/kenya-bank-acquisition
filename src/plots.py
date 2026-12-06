"""Report figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
STATUS_COLORS = {"Current": BLUE, "Lapsed": ORANGE, "Never": GREY}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)


def status_bars(t: pd.DataFrame, title: str, fname: str):
    """Stacked horizontal bars: share Current / Lapsed / Never per group (rows sum to 1)."""
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(t) + 1.4))
    left = np.zeros(len(t))
    for s in ["Current", "Lapsed", "Never"]:
        v = t[s].to_numpy() * 100
        ax.barh(t.index.astype(str), v, left=left, color=STATUS_COLORS[s], height=0.62, label=s,
                edgecolor="white", linewidth=2)
        for i, (l, x) in enumerate(zip(left, v)):
            if x >= 7:
                ax.text(l + x / 2, i, f"{x:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if s != "Never" else INK)
        left += v
    ax.set_xlim(0, 100)
    ax.set_xlabel("Adults (%), survey-weighted")
    ax.set_title(title)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.18 if len(t) < 4 else -0.08), fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    _save(fig, fname)


def county_prospects(t: pd.DataFrame, fname="02_prospects_by_county.png", top=15):
    t = t.sort_values("never_millions", ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(t) + 1.2))
    ax.barh(t.index, t["never_millions"] * 1000, color=BLUE, height=0.62)
    for i, (v, s) in enumerate(zip(t["never_millions"], t["never_share"])):
        ax.text(v * 1000 + 8, i, f"{v * 1000:,.0f}k  ({s:.0%} of adults)", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, t["never_millions"].max() * 1000 * 1.45)
    ax.set_xlabel("Adults who have never had a bank account (thousands)")
    ax.set_title(f"Where the unbanked are: top {top} counties")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def gains(y, p_model, p_base, fname="03_cumulative_gains.png"):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for p, color, label in [(p_model, BLUE, "LightGBM"), (p_base, ORANGE, "Logistic regression")]:
        order = np.argsort(-p)
        cum = np.cumsum(np.asarray(y)[order]) / np.sum(y)
        share = np.arange(1, len(order) + 1) / len(order)
        ax.plot(share * 100, cum * 100, color=color, label=label)
    ax.plot([0, 100], [0, 100], color=GREY, linestyle="--", linewidth=1, label="Random")
    ax.set_xlabel("Adults ranked by look-alike score (%)")
    ax.set_ylabel("Share of account holders found (%)")
    ax.set_title("Look-alike model, cumulative gains (test set)")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, fname)


def score_by_status(scores: pd.Series, status: pd.Series, fname="04_lapsed_check.png"):
    """Score distribution by status. Lapsed adults were never used in training."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    bins = np.linspace(0, 1, 21)
    for s in ["Never", "Lapsed", "Current"]:
        v = scores[status == s]
        h, _ = np.histogram(v, bins=bins)
        ax.plot((bins[:-1] + bins[1:]) / 2, h / h.sum() * 100, color=STATUS_COLORS[s], marker="o", markersize=4,
                label=f"{s} (median {np.median(v):.2f})")
    ax.set_xlabel("Look-alike score")
    ax.set_ylabel("Adults in group (%)")
    ax.set_title("Adults who once opened an account score well above never-banked ones")
    ax.legend(fontsize=8)
    _save(fig, fname)


def channel_economics(be: dict, fname="05_channel_economics.png"):
    """Expected profit per contacted prospect vs score, one line per channel."""
    p = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for (name, c), color in zip(config.CHANNELS.items(), [GREEN, BLUE]):
        ax.plot(p, c["factor"] * p * config.VALUE_PER_ACCOUNT_KES - c["cost"], color=color,
                label=f"{name}: KES {c['cost']} per contact, break-even score {be[name]:.2f}")
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set_xlabel("Prospect look-alike score")
    ax.set_ylabel("Expected profit per contact (KES)")
    ax.set_title("Digital is cheap but converts less; agents pay off only for strong prospects")
    ax.legend(fontsize=7.5, loc="upper left")
    _save(fig, fname)


def campaign_plan(plan: pd.DataFrame, fname="06_campaign_plan.png"):
    colors = {"Don't contact": GREY, "Digital (SMS + app onboarding)": GREEN, "Agent visit": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6))
    for ax, col, label in [(axes[0], "prospects", "Never-banked adults (millions)"),
                           (axes[1], "expected_accounts", "Expected new accounts (thousands)")]:
        scale = 1e6 if col == "prospects" else 1e3
        v = plan[col] / scale
        ax.barh(plan.index, v, color=[colors[i] for i in plan.index], height=0.6)
        for i, x in enumerate(v):
            ax.text(x, i, f" {x:,.1f}", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, v.max() * 1.25)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    axes[1].set_yticklabels([])
    axes[0].set_title("National acquisition plan: who to contact, and how")
    _save(fig, fname)


def county_priority(t: pd.DataFrame, fname="07_county_priority.png", top=15):
    t = t.sort_values("expected_accounts", ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(t) + 1.2))
    ax.barh(t.index, t["expected_accounts"] / 1000, color=BLUE, height=0.62)
    for i, (v, c) in enumerate(zip(t["expected_accounts"], t["cost_per_account_kes"])):
        ax.text(v / 1000 + 0.3, i, f"{v / 1000:,.1f}k  (KES {c:,.0f} per account)", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, t["expected_accounts"].max() / 1000 * 1.6)
    ax.set_xlabel("Expected new accounts from the plan (thousands)")
    ax.set_title(f"Where to launch: top {top} counties by expected accounts")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)


def drivers(imp: pd.Series, fname="08_drivers.png", top=12):
    imp = imp.sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.62)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("What makes someone look like an account holder")
    ax.grid(axis="y", visible=False)
    _save(fig, fname)
