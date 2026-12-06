"""Run the whole project end to end: python -m src.pipeline"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src import acquisition as acq
from src import config, data, evaluate, features, models, plots

PRETTY = {
    "mobile_money": "Uses mobile money", "sacco": "SACCO member", "chama": "Chama member",
    "fuliza": "Uses Fuliza", "hustler_fund": "Hustler Fund loan", "digital_app_loan": "Digital app loan",
    "nhif": "NHIF / SHA member", "nssf": "NSSF member", "private_pension": "Private pension",
    "products_held": "Non-bank products held", "has_id": "Has national ID", "has_smartphone": "Has smartphone",
    "experienced_shock": "Had a financial shock", "age": "Age", "household_size": "Household size",
    "county": "County", "urban_rural": "Urban / rural", "education": "Education", "marital": "Marital status",
    "wealth_quintile": "Wealth quintile", "livelihood": "Livelihood", "financial_literacy": "Financial literacy",
    "phone_ownership": "Phone ownership", "internet_frequency": "Internet use", "app_skill": "App skills",
}


def wshare(mask, w) -> float:
    return float(np.average(np.asarray(mask, dtype=float), weights=w))


def status_table(df, col, order=None) -> pd.DataFrame:
    t = (df.groupby([col, config.STATUS], observed=True)[config.WEIGHT].sum().unstack(fill_value=0))
    t = t.div(t.sum(axis=1), axis=0)[["Current", "Lapsed", "Never"]]
    return t.loc[[o for o in order if o in t.index]] if order else t


def out_of_fold_scores(X, y, train_mask, groups, n_trees, folds=5) -> np.ndarray:
    """Honest scores for every adult: each is scored by a model that never saw their cluster.

    Training uses current holders vs never-banked only. Lapsed adults are scored by every
    fold model and averaged, since none of the models saw them.
    """
    params = {**config.LGBM_PARAMS, "n_estimators": n_trees}
    raw = np.zeros(len(X))
    lapsed_sum = np.zeros(len(X))
    idx = np.where(train_mask)[0]
    for k, (a, b) in enumerate(GroupKFold(folds).split(idx, groups=groups[idx])):
        m = lgb.LGBMClassifier(**params).fit(X.iloc[idx[a]], y[idx[a]])
        raw[idx[b]] = m.predict_proba(X.iloc[idx[b]])[:, 1]
        lapsed_sum += m.predict_proba(X)[:, 1]
    raw[~train_mask] = lapsed_sum[~train_mask] / folds
    # Platt calibration of the out-of-fold scores
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    platt = LogisticRegression().fit(logit(raw[train_mask]), y[train_mask])
    return platt.predict_proba(logit(raw))[:, 1]


def main() -> dict:
    # Step 2-3: data and exploration
    df = data.load()
    w = df[config.WEIGHT]
    st = df[config.STATUS]
    results = {"dataset": {
        "adults_interviewed": len(df),
        "adults_represented_millions": round(float(w.sum()) / 1e6, 2),
        "status_share_weighted": {s: round(wshare(st == s, w), 4) for s in ["Current", "Lapsed", "Never"]},
        "never_banked_millions": round(float(w[st == "Never"].sum()) / 1e6, 2),
    }}
    X_all = features.build_features(df)
    eda = X_all.assign(**{config.STATUS: st, config.WEIGHT: w})
    eda["age_group"] = pd.cut(X_all["age"], [17, 24, 34, 44, 54, 120], labels=["18-24", "25-34", "35-44", "45-54", "55+"])
    eda["digital"] = np.where(features.digital_ready(X_all), "Smartphone + weekly internet", "Not digitally ready")
    parts = {
        "Wealth": status_table(eda, "wealth_quintile", ["Highest", "Fourth", "Middle", "Second", "Lowest"]),
        "Area": status_table(eda, "urban_rural"),
        "Age": status_table(eda, "age_group", ["18-24", "25-34", "35-44", "45-54", "55+"]),
        "Digital": status_table(eda, "digital"),
    }
    funnel = pd.concat([pd.DataFrame({"Current": [wshare(st == "Current", w)], "Lapsed": [wshare(st == "Lapsed", w)],
                                      "Never": [wshare(st == "Never", w)]}, index=["Kenya, all adults"])]
                       + [t.rename(index=lambda i, k=k: f"{k}: {i}") for k, t in parts.items()])
    plots.status_bars(funnel, "Bank account status of Kenyan adults, 2024", "01_account_status.png")
    results["eda"] = {k: t.round(3).to_dict(orient="index") for k, t in parts.items()}

    county = df.groupby("county", observed=True).apply(
        lambda d: pd.Series({"never_millions": d.loc[d[config.STATUS] == "Never", config.WEIGHT].sum() / 1e6,
                             "never_share": wshare(d[config.STATUS] == "Never", d[config.WEIGHT])}),
        include_groups=False)
    plots.county_prospects(county)

    # Steps 4-5: look-alike model on current holders vs never-banked, split by cluster
    split = data.cluster_split(df)
    X = X_all.drop(columns=config.PROTECTED)
    y = df[config.TARGET].to_numpy()
    model_rows = (st != "Lapsed").to_numpy()
    tr, va, te = [(split == s).to_numpy() & model_rows for s in ("train", "valid", "test")]
    X_tr = X[tr]
    X_va, X_te = (features.align_categories(X_tr, X[m]) for m in (va, te))
    base = models.train_baseline(X_all[tr], y[tr], exclude=config.PROTECTED)
    lgbm = models.train_lgbm(X_tr, y[tr], X_va, y[va])
    model = models.CalibratedModel(lgbm, X_va, y[va])
    p_te = model.predict_proba(X_te)
    p_base = models.predict_baseline(base, X_all[te])

    # Step 6: evaluation
    results["split"] = {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())}
    results["test_metrics"] = {
        "logistic_regression": evaluate.model_metrics(y[te], p_base, w[te]),
        "lightgbm_calibrated": evaluate.model_metrics(y[te], p_te, w[te]),
        "lightgbm_trees": int(lgbm.best_iteration_),
    }
    lift = evaluate.lift_table(y[te], p_te)
    results["lift"] = {"top_decile_lift": float(lift.loc[1, "lift"]),
                       "top_20pct_capture": float(lift.loc[2, "cum_share_of_conversions"])}
    plots.gains(y[te], p_te, p_base)

    # Out-of-sample acquisition check: lapsed adults once opened an account but were never
    # used for training. If the score captures "would open", they should outrank the never-banked.
    test_all = (split == "test").to_numpy()
    p_test_all = model.predict_proba(features.align_categories(X_tr, X[test_all]))
    st_te = st[test_all].to_numpy()
    m = np.isin(st_te, ["Lapsed", "Never"])
    results["lapsed_check"] = {
        "auc_lapsed_vs_never": round(float(roc_auc_score(st_te[m] == "Lapsed", p_test_all[m])), 4),
        "median_score": {s: round(float(np.median(p_test_all[st_te == s])), 3) for s in ["Current", "Lapsed", "Never"]},
    }
    plots.score_by_status(pd.Series(p_test_all), pd.Series(st_te))

    # Step 7: acquisition plan for all never-banked adults, using honest out-of-fold scores
    oof = out_of_fold_scores(X.reset_index(drop=True), y, model_rows, df[config.CLUSTER].to_numpy(),
                             n_trees=int(lgbm.best_iteration_))
    never = (st == "Never").to_numpy()
    ready = features.digital_ready(X_all).to_numpy()
    prospects = pd.DataFrame({"county": df.loc[never, "county"].astype(str).to_numpy(), "score": oof[never],
                              "digital_ready": ready[never], "sex": df.loc[never, "sex"].astype(str).to_numpy(),
                              "weight": w[never].to_numpy()})
    plan_rows = acq.best_channel(prospects["score"], prospects["digital_ready"])
    plan = acq.campaign_plan(plan_rows, prospects["weight"])
    be = {c: acq.break_even_score(c) for c in config.CHANNELS}
    plots.channel_economics(be)
    plots.campaign_plan(plan)
    contacted = plan.drop(index=acq.NO_CONTACT)
    tot = contacted.sum()
    results["plan"] = {
        "assumptions": {"value_per_account_kes": config.VALUE_PER_ACCOUNT_KES, "channels": config.CHANNELS},
        "break_even_score": {k: round(v, 3) for k, v in be.items()},
        "by_channel": plan.round(1).to_dict(orient="index"),
        "contacted_millions": round(float(tot.prospects) / 1e6, 3),
        "contacted_share_of_prospects": round(float(tot.prospects / plan.prospects.sum()), 3),
        "expected_accounts": round(float(tot.expected_accounts)),
        "spend_kes_millions": round(float(tot.spend_kes) / 1e6, 1),
        "cost_per_account_kes": round(float(tot.spend_kes / tot.expected_accounts), 0),
        "profit_kes_millions": round(float(tot.profit_kes) / 1e6, 1),
    }
    # Same budget, untargeted: everyone reached by agent in random order
    agent = config.CHANNELS["Agent visit"]
    rand_rate = agent["factor"] * np.average(prospects["score"], weights=prospects["weight"])
    results["plan"]["random_agent_cost_per_account_kes"] = round(agent["cost"] / rand_rate, 0)
    women = prospects["sex"] == "Female"
    contact = (plan_rows["channel"] != acq.NO_CONTACT).to_numpy()
    results["plan"]["women_share"] = {"prospects": round(wshare(women, prospects["weight"]), 3),
                                      "contacted": round(wshare(women[contact], prospects["weight"][contact]), 3)}

    by_county = (plan_rows.assign(county=prospects["county"], w=prospects["weight"])
                 .query("channel != @acq.NO_CONTACT")
                 .groupby("county").apply(lambda d: pd.Series({
                     "contacted": d.w.sum(), "expected_accounts": (d.expected_accounts * d.w).sum(),
                     "spend": (d.cost * d.w).sum()}), include_groups=False))
    by_county["cost_per_account_kes"] = by_county["spend"] / by_county["expected_accounts"]
    plots.county_priority(by_county)
    results["top_counties"] = (by_county.sort_values("expected_accounts", ascending=False).head(10)
                               [["expected_accounts", "cost_per_account_kes"]].round(0).to_dict(orient="index"))

    # Pilot: randomised hold-out per channel. Sized to detect half the assumed uplift, so the
    # test still gives a clear answer if the conversion factors turn out to be optimistic.
    results["pilot"] = {}
    for name in config.CHANNELS:
        sel = (plan_rows["channel"] == name).to_numpy()
        rate = float(np.average(plan_rows.loc[sel, "expected_accounts"], weights=prospects.loc[sel, "weight"]))
        half = config.ORGANIC_MONTHLY_OPENING + (rate - config.ORGANIC_MONTHLY_OPENING) / 2
        results["pilot"][name] = {"expected_conversion": round(rate, 4),
                                  "holdout_conversion_assumed": config.ORGANIC_MONTHLY_OPENING,
                                  "prospects_per_arm_full_uplift": acq.pilot_sample_size(rate),
                                  "prospects_per_arm_half_uplift": acq.pilot_sample_size(half)}

    # Step 7b: drivers
    import shap
    sv = shap.TreeExplainer(lgbm).shap_values(X_te)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=[PRETTY.get(c, c) for c in X_te.columns])
    plots.drivers(imp)
    results["top_drivers"] = imp.sort_values(ascending=False).head(8).round(3).to_dict()

    # Step 8: save for the app
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "levels": features.category_levels(X_tr), "columns": list(X_tr.columns)},
                config.MODEL_DIR / "acquisition_model.joblib")
    prospects.drop(columns="sex").round({"score": 4, "weight": 1}).to_csv(config.MODEL_DIR / "prospect_scores.csv", index=False)
    config.METRICS_FILE.write_text(json.dumps(results, indent=2, default=float))
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=float))
