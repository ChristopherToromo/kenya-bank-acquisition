"""Bank account acquisition planner for Kenya (FinAccess 2024).

Run: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import acquisition as acq  # noqa: E402
from src import config, features  # noqa: E402

st.set_page_config(page_title="Kenya bank acquisition planner", layout="centered")


@st.cache_resource
def load():
    return (joblib.load(config.MODEL_DIR / "acquisition_model.joblib"),
            pd.read_csv(config.MODEL_DIR / "prospect_scores.csv"))


bundle, prospects = load()
model, levels = bundle["model"], bundle["levels"]

st.title("Which unbanked Kenyans should a bank go after?")
st.write("16.7 million Kenyan adults have never had a bank account (FinAccess 2024). "
         "This tool scores how closely a prospect resembles current account holders, picks the "
         "cheapest channel that pays off, and sizes a national campaign.")

with st.sidebar:
    st.header("Campaign economics (KES)")
    value = st.number_input("First-year margin per new account", 100, 20_000, config.VALUE_PER_ACCOUNT_KES, step=100)
    channels = {}
    for name, c in config.CHANNELS.items():
        st.subheader(name)
        channels[name] = {
            "cost": st.number_input(f"Cost per contact: {name}", 1, 5_000, c["cost"], key=f"c{name}"),
            "factor": st.slider(f"Conversion factor: {name}", 0.01, 0.6, c["factor"], 0.01, key=f"f{name}",
                                help="Share of the look-alike score that becomes an account when contacted"),
        }

tab1, tab2 = st.tabs(["Score a prospect", "National plan"])

with tab1:
    def pick(col, default):
        opts = levels[col]
        return opts.index(default) if default in opts else 0

    c1, c2 = st.columns(2)
    row = {
        "county": c1.selectbox("County", levels["county"], index=pick("county", "Nakuru")),
        "urban_rural": c2.selectbox("Area", levels["urban_rural"], index=pick("urban_rural", "Urban")),
        "age": c1.number_input("Age", 18, 100, 27),
        "household_size": c2.number_input("Household size", 1, 20, 3),
        "education": c1.selectbox("Education", levels["education"], index=pick("education", "Secondary")),
        "marital": c2.selectbox("Marital status", levels["marital"], index=pick("marital", "Single/Never Married")),
        "wealth_quintile": c1.selectbox("Wealth quintile", levels["wealth_quintile"], index=pick("wealth_quintile", "Fourth")),
        "livelihood": c2.selectbox("Livelihood", levels["livelihood"], index=pick("livelihood", "Own Business")),
        "financial_literacy": c1.selectbox("Financial literacy (quiz)", levels["financial_literacy"], index=pick("financial_literacy", "Two correct")),
        "phone_ownership": c2.selectbox("Phone", levels["phone_ownership"], index=pick("phone_ownership", "Own phone")),
        "internet_frequency": c1.selectbox("Internet use", levels["internet_frequency"], index=pick("internet_frequency", "Daily")),
        "app_skill": c2.selectbox("Using apps", levels["app_skill"], index=pick("app_skill", "I can manage with ease")),
        "has_smartphone": int(c1.checkbox("Has a smartphone", True)),
        "has_id": int(c2.checkbox("Has a national ID", True)),
        "experienced_shock": int(c1.checkbox("Had a financial shock this year", False)),
    }
    st.caption("Non-bank products used")
    cols = st.columns(3)
    for i, p in enumerate(features.PRODUCTS):
        row[p] = int(cols[i % 3].checkbox(p.replace("_", " ").replace("nhif", "NHIF / SHA").replace("nssf", "NSSF").capitalize(),
                                          p in ("mobile_money", "fuliza", "chama"), key=p))
    row["products_held"] = sum(row[p] for p in features.PRODUCTS)

    X = features.align_categories(levels, pd.DataFrame([row]))[bundle["columns"]]
    score = float(model.predict_proba(X)[0])
    ready = bool(features.digital_ready(pd.DataFrame([row])).iloc[0])
    ev = acq.channel_values([score], [ready], value, channels).iloc[0]
    best = ev.idxmax()
    a, b = st.columns(2)
    a.metric("Look-alike score", f"{score:.0%}")
    b.metric("Best action", best)
    st.dataframe(pd.DataFrame({"Expected profit per contact (KES)": ev.replace(float("-inf"), None).round(0)}),
                 use_container_width=True)
    if not ready:
        st.caption("Not digitally ready (needs a smartphone and internet at least weekly), so digital onboarding is ruled out.")

with tab2:
    rows = acq.best_channel(prospects["score"], prospects["digital_ready"], value, channels)
    plan = acq.campaign_plan(rows, prospects["weight"])
    go = plan.drop(index=acq.NO_CONTACT, errors="ignore")
    m1, m2, m3 = st.columns(3)
    m1.metric("Adults to contact", f"{go.prospects.sum() / 1e6:.2f}M")
    m2.metric("Expected new accounts", f"{go.expected_accounts.sum() / 1e3:,.0f}k")
    acc = go.expected_accounts.sum()
    m3.metric("Cost per account", f"KES {go.spend_kes.sum() / acc:,.0f}" if acc else "n/a")
    show = plan.assign(prospects=lambda d: (d.prospects / 1e6).round(2),
                       expected_accounts=lambda d: d.expected_accounts.round(-2),
                       spend_kes=lambda d: (d.spend_kes / 1e6).round(1),
                       profit_kes=lambda d: (d.profit_kes / 1e6).round(1),
                       cost_per_account_kes=lambda d: d.cost_per_account_kes.round(0))
    show.columns = ["Adults (M)", "Expected accounts", "Spend (KES M)", "KES per account", "Profit (KES M)"]
    st.dataframe(show, use_container_width=True)
    county = (rows.assign(county=prospects["county"], w=prospects["weight"])
              .loc[lambda d: d.channel != acq.NO_CONTACT]
              .groupby("county").apply(lambda d: (d.expected_accounts * d.w).sum(), include_groups=False)
              .sort_values(ascending=False).head(15))
    st.subheader("Top counties by expected new accounts")
    st.dataframe(county.round(-2).astype(int).rename("Expected accounts").to_frame(), use_container_width=True)
    st.caption("Scores are out-of-fold, so no respondent is scored by a model trained on their own cluster. "
               "Totals use FinAccess survey weights. Conversion factors are assumptions to be measured in a pilot.")
