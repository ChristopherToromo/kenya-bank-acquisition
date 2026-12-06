"""Bank account acquisition planner for Kenya (FinAccess 2024), Gradio version.

Run locally: python app/gradio_app.py
On Hugging Face Spaces this file is deployed as app.py (see .github/workflows/deploy-hf-space.yml).
"""
import sys
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src import acquisition as acq  # noqa: E402
from src import config, features  # noqa: E402

bundle = joblib.load(ROOT / "models" / "acquisition_model.joblib")
prospects = pd.read_csv(ROOT / "models" / "prospect_scores.csv")
model, levels = bundle["model"], bundle["levels"]
DIGITAL, AGENT = list(config.CHANNELS)
PRODUCT_LABELS = {
    "mobile_money": "Mobile money", "sacco": "SACCO", "chama": "Chama", "fuliza": "Fuliza",
    "hustler_fund": "Hustler Fund", "digital_app_loan": "Digital app loan", "nhif": "NHIF / SHA",
    "nssf": "NSSF", "private_pension": "Private pension",
}


def channels(d_cost, d_factor, a_cost, a_factor):
    return {DIGITAL: {"cost": d_cost, "factor": d_factor}, AGENT: {"cost": a_cost, "factor": a_factor}}


def score_prospect(county, area, age, household, education, marital, wealth, livelihood, literacy, phone,
                   internet, apps, smartphone, has_id, shock, products, value, d_cost, d_factor, a_cost, a_factor):
    row = {"county": county, "urban_rural": area, "age": age, "household_size": household, "education": education,
           "marital": marital, "wealth_quintile": wealth, "livelihood": livelihood, "financial_literacy": literacy,
           "phone_ownership": phone, "internet_frequency": internet, "app_skill": apps,
           "has_smartphone": int(smartphone), "has_id": int(has_id), "experienced_shock": int(shock)}
    chosen = {k for k, v in PRODUCT_LABELS.items() if v in (products or [])}
    for p in features.PRODUCTS:
        row[p] = int(p in chosen)
    row["products_held"] = len(chosen)
    X = features.align_categories(levels, pd.DataFrame([row]))[bundle["columns"]]
    score = float(model.predict_proba(X)[0])
    ready = bool(features.digital_ready(pd.DataFrame([row])).iloc[0])
    ev = acq.channel_values([score], [ready], value, channels(d_cost, d_factor, a_cost, a_factor)).iloc[0]
    table = pd.DataFrame({"Action": ev.index,
                          "Expected profit per contact (KES)": [round(v) if v != float("-inf") else "Not digitally ready"
                                                                for v in ev.values]})
    summary = f"### Look-alike score: {score:.0%}\n### Best action: {ev.idxmax()}"
    if not ready:
        summary += "\n\nDigital onboarding needs a smartphone and internet at least weekly."
    return summary, table


def national_plan(value, d_cost, d_factor, a_cost, a_factor):
    rows = acq.best_channel(prospects["score"], prospects["digital_ready"], value,
                            channels(d_cost, d_factor, a_cost, a_factor))
    plan = acq.campaign_plan(rows, prospects["weight"])
    go = plan.drop(index=acq.NO_CONTACT, errors="ignore")
    acc = go.expected_accounts.sum()
    summary = (f"### Contact {go.prospects.sum() / 1e6:.2f}M adults → about {acc / 1e3:,.0f}k new accounts"
               f" at KES {go.spend_kes.sum() / acc:,.0f} each" if acc else "### No prospect is worth contacting at these costs")
    table = pd.DataFrame({
        "Action": plan.index,
        "Adults (M)": (plan.prospects / 1e6).round(2),
        "Expected accounts": plan.expected_accounts.round(-2).astype(int),
        "Spend (KES M)": (plan.spend_kes / 1e6).round(1),
        "KES per account": plan.cost_per_account_kes.round(0),
        "Profit (KES M)": (plan.profit_kes / 1e6).round(1),
    })
    county = (rows.assign(county=prospects["county"], w=prospects["weight"])
              .loc[lambda d: d.channel != acq.NO_CONTACT]
              .groupby("county").apply(lambda d: (d.expected_accounts * d.w).sum(), include_groups=False)
              .sort_values(ascending=False).head(15).round(-2).astype(int)
              .rename("Expected accounts").rename_axis("County").reset_index())
    return summary, table, county


def dd(label, col, default):
    opts = levels[col]
    return gr.Dropdown(opts, value=default if default in opts else opts[0], label=label)


with gr.Blocks(title="Kenya bank acquisition planner") as demo:
    gr.Markdown("# Which unbanked Kenyans should a bank go after?\n"
                "16.7 million Kenyan adults have never had a bank account (FinAccess 2024). This tool scores how "
                "closely a prospect resembles current account holders, picks the cheapest channel that pays off, "
                "and sizes a national campaign.")
    with gr.Accordion("Campaign economics (KES)", open=False):
        with gr.Row():
            value = gr.Number(config.VALUE_PER_ACCOUNT_KES, label="First-year margin per new account")
        with gr.Row():
            d_cost = gr.Number(config.CHANNELS[DIGITAL]["cost"], label="Digital: cost per contact")
            d_factor = gr.Slider(0.01, 0.6, config.CHANNELS[DIGITAL]["factor"], step=0.01, label="Digital: conversion factor")
        with gr.Row():
            a_cost = gr.Number(config.CHANNELS[AGENT]["cost"], label="Agent: cost per contact")
            a_factor = gr.Slider(0.01, 0.6, config.CHANNELS[AGENT]["factor"], step=0.01, label="Agent: conversion factor")
    econ = [value, d_cost, d_factor, a_cost, a_factor]

    with gr.Tab("Score a prospect"):
        with gr.Row():
            county = dd("County", "county", "Nakuru")
            area = dd("Area", "urban_rural", "Urban")
        with gr.Row():
            age = gr.Slider(18, 90, 27, step=1, label="Age")
            household = gr.Slider(1, 15, 3, step=1, label="Household size")
        with gr.Row():
            education = dd("Education", "education", "Secondary")
            marital = dd("Marital status", "marital", "Single/Never Married")
        with gr.Row():
            wealth = dd("Wealth quintile", "wealth_quintile", "Fourth")
            livelihood = dd("Livelihood", "livelihood", "Own Business")
        with gr.Row():
            literacy = dd("Financial literacy (quiz)", "financial_literacy", "Two correct")
            phone = dd("Phone", "phone_ownership", "Own phone")
        with gr.Row():
            internet = dd("Internet use", "internet_frequency", "Daily")
            apps = dd("Using apps", "app_skill", "I can manage with ease")
        with gr.Row():
            smartphone = gr.Checkbox(True, label="Has a smartphone")
            has_id = gr.Checkbox(True, label="Has a national ID")
            shock = gr.Checkbox(False, label="Had a financial shock this year")
        products = gr.CheckboxGroup(list(PRODUCT_LABELS.values()), value=["Mobile money", "Fuliza", "Chama"],
                                    label="Non-bank products used")
        btn = gr.Button("Score prospect", variant="primary")
        out_md = gr.Markdown()
        out_tbl = gr.Dataframe(interactive=False)
        inputs = [county, area, age, household, education, marital, wealth, livelihood, literacy, phone,
                  internet, apps, smartphone, has_id, shock, products] + econ
        btn.click(score_prospect, inputs, [out_md, out_tbl])
        demo.load(score_prospect, inputs, [out_md, out_tbl])

    with gr.Tab("National plan"):
        plan_btn = gr.Button("Recalculate plan", variant="primary")
        plan_md = gr.Markdown()
        plan_tbl = gr.Dataframe(interactive=False)
        gr.Markdown("#### Top 15 counties by expected new accounts")
        county_tbl = gr.Dataframe(interactive=False)
        plan_btn.click(national_plan, econ, [plan_md, plan_tbl, county_tbl])
        demo.load(national_plan, econ, [plan_md, plan_tbl, county_tbl])

    gr.Markdown("Scores are out-of-fold and totals use FinAccess survey weights. Conversion factors are "
                "assumptions to be measured in a pilot. Data: FinAccess 2024 (CBK, KNBS, FSD Kenya).")

if __name__ == "__main__":
    demo.launch()
