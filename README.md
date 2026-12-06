# Which unbanked Kenyans should a bank go after?

**16.7 million Kenyan adults (59%) have never had a bank or microfinance-bank account**, even though most use mobile money. This project builds a customer acquisition model on the **FinAccess 2024 household survey**. It tells a bank **who to approach, through which channel, and in which counties**, at a cost per new account below what that account earns.

**Result:** the model targets about **4.2 million prospects** (25% of the never-banked), using digital onboarding for cheaper leads and agent visits for strong ones. That is expected to bring **about 351,000 new accounts at about KES 935 each**. Sending agents to prospects in random order would cost **about KES 3,540 per account**, so targeting makes each account **74% cheaper**.

![National acquisition plan](reports/figures/06_campaign_plan.png)

---

## The end-to-end process

| Step | What was done | Where |
|---|---|---|
| 1. Business understanding | Acquisition framed as profit per prospect in KES, per channel (digital vs agent). | `src/config.py` |
| 2. Data acquisition | Official FinAccess 2024 public file, verified by SHA-256. 19,741 adults; account status from question C1_12. | `src/data.py` |
| 3. Exploratory analysis | Survey-weighted account status by wealth, area, age, digital readiness and county. | figures 01–02 |
| 4. Feature engineering | 24 features: demographics, wealth, phone and internet use, literacy, 9 non-bank products. Anything that is or sits on a bank account is excluded. Sex is kept out of the model. | `src/features.py` |
| 5. Modelling | Look-alike model: current holders vs never-banked, split by survey cluster. Logistic baseline → LightGBM → Platt calibration. | `src/models.py` |
| 6. Evaluation | ROC-AUC, gains, lift, plus an out-of-sample check on lapsed account holders the model never saw. | figures 03–04 |
| 7. Acquisition plan | Out-of-fold scores for every prospect; best channel by expected profit; national and county sizing with survey weights; pilot sample sizes. | `src/acquisition.py`, figures 05–07 |
| 8. Deployment | Gradio app on Hugging Face Spaces (plus a Streamlit version): score a prospect, change the economics, re-plan the country. | `app/`, `deploy/` |

Full walkthrough with outputs: **[notebooks/kenya_bank_acquisition.ipynb](notebooks/kenya_bank_acquisition.ipynb)**

---

## What the data shows

| Group (survey-weighted) | Has an account now | Lapsed | Never had one |
|---|---|---|---|
| Kenya, all adults (28.1M) | 28% | 13% | 59% |
| Richest fifth → poorest fifth | 51% → 7% | 14% → 7% | 35% → 86% |
| Urban → rural | 39% → 20% | 15% → 11% | 47% → 68% |
| Aged 18–24 | 18% | 3% | 79% |
| Smartphone + weekly internet → not | 44% → 15% | 13% → 12% | 43% → 73% |

Nairobi has the most never-banked adults (1.2 million), followed by Nakuru, Kiambu and Meru. The never-banked share is highest in the north: Wajir (91%), Mandera (90%), West Pokot (87%) and Turkana (83%).

## The model

| Test set (clusters never seen in training) | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression | 0.892 | 0.783 |
| **LightGBM, calibrated** | **0.899** | **0.794** |

The top 10% of scores hold 3.1 times the average share of account holders, and the top 20% contain 56% of them.

**Does it find people who will open an account, not just people who are rich?** Adults with a lapsed account once opened one, and they were never used in training. They score far above the never-banked (median score 0.24 vs 0.08, AUC 0.75).

![Lapsed check](reports/figures/04_lapsed_check.png)

The strongest signals are age, wealth, app skills, education, NHIF/SHA membership, internet use and county.

## From score to campaign

Each prospect gets the channel with the highest expected profit:

expected profit = conversion factor × look-alike score × KES 1,500 − cost per contact

| Channel | Cost per contact | Conversion factor | Pays off from score |
|---|---|---|---|
| Digital (SMS + app onboarding) | KES 10 | 5% | 0.13 (needs smartphone + weekly internet) |
| Agent visit | KES 150 | 25% | 0.40 |

| National plan | Adults | Expected accounts | KES per account |
|---|---|---|---|
| Digital | 2.1M | 29,700 | 720 |
| Agent visit | 2.0M | 321,700 | 955 |
| Don't contact | 12.5M | – | – |
| **Total contacted** | **4.2M** | **351,400** | **935** |

Expected first-year profit is about **KES 199 million**. Start in **Nairobi and Kiambu** (about 48,000 and 46,000 expected accounts), then Nakuru, Uasin Gishu, Meru and Kajiado.

Women are 58% of prospects and 54% of those contacted. Sex is not a model input; the gap comes from the wealth and digital-access gaps.

### Pilot before roll-out

Conversion factors are assumptions. A randomised pilot measures them: contact one group, hold another back. Sizes per arm (5% significance, 80% power, 0.5% organic opening) to detect half the assumed uplift:

- **Digital:** about 5,600 prospects per arm.
- **Agent:** about 80 prospects per arm. In practice, use a few hundred per arm so results can be read by county.

## Limits

- A look-alike score shows how much a prospect resembles current holders. It is not a measured response to a campaign, which is why the pilot matters.
- FinAccess is a single cross-section, and the economics are illustrative. All of them can be changed in the app.
- Out-of-fold scores are used for national sizing so no respondent is scored by a model trained on their own cluster.

## Run it

```bash
pip install -r requirements.txt
# put 2024_Finaccess_Publicdata.dta in data/raw/ (see below)
python -m src.pipeline        # figures, model, reports/metrics.json
pytest -q
python app/gradio_app.py      # or: streamlit run app/streamlit_app.py
```

Both apps use only `models/acquisition_model.joblib` and `models/prospect_scores.csv`, so they deploy without the survey file.

- **Gradio (Hugging Face Spaces):** `python app/gradio_app.py` runs it locally. The workflow `.github/workflows/deploy-hf-space.yml` publishes it to a Hugging Face Space on every push to `main`. It needs one repository secret, `HF_TOKEN`, holding a Hugging Face access token with write permission.
- **Streamlit Community Cloud:** set the main file to `app/streamlit_app.py`.

## Getting the data

Download the **FinAccess 2024 household survey public dataset (Stata)** from the KNBS FinAccess portal: finaccess.knbs.or.ke → Reports and datasets. Save it as `data/raw/2024_Finaccess_Publicdata.dta`. The pipeline checks its SHA-256 against the official file.

## Project layout

```
src/        config, data, features, models, evaluation, acquisition economics, plots, pipeline
app/        Gradio and Streamlit planners
deploy/     Hugging Face Space config
notebooks/  executed 8-step notebook
models/     saved model and out-of-fold prospect scores
reports/    metrics.json and figures
tests/      pytest
```
