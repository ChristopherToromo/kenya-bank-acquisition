import numpy as np
import pandas as pd

from src import acquisition as acq
from src import config, features

CH = {"Digital": {"cost": 10, "factor": 0.05}, "Agent": {"cost": 150, "factor": 0.25}}


def test_break_even_score():
    assert acq.break_even_score("Agent", value=1500, channels=CH) == 150 / (0.25 * 1500)


def test_best_channel_picks_most_profitable_and_respects_digital_readiness():
    plan = acq.best_channel([0.05, 0.3, 0.3, 0.9], [True, True, False, True], value=1500, channels=CH)
    # 0.05: nothing pays; 0.3: only digital pays; 0.3 not digital-ready: agent loses money -> skip
    assert plan["channel"].tolist() == [acq.NO_CONTACT, "Digital", acq.NO_CONTACT, "Agent"]
    assert np.isclose(plan["expected_accounts"].iloc[3], 0.25 * 0.9)


def test_campaign_plan_scales_with_weights():
    t = acq.campaign_plan(acq.best_channel([0.9, 0.9], [False, False]), [100, 300])
    assert np.isclose(t.loc["Agent visit", "prospects"], 400)
    assert np.isclose(t.loc["Agent visit", "spend_kes"], 400 * config.CHANNELS["Agent visit"]["cost"])


def test_pilot_needs_more_people_for_smaller_uplift():
    assert acq.pilot_sample_size(0.02, 0.005) > acq.pilot_sample_size(0.10, 0.005) > 0
    assert acq.pilot_sample_size(0.004, 0.005) == -1


def test_digital_ready_rule():
    X = pd.DataFrame({"has_smartphone": [1, 1, 0, np.nan], "internet_frequency": ["Daily", "Monthly", "Daily", "Weekly"]})
    assert features.digital_ready(X).tolist() == [True, False, False, False]


def test_no_bank_products_in_features():
    banned = {"commercial_bank", "mobile_banking", "microfinance", "formal_digital_savings"}
    assert not banned & set(features.NUMERIC + features.CATEGORICAL)
