"""Fast tests on a small simulation: data contract, leakage safety, policy maths."""

import numpy as np
import pandas as pd
import pytest

from fraudplatform import policy as P
from fraudplatform.features import build_features, feature_columns
from fraudplatform.simulator import SimConfig, generate

PARAMS = "config/business_params.yaml"


@pytest.fixture(scope="module")
def small():
    tx = generate(SimConfig(n_cards=1_500, n_merchants=800, days=40, compromised_card_share=0.03, seed=1))
    return tx, build_features(tx)


def test_authorization_contract(small):
    tx, _ = small
    assert (tx["mti"] == "0100").all()
    assert tx["txn_id"].is_unique
    assert tx["ts"].is_monotonic_increasing
    assert (tx["amount"] > 0).all()
    assert set(tx["pos_entry"].unique()) <= {"chip", "contactless", "magstripe", "ecommerce"}
    # chargebacks only for fraud, always after the transaction
    cb = tx[tx["chargeback_ts"].notna()]
    assert cb["is_fraud"].all() and (cb["chargeback_ts"] > cb["ts"]).all()
    assert set(tx.loc[tx["is_fraud"], "scenario"]) <= {"card_testing", "account_takeover", "counterfeit_cp", "one_off_cnp"}


def test_features_use_only_prior_transactions(small):
    _, f = small
    card = f["card_id"].value_counts().index[0]
    g = f[f["card_id"] == card].sort_values(["ts", "txn_id"]).reset_index(drop=True)
    for i in [0, 5, len(g) // 2, len(g) - 1]:
        t = g.loc[i, "ts"]
        prior = g.iloc[:i]
        assert g.loc[i, "n_txn_1h"] == (prior["ts"] >= t - pd.Timedelta(hours=1)).sum()
        assert g.loc[i, "amt_sum_24h"] == pytest.approx(prior.loc[prior["ts"] >= t - pd.Timedelta(hours=24), "amount"].sum())
    assert g.loc[0, "new_merchant"] == 1 and np.isnan(g.loc[0, "secs_since_last"])


def test_feature_columns_exist(small):
    _, f = small
    for c in feature_columns(True):
        assert c in f.columns


def test_policy_extremes():
    prm = P.load_params(PARAMS)
    amt = np.array([5.0, 2_000.0, 2_000.0, 2_000.0])
    p = np.array([0.0001, 0.0001, 0.05, 0.99])
    cp = np.array([0, 0, 0, 0])
    acts = P.ev_policy(p, amt, cp, prm)
    assert acts[0] == P.APPROVE and acts[1] == P.APPROVE
    assert acts[2] == P.STEP_UP      # risky enough to challenge, not certain enough to decline
    assert acts[3] == P.DECLINE
    assert list(P.de39(acts, cp)) == ["00", "00", "65", "05"]
    assert P.de39(np.array([P.STEP_UP]), np.array([1]))[0] == "05+alert"


def test_ev_policy_never_worse_than_its_options_in_expectation():
    prm = P.load_params(PARAMS)
    rng = np.random.default_rng(0)
    p, amt, cp = rng.random(1_000) ** 4, rng.lognormal(4, 1, 1_000), rng.integers(0, 2, 1_000)
    ev = P.expected_values(p, amt, cp, prm)
    col = {P.APPROVE: 0, P.STEP_UP: 1, P.DECLINE: 2}
    chosen = ev[np.arange(1_000), [col[a] for a in P.ev_policy(p, amt, cp, prm)]]
    assert np.all(chosen >= ev.max(axis=1) - 1e-9)


def test_pnl_accounting():
    prm = P.load_params(PARAMS)
    y = np.array([True, False])
    amt = np.array([100.0, 100.0])
    cp = np.array([0, 0])
    approve_all = P.outcome_pnl(np.array([P.APPROVE, P.APPROVE]), y, amt, cp, prm)
    assert approve_all["net_fraud_loss"] == pytest.approx(100 * prm["loss_given_fraud"])
    assert approve_all["interchange_revenue"] == pytest.approx(100 * prm["interchange_rate"])
    decline_all = P.outcome_pnl(np.array([P.DECLINE, P.DECLINE]), y, amt, cp, prm)
    assert decline_all["false_declines"] == 1 and decline_all["net_fraud_loss"] == 0
