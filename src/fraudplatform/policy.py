"""Decision policies and the fraud P&L they produce.

The expected-value (EV) policy picks, for each authorization, the action with the
highest expected dollar value given the fraud probability `p` and the amount `A`:

  approve  = (1-p)·A·ir                     − p·A·lgf
  step_up  = (1-p)·(1-abandon)·A·ir         − p·(1-catch)·A·lgf  − stepup_cost
  decline  = −(1-p)·churn·clv

Lost interchange on a false decline is not subtracted separately: a decline earns no
interchange, so the gap to "approve" already contains it.

Step-up depends on the channel (see docs/ARCHITECTURE.md):
  card-not-present → DE 39 "65" soft decline, merchant retries with Mastercard Identity Check
  card-present     → DE 39 "05" + "Was this you?" app alert, retry allowed once confirmed
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

APPROVE, STEP_UP, DECLINE = "approve", "step_up", "decline"


def load_params(path: str | Path) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f)
    p = {**raw["economics"], **raw["stepup"], **raw["baseline"]}
    return {k: float(v) for k, v in p.items()}


def _stepup_rates(card_present: np.ndarray, prm: dict):
    catch = np.where(card_present, prm["cp_catch_rate"], prm["cnp_catch_rate"])
    abandon = np.where(card_present, prm["cp_abandonment_rate"], prm["cnp_abandonment_rate"])
    return catch, abandon


def expected_values(p: np.ndarray, amount: np.ndarray, card_present: np.ndarray, prm: dict) -> np.ndarray:
    """Return an (n, 3) array of expected values for approve, step-up, decline."""
    ir, lgf = prm["interchange_rate"], prm["loss_given_fraud"]
    catch, abandon = _stepup_rates(card_present, prm)
    fd_cost = prm["false_decline_churn_prob"] * prm["customer_lifetime_margin"]
    ev_approve = (1 - p) * amount * ir - p * amount * lgf
    ev_step = (1 - p) * (1 - abandon) * amount * ir - p * (1 - catch) * amount * lgf - prm["stepup_cost"]
    ev_decline = -(1 - p) * fd_cost
    return np.column_stack([ev_approve, ev_step, ev_decline])


def ev_policy(p, amount, card_present, prm, allow_step_up: bool = True) -> np.ndarray:
    ev = expected_values(p, amount, card_present, prm)
    if not allow_step_up:
        ev[:, 1] = -np.inf
    return np.array([APPROVE, STEP_UP, DECLINE])[ev.argmax(axis=1)]


def cutoff_policy(p: np.ndarray, cutoff: float) -> np.ndarray:
    return np.where(p >= cutoff, DECLINE, APPROVE)


def rules_policy(df: pd.DataFrame) -> np.ndarray:
    """A deliberately simple, generic rule set (the 'before ML' baseline). Not any real issuer's rules."""
    cnp = df["card_present"].to_numpy() == 0
    hit = (
        (cnp & (df["n_small_1h"].to_numpy() >= 3))                                # card testing
        | (cnp & (df["device_new"].to_numpy() == 1) & (df["amount"].to_numpy() >= 500))
        | ((df["pos_entry"].astype(str).to_numpy() == "magstripe") & (df["cross_border"].to_numpy() == 1))
        | (cnp & (df["amt_vs_card_avg"].fillna(1).to_numpy() >= 10))
    )
    return np.where(hit, DECLINE, APPROVE)


def de39(action: np.ndarray, card_present: np.ndarray) -> np.ndarray:
    """Map platform actions to the Mastercard 0110 response code (DE 39)."""
    return np.select(
        [action == APPROVE, (action == STEP_UP) & (card_present == 0), action == STEP_UP],
        ["00", "65", "05+alert"],
        default="05",
    )


def outcome_pnl(action: np.ndarray, y: np.ndarray, amount: np.ndarray, card_present: np.ndarray, prm: dict) -> dict:
    """Realised (expected-outcome) P&L of a set of decisions against ground-truth labels."""
    y = y.astype(bool)
    ir, lgf = prm["interchange_rate"], prm["loss_given_fraud"]
    catch, abandon = _stepup_rates(card_present.astype(bool), prm)
    fd_cost = prm["false_decline_churn_prob"] * prm["customer_lifetime_margin"]
    a, s, d = action == APPROVE, action == STEP_UP, action == DECLINE
    good, bad = ~y, y

    interchange = (amount * ir * (a & good)).sum() + (amount * ir * (1 - abandon) * (s & good)).sum()
    fraud_passed = (amount * (a & bad)).sum() + (amount * (1 - catch) * (s & bad)).sum()
    fraud_loss = fraud_passed * lgf
    stepup_cost = prm["stepup_cost"] * s.sum()
    churn_cost = fd_cost * (d & good).sum()  # abandoned step-ups lose the sale, not the customer
    good_spend_lost = (amount * (d & good)).sum() + (amount * abandon * (s & good)).sum()
    approved_volume = (amount * a).sum() + (amount * (s & good) * (1 - abandon)).sum() + (amount * (s & bad) * (1 - catch)).sum()

    return {
        "transactions": int(len(action)),
        "approve_rate": float(a.mean()),
        "step_up_rate": float(s.mean()),
        "decline_rate": float(d.mean()),
        "fraud_txns_stopped_share": float(((d | s) & bad).sum() / max(1, bad.sum())),
        "fraud_dollars_total": float(amount[bad].sum()),
        "fraud_dollars_passed": float(fraud_passed),
        "fraud_loss_bps": float(fraud_passed / max(1e-9, approved_volume) * 1e4),
        "false_declines": int((d & good).sum()),
        "good_customers_challenged": int((s & good).sum()),
        "good_spend_lost": float(good_spend_lost),
        "interchange_revenue": float(interchange),
        "net_fraud_loss": float(fraud_loss),
        "step_up_cost": float(stepup_cost),
        "false_decline_cost": float(churn_cost),
        "net_pnl": float(interchange - fraud_loss - stepup_cost - churn_cost),
    }
