"""Point-in-time fraud features.

Every feature for a transaction uses only that card's *earlier* transactions, exactly
what an online feature store (Redis) would hold at authorization time. That keeps
training and serving consistent and avoids look-ahead leakage.

The windows are computed with a vectorised sorted-key trick: sort by (card, time),
build a single monotonic key, and count prior rows in a window with searchsorted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {"10m": 600, "1h": 3_600, "24h": 86_400}
SMALL_AMOUNT = 5.0

CATEGORICAL = ["mcc", "pos_entry"]

# Plain-English names, used for reason codes and charts.
FEATURE_LABELS = {
    "amount": "Transaction amount",
    "log_amount": "Transaction amount (log)",
    "hour": "Hour of day",
    "card_present": "Card present",
    "device_new": "New device (card-not-present)",
    "cross_border": "Cross-border",
    "mcc": "Merchant category",
    "pos_entry": "POS entry mode",
    "n_txn_10m": "Card transactions, last 10 min",
    "n_txn_1h": "Card transactions, last hour",
    "n_txn_24h": "Card transactions, last 24 h",
    "amt_sum_1h": "Card spend, last hour",
    "amt_sum_24h": "Card spend, last 24 h",
    "n_small_1h": "Tiny (<$5) transactions, last hour",
    "secs_since_last": "Seconds since card's last transaction",
    "amt_vs_card_avg": "Amount vs card's average",
    "card_history_len": "Card's prior transaction count",
    "new_merchant": "First time at this merchant",
    "new_mcc": "First time in this merchant category",
    "network_score": "Network fraud score (synthetic)",
}


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Return `tx` (sorted by time) with feature columns added."""
    df = tx.sort_values(["card_id", "ts", "txn_id"], kind="stable").reset_index(drop=True)
    secs = (df["ts"] - df["ts"].min()).dt.total_seconds().to_numpy().astype(np.int64)
    card = df["card_id"].to_numpy().astype(np.int64)
    span = int(secs.max()) + 10 * max(WINDOWS.values())
    key = card * span + secs  # monotonic because sorted by (card, ts)
    idx = np.arange(len(df))

    amount = df["amount"].to_numpy()
    small = (amount < SMALL_AMOUNT).astype(float)
    cs_amt = np.concatenate([[0.0], np.cumsum(amount)])
    cs_small = np.concatenate([[0.0], np.cumsum(small)])

    for name, w in WINDOWS.items():
        left = np.searchsorted(key, key - w, side="left")
        df[f"n_txn_{name}"] = idx - left
        if name in ("1h", "24h"):
            df[f"amt_sum_{name}"] = cs_amt[idx] - cs_amt[left]
        if name == "1h":
            df["n_small_1h"] = cs_small[idx] - cs_small[left]

    g = df.groupby("card_id", sort=False)
    first_row = g.cumcount().to_numpy()
    df["card_history_len"] = first_row
    prev_secs = np.r_[0, secs[:-1]]
    df["secs_since_last"] = np.where(first_row == 0, np.nan, secs - prev_secs)

    prior_sum = cs_amt[idx] - cs_amt[idx - first_row]
    with np.errstate(divide="ignore", invalid="ignore"):
        prior_avg = np.where(first_row > 0, prior_sum / np.maximum(first_row, 1), np.nan)
    df["amt_vs_card_avg"] = amount / prior_avg

    df["new_merchant"] = ~df.duplicated(["card_id", "merchant_id"])
    df["new_mcc"] = ~df.duplicated(["card_id", "mcc"])

    df["log_amount"] = np.log1p(amount)
    df["hour"] = df["ts"].dt.hour
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    for c in ["card_present", "device_new", "cross_border", "new_merchant", "new_mcc"]:
        df[c] = df[c].astype(int)

    return df.sort_values(["ts", "txn_id"], kind="stable").reset_index(drop=True)


def feature_columns(with_network_score: bool = True) -> list[str]:
    cols = [
        "amount", "log_amount", "hour", "card_present", "device_new", "cross_border",
        "mcc", "pos_entry", "n_txn_10m", "n_txn_1h", "n_txn_24h", "amt_sum_1h",
        "amt_sum_24h", "n_small_1h", "secs_since_last", "amt_vs_card_avg",
        "new_merchant", "new_mcc",
    ]
    return cols + (["network_score"] if with_network_score else [])
