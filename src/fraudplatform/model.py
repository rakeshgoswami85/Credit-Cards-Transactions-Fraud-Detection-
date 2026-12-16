"""Time-based training and evaluation of the LightGBM fraud model.

Splits follow how a real issuer would work:

* skip a burn-in month so every card has history (a live issuer's cards do),
* train on the older window, early-stop and calibrate on the most recent slice of it,
* train only on labels that had arrived (chargebacks received) by the training
  cutoff, so late-reported fraud is missing, exactly as in production,
* leave a gap, then test on a later, untouched window scored against ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .features import FEATURE_LABELS, feature_columns


@dataclass
class SplitConfig:
    history_days: int = 30      # burn-in: builds card history for features, not used for training
    train_end_day: int = 75
    valid_end_day: int = 90     # early stopping + probability calibration
    label_cutoff_day: int = 120  # labels (chargebacks) received by this day are used for training
    test_start_day: int = 120


def split(df: pd.DataFrame, cfg: SplitConfig):
    day = (df["ts"] - df["ts"].min()).dt.days
    cutoff = df["ts"].min() + pd.Timedelta(days=cfg.label_cutoff_day)
    known = df["is_fraud"] & df["chargeback_ts"].notna() & (df["chargeback_ts"] <= cutoff)
    df = df.assign(label_known=known.astype(int))
    train = df[(day >= cfg.history_days) & (day < cfg.train_end_day)]
    valid = df[(day >= cfg.train_end_day) & (day < cfg.valid_end_day)]
    test = df[day >= cfg.test_start_day]
    return train, valid, test


def train_model(train: pd.DataFrame, valid: pd.DataFrame, cols: list[str], seed: int = 7) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=2_000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        verbose=-1,
    )
    import warnings

    warnings.filterwarnings("ignore", message=".*eval_set.*")
    model.fit(
        train[cols], train["label_known"],
        eval_set=[(valid[cols], valid["label_known"])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


class PlattCalibrator:
    """Maps raw model scores to calibrated probabilities (logistic on the log-odds).

    The expected-value policy multiplies probabilities by dollars, so it needs
    probabilities that mean what they say, not just a good ranking.
    """

    def fit(self, raw: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.lr = LogisticRegression(C=1e6).fit(_logit(raw)[:, None], y)
        return self

    def predict(self, raw: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(_logit(raw)[:, None])[:, 1]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def alert_budget_metrics(y: np.ndarray, amount: np.ndarray, score: np.ndarray, budget: float) -> dict:
    """Metrics when the top `budget` share of transactions (by score) are actioned."""
    k = max(1, int(round(len(score) * budget)))
    top = np.argsort(-score, kind="stable")[:k]
    flagged = np.zeros(len(score), dtype=bool)
    flagged[top] = True
    tp = int((flagged & y).sum())
    fp = int((flagged & ~y).sum())
    return {
        "alert_rate": budget,
        "alerts": k,
        "fraud_txn_recall": tp / max(1, int(y.sum())),
        "fraud_dollar_recall": float(amount[flagged & y].sum() / max(1e-9, amount[y].sum())),
        "precision": tp / k,
        "false_positives_per_fraud": fp / max(1, tp),
    }


def evaluate(y: np.ndarray, amount: np.ndarray, score: np.ndarray) -> dict:
    y = y.astype(bool)
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "at_0.1pct_alerts": alert_budget_metrics(y, amount, score, 0.001),
        "at_0.5pct_alerts": alert_budget_metrics(y, amount, score, 0.005),
    }


def calibration_table(y: np.ndarray, score: np.ndarray, bins: int = 10) -> list[dict]:
    """Predicted vs actual fraud rate in score-ranked buckets (top buckets are where decisions happen)."""
    edges = [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0001]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (score >= lo) & (score < hi)
        if m.sum():
            out.append({"bucket": f"{lo:g}-{min(hi, 1):g}", "n": int(m.sum()),
                        "mean_predicted": float(score[m].mean()), "actual_rate": float(y[m].mean())})
    return out


def importance(model: lgb.LGBMClassifier, cols: list[str]) -> list[dict]:
    gain = model.booster_.feature_importance(importance_type="gain")
    share = gain / gain.sum()
    order = np.argsort(-share)
    return [{"feature": cols[i], "label": FEATURE_LABELS.get(cols[i], cols[i]), "gain_share": float(share[i])}
            for i in order]


def reason_codes(model: lgb.LGBMClassifier, X: pd.DataFrame, top_n: int = 3) -> list[list[str]]:
    """Top contributing features per row (TreeSHAP via LightGBM pred_contrib), in plain English."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]  # last column is the bias term
    cols = list(X.columns)
    out = []
    for row_i, row in enumerate(contrib):
        idx = np.argsort(-row)[:top_n]
        codes = []
        for i in idx:
            if row[i] <= 0:
                continue
            val = X.iloc[row_i, i]
            if isinstance(val, (float, np.floating)):
                val = round(float(val), 2)
            codes.append(f"{FEATURE_LABELS.get(cols[i], cols[i])} = {val}")
        out.append(codes)
    return out


__all__ = ["SplitConfig", "PlattCalibrator", "split", "train_model", "evaluate", "calibration_table", "importance",
           "reason_codes", "feature_columns"]
