"""Phase 1 end-to-end run: simulate → features → train → decide → fraud P&L → report.

    python -m fraudplatform.pipeline --out docs/results

Writes results.json, charts (PNG) and a sample of scored decisions to --out.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import model as M  # noqa: E402
from . import policy as P  # noqa: E402
from .features import build_features, feature_columns  # noqa: E402
from .report import render  # noqa: E402
from .simulator import SimConfig, generate  # noqa: E402

# Validated categorical slots (light surface) + neutral for baselines.
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTE, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def run(out: Path, params_path: Path, sim: SimConfig, split_cfg: M.SplitConfig) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prm = P.load_params(params_path)

    tx = generate(sim)
    df = build_features(tx)
    train, valid, test = M.split(df, split_cfg)

    # Two models: issuer features only, and issuer features + the (synthetic) network score.
    results_models = {}
    models = {}
    for name, with_net in [("issuer_features", False), ("with_network_score", True)]:
        cols = feature_columns(with_net)
        mdl = M.train_model(train, valid, cols, seed=sim.seed)
        cal = M.PlattCalibrator().fit(mdl.predict_proba(valid[cols])[:, 1], valid["label_known"].to_numpy())
        score = cal.predict(mdl.predict_proba(test[cols])[:, 1])
        results_models[name] = {
            "best_iteration": int(mdl.best_iteration_ or mdl.n_estimators),
            **M.evaluate(test["is_fraud"].to_numpy(), test["amount"].to_numpy(), score),
        }
        models[name] = (mdl, cols, score)

    champion, cols, p = models["with_network_score"]
    y = test["is_fraud"].to_numpy()
    amt = test["amount"].to_numpy()
    cp = test["card_present"].to_numpy()

    # Policies compared on the same test window.
    policies = {
        "approve_all": np.full(len(test), P.APPROVE),
        "rules_only": P.rules_policy(test),
        "fixed_cutoff": P.cutoff_policy(p, prm["fixed_cutoff"]),
        "ev_approve_decline": P.ev_policy(p, amt, cp, prm, allow_step_up=False),
        "ev_with_step_up": P.ev_policy(p, amt, cp, prm, allow_step_up=True),
    }
    pnl = {k: P.outcome_pnl(a, y, amt, cp, prm) for k, a in policies.items()}

    # Profit curve: net P&L of a fixed cutoff, swept.
    cutoffs = np.round(np.concatenate([np.linspace(0.005, 0.1, 20), np.linspace(0.12, 0.95, 42)]), 4)
    curve = [{"cutoff": float(c), "net_pnl": P.outcome_pnl(P.cutoff_policy(p, c), y, amt, cp, prm)["net_pnl"]}
             for c in cutoffs]
    best_fixed = max(curve, key=lambda r: r["net_pnl"])

    # Sensitivity: re-decide and re-score the EV policy with each parameter at 50% and 150%.
    base_net = pnl["ev_with_step_up"]["net_pnl"]
    sens = []
    for k in ["interchange_rate", "loss_given_fraud", "false_decline_churn_prob", "customer_lifetime_margin",
              "stepup_cost", "cnp_catch_rate", "cnp_abandonment_rate"]:
        row = {"parameter": k, "base": prm[k]}
        for label, mult in [("low", 0.5), ("high", 1.5)]:
            shares = {"loss_given_fraud", "false_decline_churn_prob", "cnp_catch_rate", "cnp_abandonment_rate"}
            q = {**prm, k: min(prm[k] * mult, 1.0) if k in shares else prm[k] * mult}
            acts = P.ev_policy(p, amt, cp, q)
            r = P.outcome_pnl(acts, y, amt, cp, q)
            r_fixed = P.outcome_pnl(P.cutoff_policy(p, prm["fixed_cutoff"]), y, amt, cp, q)
            row[f"{label}_value"] = q[k]
            row[f"{label}_ev_uplift_vs_fixed"] = r["net_pnl"] - r_fixed["net_pnl"]
        sens.append(row)

    # Recall by attack type for the champion EV policy.
    ev_actions = policies["ev_with_step_up"]
    by_scenario = []
    for s, g in test[test["is_fraud"]].groupby("scenario"):
        acted = np.isin(ev_actions[test.index.get_indexer(g.index)], [P.STEP_UP, P.DECLINE])
        by_scenario.append({"scenario": s, "fraud_txns": int(len(g)), "stopped_or_challenged": float(acted.mean()),
                            "fraud_dollars": float(g["amount"].sum())})

    # Sample decisions with Mastercard response codes and reason codes.
    test_out = test.assign(score=p, action=ev_actions, de39=P.de39(ev_actions, cp))
    flagged = test_out[test_out["action"] != P.APPROVE]
    sample = pd.concat([
        flagged[flagged["is_fraud"]].sample(min(6, int(flagged["is_fraud"].sum())), random_state=1),
        flagged[~flagged["is_fraud"]].sample(min(4, int((~flagged["is_fraud"]).sum())), random_state=1),
    ])
    sample_codes = M.reason_codes(champion, sample[cols])
    samples = [{
        "ts": str(r.ts), "mcc": str(r.mcc), "amount": float(r.amount), "pos_entry": str(r.pos_entry),
        "score": round(float(r.score), 4), "action": r.action, "de39": r.de39,
        "actually_fraud": bool(r.is_fraud), "scenario": r.scenario, "reasons": codes,
    } for r, codes in zip(sample.itertuples(), sample_codes)]

    day = (df["ts"] - df["ts"].min()).dt.days
    cutoff_ts = df["ts"].min() + pd.Timedelta(days=split_cfg.label_cutoff_day)
    train_fraud = train["is_fraud"].sum() + valid["is_fraud"].sum()
    train_known = train["label_known"].sum() + valid["label_known"].sum()

    results = {
        "generated_in_seconds": None,
        "data": {
            "transactions": int(len(df)),
            "cards": sim.n_cards,
            "days": sim.days,
            "fraud_txns": int(df["is_fraud"].sum()),
            "fraud_rate_txn": float(df["is_fraud"].mean()),
            "fraud_bps_of_sales": float(df.loc[df["is_fraud"], "amount"].sum() / df["amount"].sum() * 1e4),
            "scenarios": df.loc[df["is_fraud"], "scenario"].value_counts().to_dict(),
            "split_days": {"history_only": [0, split_cfg.history_days], "train": [split_cfg.history_days, split_cfg.train_end_day], "early_stop_and_calibration": [split_cfg.train_end_day, split_cfg.valid_end_day],
                           "test": [split_cfg.test_start_day, int(day.max()) + 1]},
            "label_cutoff": str(cutoff_ts.date()),
            "training_fraud_labels_known_at_cutoff": float(train_known / max(1, train_fraud)),
            "test_transactions": int(len(test)),
            "test_fraud_txns": int(y.sum()),
        },
        "params": prm,
        "models": results_models,
        "calibration": M.calibration_table(y, p),
        "feature_importance": M.importance(champion, cols),
        "policies": pnl,
        "profit_curve": curve,
        "best_fixed_cutoff_in_hindsight": best_fixed,
        "sensitivity": sens,
        "by_scenario": by_scenario,
        "sample_decisions": samples,
        "decision_mix_ev": {k: int(v) for k, v in pd.Series(P.de39(ev_actions, cp)).value_counts().items()},
    }
    results["generated_in_seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    _charts(out, results, base_net)
    (out.parent / "RESULTS.md").write_text(render(results))
    return results


def _charts(out: Path, r: dict, base_net: float) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTE})

    # 1. Profit curve vs EV policy.
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    xs = [c["cutoff"] for c in r["profit_curve"]]
    ys = [c["net_pnl"] / 1e3 for c in r["profit_curve"]]
    ax.plot(xs, ys, color=BLUE, linewidth=2)
    ax.axhline(base_net / 1e3, color=ORANGE, linewidth=2)
    ax.text(0.95, base_net / 1e3, "  Expected-value policy\n  (approve / step-up / decline)", color=INK, fontsize=9,
            va="bottom", ha="right")
    b = r["best_fixed_cutoff_in_hindsight"]
    ax.scatter([b["cutoff"]], [b["net_pnl"] / 1e3], color=BLUE, s=36, zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"Best fixed cutoff, picked in hindsight ({b['cutoff']:g})", (b["cutoff"], b["net_pnl"] / 1e3),
                xytext=(0, -26), textcoords="offset points", fontsize=9, color=INK, ha="left")
    i = xs.index(min(xs, key=lambda v: abs(v - 0.3)))
    ax.annotate("Model with a fixed score cutoff", (xs[i], ys[i]), xytext=(-12, -4), textcoords="offset points",
                fontsize=9, color=INK, ha="right", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("Decline if fraud score ≥ cutoff (log scale)")
    ax.set_ylabel("Net P&L on test window ($ thousands)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "profit_curve.png")
    plt.close(fig)

    # 2. Policy comparison: net P&L change versus approving everything.
    names = {"rules_only": "Rules only", "fixed_cutoff": "Model, fixed cutoff 0.5",
             "ev_approve_decline": "Model, EV approve/decline", "ev_with_step_up": "Model, EV with step-up"}
    keys = list(names)
    base = r["policies"]["approve_all"]["net_pnl"]
    vals = [(r["policies"][k]["net_pnl"] - base) / 1e3 for k in keys]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    colors = [GRAY, BLUE, BLUE, ORANGE]
    bars = ax.barh([names[k] for k in keys][::-1], vals[::-1], color=colors[::-1], height=0.6)
    for bar, v in zip(bars, vals[::-1]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f"  {'+' if v >= 0 else '−'}${abs(v):,.0f}k  " , va="center", fontsize=9, color=INK,
                ha="left" if v >= 0 else "right")
    ax.axvline(0, color=MUTE, linewidth=1)
    ax.set_xlabel("Change in net P&L vs approving everything, test window ($ thousands)")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    span = max(abs(v) for v in vals)
    ax.set_xlim(min(0, min(vals)) - span * 0.35, max(vals) + span * 0.3)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out / "policy_comparison.png")
    plt.close(fig)

    # 3. Feature importance (top 10).
    fi = r["feature_importance"][:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    ax.barh([f["label"] for f in fi], [f["gain_share"] * 100 for f in fi], color=BLUE, height=0.6)
    ax.set_xlabel("Share of model gain (%)")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png")
    plt.close(fig)

    # 4. Catch rate by attack type.
    sc = sorted(r["by_scenario"], key=lambda s: s["stopped_or_challenged"])
    pretty = {"card_testing": "Card testing", "account_takeover": "Account takeover",
              "counterfeit_cp": "Counterfeit card-present", "one_off_cnp": "One-off online fraud"}
    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=150)
    bars = ax.barh([pretty.get(s["scenario"], s["scenario"]) for s in sc],
                   [s["stopped_or_challenged"] * 100 for s in sc], color=AQUA, height=0.6)
    for bar, s in zip(bars, sc):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f"  {s['stopped_or_challenged']:.0%} of {s['fraud_txns']} txns", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Fraud transactions declined or stepped up by the EV policy (%)")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "catch_by_attack.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/results", type=Path)
    ap.add_argument("--params", default="config/business_params.yaml", type=Path)
    ap.add_argument("--cards", type=int, default=SimConfig.n_cards)
    ap.add_argument("--days", type=int, default=SimConfig.days)
    ap.add_argument("--seed", type=int, default=SimConfig.seed)
    a = ap.parse_args(argv)
    r = run(a.out, a.params, SimConfig(n_cards=a.cards, days=a.days, seed=a.seed), M.SplitConfig())
    ev, fixed = r["policies"]["ev_with_step_up"], r["policies"]["fixed_cutoff"]
    print(json.dumps({
        "roc_auc": r["models"]["with_network_score"]["roc_auc"],
        "pr_auc": r["models"]["with_network_score"]["pr_auc"],
        "ev_net_pnl": ev["net_pnl"], "fixed_net_pnl": fixed["net_pnl"],
        "seconds": r["generated_in_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
