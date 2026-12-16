"""Synthetic Mastercard authorization stream with injected fraud attacks.

The simulator plays the merchants, acquirers and the Mastercard network. Each row is a
simplified `0100` authorization request as the issuer would receive it, plus the
ground-truth fraud flag and the date a chargeback would arrive (label latency).

Everything is synthetic. Distributions are hand-picked to look like card traffic in
shape (daily cycle, card-present vs card-not-present mix, merchant categories,
heavy-tailed amounts), not calibrated to any real portfolio.

Attack scenarios
----------------
card_testing    Bursts of tiny card-not-present (CNP) purchases at digital merchants,
                then a few large CNP purchases once the card is confirmed live.
account_takeover  Several high-value CNP purchases on a new device, often at night.
counterfeit_cp  Card-present burst with a cloned card (often magstripe), often abroad.
one_off_cnp     A single larger-than-usual CNP purchase on a new device.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Merchant category codes (ISO 18245) used in the simulation.
# columns: mcc, description, share of merchants, ecommerce share, log-amount offset
MCC_TABLE = [
    ("5411", "Grocery stores", 0.20, 0.05, 0.0),
    ("5541", "Service stations", 0.10, 0.00, -0.2),
    ("5812", "Restaurants", 0.18, 0.05, -0.3),
    ("5814", "Fast food", 0.10, 0.05, -1.0),
    ("5999", "Misc. retail / online marketplace", 0.12, 0.70, 0.2),
    ("5816", "Digital goods / games", 0.05, 1.00, -0.8),
    ("5732", "Electronics stores", 0.06, 0.45, 1.3),
    ("5944", "Jewelry stores", 0.02, 0.30, 1.6),
    ("4511", "Airlines", 0.03, 0.90, 1.8),
    ("5311", "Department stores", 0.08, 0.30, 0.6),
    ("4121", "Taxis / rideshare", 0.06, 0.80, -0.6),
]

HIGH_RISK_GOODS = ["5732", "5944", "4511", "5999"]
DIGITAL = ["5816", "5999"]


@dataclass
class SimConfig:
    n_cards: int = 25_000
    n_merchants: int = 6_000
    days: int = 150
    compromised_card_share: float = 0.012
    gamer_card_share: float = 0.04      # genuine bursts of tiny digital purchases (look like card testing)
    traveller_card_share: float = 0.06  # genuine cross-border trips (look like counterfeit use abroad)
    chargeback_report_rate: float = 0.92
    start: str = "2025-01-01"
    seed: int = 7


def _merchants(cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    mcc = np.array([m[0] for m in MCC_TABLE])
    share = np.array([m[2] for m in MCC_TABLE])
    share = share / share.sum()
    idx = rng.choice(len(MCC_TABLE), size=cfg.n_merchants, p=share)
    ecom_share = np.array([m[3] for m in MCC_TABLE])[idx]
    out = pd.DataFrame(
        {
            "merchant_id": np.arange(cfg.n_merchants),
            "mcc": mcc[idx],
            "is_ecommerce": rng.random(cfg.n_merchants) < ecom_share,
            "amount_offset": np.array([m[4] for m in MCC_TABLE])[idx],
        }
    )
    # The first 15 online marketplace merchants act as the "everyone shops here" giants.
    mkt = out[(out["mcc"] == "5999") & out["is_ecommerce"]]["merchant_id"].to_numpy()[:15]
    out.attrs["marketplaces"] = mkt
    return out


def _hour_of_day(n: int, rng: np.random.Generator) -> np.ndarray:
    """Genuine spend follows a daily cycle: quiet overnight, peaks at lunch and evening."""
    weights = np.array(
        [0.4, 0.25, 0.15, 0.1, 0.1, 0.3, 0.8, 1.5, 2.5, 3.0, 3.4, 3.8,
         4.6, 4.2, 3.6, 3.4, 3.6, 4.2, 4.8, 4.4, 3.6, 2.6, 1.6, 0.9]
    )
    return rng.choice(24, size=n, p=weights / weights.sum())


def _genuine(cfg: SimConfig, merchants: pd.DataFrame, rng: np.random.Generator):
    n = cfg.n_cards
    cards = pd.DataFrame(
        {
            "card_id": np.arange(n),
            "txn_per_day": rng.lognormal(np.log(0.9), 0.6, n).clip(0.05, 8),
            "amount_mu": rng.normal(np.log(38), 0.45, n),
            "cnp_pref": rng.beta(2, 5, n),
        }
    )
    counts = rng.poisson(cards["txn_per_day"].to_numpy() * cfg.days)
    card_id = np.repeat(cards["card_id"].to_numpy(), counts)
    total = len(card_id)

    day = rng.integers(0, cfg.days, total)
    seconds = day * 86_400 + _hour_of_day(total, rng) * 3_600 + rng.integers(0, 3_600, total)

    # Each card has a small set of regular merchants; most spend goes there.
    favourites = rng.integers(0, cfg.n_merchants, size=(n, 20))
    use_fav = rng.random(total) < 0.75
    merchant = np.where(
        use_fav,
        favourites[card_id, rng.integers(0, 20, total)],
        rng.integers(0, cfg.n_merchants, total),
    )
    # Card-not-present appetite: low-CNP cards re-draw online merchants half the time.
    m_ecom = merchants["is_ecommerce"].to_numpy()
    redraw = m_ecom[merchant] & (rng.random(total) > cards["cnp_pref"].to_numpy()[card_id] + 0.5)
    merchant = np.where(redraw, rng.integers(0, cfg.n_merchants, total), merchant)
    # A handful of big online marketplaces take a large share of everyone's spend.
    marketplaces = merchants.attrs["marketplaces"]
    to_mkt = rng.random(total) < 0.10
    merchant = np.where(to_mkt, rng.choice(marketplaces, total), merchant)

    m = merchants.iloc[merchant]
    amount = np.exp(
        cards["amount_mu"].to_numpy()[card_id] + m["amount_offset"].to_numpy() + rng.normal(0, 0.8, total)
    )
    cnp = m["is_ecommerce"].to_numpy()

    # Genuine big-ticket purchases (a laptop, a flight) that look like fraud on amount alone.
    big = np.isin(m["mcc"].to_numpy(), HIGH_RISK_GOODS) & (rng.random(total) < 0.05)
    amount = np.where(big, amount * rng.uniform(3, 10, total), amount)

    # Genuine travellers: every transaction during a 3-12 day trip is cross-border.
    cross_border = rng.random(total) < 0.01
    travellers = rng.random(n) < cfg.traveller_card_share
    trip_start = rng.integers(0, cfg.days, n) * 86_400
    trip_end = trip_start + rng.integers(3, 13, n) * 86_400
    on_trip = travellers[card_id] & (seconds >= trip_start[card_id]) & (seconds < trip_end[card_id])
    cross_border |= on_trip
    genuine = pd.DataFrame(
        {
            "card_id": card_id,
            "seconds": seconds,
            "merchant_id": merchant,
            "mcc": m["mcc"].to_numpy(),
            "amount": amount.round(2).clip(0.5, 25_000),
            "card_present": ~cnp,
            "device_new": cnp & (rng.random(total) < 0.08),
            "cross_border": cross_border,
            "is_fraud": False,
            "scenario": "genuine",
        }
    )

    # Genuine "gamers": occasional sessions of many tiny in-app purchases.
    digital = merchants.loc[merchants["mcc"] == "5816", "merchant_id"].to_numpy()
    gamers = np.flatnonzero(rng.random(n) < cfg.gamer_card_share)
    rows = []
    for c in gamers:
        for _ in range(rng.poisson(4)):
            t = int(rng.integers(0, cfg.days * 86_400 - 7_200))
            mid = int(rng.choice(digital))
            for _ in range(rng.integers(3, 10)):
                t += int(rng.integers(30, 900))
                rows.append((c, t, mid, "5816", round(float(rng.choice([0.99, 1.99, 2.99, 4.99])), 2),
                             False, bool(rng.random() < 0.05), False, False, "genuine"))
    if rows:
        extra = pd.DataFrame(rows, columns=genuine.columns)
        genuine = pd.concat([genuine, extra], ignore_index=True)
    return genuine, cards


def _attack(kind: str, card, t0: int, merchants_by_mcc, rng: np.random.Generator) -> list[dict]:
    rows = []

    def pick(mccs, marketplace_share=0.0):
        if rng.random() < marketplace_share:
            return int(rng.choice(merchants_by_mcc["_marketplaces"])), "5999"
        mcc = rng.choice(mccs)
        pool = merchants_by_mcc[mcc]
        return int(rng.choice(pool)), mcc

    typical = float(np.exp(card.amount_mu))
    if kind == "card_testing":
        t = t0
        for _ in range(rng.integers(3, 9)):
            t += int(rng.integers(20, 400))
            mid, mcc = pick(DIGITAL)
            rows.append(dict(seconds=t, merchant_id=mid, mcc=mcc, amount=round(rng.uniform(0.5, 5), 2),
                             card_present=False, device_new=rng.random() < 0.5, cross_border=rng.random() < 0.3))
        for _ in range(rng.integers(1, 4)):
            t += int(rng.integers(600, 7_200))
            mid, mcc = pick(HIGH_RISK_GOODS, marketplace_share=0.3)
            rows.append(dict(seconds=t, merchant_id=mid, mcc=mcc, amount=round(rng.uniform(150, 1_500), 2),
                             card_present=False, device_new=rng.random() < 0.5, cross_border=rng.random() < 0.3))
    elif kind == "account_takeover":
        t = t0 - (t0 % 86_400) + int(rng.choice([0, 1, 2, 3, 4, 22, 23, 14])) * 3_600
        for _ in range(rng.integers(2, 6)):
            t += int(rng.integers(300, 5_400))
            mid, mcc = pick(HIGH_RISK_GOODS, marketplace_share=0.4)
            rows.append(dict(seconds=t, merchant_id=mid, mcc=mcc,
                             amount=round(typical * rng.uniform(2, 12), 2),
                             card_present=False, device_new=rng.random() < 0.6, cross_border=rng.random() < 0.1))
    elif kind == "counterfeit_cp":
        t = t0
        for _ in range(rng.integers(2, 7)):
            t += int(rng.integers(300, 3_600))
            mid, mcc = pick(["5732", "5944", "5541", "5311"])
            rows.append(dict(seconds=t, merchant_id=mid, mcc=mcc, amount=round(rng.uniform(80, 2_000), 2),
                             card_present=True, device_new=False, cross_border=rng.random() < 0.5,
                             magstripe=rng.random() < 0.6))
    else:  # one_off_cnp
        mid, mcc = pick(HIGH_RISK_GOODS + ["5311"], marketplace_share=0.5)
        rows.append(dict(seconds=t0, merchant_id=mid, mcc=mcc, amount=round(typical * rng.uniform(1, 4), 2),
                         card_present=False, device_new=rng.random() < 0.3, cross_border=rng.random() < 0.1))
    for r in rows:
        r.update(card_id=int(card.card_id), is_fraud=True, scenario=kind)
    return rows


def _pos_entry(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """DE 22 POS entry mode, simplified to a label."""
    n = len(df)
    cp_mode = rng.choice(["chip", "contactless", "magstripe"], size=n, p=[0.66, 0.31, 0.03])
    pos = np.where(df["card_present"].to_numpy(), cp_mode, "ecommerce")
    if "magstripe" in df:
        pos = np.where(df["magstripe"].fillna(False).astype(bool).to_numpy(), "magstripe", pos)
    return pos


def _network_score(is_fraud: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Synthetic Mastercard-style network risk score (0-999): informative but noisy."""
    genuine = rng.beta(1.3, 9, len(is_fraud))
    fraud = rng.beta(2.0, 4.5, len(is_fraud))
    return np.round(np.where(is_fraud, fraud, genuine) * 999).astype(int)


def generate(cfg: SimConfig | None = None) -> pd.DataFrame:
    """Generate the authorization stream, sorted by time."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    merchants = _merchants(cfg, rng)
    genuine, cards = _genuine(cfg, merchants, rng)
    merchants_by_mcc = {m: g["merchant_id"].to_numpy() for m, g in merchants.groupby("mcc")}
    merchants_by_mcc["_marketplaces"] = merchants.attrs["marketplaces"]

    n_comp = int(cfg.n_cards * cfg.compromised_card_share)
    victims = cards.sample(n_comp, random_state=cfg.seed)
    kinds = rng.choice(
        ["card_testing", "account_takeover", "counterfeit_cp", "one_off_cnp"],
        size=n_comp, p=[0.35, 0.25, 0.15, 0.25],
    )
    fraud_rows = []
    for card, kind in zip(victims.itertuples(), kinds):
        t0 = int(rng.integers(86_400 * 3, 86_400 * (cfg.days - 1)))
        fraud_rows.extend(_attack(kind, card, t0, merchants_by_mcc, rng))
    fraud = pd.DataFrame(fraud_rows)

    df = pd.concat([genuine, fraud], ignore_index=True)
    df = df[df["seconds"] < cfg.days * 86_400]
    df["pos_entry"] = _pos_entry(df, rng)
    df = df.drop(columns=[c for c in ["magstripe"] if c in df])
    df["network_score"] = _network_score(df["is_fraud"].to_numpy(), rng)

    start = pd.Timestamp(cfg.start)
    df["ts"] = start + pd.to_timedelta(df["seconds"], unit="s")
    df = df.sort_values(["ts", "card_id"], kind="stable").reset_index(drop=True)

    # Label latency: fraud is only known when the cardholder disputes it and the
    # chargeback arrives. Some fraud is never reported.
    reported = df["is_fraud"] & (rng.random(len(df)) < cfg.chargeback_report_rate)
    delay_days = rng.lognormal(np.log(21), 0.6, len(df)).clip(2, 120)
    df["chargeback_ts"] = pd.NaT
    df.loc[reported, "chargeback_ts"] = df.loc[reported, "ts"] + pd.to_timedelta(delay_days[reported], unit="D")

    df.insert(0, "txn_id", np.arange(len(df)))
    df.insert(1, "mti", "0100")
    df["card_id"] = df["card_id"].astype(int)
    df["mcc"] = df["mcc"].astype(str)
    for c in ["card_present", "device_new", "cross_border", "is_fraud"]:
        df[c] = df[c].astype(bool)
    cols = ["txn_id", "mti", "ts", "card_id", "merchant_id", "mcc", "amount", "pos_entry",
            "card_present", "device_new", "cross_border", "network_score", "is_fraud",
            "scenario", "chargeback_ts"]
    return df[cols]
