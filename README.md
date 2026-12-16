# Card Fraud Decision Platform

**A real-time card authorization and fraud decisioning platform, built in the open, that treats fraud as a P&L problem.** The platform plays the role of a card issuer on the **Mastercard** network.

Most fraud projects stop at a model and an AUC score. This one goes end to end: from the swipe, through a hybrid rules + ML decision in under 50 ms, to analyst queues, chargeback feedback, retraining, and the fraud-loss numbers a CFO actually reads.

> All data is public or synthetic. No employer data, rules, thresholds or designs are used.

---

## Architecture

```mermaid
flowchart LR
    SIM[Transaction simulator<br/>merchant / acquirer side<br/>public data + attack scenarios] -->|purchase| MC
    MC[Mastercard network<br/>ISO 8583 · 0100 auth request] -->|0100| GW
    MC -.->|issuer timeout| STIP[Mastercard Stand-In<br/>0120 advice to issuer]
    STIP -.->|reconcile| GW

    subgraph RT[Real-time path · target p99 < 50 ms]
        GW[Auth gateway<br/>Spring Boot<br/>open-to-buy check] -->|score request| DS
        DS[Decision service<br/>Drools rules + policy] -->|get features| FS[(Online feature store<br/>Redis)]
        DS -->|score| SC[Scoring service<br/>FastAPI · LightGBM · SHAP]
        CTL[Controls service<br/>kill switch · throttles · thresholds] -->|config| DS
    end

    DS -->|approve / step-up / decline| GW
    GW -->|0110 · DE 39: 00 / 65 / 05| MC
    GW -->|decision events| K{{Kafka / Redpanda<br/>auth.decisions}}
    K -->|stream features| FC[Feature computer] -->|update velocity| FS
    K -->|alerts ranked by expected loss| CM[Case management<br/>analyst queue]
    CM -->|confirmed fraud labels| LAKE
    SIM -->|chargebacks| LAKE
    K -->|raw events| LAKE[(Data lake<br/>MinIO / Parquet)]

    subgraph OFF[Offline loop]
        LAKE --> AF[Airflow DAGs<br/>features · train · evaluate]
        AF -->|register| MLF[MLflow registry<br/>champion / challenger]
    end
    MLF -->|promote model| SC

    subgraph OBS[Monitoring and finance]
        GRAF[Grafana<br/>latency · approval rate · drift PSI]
        PNL[Fraud P&L<br/>loss bps · false-decline cost · reserves · ROI]
    end
    K --> GRAF
    LAKE --> PNL
```

A full write-up of each component, the latency budget and the design choices is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Phase 1 results

One command (`make phase1`, about a minute) simulates 4 million Mastercard-style authorizations with injected attacks, builds point-in-time fraud features, trains LightGBM with realistic chargeback latency, and compares five decision policies in dollars on an untouched 30-day test window.

| Policy | Fraud loss (bps of sales) | Genuine customers declined | Net P&L vs approve-all |
|---|---|---|---|
| Rules only | 7.8 | 6,831 | −$102k |
| Model, fixed 0.5 cutoff | 6.5 | 5 | +$41k |
| **Model, expected-value approve / step-up / decline** | **1.8** | **30** (+1,024 asked to authenticate) | **+$68k** |

![Policy comparison](docs/results/policy_comparison.png)

Full write-up with calibration, attack-by-attack catch rates, reason codes, Mastercard response codes and a sensitivity table: [`docs/RESULTS.md`](docs/RESULTS.md). Synthetic data and placeholder business parameters: read the dollars as a comparison between policies, not a forecast.

## Why it matters to the business

| Business question | Where it's answered |
|---|---|
| How much fraud are we losing, in basis points of sales? | `finance/` fraud P&L model |
| What does a false decline cost us in lost interchange and customers? | `docs/DECISION_POLICY.md` |
| Should we approve, step up or decline this transaction? | Expected-value decision policy in `services/decision-service` |
| How fast can we shut down a fraud attack? | Kill switch and throttles in `services/controls-service` |
| Is the new model worth the investment? | NPV / payback model in `finance/` |
| Can we trust the model, and is it drifting? | `docs/MODEL_CARD.md`, Grafana drift panels |

## Repository layout

```
.
├── src/fraudplatform/      # Phase 1, working: simulator, features, model, decision policy, fraud P&L, report
├── config/                 # Business parameters for the decision policy (placeholders until sourced)
├── services/
│   ├── auth-gateway/       # Java · Spring Boot: receives auths, open-to-buy check, returns decision
│   ├── decision-service/   # Java · Drools: hard rules + expected-value decision policy
│   ├── scoring-service/    # Python · FastAPI: LightGBM score + SHAP reason codes
│   ├── feature-service/    # Python: Kafka consumer computing velocity features into Redis
│   └── controls-service/   # Kill switch, throttles, thresholds, feature flags
├── simulator/              # Replays public datasets; injects card-testing, ATO and burst attacks; generates chargebacks
├── ml/                     # Feature engineering, training, evaluation, explainability
├── pipelines/airflow/      # DAGs: feature build → train → evaluate → register → champion/challenger
├── finance/                # Fraud P&L, false-decline economics, reserves, model NPV
├── monitoring/             # Prometheus config and Grafana dashboards
├── docs/                   # Architecture, decision policy, results, business case, model card, ADRs, landing page
├── data/                   # Download instructions only (data itself is git-ignored)
├── tests/                  # Contract, latency and end-to-end tests
├── docker-compose.yml      # One command to run the whole stack locally
└── Makefile
```

## Quick start

```bash
make install     # pip install -e ".[dev]"  (Python 3.10+)
make test        # data contract, leakage and policy tests
make phase1      # simulate → features → train → decide → fraud P&L → docs/RESULTS.md
```

Phase 2 adds the real-time services on top of the local stack (`make up`: Redpanda, Redis, MinIO, MLflow, Prometheus, Grafana).

## Roadmap

- [x] **Phase 1 – Foundations:** synthetic Mastercard simulator with attack scenarios, point-in-time features, LightGBM with label latency, expected-value policy, fraud P&L ([results](docs/RESULTS.md))
- [ ] **Phase 2 – Real-time decisioning:** auth gateway, Drools rules, scoring service, expected-value policy
- [ ] **Phase 3 – Defense controls:** kill switch, velocity throttles, attack scenarios
- [ ] **Phase 4 – Feedback loop:** case management queue, chargeback labels, Airflow retraining, champion/challenger
- [ ] **Phase 5 – Business layer:** fraud P&L dashboard, false-decline economics, model NPV, model card

## Datasets

Phase 1 runs on its own synthetic generator (`src/fraudplatform/simulator.py`), so the whole pipeline reproduces from a fixed seed with no downloads. Public benchmarks for later phases:

- [Sparkov synthetic credit card transactions](https://www.kaggle.com/datasets/kartik2112/fraud-detection): customer, merchant, location and time fields
- [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection): rich real-world-style features

## Author

**Rakesh Goswami**: 18+ years building card authorization, fraud and credit decisioning platforms. MBA candidate, University of Illinois Urbana-Champaign.

## License

MIT
