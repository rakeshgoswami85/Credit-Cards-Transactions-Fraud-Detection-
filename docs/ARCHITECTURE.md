# Architecture

## Design goals

1. **Decide in real time.** Every authorization gets a decision within a p99 budget of 50 ms.
2. **Rules and ML together.** Rules give hard, auditable controls (blocklists, regulatory limits). ML gives ranked risk. Neither alone is enough.
3. **Decide on dollars, not scores.** The final action comes from an expected-value policy, not a fixed score cutoff.
4. **Stop attacks in minutes.** Operators can throttle or kill a risky flow without a deployment.
5. **Close the loop.** Confirmed fraud and chargebacks flow back as labels so models keep up with fraudsters.
6. **Report in financial terms.** Every metric rolls up to loss basis points, false-decline cost and ROI.

## Network: Mastercard

The platform acts as the **issuer processor** on the Mastercard network. Merchants and acquirers are played by the simulator.

| Message | Direction | Meaning in this platform |
|---|---|---|
| `0100` Authorization request | Mastercard → auth gateway | A purchase to decide on |
| `0110` Authorization response | Auth gateway → Mastercard | The decision, carried in DE 39 |
| `0120` Authorization advice | Mastercard → auth gateway | Mastercard Stand-In decided for us (e.g. we timed out); reconcile and score after the fact |

Fields used (simplified JSON over the ISO 8583 layout): PAN token, amount and currency (DE 4/49), merchant category code (DE 18), POS entry mode (DE 22), merchant/acceptor ID and location (DE 42/43), POS data (DE 61), and a 3DS / Identity Check authentication indicator for card-not-present.

**Decision → DE 39 response code**

| Platform action | DE 39 | Notes |
|---|---|---|
| Approve | `00` | Approved |
| Step-up, card-not-present | `65` | Mastercard soft decline: authentication required. Merchant retries with Mastercard Identity Check (EMV 3DS). Required under PSD2 SCA in the EEA/UK; a policy choice elsewhere |
| Step-up, card-present | `05` + customer alert | Decline, push "Was this you?" to the cardholder's app, allow the retry once confirmed |
| Decline | `05` | Do not honor |
| Insufficient open-to-buy | `51` | Insufficient funds / over limit |

**Stand-In:** if the issuer does not answer in time, Mastercard Stand-In processing approves or declines on the issuer's behalf using issuer-set parameters. The platform consumes the `0120` advice, scores it retroactively, and reports Stand-In fraud losses separately: a real source of loss that most designs ignore.

**Network risk signal (optional):** Mastercard offers network-level fraud scoring to issuers. The simulator can attach a synthetic network score so the model can show how much a network signal adds on top of issuer features.

## Real-time path

| Step | Component | What it does | Latency budget |
|---|---|---|---|
| 1 | Auth gateway | Validates the request, checks open-to-buy against the ledger stub | 5 ms |
| 2 | Feature lookup | Reads velocity, profile and merchant-risk features from Redis | 5 ms |
| 3 | Rules (Drools) | Hard declines, blocklists, controls overrides | 5 ms |
| 4 | ML scoring | LightGBM probability + top SHAP reason codes | 15 ms |
| 5 | Decision policy | Expected-value choice: approve, step-up or decline | 2 ms |
| 6 | Response + event | Return decision, publish event to Kafka (async) | 3 ms |
| | **Headroom** | Network, serialization, retries | 15 ms |
| | **Total** | | **≤ 50 ms p99** |

**Fallback:** if scoring times out, the decision service falls back to rules only and tags the decision `degraded=true`. A fraud system must never block legitimate spend because a model is slow.

## Components

### Auth gateway (`services/auth-gateway`)
Java / Spring Boot. Accepts Mastercard `0100` authorization requests (simplified ISO 8583 as JSON), checks available credit (open-to-buy), calls the decision service synchronously, returns a `0110` with the DE 39 response code, handles `0120` Stand-In advices, and publishes every decision to `auth.decisions`.

### Decision service (`services/decision-service`)
Java with Drools. Runs in three stages:
1. **Hard rules:** blocklisted card/merchant/device, impossible travel, controls overrides.
2. **Score:** calls the scoring service.
3. **Policy:** picks the action with the highest expected value (see `DECISION_POLICY.md`).

Every decision records the rules fired, the model version, the score, and the reason codes, giving a full audit trail.

### Scoring service (`services/scoring-service`)
Python / FastAPI. Loads the champion model from MLflow, returns a fraud probability and the top three SHAP reason codes in plain English (e.g. "5 transactions in the last 10 minutes"). Optionally scores a challenger model in shadow mode.

### Feature service (`services/feature-service`)
Python Kafka consumer. Maintains online features in Redis:
- Transaction count and amount, card level, last 10 min / 1 h / 24 h
- Distance from the card's usual location
- Amount relative to the card's typical spend
- Merchant and merchant-category risk rates (lagged to avoid label leakage)
- New merchant / new device flags

The same feature definitions are reused offline so training and serving match.

### Controls service (`services/controls-service`)
Operator controls that take effect without a deployment:
- **Kill switch:** decline or step up an entire segment (merchant category, country, BIN range)
- **Throttles:** cap approval volume or dollars per segment per minute
- **Metric triggers:** automatically engage a throttle when decline rate or fraud-score mix spikes
- **Thresholds and feature flags:** tune the policy, enable challenger models

### Simulator (`simulator/`)
Replays the public dataset as a stream and injects attack scenarios:
- **Card testing:** bursts of small authorizations across many cards at one merchant
- **Account takeover:** behavior change followed by high-value purchases
- **Bust-out burst:** a spike in high-dollar fraud to exercise the kill switch

It also produces delayed chargebacks to imitate real label latency.

### Case management
Alerts are ranked by **expected loss** (probability × amount), not raw score, so analysts work the most valuable cases first within a fixed daily capacity. Analyst outcomes become labels.

## Offline loop

Airflow DAGs in `pipelines/airflow/dags`:
1. `build_features`: recompute training features from the lake
2. `train_model`: time-based split, LightGBM, hyperparameter search
3. `evaluate_model`: precision@capacity, dollars caught, false-decline rate, PSI against training
4. `register_and_compare`: register in MLflow, run champion vs. challenger, promote only if dollar-weighted performance improves

## Monitoring and finance

- **Operational (Grafana):** p50/p99 latency, throughput, approval / step-up / decline mix, degraded-mode rate, kill-switch activations
- **Model health:** score distribution, PSI drift by feature, precision@capacity over time
- **Financial:** gross fraud, recoveries, net fraud loss in bps of sales, false-decline cost, analyst cost, reserve for pending claims, model ROI

## Technology choices

| Need | Choice | Why |
|---|---|---|
| Event streaming | Redpanda (Kafka API) | Kafka-compatible, single binary, easy locally |
| Online features | Redis | Sub-millisecond reads |
| Rules | Drools | Industry-standard, auditable rules engine |
| Model | LightGBM | Strong on tabular fraud data, fast inference |
| Explainability | SHAP | Per-decision reason codes |
| Model registry | MLflow | Versioning and champion/challenger |
| Orchestration | Airflow | Standard for batch ML pipelines |
| Object storage | MinIO | S3-compatible lake running locally |
| Observability | Prometheus + Grafana | Standard metrics stack |
