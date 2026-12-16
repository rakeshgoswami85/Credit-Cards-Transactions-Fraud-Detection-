# Finance layer

**Done (Phase 1):** fraud P&L per decision policy in [`src/fraudplatform/policy.py`](../src/fraudplatform/policy.py): interchange earned, fraud loss (bps of approved sales), step-up cost, false-decline cost, net P&L, plus a sensitivity table. See [`docs/RESULTS.md`](../docs/RESULTS.md).

**Next (Phase 5):** reserves for pending claims, customer lifetime value model, model investment case (NPV, payback).

## Assumptions to source

Every value in [`config/business_params.yaml`](../config/business_params.yaml) is a placeholder today. Replace each with a public, cited figure here:

| Parameter | Placeholder | Public source | Value |
|---|---|---|---|
| `interchange_rate` | 2.0% | TBD | TBD |
| `loss_given_fraud` | 90% | TBD | TBD |
| `cnp_catch_rate` | 85% | TBD | TBD |
| `cnp_abandonment_rate` | 8% | TBD | TBD |
| `cp_catch_rate` / `cp_abandonment_rate` | 80% / 25% | TBD | TBD |
| `stepup_cost` | $0.10 | TBD | TBD |
| `false_decline_churn_prob` | 1% | TBD | TBD |
| `customer_lifetime_margin` | $150 | TBD | TBD |
