# Decision Policy: deciding on dollars, not scores

A fixed score cutoff ignores what is at stake. A $4 coffee and a $4,000 laptop with the same fraud probability should not get the same decision.

## Expected value of each action

For a transaction with amount `A` and calibrated fraud probability `p`:

| Action | Expected value |
|---|---|
| Approve | `(1 − p) × A × interchange_rate − p × A × loss_given_fraud` |
| Step-up | `(1 − p) × (1 − abandonment_rate) × A × interchange_rate − p × (1 − stepup_catch_rate) × A × loss_given_fraud − stepup_cost` |
| Decline | `− (1 − p) × false_decline_churn_prob × customer_lifetime_margin` |

The policy chooses the action with the highest expected value. Lost interchange on a false decline is not subtracted again: a decline earns none, so the gap to "approve" already contains it. Catch and abandonment rates differ by channel (Identity Check for card-not-present, app alert for card-present).

Implementation: [`src/fraudplatform/policy.py`](../src/fraudplatform/policy.py). Results: [`RESULTS.md`](RESULTS.md).

## How actions reach Mastercard

Approve → DE 39 `00`. Decline → `05`. Step-up on card-not-present → `65` soft decline, so the merchant retries with Mastercard Identity Check (EMV 3DS). Step-up on card-present → `05` plus an in-app "Was this you?" alert. Full mapping in `ARCHITECTURE.md`.

## Business parameters

All parameters live in [`config/business_params.yaml`](../config/business_params.yaml) (later: the controls service), so the business can tune them without code changes. **Current values are illustrative placeholders, not sourced figures.**

| Parameter | Meaning | Placeholder | Source |
|---|---|---|---|
| `interchange_rate` | Issuer revenue per dollar approved | 2.0% | TBD |
| `loss_given_fraud` | Share of fraud dollars the issuer finally absorbs | 90% | TBD |
| `cnp_catch_rate` / `cp_catch_rate` | Share of fraud stopped by Identity Check (3DS) / app alert | 85% / 80% | TBD |
| `cnp_abandonment_rate` / `cp_abandonment_rate` | Genuine customers who drop off at step-up | 8% / 25% | TBD |
| `stepup_cost` | Cost per step-up (OTP, push, servicing) | $0.10 | TBD |
| `false_decline_churn_prob` × `customer_lifetime_margin` | Expected customer value lost per false decline | 1% × $150 | TBD |

> Replace each with a cited public figure in `finance/README.md`. The sensitivity table in `RESULTS.md` shows `loss_given_fraud` matters most, so source it first.

## What the portfolio shows

- A profit curve comparing a fixed cutoff with the expected-value policy
- Approval rate, fraud loss in bps and false-decline cost under each policy
- Sensitivity of the decision to each business parameter
