# Simulator

Plays the merchant, acquirer and Mastercard network. Phase 1 code: [`src/fraudplatform/simulator.py`](../src/fraudplatform/simulator.py).

**Done (Phase 1):** synthetic `0100` authorization stream with a daily cycle, MCC mix, card-present vs card-not-present, POS entry mode, big online marketplaces, and four attack scenarios (card testing, account takeover, counterfeit card-present, one-off online fraud). Genuine look-alikes (in-app micro-purchase bursts, travel, big-ticket buys) keep it honest. Fraud gets delayed Mastercard chargebacks; some is never reported.

```bash
python -m fraudplatform.cli simulate --out data/authorizations.parquet
```

**Next (Phase 2–3):** stream to Kafka at a set speed, retry `65` soft declines with a simulated Identity Check result, emit `0120` Stand-In advices on issuer timeout, and replay public datasets.
