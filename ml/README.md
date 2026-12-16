# ML

Phase 1 code lives in the Python package, so the same feature definitions serve training now and the feature service later:

- [`src/fraudplatform/features.py`](../src/fraudplatform/features.py): point-in-time velocity, behaviour and channel features (vectorised; prior transactions only)
- [`src/fraudplatform/model.py`](../src/fraudplatform/model.py): time-based split with label latency, LightGBM, Platt calibration, alert-budget metrics, TreeSHAP reason codes

Run `make phase1`. Results: [`docs/RESULTS.md`](../docs/RESULTS.md). Model card: [`docs/MODEL_CARD.md`](../docs/MODEL_CARD.md).

Next: IEEE-CIS benchmark, MLflow registration, champion/challenger.
