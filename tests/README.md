# Tests

`make test` runs [`test_phase1.py`](test_phase1.py) in under a second: authorization data contract, point-in-time feature correctness (no look-ahead), expected-value policy maths, Mastercard DE 39 mapping and P&L accounting.

Later phases add contract tests between services, latency tests against the 50 ms p99 budget, and end-to-end attack-scenario tests.
