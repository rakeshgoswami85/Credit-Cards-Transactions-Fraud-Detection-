# ADR 0001: Hybrid rules + ML decisioning

**Status:** Accepted

**Context:** Pure ML is hard to audit and slow to react to a brand-new attack. Pure rules miss subtle patterns and create high false-decline rates.

**Decision:** Run Drools hard rules first, then an ML score, then an expected-value policy. Controls (kill switch, throttles) sit above both.

**Consequences:** Auditable hard controls, fast attack response without deploys, and ML-driven ranking. Cost: two systems to maintain and a clear ownership model for rules vs. models.
