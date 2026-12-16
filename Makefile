.PHONY: install phase1 test up down data train simulate

install:   ## Install the Python package and test tools
	pip install -e ".[dev]"

phase1:    ## Simulate → features → train → decide → fraud P&L; writes docs/results and docs/RESULTS.md
	python -m fraudplatform.pipeline --out docs/results

test:      ## Fast tests (data contract, leakage, policy maths)
	pytest -q

up:        ## Start the local infrastructure (Phase 2+ services plug into this)
	docker compose up -d

down:      ## Stop everything
	docker compose down

data:      ## Optional: public datasets for later benchmarks (see data/README.md)
	@cat data/README.md

simulate:  ## Generate the synthetic Mastercard authorization stream only
	python -m fraudplatform.cli simulate --out data/authorizations.parquet
