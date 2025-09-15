.PHONY: help install test train calibrate validate backtest sweep simulate health live clean report

help:
	@echo "Tennis Blowout Detection - Production Pipeline"
	@echo "=============================================="
	@echo "make install    - Install dependencies"
	@echo "make test       - Run test suite"
	@echo "make train      - Train micro model"
	@echo "make calibrate  - Calibrate models"
	@echo "make validate   - Validate all models"
	@echo "make backtest   - Run backtest"
	@echo "make sweep      - Hyperparameter sweep"
	@echo "make simulate   - Run simulation"
	@echo "make health     - Health check"
	@echo "make live       - Start live trading"
	@echo "make report     - Generate calibration report"
	@echo "make clean      - Clean artifacts"

install:
	poetry install
	mkdir -p artifacts datasets reports logs

test:
	poetry run pytest tests/ -v --cov=src/tennis_sim

train:
	poetry run python scripts/ingest_points.py
	poetry run python scripts/build_features.py
	poetry run python scripts/train_micro_mcmc.py
	poetry run python scripts/calibrate_micro.py

validate:
	poetry run python scripts/validate_game_kernel.py
	poetry run python scripts/validate_set_dp.py

backtest:
	poetry run python scripts/backtest_strategy.py

sweep:
	poetry run python scripts/sweep_hyperparams.py

simulate:
	poetry run python scripts/strategy_simulate.py

health:
	poetry run python scripts/healthcheck.py

live:
	poetry run python scripts/strategy_live.py

report:
	@echo "Generating calibration report..."
	@mkdir -p reports
	poetry run python scripts/report_calibration.py --in reports/calibration_input.csv --outdir reports

clean:
	rm -rf artifacts/*.pt artifacts/*.pkl
	rm -rf reports/*.html reports/*.pdf reports/*.png
	rm -rf logs/*.log
