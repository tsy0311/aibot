# AI Forex Bot

Modular AI-based Forex trading system for data ingestion, feature engineering, prediction, risk management, execution, and backtesting.

## Features

- Multi-model prediction stack (`XGBoost`, ensemble, adaptive learner)
- Advanced feature engineering for OHLCV time series
- Risk controls (position sizing, drawdown checks, exposure limits)
- Agent-based orchestration for prediction and execution flow
- Backtesting utilities and metrics reporting
- Scripted workflows for data download, backtest, and live run

## Project Structure

```text
config/      # Settings and YAML strategy configuration
src/
  data/      # Ingestion, features, database access
  models/    # XGBoost, ensemble, adaptive learner
  trading/   # Execution and risk manager
  agents/    # Prediction/risk orchestration
  utils/     # Logging, metrics, backtester
scripts/     # CLI entrypoints (download, backtest, live run)
tests/       # Unit tests for models/risk/execution
notebooks/   # Research and exploration notebooks
```

## Requirements

- Python `3.10` or `3.11` recommended
- `pip` and virtual environment tool (`venv`)
- Optional for infra services: Docker + Docker Compose

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate    # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

1. Copy `.env.example` to `.env`
2. Fill required broker/database credentials:
   - `BROKER_API_KEY`
   - `BROKER_ACCOUNT_ID`
   - `INFLUXDB_*`
   - `REDIS_*`
3. Review:
   - `config/settings.py` (runtime config class)
   - `config/trading_config.yaml` (strategy/risk/model config)

## Dataset

### Data source

- Primary source: broker API market candles (currently OANDA endpoints in `src/data/ingestion.py`)
- Data schema: timestamp, open, high, low, close, volume

### Where data is stored

- Local cache/output directory: `data/`
- Typical output format: parquet (`*.parquet`)

### Download data

```bash
python scripts/download_data.py --days 365 --timeframe 15m
```

Optional:

```bash
python scripts/download_data.py --symbols EUR/USD GBP/USD --days 730 --timeframe 1h
```

## Usage

### Run tests

```bash
python -m pytest -q
```

### Run backtest

```bash
python scripts/backtest.py
```

### Run live/paper workflow

```bash
python scripts/run_live.py
```

### Start infra services (optional)

```bash
docker compose up -d
```

InfluxDB (`8086`), Redis (`6379`) and Grafana (`3000`) are published on `127.0.0.1` only, so other machines cannot reach them. To use another host address, set `INFRA_BIND_HOST` in `.env` or the shell. Scripts run on the host then need the same address in `INFLUXDB_URL` and `REDIS_HOST`:

```bash
INFRA_BIND_HOST=192.168.1.10 docker compose up -d
```

`INFRA_BIND_HOST=0.0.0.0` publishes on all interfaces. Redis has no password in this setup, so only do this on a trusted network or behind a firewall.

## Known Issues / To Fix

1. `scripts/backtest.py` currently calls `Backtester.download_data(...)`, but `download_data` is not implemented in `src/utils/backtester.py`.
2. Live run may fail when ingestion returns invalid/empty data (for example API `404`) and downstream code expects `close` column.
3. Some dependency pins may be incompatible with Python 3.12; use Python 3.10/3.11 or update pins.

## Development Notes

- Keep secrets out of git (`.env`, API keys, tokens).
- Ensure `settings.py` and `trading_config.yaml` remain aligned.
- Add robust error handling around API responses before production deployment.

## License

No license file is currently included. Add one before open-source distribution.
