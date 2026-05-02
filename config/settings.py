import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models_saved"
    LOGS_DIR = BASE_DIR / "logs"
    
    # Create directories
    for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
        dir_path.mkdir(exist_ok=True)
    
    # Trading Parameters
    INITIAL_CAPITAL = float(os.getenv("INITIAL_CAPITAL", 10000))
    MAX_POSITION_SIZE = float(os.getenv("MAX_POSITION_SIZE", 0.15))  # 15% of capital
    RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", 0.02))  # 2% per trade
    
    # Risk Limits
    MAX_DAILY_LOSS = float(os.getenv("MAX_DAILY_LOSS", 0.05))  # 5% daily loss limit
    MAX_DRAWDOWN = float(os.getenv("MAX_DRAWDOWN", 0.15))  # 15% absolute drawdown
    MAX_CORRELATION = float(os.getenv("MAX_CORRELATION", 0.7))  # Max correlation between positions
    
    # Model Parameters
    WIN_RATE_TARGET = 0.70  # 70% target win rate
    MIN_PREDICTION_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", 0.65))
    RETRAIN_INTERVAL = int(os.getenv("RETRAIN_INTERVAL", 100))  # Retrain every N trades
    
    # Broker Configuration
    BROKER = os.getenv("BROKER", "oanda")  # oanda, ib, binance
    BROKER_API_KEY = os.getenv("BROKER_API_KEY")
    BROKER_SECRET_KEY = os.getenv("BROKER_SECRET_KEY")
    BROKER_ACCOUNT_ID = os.getenv("BROKER_ACCOUNT_ID")
    
    # Database
    INFLUXDB_URL = os.getenv("INFLUXDB_URL", "http://localhost:8086")
    INFLUXDB_TOKEN = os.getenv("INFLUXDB_TOKEN")
    INFLUXDB_ORG = os.getenv("INFLUXDB_ORG", "forex_trading")
    INFLUXDB_BUCKET = os.getenv("INFLUXDB_BUCKET", "market_data")
    
    # Redis
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
    
    # Trading Pairs
    SYMBOLS = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD"]
    TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]
    PRIMARY_TIMEFRAME = "15m"
    
    # Feature Engineering
    TECHNICAL_INDICATORS = [
        "rsi", "macd", "bbands", "ema_9", "ema_21", "ema_50",
        "atr", "volume", "ichimoku", "adx", "stoch"
    ]
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_RETENTION_DAYS = 30

config = Config()