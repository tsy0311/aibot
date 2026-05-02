import sys
import logging
from pathlib import Path
from loguru import logger
from datetime import datetime
from typing import Optional

class TradingLogger:
    """
    Comprehensive logging system for trading operations
    """
    
    def __init__(self, config):
        self.config = config
        self.log_dir = Path(config.LOGS_DIR)
        self.log_dir.mkdir(exist_ok=True)
        
        # Trading-specific log files
        self.trade_log = self.log_dir / f"trades_{datetime.now().strftime('%Y%m%d')}.log"
        self.error_log = self.log_dir / f"errors_{datetime.now().strftime('%Y%m%d')}.log"
        self.performance_log = self.log_dir / f"performance_{datetime.now().strftime('%Y%m%d')}.log"
        
        self._setup_logger()
    
    def _setup_logger(self):
        """Configure loguru logger"""
        
        # Remove default handler
        logger.remove()
        
        # Console logging
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> | <level>{message}</level>",
            level=self.config.LOG_LEVEL,
            colorize=True
        )
        
        # Trade log file
        logger.add(
            self.trade_log,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
            level="INFO",
            rotation="1 day",
            retention=f"{self.config.LOG_RETENTION_DAYS} days"
        )
        
        # Error log file
        logger.add(
            self.error_log,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{line} | {message}",
            level="ERROR",
            rotation="1 week",
            retention="30 days"
        )
        
        # Performance log file
        logger.add(
            self.performance_log,
            format="{time:YYYY-MM-DD HH:mm:ss} | {message}",
            level="INFO",
            filter=lambda record: "PERF" in record["extra"],
            rotation="1 day"
        )
        
        logger.info("Logging system initialized")
    
    def log_trade(self, trade_data: dict):
        """Log trade execution details"""
        logger.bind(trade_type="execution").info(
            f"TRADE | {trade_data.get('symbol')} | {trade_data.get('direction')} | "
            f"Size: {trade_data.get('size')} | Entry: {trade_data.get('entry_price')} | "
            f"Confidence: {trade_data.get('confidence', 0):.2%}"
        )
    
    def log_trade_result(self, trade_result: dict):
        """Log trade outcome"""
        logger.bind(trade_type="result").info(
            f"RESULT | {trade_result.get('symbol')} | P&L: ${trade_result.get('pnl', 0):.2f} | "
            f"Win: {trade_result.get('win', False)} | Exit: {trade_result.get('exit_price')}"
        )
    
    def log_performance(self, metrics: dict):
        """Log performance metrics"""
        logger.bind(perf=True).info(
            f"PERF | Equity: ${metrics.get('equity', 0):,.2f} | "
            f"Win Rate: {metrics.get('win_rate', 0):.2%} | "
            f"Drawdown: {metrics.get('drawdown', 0):.2%} | "
            f"Sharpe: {metrics.get('sharpe', 0):.2f}"
        )
    
    def log_error(self, error: Exception, context: Optional[dict] = None):
        """Log errors with context"""
        logger.error(f"ERROR | {str(error)} | Context: {context}")
    
    def log_signal(self, signal: dict):
        """Log trading signals"""
        logger.bind(signal=True).info(
            f"SIGNAL | {signal.get('direction')} | Conf: {signal.get('confidence', 0):.2%} | "
            f"R:R: {signal.get('risk_reward_ratio', 0):.1f}"
        )

def setup_logger(config):
    """Convenience function to setup logger"""
    return TradingLogger(config)