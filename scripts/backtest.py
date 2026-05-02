#!/usr/bin/env python3
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from datetime import datetime, timedelta

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import config
from src.models.xgboost_model import XGBoostPredictor
from src.agents.risk_agent import RiskAgent
from src.utils.backtester import Backtester
from loguru import logger

def run_backtest():
    """Run comprehensive backtest"""
    
    logger.info("Starting backtest...")
    
    # Initialize components
    predictor = XGBoostPredictor(config)
    risk_agent = RiskAgent(config)
    backtester = Backtester(config)
    
    # Load historical data
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*2)  # 2 years
    
    # Download data
    data = backtester.download_data(
        symbol="EUR/USD",
        start=start_date,
        end=end_date,
        timeframe=config.PRIMARY_TIMEFRAME
    )
    
    # Train model on first 18 months
    train_data = data[data.index < start_date + timedelta(days=365*1.5)]
    test_data = data[data.index >= start_date + timedelta(days=365*1.5)]
    
    X_train, y_train = predictor.prepare_features(train_data)
    metrics = predictor.train(X_train, y_train)
    
    logger.info(f"Training metrics: {metrics}")
    
    # Run backtest
    results = backtester.run(
        predictor=predictor,
        risk_agent=risk_agent,
        test_data=test_data
    )
    
    # Print results
    logger.info("\n" + "="*50)
    logger.info("BACKTEST RESULTS")
    logger.info("="*50)
    logger.info(f"Total Return: {results['total_return']:.2%}")
    logger.info(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
    logger.info(f"Max Drawdown: {results['max_drawdown']:.2%}")
    logger.info(f"Win Rate: {results['win_rate']:.2%}")
    logger.info(f"Profit Factor: {results['profit_factor']:.2f}")
    logger.info(f"Total Trades: {results['total_trades']}")
    
    # Save results
    results_df = pd.DataFrame(results['trades'])
    results_df.to_csv(config.DATA_DIR / "backtest_results.csv")
    logger.info("Results saved to data/backtest_results.csv")
    
    return results

if __name__ == "__main__":
    run_backtest()