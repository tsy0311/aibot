#!/usr/bin/env python3
"""
Historical data download script for AI Forex trading bot
"""

import sys
import asyncio
import argparse
from pathlib import Path
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import config
from src.data.ingestion import DataIngestion
from loguru import logger

async def download_data(symbols=None, days=365, timeframe="15m"):
    """
    Download historical data for training
    """
    if symbols is None:
        symbols = config.SYMBOLS
    
    ingestion = DataIngestion(config)
    
    logger.info(f"Starting data download for {len(symbols)} symbols")
    logger.info(f"Period: {days} days")
    logger.info(f"Timeframe: {timeframe}")
    
    for symbol in symbols:
        logger.info(f"Downloading {symbol}...")
        df = await ingestion.download_historical_data(
            symbol=symbol,
            days=days,
            timeframe=timeframe
        )
        
        if not df.empty:
            logger.success(f"Downloaded {len(df)} candles for {symbol}")
        else:
            logger.error(f"Failed to download data for {symbol}")
        
        # Rate limiting
        await asyncio.sleep(1)
    
    logger.success("Data download complete!")

def main():
    parser = argparse.ArgumentParser(description='Download historical Forex data')
    parser.add_argument('--symbols', nargs='+', help='Symbols to download (default: all configured)')
    parser.add_argument('--days', type=int, default=365, help='Days of history (default: 365)')
    parser.add_argument('--timeframe', default='15m', help='Timeframe (default: 15m)')
    
    args = parser.parse_args()
    
    asyncio.run(download_data(
        symbols=args.symbols,
        days=args.days,
        timeframe=args.timeframe
    ))

if __name__ == "__main__":
    main()