import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional, Dict
import aiohttp
from loguru import logger
from pathlib import Path

class DataIngestion:
    """Handles real-time and historical data fetching from multiple sources"""
    
    def __init__(self, config):
        self.config = config
        self.cache = {}
        self.data_dir = Path(config.DATA_DIR)
        
        # OANDA API endpoints (example)
        self.oanda_base_url = "https://api-fxtrade.oanda.com/v3"
        self.headers = {
            "Authorization": f"Bearer {config.BROKER_API_KEY}",
            "Content-Type": "application/json"
        }
        
    async def get_latest_data(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Get latest market data for a symbol"""
        try:
            # Check cache first
            cache_key = f"{symbol}_{timeframe}"
            if cache_key in self.cache:
                cache_time, data = self.cache[cache_key]
                if (datetime.now() - cache_time).seconds < 60:  # 1 minute cache
                    return data
            
            # Fetch from API
            async with aiohttp.ClientSession() as session:
                params = {
                    "count": 100,
                    "granularity": timeframe.upper(),
                    "price": "M"
                }
                url = f"{self.oanda_base_url}/instruments/{symbol}/candles"
                
                async with session.get(url, headers=self.headers, params=params) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        df = self._parse_candles(data)
                        self.cache[cache_key] = (datetime.now(), df)
                        return df
                    else:
                        logger.error(f"Failed to fetch data: {resp.status}")
                        return None
                        
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return None
    
    def _parse_candles(self, data: Dict) -> pd.DataFrame:
        """Parse OANDA candle data into DataFrame"""
        candles = []
        for candle in data.get('candles', []):
            if candle['complete']:
                candles.append({
                    'timestamp': pd.to_datetime(candle['time']),
                    'open': float(candle['mid']['o']),
                    'high': float(candle['mid']['h']),
                    'low': float(candle['mid']['l']),
                    'close': float(candle['mid']['c']),
                    'volume': candle.get('volume', 0)
                })
        
        df = pd.DataFrame(candles)
        if not df.empty:
            df.set_index('timestamp', inplace=True)
        return df
    
    async def download_historical_data(self, symbol: str, days: int = 365, 
                                       timeframe: str = "15m") -> pd.DataFrame:
        """Download historical data for training"""
        logger.info(f"Downloading {days} days of {symbol} {timeframe} data...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        all_candles = []
        current_start = start_date
        
        async with aiohttp.ClientSession() as session:
            while current_start < end_date:
                params = {
                    "granularity": timeframe.upper(),
                    "price": "M",
                    "from": current_start.isoformat() + "Z",
                    "to": end_date.isoformat() + "Z"
                }
                
                url = f"{self.oanda_base_url}/instruments/{symbol}/candles"
                async with session.get(url, headers=self.headers, params=params) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        candles = self._parse_candles(data)
                        if not candles.empty:
                            all_candles.append(candles)
                            
                        # Update current_start to last timestamp
                        if len(candles) > 0:
                            current_start = candles.index[-1]
                        else:
                            break
                    else:
                        logger.error(f"Failed: {resp.status}")
                        break
                
                await asyncio.sleep(0.5)  # Rate limiting
        
        if all_candles:
            df = pd.concat(all_candles)
            df = df[~df.index.duplicated(keep='first')]
            
            # Save to parquet for caching
            save_path = self.data_dir / f"{symbol}_{timeframe}_{days}d.parquet"
            df.to_parquet(save_path)
            logger.info(f"Saved {len(df)} candles to {save_path}")
            return df
        
        return pd.DataFrame()
    
    async def get_recent_data(self, days: int = 30, timeframe: str = "15m") -> pd.DataFrame:
        """Get recent data for model retraining"""
        dfs = []
        for symbol in self.config.SYMBOLS:
            file_path = self.data_dir / f"{symbol}_{timeframe}_{365}d.parquet"
            if file_path.exists():
                df = pd.read_parquet(file_path)
                cutoff = datetime.now() - timedelta(days=days)
                df = df[df.index >= cutoff]
                dfs.append(df)
        
        if dfs:
            return pd.concat(dfs)
        return pd.DataFrame()