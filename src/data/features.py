import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from ta import add_all_ta_features
from ta.volatility import AverageTrueRange
from ta.trend import ADXIndicator, IchimokuIndicator
from loguru import logger

class FeatureEngineer:
    """Advanced feature engineering for Forex trading"""
    
    def __init__(self, config):
        self.config = config
        
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create comprehensive feature set for ML model"""
        df = df.copy()
        
        # 1. Basic price features
        df = self._add_price_features(df)
        
        # 2. Technical indicators
        df = self._add_technical_indicators(df)
        
        # 3. Market regime features
        df = self._add_regime_features(df)
        
        # 4. Time-based features
        df = self._add_time_features(df)
        
        # 5. Cross-asset features (if multiple symbols available)
        df = self._add_cross_asset_features(df)
        
        # 6. Order flow features (simulated)
        df = self._add_order_flow_features(df)
        
        # Handle NaN values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        return df
    
    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-based features"""
        # Returns at multiple horizons
        for period in [1, 5, 10, 20, 50]:
            df[f'return_{period}'] = df['close'].pct_change(period)
            df[f'log_return_{period}'] = np.log(df['close'] / df['close'].shift(period))
        
        # Price position in recent range
        for period in [20, 50, 100]:
            rolling_high = df['high'].rolling(period).max()
            rolling_low = df['low'].rolling(period).min()
            df[f'price_position_{period}'] = (df['close'] - rolling_low) / (rolling_high - rolling_low)
        
        # Volatility features
        df['realized_vol'] = df['return_1'].rolling(20).std()
        df['volatility_regime'] = df['realized_vol'].rolling(50).mean()
        
        # Price acceleration
        df['acceleration'] = df['return_5'] - df['return_10']
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add comprehensive technical indicators"""
        
        # Moving averages
        for period in [9, 21, 50, 100, 200]:
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
            
            # Price vs MA
            df[f'price_vs_sma_{period}'] = df['close'] / df[f'sma_{period}']
            df[f'price_vs_ema_{period}'] = df['close'] / df[f'ema_{period}']
        
        # RSI with multiple periods
        for period in [7, 14, 21]:
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        for period in [20, 50]:
            middle = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            df[f'bb_upper_{period}'] = middle + (std * 2)
            df[f'bb_lower_{period}'] = middle - (std * 2)
            df[f'bb_width_{period}'] = (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}']) / middle
            df[f'bb_position_{period}'] = (df['close'] - df[f'bb_lower_{period}']) / (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}'])
        
        # ATR
        atr = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14)
        df['atr'] = atr.average_true_range()
        df['atr_percent'] = df['atr'] / df['close']
        
        # ADX
        adx = ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=14)
        df['adx'] = adx.adx()
        df['plus_di'] = adx.adx_pos()
        df['minus_di'] = adx.adx_neg()
        
        # Stochastic
        for period in [14, 21]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            df[f'stoch_k_{period}'] = 100 * ((df['close'] - low_min) / (high_max - low_min))
            df[f'stoch_d_{period}'] = df[f'stoch_k_{period}'].rolling(3).mean()
        
        # Ichimoku
        ichimoku = IchimokuIndicator(high=df['high'], low=df['low'], window1=9, window2=26, window3=52)
        df['ichimoku_a'] = ichimoku.ichimoku_a()
        df['ichimoku_b'] = ichimoku.ichimoku_b()
        df['ichimoku_base'] = ichimoku.ichimoku_base_line()
        df['ichimoku_conversion'] = ichimoku.ichimoku_conversion_line()
        
        return df
    
    def _add_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market regime detection features"""
        
        # Trend strength
        df['trend_strength'] = abs(df['adx'] / 100)
        
        # Volatility regime
        vol_zscore = (df['realized_vol'] - df['realized_vol'].rolling(100).mean()) / df['realized_vol'].rolling(100).std()
        df['vol_regime'] = pd.cut(vol_zscore, bins=[-np.inf, -1, 1, np.inf], labels=['low', 'normal', 'high'])
        df['vol_regime'] = df['vol_regime'].map({'low': 0, 'normal': 1, 'high': 2})
        
        # Market phase (trending vs ranging)
        df['is_trending'] = (df['adx'] > 25).astype(int)
        df['trend_direction'] = np.sign(df['ema_50'] - df['ema_200'])
        
        # Mean reversion signal
        df['mean_reversion_score'] = abs(df['price_position_20'] - 0.5) * 2
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        
        if hasattr(df.index, 'hour'):
            # Hour of day (0-23) normalized
            df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
            
            # Day of week (0-6) normalized
            df['dow_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
            
            # Month
            df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
            df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
            
            # Session indicators (Asian, London, NY)
            df['is_asia_session'] = ((df.index.hour >= 0) & (df.index.hour < 8)).astype(int)
            df['is_london_session'] = ((df.index.hour >= 8) & (df.index.hour < 16)).astype(int)
            df['is_ny_session'] = ((df.index.hour >= 13) & (df.index.hour < 22)).astype(int)
        
        return df
    
    def _add_cross_asset_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add cross-asset correlations (simplified)"""
        
        # DXY correlation (simulated - in production, fetch actual DXY data)
        # This is a placeholder - you'd want to add actual DXY data
        df['dxy_correlation'] = df['close'].rolling(20).corr(df['close'].shift(1))
        
        return df
    
    def _add_order_flow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add order flow simulation features"""
        
        # Cumulative delta (simplified using volume and price)
        if 'volume' in df.columns:
            df['delta'] = np.where(df['close'] > df['open'], df['volume'], 
                                   -df['volume'] if df['close'] < df['open'] else 0)
            df['cumulative_delta'] = df['delta'].cumsum()
            df['delta_sma'] = df['delta'].rolling(20).mean()
        
        # Tick imbalance (if available)
        if 'tick_volume' in df.columns:
            df['tick_imbalance'] = df['tick_volume'] - df['tick_volume'].shift(1)
        
        return df