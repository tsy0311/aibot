import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from loguru import logger

class SignalGenerator:
    """
    Generates trading signals based on multiple model predictions and technical analysis
    """
    
    def __init__(self, config):
        self.config = config
        self.signal_history = []
        self.min_confidence = config.MIN_PREDICTION_CONFIDENCE
        
    def generate_signal(self, 
                       model_prediction: Tuple[int, float],
                       technical_indicators: Dict,
                       market_data: pd.DataFrame,
                       ensemble_prediction: Optional[Tuple[int, float]] = None) -> Optional[Dict]:
        """
        Generate final trading signal from multiple sources
        """
        
        direction, confidence = model_prediction
        
        # Check minimum confidence
        if confidence < self.min_confidence:
            return None
        
        # If ensemble available, use it for confirmation
        if ensemble_prediction:
            ensemble_dir, ensemble_conf = ensemble_prediction
            if ensemble_dir != direction:
                # Disagreement - reduce confidence or reject
                confidence *= 0.7
                if confidence < self.min_confidence:
                    return None
        
        # Get market regime
        market_regime = self._detect_market_regime(market_data)
        
        # Only trade in favorable regimes
        if market_regime == 'ranging' and confidence < 0.75:
            return None
        
        # Calculate dynamic SL/TP
        atr = technical_indicators.get('atr', market_data['atr'].iloc[-1] if 'atr' in market_data.columns else 0.001)
        current_price = market_data['close'].iloc[-1]
        
        if direction == 1:  # Long
            stop_loss = current_price - (atr * 1.5)
            take_profit = current_price + (atr * 3 * confidence)
        else:  # Short
            stop_loss = current_price + (atr * 1.5)
            take_profit = current_price - (atr * 3 * confidence)
        
        # Check for confluence with technical levels
        confluence_score = self._check_confluence(current_price, technical_indicators, direction)
        
        if confluence_score < 0.3:  # Low confluence
            return None
        
        # Create signal
        signal = {
            'direction': 'long' if direction == 1 else 'short',
            'direction_code': direction,
            'confidence': confidence,
            'entry_price': current_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'market_regime': market_regime,
            'confluence_score': confluence_score,
            'timestamp': datetime.now(),
            'risk_reward_ratio': abs(take_profit - current_price) / abs(stop_loss - current_price) if direction == 1 else abs(current_price - take_profit) / abs(stop_loss - current_price)
        }
        
        # Log signal
        self.signal_history.append(signal)
        logger.info(f"Signal generated: {signal['direction']} at {current_price:.5f}, "
                   f"Confidence: {confidence:.2%}, R:R: {signal['risk_reward_ratio']:.1f}")
        
        return signal
    
    def _detect_market_regime(self, data: pd.DataFrame) -> str:
        """
        Detect current market regime (trending, ranging, volatile)
        """
        if 'adx' not in data.columns:
            return 'unknown'
        
        adx = data['adx'].iloc[-1]
        volatility = data['atr'].iloc[-1] / data['close'].iloc[-1] if 'atr' in data.columns else 0
        
        if adx > 25:
            return 'trending'
        elif volatility > 0.01:
            return 'volatile'
        else:
            return 'ranging'
    
    def _check_confluence(self, price: float, indicators: Dict, direction: int) -> float:
        """
        Check if signal aligns with multiple technical indicators
        Max score: 1.0
        """
        score = 0.0
        criteria = 0
        
        # RSI confluences
        if 'rsi' in indicators:
            rsi = indicators['rsi']
            if direction == 1 and rsi < 40:  # Oversold for longs
                score += 0.2
            elif direction == 0 and rsi > 60:  # Overbought for shorts
                score += 0.2
            criteria += 1
        
        # Moving average alignment
        if 'ema_9' in indicators and 'ema_21' in indicators:
            ema_9 = indicators['ema_9']
            ema_21 = indicators['ema_21']
            if direction == 1 and ema_9 > ema_21:
                score += 0.2
            elif direction == 0 and ema_9 < ema_21:
                score += 0.2
            criteria += 1
        
        # MACD alignment
        if 'macd' in indicators and 'macd_signal' in indicators:
            macd = indicators['macd']
            macd_signal = indicators['macd_signal']
            if direction == 1 and macd > macd_signal:
                score += 0.2
            elif direction == 0 and macd < macd_signal:
                score += 0.2
            criteria += 1
        
        # Bollinger Band position
        if 'bb_position' in indicators:
            bb_pos = indicators['bb_position']
            if direction == 1 and bb_pos < 0.2:  # Near lower band for longs
                score += 0.2
            elif direction == 0 and bb_pos > 0.8:  # Near upper band for shorts
                score += 0.2
            criteria += 1
        
        return score / max(criteria, 1)