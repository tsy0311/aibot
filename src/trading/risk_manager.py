import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
from collections import deque
from loguru import logger

@dataclass
class PositionRisk:
    symbol: str
    current_pnl: float
    unrealized_pnl: float
    risk_exposure: float
    time_in_trade: float  # hours
    stop_loss_distance: float
    take_profit_distance: float

class RiskManager:
    """
    Advanced risk management with dynamic position sizing and portfolio-level controls
    """
    
    def __init__(self, config):
        self.config = config
        self.initial_capital = config.INITIAL_CAPITAL
        self.current_capital = config.INITIAL_CAPITAL
        self.peak_capital = config.INITIAL_CAPITAL
        
        # Risk limits
        self.max_portfolio_risk = 0.15  # 15% max portfolio risk
        self.max_correlated_exposure = 0.25  # 25% max correlated exposure
        self.max_leverage = 10  # 10:1 max leverage
        
        # Tracking
        self.open_positions: Dict[str, PositionRisk] = {}
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        
        # Position sizing parameters
        self.kelly_fraction = 0.25  # Use quarter Kelly for safety
        self.volatility_scaling = True
        
    def calculate_position_size(self, signal: Dict, current_volatility: float) -> float:
        """
        Calculate optimal position size using multiple methods
        """
        # Method 1: Kelly Criterion based sizing
        kelly_size = self._kelly_sizing(signal)
        
        # Method 2: Volatility-based sizing
        vol_size = self._volatility_sizing(current_volatility)
        
        # Method 3: Fixed fraction
        fixed_size = self.config.RISK_PER_TRADE
        
        # Combine methods (weighted average)
        weights = {'kelly': 0.4, 'volatility': 0.3, 'fixed': 0.3}
        position_size = (kelly_size * weights['kelly'] + 
                        vol_size * weights['volatility'] + 
                        fixed_size * weights['fixed'])
        
        # Apply limits
        position_size = min(position_size, self.max_portfolio_risk)
        position_size = max(position_size, 0.005)  # Minimum 0.5% risk
        
        # Adjust for consecutive losses (reduce size)
        if self.consecutive_losses > 3:
            position_size *= (0.5 ** (self.consecutive_losses - 3))
        
        # Adjust for consecutive wins (increase size cautiously)
        if self.consecutive_wins > 5:
            position_size *= min(1.5, 1 + (self.consecutive_wins - 5) * 0.05)
        
        return position_size
    
    def _kelly_sizing(self, signal: Dict) -> float:
        """
        Kelly Criterion position sizing
        f* = (p * b - q) / b
        where p = win probability, q = loss probability, b = win/loss ratio
        """
        # Estimate win probability from signal confidence and historical performance
        p = signal.get('confidence', 0.65)
        q = 1 - p
        
        # Average win/loss ratio (default 2:1 risk:reward)
        avg_win = signal.get('expected_reward', 2.0)
        avg_loss = 1.0
        
        b = avg_win / avg_loss
        
        # Kelly formula
        kelly = (p * b - q) / b
        
        # Apply Kelly fraction for safety
        return max(0, kelly * self.kelly_fraction)
    
    def _volatility_sizing(self, current_volatility: float) -> float:
        """
        Reduce position size in high volatility environments
        """
        if not self.volatility_scaling:
            return self.config.RISK_PER_TRADE
        
        # Baseline volatility (ATR percentage of price)
        baseline_vol = 0.005  # 0.5% baseline
        
        if current_volatility > 0:
            vol_ratio = baseline_vol / current_volatility
            return self.config.RISK_PER_TRADE * min(2.0, max(0.25, vol_ratio))
        
        return self.config.RISK_PER_TRADE
    
    def check_portfolio_risk(self, new_position: Dict) -> Tuple[bool, str]:
        """
        Check if new position would exceed portfolio risk limits
        """
        # Check total exposure
        total_exposure = sum(pos.risk_exposure for pos in self.open_positions.values())
        new_exposure = new_position.get('size', 0.02)
        
        if total_exposure + new_exposure > self.max_portfolio_risk:
            return False, f"Portfolio risk limit exceeded: {total_exposure + new_exposure:.2%}"
        
        # Check correlated exposure
        correlated_exposure = self._calculate_correlated_exposure(new_position['symbol'])
        if correlated_exposure + new_exposure > self.max_correlated_exposure:
            return False, f"Correlated exposure limit exceeded: {correlated_exposure + new_exposure:.2%}"
        
        # Check leverage
        total_notional = sum(pos.risk_exposure * self.current_capital for pos in self.open_positions.values())
        new_notional = new_exposure * self.current_capital
        total_leverage = (total_notional + new_notional) / self.current_capital
        
        if total_leverage > self.max_leverage:
            return False, f"Leverage limit exceeded: {total_leverage:.1f}x"
        
        return True, "OK"
    
    def _calculate_correlated_exposure(self, new_symbol: str) -> float:
        """
        Calculate exposure to assets correlated with the new symbol
        """
        correlation_matrix = {
            'EUR/USD': {'GBP/USD': 0.85, 'AUD/USD': 0.75},
            'GBP/USD': {'EUR/USD': 0.85, 'AUD/USD': 0.70},
            'USD/JPY': {'USD/CHF': 0.80},
            'AUD/USD': {'EUR/USD': 0.75, 'GBP/USD': 0.70, 'NZD/USD': 0.85},
            'USD/CAD': {'AUD/USD': 0.65}
        }
        
        correlated_exposure = 0.0
        
        for symbol, position in self.open_positions.items():
            if symbol in correlation_matrix.get(new_symbol, {}):
                correlation = correlation_matrix[new_symbol][symbol]
                correlated_exposure += position.risk_exposure * correlation
        
        return correlated_exposure
    
    def update_pnl(self, symbol: str, pnl: float):
        """
        Update P&L and risk metrics after trade closure
        """
        self.current_capital += pnl
        self.daily_pnl += pnl
        
        if self.current_capital > self.peak_capital:
            self.peak_capital = self.current_capital
        
        # Update win/loss streaks
        if pnl > 0:
            self.consecutive_wins += 1
            self.consecutive_losses = 0
        else:
            self.consecutive_losses += 1
            self.consecutive_wins = 0
        
        self.daily_trades += 1
        
        # Remove from open positions
        if symbol in self.open_positions:
            del self.open_positions[symbol]
        
        # Check if we need to reduce risk due to drawdown
        current_drawdown = (self.peak_capital - self.current_capital) / self.peak_capital
        if current_drawdown > self.config.MAX_DRAWDOWN:
            logger.warning(f"Max drawdown reached: {current_drawdown:.2%}")
            return False  # Signal to stop trading
        
        return True
    
    def get_daily_metrics(self) -> Dict:
        """
        Get daily risk metrics
        """
        return {
            'daily_pnl': self.daily_pnl,
            'daily_pnl_percent': self.daily_pnl / self.initial_capital,
            'daily_trades': self.daily_trades,
            'consecutive_wins': self.consecutive_wins,
            'consecutive_losses': self.consecutive_losses,
            'current_capital': self.current_capital,
            'peak_capital': self.peak_capital,
            'current_drawdown': (self.peak_capital - self.current_capital) / self.peak_capital,
            'open_positions': len(self.open_positions),
            'total_exposure': sum(pos.risk_exposure for pos in self.open_positions.values())
        }
    
    def reset_daily(self):
        """
        Reset daily metrics at midnight
        """
        self.daily_pnl = 0.0
        self.daily_trades = 0
        # Don't reset consecutive streaks - they carry over
    
    def calculate_stop_loss(self, entry_price: float, direction: str, volatility: float) -> float:
        """
        Calculate dynamic stop loss based on ATR and market conditions
        """
        # Base stop loss in pips
        if direction == 'long':
            stop_loss = entry_price - (volatility * 1.5)
        else:
            stop_loss = entry_price + (volatility * 1.5)
        
        # Adjust for consecutive losses (tighter stops)
        if self.consecutive_losses > 2:
            adjustment = 1 - (self.consecutive_losses - 2) * 0.1
            adjustment = max(0.5, adjustment)
            if direction == 'long':
                stop_loss = entry_price - (volatility * 1.5 * adjustment)
            else:
                stop_loss = entry_price + (volatility * 1.5 * adjustment)
        
        return stop_loss
    
    def calculate_take_profit(self, entry_price: float, direction: str, volatility: float, confidence: float) -> float:
        """
        Calculate dynamic take profit based on confidence and volatility
        """
        # Risk:Reward ratio increases with confidence
        rr_ratio = 2.0 + (confidence - 0.5) * 2  # 2 to 3 ratio
        
        if direction == 'long':
            take_profit = entry_price + (volatility * rr_ratio)
        else:
            take_profit = entry_price - (volatility * rr_ratio)
        
        return take_profit