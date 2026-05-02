import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from collections import deque
from loguru import logger
from dataclasses import dataclass

@dataclass
class Position:
    symbol: str
    size: float
    entry_price: float
    current_price: float
    pnl: float
    pnl_percent: float
    direction: str  # 'long' or 'short'

class RiskAgent:
    """
    Institutional-grade risk management agent with absolute authority
    over all trading decisions.
    """
    
    def __init__(self, config):
        self.config = config
        self.positions: Dict[str, Position] = {}
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.daily_losses = 0
        self.daily_wins = 0
        self.max_drawdown_reached = 0.0
        self.kill_switch_engaged = False
        self.kill_switch_reason = None
        
        # Performance tracking
        self.pnl_history = deque(maxlen=1000)
        self.drawdown_history = deque(maxlen=1000)
        
        # Initialize metrics
        self.peak_equity = self.config.INITIAL_CAPITAL
        self.current_equity = self.config.INITIAL_CAPITAL
        
    def approve_trade(self, signal: Dict) -> Tuple[bool, str]:
        """
        Main approval function - returns (approved, rejection_reason)
        """
        # Check kill switch first (absolute authority)
        if self.kill_switch_engaged:
            return False, f"Kill switch engaged: {self.kill_switch_reason}"
        
        # Rule 1: Daily loss limit check
        daily_loss_pct = abs(self.daily_pnl / self.config.INITIAL_CAPITAL)
        if daily_loss_pct > self.config.MAX_DAILY_LOSS:
            return False, f"Daily loss limit exceeded: {daily_loss_pct:.2%} > {self.config.MAX_DAILY_LOSS:.2%}"
        
        # Rule 2: Position size limits
        position_size_pct = signal.get('size', self.config.RISK_PER_TRADE)
        if position_size_pct > self.config.MAX_POSITION_SIZE:
            return False, f"Position size too large: {position_size_pct:.2%} > {self.config.MAX_POSITION_SIZE:.2%}"
        
        # Rule 3: Correlation check
        if self._has_correlated_positions(signal['symbol']):
            return False, f"Correlated exposure too high for {signal['symbol']}"
        
        # Rule 4: Maximum positions check
        if len(self.positions) >= 5:  # Max 5 concurrent positions
            return False, "Maximum number of positions reached"
        
        # Rule 5: Minimum confidence check
        if signal.get('confidence', 0) < self.config.MIN_PREDICTION_CONFIDENCE:
            return False, f"Confidence too low: {signal['confidence']:.2%} < {self.config.MIN_PREDICTION_CONFIDENCE:.2%}"
        
        # Rule 6: Market volatility check
        if self._is_volatility_spike():
            return False, "Market volatility spike detected - reducing exposure"
        
        return True, "Approved"
    
    def update_position(self, position: Position):
        """Update or add a position"""
        self.positions[position.symbol] = position
        
    def close_position(self, symbol: str, pnl: float):
        """Close a position and update metrics"""
        if symbol in self.positions:
            # Update daily P&L
            self.daily_pnl += pnl
            self.current_equity += pnl
            
            # Update peak equity for drawdown calculation
            if self.current_equity > self.peak_equity:
                self.peak_equity = self.current_equity
            
            # Calculate current drawdown
            current_drawdown = (self.peak_equity - self.current_equity) / self.peak_equity
            self.drawdown_history.append(current_drawdown)
            self.max_drawdown_reached = max(self.max_drawdown_reached, current_drawdown)
            
            # Check max drawdown limit
            if current_drawdown > self.config.MAX_DRAWDOWN:
                self.engage_kill_switch(f"Max drawdown exceeded: {current_drawdown:.2%}")
            
            # Update win/loss stats
            self.daily_trades += 1
            if pnl > 0:
                self.daily_wins += 1
            else:
                self.daily_losses += 1
            
            # Check kill switch based on losing streak
            if self.daily_losses - self.daily_wins > 5:  # 5 more losses than wins
                self.engage_kill_switch("Excessive losing streak")
            
            # Remove position
            del self.positions[symbol]
            
            logger.info(f"Position closed: {symbol}, P&L: ${pnl:.2f}, "
                       f"Win Rate Today: {self.get_daily_win_rate():.2%}")
    
    def engage_kill_switch(self, reason: str):
        """Engage kill switch - flattens all positions and stops trading"""
        self.kill_switch_engaged = True
        self.kill_switch_reason = reason
        logger.error(f"KILL SWITCH ENGAGED: {reason}")
        
        # This would trigger a call to execution agent to close all positions
        # Implemented in orchestrator
        
    def reset_daily_metrics(self):
        """Reset daily metrics at midnight"""
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.daily_losses = 0
        self.daily_wins = 0
        
        # Auto-reset kill switch at new day if enabled in config
        if self.kill_switch_engaged and self.config.get('AUTO_RESET_DAILY', False):
            self.kill_switch_engaged = False
            self.kill_switch_reason = None
            logger.info("Daily kill switch reset")
    
    def get_position_size(self, signal: Dict, account_equity: float) -> float:
        """
        Calculate optimal position size using Kelly Criterion with safety factor
        """
        # Get win rate from historical data
        win_rate = self.get_historical_win_rate()
        avg_win = self.get_avg_win_ratio()
        avg_loss = self.get_avg_loss_ratio()
        
        if avg_loss > 0:
            # Kelly Formula: f* = (p * b - q) / b
            # where p = win probability, q = loss probability, b = win/loss ratio
            b = avg_win / avg_loss if avg_loss > 0 else 1
            p = win_rate
            q = 1 - p
            
            kelly_fraction = (p * b - q) / b
            
            # Use half-Kelly for safety
            optimal_fraction = max(0, min(0.25, kelly_fraction * 0.5))
        else:
            optimal_fraction = self.config.RISK_PER_TRADE
        
        # Calculate position size in units
        risk_amount = account_equity * optimal_fraction
        position_units = risk_amount / signal.get('stop_loss_pips', 50) / 10  # Adjust for pip value
        
        # Apply maximum position size limit
        max_units = account_equity * self.config.MAX_POSITION_SIZE / 10
        position_units = min(position_units, max_units)
        
        return position_units
    
    def get_daily_win_rate(self) -> float:
        """Get today's win rate"""
        if self.daily_trades == 0:
            return 0.0
        return self.daily_wins / self.daily_trades
    
    def get_historical_win_rate(self) -> float:
        """Get win rate from last 100 trades"""
        if len(self.pnl_history) == 0:
            return 0.65  # Default to 65% if no history
        
        wins = sum(1 for pnl in self.pnl_history if pnl > 0)
        return wins / len(self.pnl_history)
    
    def get_avg_win_ratio(self) -> float:
        """Average win amount relative to position size"""
        wins = [pnl for pnl in self.pnl_history if pnl > 0]
        if not wins:
            return 1.5  # Default risk:reward ratio
        
        return np.mean(wins)
    
    def get_avg_loss_ratio(self) -> float:
        """Average loss amount relative to position size"""
        losses = [abs(pnl) for pnl in self.pnl_history if pnl < 0]
        if not losses:
            return 1.0
        
        return np.mean(losses)
    
    def _has_correlated_positions(self, new_symbol: str) -> bool:
        """Check if new position would create correlation risk"""
        # Define correlation matrix for major pairs
        # Simplified - in production, calculate from historical data
        correlation_groups = {
            'EUR/USD': ['GBP/USD', 'AUD/USD', 'NZD/USD'],
            'GBP/USD': ['EUR/USD', 'AUD/USD'],
            'USD/JPY': ['USD/CHF'],
            'USD/CAD': ['AUD/USD'],
            'AUD/USD': ['EUR/USD', 'GBP/USD', 'NZD/USD', 'USD/CAD']
        }
        
        correlated_pairs = correlation_groups.get(new_symbol, [])
        
        # Check if any correlated positions are open
        for pos_symbol in self.positions:
            if pos_symbol in correlated_pairs:
                return True
        
        return False
    
    def _is_volatility_spike(self) -> bool:
        """Detect market volatility spikes"""
        # Simplified check - in production, compare ATR to historical averages
        if len(self.drawdown_history) < 20:
            return False
        
        recent_volatility = np.mean(list(self.drawdown_history)[-5:])
        historical_volatility = np.mean(list(self.drawdown_history))
        
        # Spike if recent volatility is 2x historical
        return recent_volatility > historical_volatility * 2
    
    def get_metrics(self) -> Dict:
        """Get current risk metrics"""
        return {
            'current_equity': self.current_equity,
            'peak_equity': self.peak_equity,
            'current_drawdown': (self.peak_equity - self.current_equity) / self.peak_equity,
            'max_drawdown': self.max_drawdown_reached,
            'daily_pnl': self.daily_pnl,
            'daily_win_rate': self.get_daily_win_rate(),
            'positions_open': len(self.positions),
            'kill_switch': self.kill_switch_engaged,
            'total_trades': self.daily_trades
        }