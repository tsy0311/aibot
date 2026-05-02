import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass

@dataclass
class TradeRecord:
    timestamp: datetime
    symbol: str
    direction: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    win: bool
    confidence: float

class MetricsCalculator:
    """
    Calculates and tracks trading performance metrics
    """
    
    def __init__(self, config):
        self.config = config
        self.trades: List[TradeRecord] = []
        self.daily_metrics = []
        
    def add_trade(self, trade: Dict):
        """Add a completed trade to history"""
        record = TradeRecord(
            timestamp=trade.get('timestamp', datetime.now()),
            symbol=trade['symbol'],
            direction=trade['direction'],
            entry_price=trade['entry_price'],
            exit_price=trade['exit_price'],
            size=trade['size'],
            pnl=trade['pnl'],
            win=trade['pnl'] > 0,
            confidence=trade.get('confidence', 0)
        )
        self.trades.append(record)
        
        # Update daily metrics
        self._update_daily_metrics(record)
    
    def _update_daily_metrics(self, trade: TradeRecord):
        """Update daily aggregated metrics"""
        date = trade.timestamp.date()
        
        # Find or create daily record
        daily = next((d for d in self.daily_metrics if d['date'] == date), None)
        if not daily:
            daily = {
                'date': date,
                'trades': 0,
                'wins': 0,
                'losses': 0,
                'total_pnl': 0,
                'avg_confidence': 0
            }
            self.daily_metrics.append(daily)
        
        daily['trades'] += 1
        if trade.win:
            daily['wins'] += 1
        else:
            daily['losses'] += 1
        daily['total_pnl'] += trade.pnl
        daily['avg_confidence'] = (daily['avg_confidence'] * (daily['trades'] - 1) + trade.confidence) / daily['trades']
    
    def get_win_rate(self, days: Optional[int] = None) -> float:
        """Calculate win rate over specified period"""
        trades = self.trades
        if days:
            cutoff = datetime.now() - timedelta(days=days)
            trades = [t for t in trades if t.timestamp >= cutoff]
        
        if not trades:
            return 0.0
        
        wins = sum(1 for t in trades if t.win)
        return wins / len(trades)
    
    def get_sharpe_ratio(self, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio from daily returns"""
        if len(self.daily_metrics) < 2:
            return 0.0
        
        # Calculate daily returns
        daily_returns = []
        capital = self.config.INITIAL_CAPITAL
        
        for daily in sorted(self.daily_metrics, key=lambda x: x['date']):
            daily_return = daily['total_pnl'] / capital
            daily_returns.append(daily_return)
            capital += daily['total_pnl']
        
        if not daily_returns:
            return 0.0
        
        excess_returns = [r - (risk_free_rate / 252) for r in daily_returns]
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
        
        return sharpe if not np.isnan(sharpe) else 0.0
    
    def get_max_drawdown(self) -> float:
        """Calculate maximum drawdown from equity curve"""
        if not self.trades:
            return 0.0
        
        # Build equity curve
        equity = [self.config.INITIAL_CAPITAL]
        for trade in sorted(self.trades, key=lambda x: x.timestamp):
            equity.append(equity[-1] + trade.pnl)
        
        # Calculate drawdown
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        max_drawdown = np.max(drawdown)
        
        return float(max_drawdown)
    
    def get_profit_factor(self) -> float:
        """Calculate profit factor (gross profits / gross losses)"""
        if not self.trades:
            return 0.0
        
        gross_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))
        
        if gross_loss == 0:
            return gross_profit
        
        return gross_profit / gross_loss
    
    def get_average_rr_ratio(self) -> float:
        """Calculate average risk-reward ratio"""
        if not self.trades:
            return 0.0
        
        # Estimate risk from stop loss (would need actual SL data)
        # Using a proxy: avg win / avg loss
        avg_win = np.mean([t.pnl for t in self.trades if t.pnl > 0]) if any(t.pnl > 0 for t in self.trades) else 0
        avg_loss = abs(np.mean([t.pnl for t in self.trades if t.pnl < 0])) if any(t.pnl < 0 for t in self.trades) else 1
        
        if avg_loss == 0:
            return avg_win
        
        return avg_win / avg_loss
    
    def get_total_return(self) -> float:
        """Calculate total return percentage"""
        if not self.trades:
            return 0.0
        
        total_pnl = sum(t.pnl for t in self.trades)
        return total_pnl / self.config.INITIAL_CAPITAL
    
    def get_win_loss_ratio(self) -> float:
        """Calculate win/loss ratio"""
        wins = sum(1 for t in self.trades if t.win)
        losses = len(self.trades) - wins
        
        if losses == 0:
            return wins
        
        return wins / losses
    
    def get_expectancy(self) -> float:
        """Calculate average profit per trade"""
        if not self.trades:
            return 0.0
        
        avg_win = np.mean([t.pnl for t in self.trades if t.pnl > 0]) if any(t.pnl > 0 for t in self.trades) else 0
        avg_loss = np.mean([t.pnl for t in self.trades if t.pnl < 0]) if any(t.pnl < 0 for t in self.trades) else 0
        win_rate = self.get_win_rate()
        loss_rate = 1 - win_rate
        
        return (avg_win * win_rate) + (avg_loss * loss_rate)
    
    def get_confidence_accuracy_correlation(self) -> float:
        """Check if higher confidence leads to higher win rate"""
        if len(self.trades) < 20:
            return 0.0
        
        # Group trades by confidence buckets
        confidence_buckets = {}
        for trade in self.trades:
            bucket = int(trade.confidence * 10) / 10  # 0.5, 0.6, 0.7, etc.
            if bucket not in confidence_buckets:
                confidence_buckets[bucket] = {'wins': 0, 'total': 0}
            confidence_buckets[bucket]['total'] += 1
            if trade.win:
                confidence_buckets[bucket]['wins'] += 1
        
        # Calculate win rate per bucket
        win_rates = []
        for bucket, stats in confidence_buckets.items():
            if stats['total'] >= 5:
                win_rates.append((bucket, stats['wins'] / stats['total']))
        
        if len(win_rates) < 2:
            return 0.0
        
        # Correlation between confidence and win rate
        confidences = [wr[0] for wr in win_rates]
        win_rates_vals = [wr[1] for wr in win_rates]
        
        correlation = np.corrcoef(confidences, win_rates_vals)[0, 1]
        
        return float(correlation) if not np.isnan(correlation) else 0.0
    
    def get_comprehensive_metrics(self) -> Dict:
        """Get all metrics in one dictionary"""
        return {
            'total_trades': len(self.trades),
            'win_rate': self.get_win_rate(),
            'win_rate_30d': self.get_win_rate(30),
            'win_rate_7d': self.get_win_rate(7),
            'sharpe_ratio': self.get_sharpe_ratio(),
            'max_drawdown': self.get_max_drawdown(),
            'profit_factor': self.get_profit_factor(),
            'total_return': self.get_total_return(),
            'avg_rr_ratio': self.get_average_rr_ratio(),
            'win_loss_ratio': self.get_win_loss_ratio(),
            'expectancy': self.get_expectancy(),
            'confidence_correlation': self.get_confidence_accuracy_correlation()
        }
    
    def generate_report(self) -> str:
        """Generate a formatted performance report"""
        metrics = self.get_comprehensive_metrics()
        
        report = f"""
        ========================================
        TRADING PERFORMANCE REPORT
        ========================================
        
        SUMMARY STATISTICS:
        - Total Trades: {metrics['total_trades']}
        - Win Rate: {metrics['win_rate']:.2%}
        - Win Rate (30d): {metrics['win_rate_30d']:.2%}
        - Win Rate (7d): {metrics['win_rate_7d']:.2%}
        
        RISK METRICS:
        - Sharpe Ratio: {metrics['sharpe_ratio']:.2f}
        - Max Drawdown: {metrics['max_drawdown']:.2%}
        - Win/Loss Ratio: {metrics['win_loss_ratio']:.2f}
        
        PROFITABILITY:
        - Total Return: {metrics['total_return']:.2%}
        - Profit Factor: {metrics['profit_factor']:.2f}
        - Average R:R Ratio: {metrics['avg_rr_ratio']:.2f}
        - Expectancy per Trade: ${metrics['expectancy']:.2f}
        
        MODEL QUALITY:
        - Confidence Correlation: {metrics['confidence_correlation']:.3f}
        
        TARGET METRICS:
        - Win Rate Target (70%): {'ACHIEVED' if metrics['win_rate'] >= 0.70 else f'NEED {0.70 - metrics["win_rate"]:.2%} MORE'}
        - Sharpe Target (2.0): {'ACHIEVED' if metrics['sharpe_ratio'] >= 2.0 else f'NEED {2.0 - metrics["sharpe_ratio"]:.2f} MORE'}
        - Drawdown Target (<15%): {'ACHIEVED' if metrics['max_drawdown'] < 0.15 else f'EXCEEDED BY {metrics["max_drawdown"] - 0.15:.2%}'}
        
        ========================================
        """
        
        return report