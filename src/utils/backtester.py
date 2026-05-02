import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime
from loguru import logger

class Backtester:
    """Event-driven backtesting engine"""
    
    def __init__(self, config):
        self.config = config
        self.results = {}
        
    def run(self, predictor, risk_agent, test_data: pd.DataFrame) -> Dict:
        """Run backtest on historical data"""
        
        trades = []
        equity_curve = [self.config.INITIAL_CAPITAL]
        positions = []
        
        for i in range(100, len(test_data)):
            current_data = test_data.iloc[:i]
            current_price = test_data['close'].iloc[i]
            
            # Generate prediction
            direction, confidence = predictor.predict(current_data)
            
            # Check if prediction is valid
            if confidence > self.config.MIN_PREDICTION_CONFIDENCE and len(positions) == 0:
                # Calculate SL/TP
                atr = current_data['atr'].iloc[-1] if 'atr' in current_data.columns else 0.001
                if direction == 1:  # Long
                    entry = current_price
                    sl = entry - (atr * 1.5)
                    tp = entry + (atr * 3)
                else:  # Short
                    entry = current_price
                    sl = entry + (atr * 1.5)
                    tp = entry - (atr * 3)
                
                # Open position
                positions.append({
                    'direction': direction,
                    'entry': entry,
                    'sl': sl,
                    'tp': tp,
                    'size': risk_agent.get_position_size({'stop_loss_pips': atr * 10000}, 
                                                          equity_curve[-1])
                })
            
            # Check existing positions
            for pos in positions[:]:
                current_price = test_data['close'].iloc[i]
                
                # Check SL/TP
                if pos['direction'] == 1:  # Long
                    if current_price <= pos['sl'] or current_price >= pos['tp']:
                        # Close position
                        pnl = (current_price - pos['entry']) * pos['size'] * 100000
                        trades.append({
                            'entry_time': test_data.index[i - 50],
                            'exit_time': test_data.index[i],
                            'direction': 'long',
                            'entry': pos['entry'],
                            'exit': current_price,
                            'pnl': pnl,
                            'win': pnl > 0
                        })
                        equity_curve.append(equity_curve[-1] + pnl)
                        positions.remove(pos)
                        
                else:  # Short
                    if current_price >= pos['sl'] or current_price <= pos['tp']:
                        pnl = (pos['entry'] - current_price) * pos['size'] * 100000
                        trades.append({
                            'entry_time': test_data.index[i - 50],
                            'exit_time': test_data.index[i],
                            'direction': 'short',
                            'entry': pos['entry'],
                            'exit': current_price,
                            'pnl': pnl,
                            'win': pnl > 0
                        })
                        equity_curve.append(equity_curve[-1] + pnl)
                        positions.remove(pos)
        
        # Calculate metrics
        results = self._calculate_metrics(trades, equity_curve)
        results['trades'] = trades
        results['equity_curve'] = equity_curve
        
        return results
    
    def _calculate_metrics(self, trades: List[Dict], equity_curve: List[float]) -> Dict:
        """Calculate performance metrics"""
        
        if not trades:
            return {
                'total_return': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'win_rate': 0,
                'profit_factor': 0,
                'total_trades': 0
            }
        
        df = pd.DataFrame(trades)
        
        # Win rate
        win_rate = df['win'].mean()
        
        # Profit factor
        gross_profit = df[df['win']]['pnl'].sum()
        gross_loss = abs(df[~df['win']]['pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else gross_profit
        
        # Returns
        returns = np.diff(equity_curve) / equity_curve[:-1]
        total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0]
        
        # Sharpe ratio
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        
        # Max drawdown
        peak = np.maximum.accumulate(equity_curve)
        drawdown = (peak - equity_curve) / peak
        max_drawdown = drawdown.max()
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(trades)
        }