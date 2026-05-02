import asyncio
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from loguru import logger
import pandas as pd

from src.models.xgboost_model import XGBoostPredictor
from src.agents.risk_agent import RiskAgent, Position
from src.trading.execution import ExecutionAgent
from src.data.ingestion import DataIngestion

class TradingOrchestrator:
    """
    Main orchestrator that coordinates all agents and executes the trading strategy
    """
    
    def __init__(self, config):
        self.config = config
        self.running = False
        
        # Initialize agents
        self.predictor = XGBoostPredictor(config)
        self.risk_agent = RiskAgent(config)
        self.execution = ExecutionAgent(config)
        self.data_ingestion = DataIngestion(config)
        
        # Trading state
        self.current_signals = {}
        self.trade_count = 0
        self.last_retrain = datetime.now()
        
        logger.info("Trading Orchestrator initialized")
    
    async def start(self):
        """Start the trading system"""
        self.running = True
        
        # Load or train model
        model_path = self.config.MODELS_DIR / "xgboost_model.joblib"
        if model_path.exists():
            self.predictor.load(model_path)
            logger.info("Loaded existing model")
        else:
            await self.train_initial_model()
        
        # Main trading loop
        logger.info("Starting main trading loop")
        while self.running:
            try:
                await self.trading_cycle()
                await asyncio.sleep(15)  # Check every 15 seconds
                
                # Daily reset at midnight
                if datetime.now().hour == 0 and datetime.now().minute < 5:
                    self.risk_agent.reset_daily_metrics()
                
                # Retrain model periodically
                if self.trade_count >= self.config.RETRAIN_INTERVAL:
                    await self.retrain_model()
                    
            except Exception as e:
                logger.error(f"Error in trading cycle: {e}")
                await asyncio.sleep(60)  # Wait before retrying
    
    async def trading_cycle(self):
        """Main trading cycle - generate signals and execute trades"""
        
        for symbol in self.config.SYMBOLS:
            # Get latest market data
            market_data = await self.data_ingestion.get_latest_data(
                symbol, 
                self.config.PRIMARY_TIMEFRAME
            )
            
            if market_data is None or len(market_data) < 100:
                continue
            
            # Generate prediction
            prediction, confidence = self.predictor.predict(market_data)
            
            # Skip if confidence too low
            if confidence < self.config.MIN_PREDICTION_CONFIDENCE:
                continue
            
            # Check if we already have a position for this symbol
            if symbol in self.risk_agent.positions:
                # Check exit conditions
                await self.check_exit_conditions(symbol, market_data)
                continue
            
            # Calculate technical levels for entry
            entry_price = market_data['close'].iloc[-1]
            stop_loss, take_profit = self.calculate_sl_tp(
                market_data, 
                prediction,
                confidence
            )
            
            # Create trade signal
            signal = {
                'symbol': symbol,
                'direction': 'long' if prediction == 1 else 'short',
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'confidence': confidence,
                'timestamp': datetime.now()
            }
            
            # Get position size from risk agent
            if signal['direction'] == 'long':
                signal['size'] = self.risk_agent.get_position_size(
                    signal, 
                    self.risk_agent.current_equity
                )
            else:
                signal['size'] = self.risk_agent.get_position_size(
                    signal,
                    self.risk_agent.current_equity
                )
            
            # Get approval from risk agent
            approved, reason = self.risk_agent.approve_trade(signal)
            
            if approved:
                # Execute trade
                trade_result = await self.execution.execute_trade(signal)
                
                if trade_result['success']:
                    # Create position object
                    position = Position(
                        symbol=symbol,
                        size=signal['size'],
                        entry_price=entry_price,
                        current_price=entry_price,
                        pnl=0,
                        pnl_percent=0,
                        direction=signal['direction']
                    )
                    
                    self.risk_agent.update_position(position)
                    self.trade_count += 1
                    
                    logger.info(f"Trade executed: {symbol} {signal['direction']} "
                              f"Size: {signal['size']:.2f}, Confidence: {confidence:.2%}")
                else:
                    logger.error(f"Trade execution failed: {trade_result['error']}")
            else:
                logger.debug(f"Trade rejected for {symbol}: {reason}")
    
    async def check_exit_conditions(self, symbol: str, market_data: pd.DataFrame):
        """Check if position should be closed"""
        position = self.risk_agent.positions[symbol]
        current_price = market_data['close'].iloc[-1]
        
        # Calculate current P&L
        if position.direction == 'long':
            pnl = (current_price - position.entry_price) * position.size * 100000  # Standard lot
            pnl_percent = (current_price - position.entry_price) / position.entry_price
        else:
            pnl = (position.entry_price - current_price) * position.size * 100000
            pnl_percent = (position.entry_price - current_price) / position.entry_price
        
        position.current_price = current_price
        position.pnl = pnl
        position.pnl_percent = pnl_percent
        
        # Check stop loss
        if position.direction == 'long' and current_price <= position.entry_price * (1 - 0.005):  # 50 pips
            await self.close_position(symbol, pnl, "Stop loss hit")
        elif position.direction == 'short' and current_price >= position.entry_price * (1 + 0.005):
            await self.close_position(symbol, pnl, "Stop loss hit")
        
        # Check take profit
        elif position.direction == 'long' and current_price >= position.entry_price * (1 + 0.015):  # 150 pips
            await self.close_position(symbol, pnl, "Take profit hit")
        elif position.direction == 'short' and current_price <= position.entry_price * (1 - 0.015):
            await self.close_position(symbol, pnl, "Take profit hit")
        
        # Trailing stop logic (optional)
        elif abs(pnl_percent) > 0.01:  # 1% profit
            # Implement trailing stop
            pass
    
    async def close_position(self, symbol: str, pnl: float, reason: str):
        """Close a position and update metrics"""
        close_result = await self.execution.close_position(symbol)
        
        if close_result['success']:
            self.risk_agent.close_position(symbol, pnl)
            logger.info(f"Position closed: {symbol}, Reason: {reason}, P&L: ${pnl:.2f}")
            
            # Update win rate tracking
            current_win_rate = self.risk_agent.get_daily_win_rate()
            if current_win_rate >= self.config.WIN_RATE_TARGET:
                logger.success(f"Target win rate achieved: {current_win_rate:.2%}")
    
    async def train_initial_model(self):
        """Train the initial XGBoost model"""
        logger.info("Training initial model...")
        
        # Download historical data
        historical_data = await self.data_ingestion.download_historical_data(
            self.config.SYMBOLS[0],  # Start with EUR/USD
            days=365 * 3  # 3 years of data
        )
        
        # Prepare features and train
        X, y = self.predictor.prepare_features(historical_data)
        metrics = self.predictor.train(X, y)
        
        # Save model
        self.predictor.save(self.config.MODELS_DIR / "xgboost_model.joblib")
        
        logger.info(f"Initial training complete - Accuracy: {metrics['accuracy']:.3f}, "
                   f"Precision: {metrics['precision']:.3f}")
    
    async def retrain_model(self):
        """Retrain model with recent data"""
        logger.info("Retraining model with recent data...")
        
        # Get recent data
        recent_data = await self.data_ingestion.get_recent_data(
            days=30,
            timeframe=self.config.PRIMARY_TIMEFRAME
        )
        
        # Retrain
        X, y = self.predictor.prepare_features(recent_data)
        metrics = self.predictor.train(X, y)
        
        # Save new model
        self.predictor.save(self.config.MODELS_DIR / "xgboost_model.joblib")
        
        self.trade_count = 0
        logger.info(f"Retraining complete - New accuracy: {metrics['accuracy']:.3f}")
    
    def calculate_sl_tp(self, market_data: pd.DataFrame, prediction: int, confidence: float) -> tuple:
        """Calculate dynamic stop loss and take profit levels"""
        current_price = market_data['close'].iloc[-1]
        atr = market_data['atr'].iloc[-1] if 'atr' in market_data.columns else 0.001
        
        # Adjust risk based on confidence
        confidence_multiplier = confidence / 0.7  # Base at 70% confidence
        
        if prediction == 1:  # Long
            stop_loss = current_price - (atr * 1.5 * confidence_multiplier)
            take_profit = current_price + (atr * 3 * confidence_multiplier)
        else:  # Short
            stop_loss = current_price + (atr * 1.5 * confidence_multiplier)
            take_profit = current_price - (atr * 3 * confidence_multiplier)
        
        return stop_loss, take_profit
    
    def stop(self):
        """Stop the trading system"""
        self.running = False
        logger.info("Trading system stopped")
    
    def get_performance_metrics(self) -> Dict:
        """Get current system performance metrics"""
        return {
            'equity': self.risk_agent.current_equity,
            'peak_equity': self.risk_agent.peak_equity,
            'drawdown': self.risk_agent.max_drawdown_reached,
            'daily_win_rate': self.risk_agent.get_daily_win_rate(),
            'total_trades': self.trade_count,
            'kill_switch': self.risk_agent.kill_switch_engaged,
            'active_positions': len(self.risk_agent.positions)
        }