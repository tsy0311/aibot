"""
Unit tests for risk management
"""

import pytest
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import config
from src.agents.risk_agent import RiskAgent
from src.trading.risk_manager import RiskManager

class TestRiskAgent:
    """Test Risk Agent functionality"""
    
    def setup_method(self):
        self.risk_agent = RiskAgent(config)
    
    def test_trade_approval_basic(self):
        """Test basic trade approval logic"""
        signal = {
            'symbol': 'EUR/USD',
            'size': 0.02,
            'confidence': 0.75,
            'direction': 'long'
        }
        
        approved, reason = self.risk_agent.approve_trade(signal)
        
        assert isinstance(approved, bool)
        assert isinstance(reason, str)
    
    def test_daily_loss_limit(self):
        """Test daily loss limit enforcement"""
        # Simulate reaching daily loss limit
        self.risk_agent.daily_pnl = -self.risk_agent.config.INITIAL_CAPITAL * 0.06
        
        signal = {
            'symbol': 'EUR/USD',
            'size': 0.02,
            'confidence': 0.75,
            'direction': 'long'
        }
        
        approved, reason = self.risk_agent.approve_trade(signal)
        
        # Should be rejected due to daily loss limit
        assert approved == False
        assert 'daily loss' in reason.lower()
    
    def test_position_sizing(self):
        """Test position size calculation"""
        signal = {
            'stop_loss_pips': 50,
            'confidence': 0.75
        }
        
        size = self.risk_agent.get_position_size(signal, 10000)
        
        assert size > 0
        assert size <= self.risk_agent.config.MAX_POSITION_SIZE * 10000 / 10

class TestRiskManager:
    """Test Risk Manager functionality"""
    
    def setup_method(self):
        self.rm = RiskManager(config)
    
    def test_portfolio_risk_check(self):
        """Test portfolio risk limits"""
        new_position = {
            'symbol': 'EUR/USD',
            'size': 0.05
        }
        
        approved, reason = self.rm.check_portfolio_risk(new_position)
        
        assert isinstance(approved, bool)
    
    def test_position_sizing_calculation(self):
        """Test position sizing logic"""
        signal = {'confidence': 0.75}
        size = self.rm.calculate_position_size(signal, 0.005)
        
        assert 0.005 <= size <= 0.15

def run_tests():
    """Run all tests"""
    pytest.main([__file__, '-v', '--tb=short'])

if __name__ == "__main__":
    run_tests()