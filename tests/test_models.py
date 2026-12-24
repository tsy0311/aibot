"""
Unit tests for ML models
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import config
from src.models.xgboost_model import XGBoostPredictor
from src.models.ensemble import EnsembleModel
from src.models.adaptive_learner import AdaptiveLearner

class TestXGBoostModel:
    """Test XGBoost model functionality"""
    
    def setup_method(self):
        self.model = XGBoostPredictor(config)
        
    def test_model_initialization(self):
        """Test model initializes correctly"""
        assert self.model is not None
        assert hasattr(self.model, 'params')
        
    def test_feature_preparation(self):
        """Test feature preparation creates correct shape"""
        # Create sample data: needs > 215 rows (200-period SMA + 15-row forward label)
        dates = pd.date_range(start='2024-01-01', periods=300, freq='15min')
        df = pd.DataFrame({
            'open': np.random.randn(300) + 1.1,
            'high': np.random.randn(300) + 1.12,
            'low': np.random.randn(300) + 1.08,
            'close': np.random.randn(300) + 1.1,
            'volume': np.random.randint(1000, 10000, 300)
        }, index=dates)
        
        X, y = self.model.prepare_features(df)
        
        assert len(X) > 0
        assert len(y) > 0
        assert X.shape[0] == y.shape[0]
    
    def test_prediction_output(self):
        """Test prediction returns correct format"""
        # Skip if model not trained
        if self.model.model is None:
            return
        
        dates = pd.date_range(start='2024-01-01', periods=200, freq='15min')
        df = pd.DataFrame({
            'open': np.random.randn(200) + 1.1,
            'high': np.random.randn(200) + 1.12,
            'low': np.random.randn(200) + 1.08,
            'close': np.random.randn(200) + 1.1,
            'volume': np.random.randint(1000, 10000, 200)
        }, index=dates)
        
        direction, confidence = self.model.predict(df)
        
        assert direction in [0, 1]
        assert 0 <= confidence <= 1

class TestEnsembleModel:
    """Test ensemble model functionality"""
    
    def setup_method(self):
        self.model = EnsembleModel(config)
        self.model.initialize_models()
    
    def test_ensemble_initialization(self):
        """Test ensemble initializes correctly"""
        assert len(self.model.models) == 3
        assert 'xgb' in self.model.models
        assert 'rf' in self.model.models
        assert 'lr' in self.model.models

class TestAdaptiveLearner:
    """Test adaptive learning model"""
    
    def setup_method(self):
        self.model = AdaptiveLearner(config)
    
    def test_adaptive_prediction(self):
        """Test adaptive model makes predictions"""
        X = np.random.randn(10, 20)
        direction, confidence = self.model.predict(X[0])
        
        assert direction in [0, 1]
        assert 0 <= confidence <= 1

def run_tests():
    """Run all tests"""
    pytest.main([__file__, '-v', '--tb=short'])

if __name__ == "__main__":
    run_tests()