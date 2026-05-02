import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import deque
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
import joblib
from loguru import logger

class AdaptiveLearner:
    """
    Online learning model that adapts to changing market conditions
    Retrains incrementally every N trades to maintain performance
    """
    
    def __init__(self, config):
        self.config = config
        self.model = SGDClassifier(
            loss='log_loss',
            penalty='l2',
            alpha=0.0001,
            learning_rate='adaptive',
            eta0=0.01,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.trade_buffer = deque(maxlen=500)  # Store last 500 trades
        self.feature_buffer = deque(maxlen=500)
        self.is_fitted = False
        self.performance_history = deque(maxlen=100)
        
    def partial_fit(self, X: np.ndarray, y: np.ndarray):
        """
        Incrementally train the model on new data
        """
        if not self.is_fitted:
            # First fit
            X_scaled = self.scaler.fit_transform(X)
            self.model.partial_fit(X_scaled, y, classes=[0, 1])
            self.is_fitted = True
        else:
            # Subsequent updates
            X_scaled = self.scaler.transform(X)
            self.model.partial_fit(X_scaled, y)
        
        logger.debug(f"Adaptive learner updated with {len(X)} samples")
    
    def predict(self, X: np.ndarray) -> Tuple[int, float]:
        """
        Predict direction and confidence
        """
        if not self.is_fitted:
            return 0, 0.5
        
        X_scaled = self.scaler.transform(X.reshape(1, -1))
        prediction = self.model.predict(X_scaled)[0]
        
        # Get probability if available
        try:
            proba = self.model.predict_proba(X_scaled)[0]
            confidence = float(proba[prediction])
        except:
            confidence = 0.5
        
        return int(prediction), confidence
    
    def update_from_trade(self, features: np.ndarray, outcome: int):
        """
        Update model based on trade outcome
        outcome: 1 for winning trade, 0 for losing trade
        """
        self.trade_buffer.append(outcome)
        self.feature_buffer.append(features)
        
        # Retrain every 50 trades
        if len(self.trade_buffer) >= 50 and len(self.trade_buffer) % 10 == 0:
            X_batch = np.array(list(self.feature_buffer))
            y_batch = np.array(list(self.trade_buffer))
            self.partial_fit(X_batch, y_batch)
            
            # Calculate recent performance
            recent_win_rate = np.mean(list(self.trade_buffer)[-50:])
            self.performance_history.append(recent_win_rate)
            logger.info(f"Adaptive learner retrained - Recent win rate: {recent_win_rate:.2%}")
    
    def detect_regime_shift(self, current_features: np.ndarray) -> bool:
        """
        Detect if market regime has shifted significantly
        """
        if len(self.feature_buffer) < 100:
            return False
        
        # Compare recent feature distribution to historical
        historical = np.array(list(self.feature_buffer))[-100:]
        current_mean = current_features.mean()
        historical_mean = historical.mean(axis=0).mean()
        
        # If mean shift > 2 standard deviations, regime may have changed
        threshold = historical.std(axis=0).mean() * 2
        
        if abs(current_mean - historical_mean) > threshold:
            logger.warning(f"Potential regime shift detected: {current_mean:.4f} vs {historical_mean:.4f}")
            return True
        
        return False
    
    def reset(self):
        """
        Reset the model (used after regime shift)
        """
        self.model = SGDClassifier(
            loss='log_loss',
            penalty='l2',
            alpha=0.0001,
            learning_rate='adaptive',
            eta0=0.01,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.trade_buffer.clear()
        self.feature_buffer.clear()
        logger.info("Adaptive learner reset due to regime shift")
    
    def save(self, path: str):
        """Save model to disk"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'is_fitted': self.is_fitted
        }, path)
        logger.info(f"Adaptive learner saved to {path}")
    
    def load(self, path: str):
        """Load model from disk"""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.is_fitted = data['is_fitted']
        logger.info(f"Adaptive learner loaded from {path}")