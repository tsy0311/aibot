import asyncio
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from datetime import datetime, timedelta
from loguru import logger

from src.models.xgboost_model import XGBoostPredictor
from src.models.ensemble import EnsembleModel
from src.models.adaptive_learner import AdaptiveLearner
from src.data.features import FeatureEngineer

class PredictionAgent:
    """
    Coordinated prediction using multiple models with voting mechanism
    """
    
    def __init__(self, config):
        self.config = config
        self.feature_engineer = FeatureEngineer(config)
        
        # Initialize models
        self.xgboost = XGBoostPredictor(config)
        self.ensemble = EnsembleModel(config)
        self.adaptive = AdaptiveLearner(config)
        
        # Model weights (dynamic)
        self.model_weights = {
            'xgboost': 0.5,
            'ensemble': 0.3,
            'adaptive': 0.2
        }
        
        # Performance tracking
        self.model_performance = {
            'xgboost': [],
            'ensemble': [],
            'adaptive': []
        }
        
        self.last_prediction_time = None
        self.prediction_cache = {}
        
    async def get_prediction(self, market_data: pd.DataFrame) -> Tuple[int, float, Dict]:
        """
        Get combined prediction from all models
        Returns: (direction, confidence, details)
        """
        
        # Create features
        features_df = self.feature_engineer.create_features(market_data)
        
        if len(features_df) < 100:
            return 0, 0.0, {'error': 'Insufficient data'}
        
        # Get individual predictions
        predictions = {}
        
        # XGBoost
        try:
            xgb_dir, xgb_conf = self.xgboost.predict(features_df)
            predictions['xgboost'] = {'direction': xgb_dir, 'confidence': xgb_conf}
        except Exception as e:
            logger.error(f"XGBoost prediction failed: {e}")
            predictions['xgboost'] = {'direction': 0, 'confidence': 0.5}
        
        # Ensemble
        try:
            X_features = features_df.iloc[-1:].values
            if len(X_features) > 0:
                ensemble_dir, ensemble_conf = self.ensemble.predict(X_features)
                predictions['ensemble'] = {'direction': ensemble_dir, 'confidence': ensemble_conf}
            else:
                predictions['ensemble'] = {'direction': 0, 'confidence': 0.5}
        except Exception as e:
            logger.error(f"Ensemble prediction failed: {e}")
            predictions['ensemble'] = {'direction': 0, 'confidence': 0.5}
        
        # Adaptive
        try:
            X_features = features_df.iloc[-1:].values.flatten()
            adaptive_dir, adaptive_conf = self.adaptive.predict(X_features)
            predictions['adaptive'] = {'direction': adaptive_dir, 'confidence': adaptive_conf}
        except Exception as e:
            logger.error(f"Adaptive prediction failed: {e}")
            predictions['adaptive'] = {'direction': 0, 'confidence': 0.5}
        
        # Weighted voting
        total_weight = sum(self.model_weights.values())
        weighted_direction = 0
        weighted_confidence = 0
        
        for model_name, pred in predictions.items():
            weight = self.model_weights.get(model_name, 0.2) / total_weight
            weighted_direction += pred['direction'] * weight
            weighted_confidence += pred['confidence'] * weight
        
        final_direction = 1 if weighted_direction > 0.5 else 0
        final_confidence = weighted_confidence
        
        # Cache result
        self.prediction_cache = {
            'direction': final_direction,
            'confidence': final_confidence,
            'timestamp': datetime.now(),
            'individual': predictions,
            'weights': self.model_weights
        }
        
        self.last_prediction_time = datetime.now()
        
        logger.debug(f"Prediction: {'LONG' if final_direction == 1 else 'SHORT'} "
                    f"with {final_confidence:.2%} confidence")
        
        return final_direction, final_confidence, self.prediction_cache
    
    def update_model_weights(self, trade_outcome: Dict):
        """
        Update model weights based on prediction accuracy
        """
        # Get which model's prediction was most accurate
        if 'individual' not in self.prediction_cache:
            return
        
        actual_outcome = 1 if trade_outcome['pnl'] > 0 else 0
        
        for model_name, pred in self.prediction_cache['individual'].items():
            if pred['direction'] == actual_outcome:
                # Increase weight for correct predictions
                self.model_weights[model_name] = min(0.6, self.model_weights[model_name] * 1.05)
                
                # Track performance
                self.model_performance[model_name].append(1)
            else:
                # Decrease weight for incorrect predictions
                self.model_weights[model_name] = max(0.1, self.model_weights[model_name] * 0.95)
                
                # Track performance
                self.model_performance[model_name].append(0)
            
            # Keep performance history manageable
            if len(self.model_performance[model_name]) > 100:
                self.model_performance[model_name] = self.model_performance[model_name][-100:]
        
        # Normalize weights
        total = sum(self.model_weights.values())
        for model_name in self.model_weights:
            self.model_weights[model_name] /= total
        
        logger.info(f"Updated model weights: XGB={self.model_weights['xgboost']:.2f}, "
                   f"Ensemble={self.model_weights['ensemble']:.2f}, "
                   f"Adaptive={self.model_weights['adaptive']:.2f}")
    
    async def retrain_models(self, historical_data: pd.DataFrame):
        """
        Retrain all models with latest data
        """
        logger.info("Starting model retraining...")
        
        # Prepare features
        features_df = self.feature_engineer.create_features(historical_data)
        X, y = self._prepare_training_data(features_df)
        
        # Retrain XGBoost
        if len(X) > 1000:
            self.xgboost.train(X, y)
            self.xgboost.save(self.config.MODELS_DIR / "xgboost_model.joblib")
        
        # Retrain Ensemble
        if len(X) > 1000:
            self.ensemble.initialize_models()
            self.ensemble.train(X[:int(len(X)*0.8)], y[:int(len(y)*0.8)])
        
        logger.info("Model retraining complete")
    
    def _prepare_training_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data from features
        """
        # Create target (15-minute forward return)
        df['future_return'] = df['close'].shift(-15).pct_change(15)
        df['target'] = (df['future_return'] > 0.0003).astype(int)
        
        # Select feature columns
        feature_cols = [col for col in df.columns if col not in ['target', 'future_return']]
        
        # Remove NaN
        df = df.dropna()
        
        X = df[feature_cols].values
        y = df['target'].values
        
        return X, y
    
    def get_performance_metrics(self) -> Dict:
        """
        Get prediction performance metrics
        """
        metrics = {}
        
        for model_name, performance in self.model_performance.items():
            if performance:
                accuracy = sum(performance) / len(performance)
                metrics[f'{model_name}_accuracy'] = accuracy
        
        metrics['combined_win_rate'] = sum(self.model_performance.get('xgboost', [])) / max(len(self.model_performance.get('xgboost', [])), 1)
        
        return metrics