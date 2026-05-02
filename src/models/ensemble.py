import numpy as np
from typing import Dict, List, Tuple
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from loguru import logger

class EnsembleModel:
    """Ensemble of multiple ML models for robust predictions"""
    
    def __init__(self, config):
        self.config = config
        self.models = {}
        self.voting_classifier = None
        self.weights = {'xgb': 0.5, 'rf': 0.3, 'lr': 0.2}
        
    def initialize_models(self):
        """Initialize individual models"""
        
        # XGBoost
        self.models['xgb'] = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.01,
            objective='binary:logistic',
            random_state=42
        )
        
        # Random Forest
        self.models['rf'] = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        )
        
        # Logistic Regression
        self.models['lr'] = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        )
        
        # Voting classifier
        estimators = [(name, model) for name, model in self.models.items()]
        self.voting_classifier = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=[self.weights['xgb'], self.weights['rf'], self.weights['lr']]
        )
        
        logger.info("Ensemble models initialized")
    
    def train(self, X: np.ndarray, y: np.ndarray):
        """Train all models"""
        for name, model in self.models.items():
            model.fit(X, y)
            logger.info(f"Trained {name}")
        
        self.voting_classifier.fit(X, y)
        logger.info("Ensemble training complete")
    
    def predict(self, X: np.ndarray) -> Tuple[int, float]:
        """Predict using ensemble"""
        # Get probabilities from each model
        probas = []
        for name, model in self.models.items():
            proba = model.predict_proba(X)[:, 1]
            probas.append(proba * self.weights[name])
        
        # Weighted average probability
        ensemble_proba = np.sum(probas, axis=0)
        
        # Get voting classifier prediction
        ensemble_pred = self.voting_classifier.predict(X)
        
        # Return prediction and confidence
        confidence = float(ensemble_proba[0]) if len(ensemble_proba) > 0 else 0.5
        return int(ensemble_pred[0]), confidence
    
    def update_weights(self, recent_performance: Dict):
        """Dynamically update model weights based on recent performance"""
        # This would adjust weights based on which model performed best recently
        pass