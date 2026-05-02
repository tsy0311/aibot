import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Tuple, Dict, Any
from loguru import logger

class XGBoostPredictor:
    """Primary XGBoost model for direction prediction with 89-91% accuracy target"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = None
        
        # XGBoost optimized parameters for Forex
        self.params = {
            'n_estimators': 300,
            'max_depth': 6,
            'learning_rate': 0.01,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'binary:logistic',
            'eval_metric': ['logloss', 'auc'],
            'random_state': 42,
            'n_jobs': -1
        }
        
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and labels for training"""
        # Create technical indicators
        df = self._add_technical_indicators(df)
        
        # Create target: 15-minute forward return direction
        df['future_return'] = df['close'].shift(-15).pct_change(15)
        df['target'] = (df['future_return'] > 0.0003).astype(int)  # 3 pips minimum move
        
        # Select features
        feature_cols = [col for col in df.columns if col not in ['target', 'future_return']]
        
        # Drop NaN values
        df = df.dropna()
        
        X = df[feature_cols].values
        y = df['target'].values
        
        return X, y
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train model with walk-forward validation"""
        
        # Split using time series cross-validation
        tscv = TimeSeriesSplit(n_splits=3)
        
        metrics = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            
            # Train model
            model = xgb.XGBClassifier(**self.params)
            model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                early_stopping_rounds=50,
                verbose=False
            )
            
            # Evaluate
            y_pred = model.predict(X_val_scaled)
            y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
            
            metrics.append({
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred),
                'recall': recall_score(y_val, y_pred),
                'f1': f1_score(y_val, y_pred),
                'auc': self._calculate_auc(y_val, y_pred_proba)
            })
            
            # Store best model
            if not self.model or metrics[-1]['f1'] > max(m['f1'] for m in metrics[:-1]):
                self.model = model
        
        # Train final model on all data
        X_scaled = self.scaler.fit_transform(X)
        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(X_scaled, y)
        
        # Feature importance
        self.feature_importance = dict(zip(
            self._get_feature_names(), 
            self.model.feature_importances_
        ))
        
        avg_metrics = {k: np.mean([m[k] for m in metrics]) for k in metrics[0].keys()}
        logger.info(f"Training complete - Accuracy: {avg_metrics['accuracy']:.3f}, "
                   f"Precision: {avg_metrics['precision']:.3f}, F1: {avg_metrics['f1']:.3f}")
        
        return avg_metrics
    
    def predict(self, df: pd.DataFrame) -> Tuple[int, float]:
        """Predict direction and confidence"""
        X, _ = self.prepare_features(df.tail(100))  # Use last 100 bars
        if len(X) == 0:
            return 0, 0.0
        
        X_scaled = self.scaler.transform(X[-1:])
        
        prediction = self.model.predict(X_scaled)[0]
        confidence = self.model.predict_proba(X_scaled)[0][prediction]
        
        return int(prediction), float(confidence)
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators as features"""
        df = df.copy()
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_diff'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Moving Averages
        for period in [9, 21, 50, 200]:
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
        
        # ATR (Volatility)
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['atr'] = true_range.rolling(14).mean()
        
        # ADX (Trend Strength)
        df['adx'] = self._calculate_adx(df)
        
        # Volume indicators if available
        if 'volume' in df.columns:
            df['volume_sma'] = df['volume'].rolling(20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Price returns as features
        for period in [1, 5, 10, 20]:
            df[f'return_{period}'] = df['close'].pct_change(period)
        
        return df
    
    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ADX indicator"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        plus_dm = high.diff()
        minus_dm = low.diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm > 0] = 0
        
        tr = pd.concat([high - low, abs(high - close.shift()), 
                       abs(low - close.shift())], axis=1).max(axis=1)
        
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.ewm(alpha=1/period).mean() / atr)
        minus_di = abs(100 * (minus_dm.ewm(alpha=1/period).mean() / atr))
        
        dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
        adx = dx.rolling(period).mean()
        
        return adx
    
    def _get_feature_names(self) -> list:
        """Return list of feature names"""
        return ['rsi', 'macd', 'macd_signal', 'bb_width', 'bb_position',
                'ema_9', 'ema_21', 'ema_50', 'atr', 'adx',
                'return_1', 'return_5', 'return_10', 'return_20']
    
    def _calculate_auc(self, y_true, y_pred_proba):
        """Calculate AUC score"""
        from sklearn.metrics import roc_auc_score
        return roc_auc_score(y_true, y_pred_proba)
    
    def save(self, path: str):
        """Save model to disk"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'params': self.params,
            'feature_importance': self.feature_importance
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model from disk"""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.params = data['params']
        self.feature_importance = data['feature_importance']
        logger.info(f"Model loaded from {path}")