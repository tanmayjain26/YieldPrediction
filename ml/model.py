import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import json
from datetime import datetime
import os

class CropYieldPredictor:
    def __init__(self, model_params=None):
        self.model_params = model_params or {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': 42
        }
        self.model = RandomForestRegressor(**self.model_params)
        self.feature_importance = None
        self.cv_scores = None
        self.best_params = None
        self.training_history = []
    
    def tune_hyperparameters(self, X_train, y_train, param_grid=None):
        """
        Perform hyperparameter tuning using GridSearchCV
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        
        grid_search = GridSearchCV(
            RandomForestRegressor(random_state=42),
            param_grid,
            cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        self.best_params = grid_search.best_params_
        self.model = RandomForestRegressor(**self.best_params)
        
        return self.best_params
    
    def train(self, X_train, y_train, tune_params=True):
        """
        Train the model using the provided data with optional hyperparameter tuning
        """
        if tune_params:
            self.tune_hyperparameters(X_train, y_train)
        
        self.model.fit(X_train, y_train)
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Record training metrics
        train_pred = self.predict(X_train)
        train_metrics = self._calculate_metrics(y_train, train_pred)
        self.training_history.append({
            'timestamp': datetime.now().isoformat(),
            'model_params': self.model.get_params(),
            'metrics': train_metrics,
            'feature_importance': self.feature_importance.to_dict()
        })
    
    def cross_validate(self, X, y, n_splits=5):
        """
        Perform cross-validation and return scores
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        self.cv_scores = {
            'mse': -cross_val_score(self.model, X, y, scoring='neg_mean_squared_error', cv=kf),
            'mae': -cross_val_score(self.model, X, y, scoring='neg_mean_absolute_error', cv=kf),
            'r2': cross_val_score(self.model, X, y, scoring='r2', cv=kf)
        }
        return self.cv_scores
    
    def predict(self, X):
        """
        Make predictions using the trained model
        """
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model performance with detailed metrics
        """
        predictions = self.predict(X_test)
        return self._calculate_metrics(y_test, predictions)
    
    def _calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive model evaluation metrics
        """
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Calculate additional metrics
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        explained_variance = 1 - np.var(y_true - y_pred) / np.var(y_true)
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2_score': r2,
            'mape': mape,
            'explained_variance': explained_variance
        }
    
    def save_model(self, model_dir='models'):
        """
        Save the trained model and its metadata to disk
        """
        os.makedirs(model_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save the model
        model_path = os.path.join(model_dir, f'crop_yield_model_{timestamp}.joblib')
        joblib.dump(self.model, model_path)
        
        # Save model metadata
        metadata = {
            'model_params': self.model.get_params(),
            'feature_importance': self.feature_importance.to_dict() if self.feature_importance is not None else None,
            'cv_scores': self.cv_scores,
            'training_history': self.training_history,
            'timestamp': timestamp
        }
        
        metadata_path = os.path.join(model_dir, f'model_metadata_{timestamp}.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return model_path, metadata_path
    
    @staticmethod
    def load_model(model_path, metadata_path=None):
        """
        Load a trained model and its metadata from disk
        """
        model = joblib.load(model_path)
        metadata = None
        
        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        
        predictor = CropYieldPredictor()
        predictor.model = model
        
        if metadata:
            predictor.feature_importance = pd.DataFrame(metadata['feature_importance']) if metadata['feature_importance'] else None
            predictor.cv_scores = metadata['cv_scores']
            predictor.training_history = metadata['training_history']
        
        return predictor