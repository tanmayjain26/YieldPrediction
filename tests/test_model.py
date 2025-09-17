import unittest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os
import json
import joblib
from datetime import datetime, date

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.model import CropYieldPredictor
from ml.train import ModelTrainer
from ml.experiment_tracker import ExperimentTracker

class TestCropYieldPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test data and model instance"""
        cls.test_data = pd.DataFrame({
            'field_size': np.random.uniform(1, 100, 100),
            'rainfall': np.random.uniform(500, 2000, 100),
            'temperature': np.random.uniform(20, 35, 100),
            'humidity': np.random.uniform(40, 80, 100),
            'soil_ph': np.random.uniform(5.5, 7.5, 100),
            'irrigation_frequency': np.random.randint(0, 30, 100),
            'fertilizer_quantity': np.random.uniform(50, 200, 100),
            'irrigation_type_irrigated': np.random.randint(0, 2, 100),
            'soil_type_loamy': np.random.randint(0, 2, 100),
            'farming_type_organic': np.random.randint(0, 2, 100),
            'pesticide_used': np.random.randint(0, 2, 100),
            'state_maharashtra': np.random.randint(0, 2, 100),
            'crop_type_wheat': np.random.randint(0, 2, 100),
            'yield': np.random.uniform(20, 50, 100)
        })
        
        cls.model = CropYieldPredictor(
            model_type='random_forest',
            hyperparameters={
                'n_estimators': 100,
                'max_depth': 10
            }
        )
    
    def test_model_initialization(self):
        """Test model initialization with different parameters"""
        model = CropYieldPredictor(
            model_type='random_forest',
            hyperparameters={'n_estimators': 50}
        )
        self.assertIsNotNone(model.model)
        self.assertEqual(model.model_type, 'random_forest')
        self.assertEqual(model.hyperparameters['n_estimators'], 50)
    
    def test_model_training(self):
        """Test model training process"""
        X = self.test_data.drop('yield', axis=1)
        y = self.test_data['yield']
        
        # Train model
        metrics = self.model.train(X, y)
        
        # Check if metrics are computed
        self.assertIn('r2_score', metrics)
        self.assertIn('mae', metrics)
        self.assertIn('rmse', metrics)
        
        # Check if metrics are reasonable
        self.assertGreaterEqual(metrics['r2_score'], 0)
        self.assertLessEqual(metrics['r2_score'], 1)
        self.assertGreaterEqual(metrics['mae'], 0)
        self.assertGreaterEqual(metrics['rmse'], 0)
    
    def test_model_prediction(self):
        """Test model prediction functionality"""
        # Train model first
        X = self.test_data.drop('yield', axis=1)
        y = self.test_data['yield']
        self.model.train(X, y)
        
        # Make predictions
        predictions = self.model.predict(X)
        
        # Check predictions shape and values
        self.assertEqual(len(predictions), len(X))
        self.assertTrue(all(pred >= 0 for pred in predictions))
    
    def test_feature_importance(self):
        """Test feature importance calculation"""
        X = self.test_data.drop('yield', axis=1)
        y = self.test_data['yield']
        self.model.train(X, y)
        
        importance = self.model.get_feature_importance()
        
        # Check if importance dict is correct
        self.assertEqual(len(importance), len(X.columns))
        self.assertTrue(all(imp >= 0 for imp in importance.values()))
        self.assertAlmostEqual(sum(importance.values()), 1.0, places=5)
    
    def test_model_save_load(self):
        """Test model saving and loading functionality"""
        X = self.test_data.drop('yield', axis=1)
        y = self.test_data['yield']
        self.model.train(X, y)
        
        # Save model
        save_path = "test_model.joblib"
        metadata_path = "test_model_metadata.json"
        self.model.save(save_path, metadata_path)
        
        # Check if files exist
        self.assertTrue(os.path.exists(save_path))
        self.assertTrue(os.path.exists(metadata_path))
        
        # Load model
        new_model = CropYieldPredictor()
        new_model.load(save_path, metadata_path)
        
        # Compare predictions
        original_preds = self.model.predict(X)
        loaded_preds = new_model.predict(X)
        np.testing.assert_array_almost_equal(original_preds, loaded_preds)
        
        # Clean up
        os.remove(save_path)
        os.remove(metadata_path)
    
    def test_cross_validation(self):
        """Test cross-validation functionality"""
        X = self.test_data.drop('yield', axis=1)
        y = self.test_data['yield']
        
        cv_scores = self.model.cross_validate(X, y, cv=5)
        
        # Check if CV scores are computed
        self.assertEqual(len(cv_scores['r2_scores']), 5)
        self.assertEqual(len(cv_scores['mae_scores']), 5)
        self.assertEqual(len(cv_scores['rmse_scores']), 5)
        
        # Check if mean scores are reasonable
        self.assertGreaterEqual(np.mean(cv_scores['r2_scores']), 0)
        self.assertLessEqual(np.mean(cv_scores['r2_scores']), 1)

if __name__ == '__main__':
    unittest.main()