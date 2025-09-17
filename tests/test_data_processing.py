import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.train import ModelTrainer
from data.data_preprocessing import DataPreprocessor

class TestDataProcessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test data"""
        # Create sample weather data
        cls.weather_data = pd.DataFrame({
            'date': pd.date_range(start='2023-01-01', periods=100),
            'temperature': np.random.uniform(20, 35, 100),
            'rainfall': np.random.uniform(0, 100, 100),
            'humidity': np.random.uniform(40, 80, 100),
            'state': ['Maharashtra'] * 100,
            'district': ['Pune'] * 100
        })
        
        # Create sample soil data
        cls.soil_data = pd.DataFrame({
            'state': ['Maharashtra'] * 50,
            'district': ['Pune'] * 50,
            'soil_type': ['loamy'] * 50,
            'ph_value': np.random.uniform(5.5, 7.5, 50),
            'organic_matter': np.random.uniform(1, 5, 50),
            'nitrogen': np.random.uniform(100, 300, 50),
            'phosphorus': np.random.uniform(10, 50, 50),
            'potassium': np.random.uniform(100, 300, 50)
        })
        
        # Create sample crop data
        cls.crop_data = pd.DataFrame({
            'state': ['Maharashtra'] * 75,
            'district': ['Pune'] * 75,
            'crop_type': ['wheat'] * 75,
            'yield': np.random.uniform(20, 50, 75),
            'year': [2023] * 75,
            'season': ['rabi'] * 75
        })
        
        cls.preprocessor = DataPreprocessor()
    
    def test_weather_data_processing(self):
        """Test weather data preprocessing"""
        processed_weather = self.preprocessor.process_weather_data(self.weather_data.copy())
        
        # Check if all required columns exist
        required_columns = ['temperature', 'rainfall', 'humidity', 'state', 'district']
        for col in required_columns:
            self.assertIn(col, processed_weather.columns)
        
        # Check if data is properly aggregated
        self.assertLessEqual(len(processed_weather), len(self.weather_data))
        
        # Check if there are no missing values
        self.assertEqual(processed_weather.isnull().sum().sum(), 0)
    
    def test_soil_data_processing(self):
        """Test soil data preprocessing"""
        processed_soil = self.preprocessor.process_soil_data(self.soil_data.copy())
        
        # Check if all required columns exist
        required_columns = ['soil_type', 'ph_value', 'organic_matter', 'state', 'district']
        for col in required_columns:
            self.assertIn(col, processed_soil.columns)
        
        # Check if categorical variables are properly encoded
        self.assertTrue(all(isinstance(val, (int, float)) for val in processed_soil['soil_type']))
        
        # Check if there are no missing values
        self.assertEqual(processed_soil.isnull().sum().sum(), 0)
    
    def test_crop_data_processing(self):
        """Test crop data preprocessing"""
        processed_crop = self.preprocessor.process_crop_data(self.crop_data.copy())
        
        # Check if all required columns exist
        required_columns = ['crop_type', 'yield', 'state', 'district']
        for col in required_columns:
            self.assertIn(col, processed_crop.columns)
        
        # Check if categorical variables are properly encoded
        self.assertTrue(all(isinstance(val, (int, float)) for val in processed_crop['crop_type']))
        
        # Check if there are no missing values
        self.assertEqual(processed_crop.isnull().sum().sum(), 0)
    
    def test_data_merging(self):
        """Test data merging functionality"""
        # Process individual datasets
        processed_weather = self.preprocessor.process_weather_data(self.weather_data.copy())
        processed_soil = self.preprocessor.process_soil_data(self.soil_data.copy())
        processed_crop = self.preprocessor.process_crop_data(self.crop_data.copy())
        
        # Merge datasets
        merged_data = self.preprocessor.merge_datasets(
            weather_data=processed_weather,
            soil_data=processed_soil,
            crop_data=processed_crop
        )
        
        # Check if merged data contains all necessary features
        expected_features = [
            'temperature', 'rainfall', 'humidity',  # Weather features
            'soil_type', 'ph_value', 'organic_matter',  # Soil features
            'crop_type', 'yield'  # Crop features
        ]
        for feature in expected_features:
            self.assertIn(feature, merged_data.columns)
        
        # Check if there are no missing values
        self.assertEqual(merged_data.isnull().sum().sum(), 0)
    
    def test_feature_scaling(self):
        """Test feature scaling functionality"""
        # Process and merge data
        processed_weather = self.preprocessor.process_weather_data(self.weather_data.copy())
        processed_soil = self.preprocessor.process_soil_data(self.soil_data.copy())
        processed_crop = self.preprocessor.process_crop_data(self.crop_data.copy())
        
        merged_data = self.preprocessor.merge_datasets(
            weather_data=processed_weather,
            soil_data=processed_soil,
            crop_data=processed_crop
        )
        
        # Scale features
        scaled_data = self.preprocessor.scale_features(merged_data)
        
        # Check if numerical features are scaled properly
        numerical_features = ['temperature', 'rainfall', 'humidity', 'ph_value', 'organic_matter']
        for feature in numerical_features:
            if feature in scaled_data.columns:
                self.assertAlmostEqual(scaled_data[feature].mean(), 0, places=1)
                self.assertAlmostEqual(scaled_data[feature].std(), 1, places=1)
    
    def test_data_validation(self):
        """Test data validation functionality"""
        # Create data with invalid values
        invalid_weather = self.weather_data.copy()
        invalid_weather.loc[0, 'temperature'] = -100  # Invalid temperature
        
        # Check if validation raises error for invalid data
        with self.assertRaises(ValueError):
            self.preprocessor.validate_weather_data(invalid_weather)
        
        # Create data with missing values
        invalid_soil = self.soil_data.copy()
        invalid_soil.loc[0, 'ph_value'] = np.nan  # Missing pH value
        
        # Check if validation raises error for missing data
        with self.assertRaises(ValueError):
            self.preprocessor.validate_soil_data(invalid_soil)

if __name__ == '__main__':
    unittest.main()