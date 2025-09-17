import unittest
from fastapi.testclient import TestClient
from datetime import date, timedelta
import json
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.api import app, PredictionInput

class TestCropYieldAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test client and sample data"""
        cls.client = TestClient(app)
        cls.future_date = date.today() + timedelta(days=30)
        cls.harvest_date = cls.future_date + timedelta(days=120)
        
        cls.valid_input = {
            "field_size": 10.5,
            "district": "Pune",
            "state": "Maharashtra",
            "irrigation_type": "irrigated",
            "crop_type": "wheat",
            "crop_variety": "HD-2967",
            "planting_date": cls.future_date.isoformat(),
            "expected_harvest_date": cls.harvest_date.isoformat(),
            "soil_type": "loamy",
            "soil_ph": 6.5,
            "previous_crop": "soybean",
            "farming_type": "conventional",
            "fertilizer_type": "NPK",
            "fertilizer_quantity": 100.0,
            "pesticide_used": True,
            "irrigation_frequency": 7,
            "rainfall": 800.0,
            "temperature": 25.0,
            "humidity": 65.0
        }
    
    def test_predict_valid_input(self):
        """Test prediction endpoint with valid input"""
        response = self.client.post("/predict", json=self.valid_input)
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        # Check response structure
        self.assertIn("predicted_yield", data)
        self.assertIn("confidence_score", data)
        self.assertIn("prediction_interval", data)
        self.assertIn("recommendations", data)
        self.assertIn("risk_factors", data)
        self.assertIn("optimal_harvest_window", data)
        self.assertIn("feature_importance", data)
        self.assertIn("model_metadata", data)
        
        # Check value ranges
        self.assertGreaterEqual(data["predicted_yield"], 0)
        self.assertGreaterEqual(data["confidence_score"], 0)
        self.assertLessEqual(data["confidence_score"], 1)
    
    def test_predict_invalid_input(self):
        """Test prediction endpoint with invalid input"""
        invalid_input = self.valid_input.copy()
        invalid_input["field_size"] = -1  # Invalid field size
        
        response = self.client.post("/predict", json=invalid_input)
        self.assertEqual(response.status_code, 422)
    
    def test_predict_missing_fields(self):
        """Test prediction endpoint with missing required fields"""
        invalid_input = self.valid_input.copy()
        del invalid_input["field_size"]  # Remove required field
        
        response = self.client.post("/predict", json=invalid_input)
        self.assertEqual(response.status_code, 422)
    
    def test_predict_invalid_dates(self):
        """Test prediction endpoint with invalid dates"""
        invalid_input = self.valid_input.copy()
        invalid_input["planting_date"] = "2023-01-01"  # Past date
        
        response = self.client.post("/predict", json=invalid_input)
        self.assertEqual(response.status_code, 422)
    
    def test_predict_invalid_irrigation_type(self):
        """Test prediction endpoint with invalid irrigation type"""
        invalid_input = self.valid_input.copy()
        invalid_input["irrigation_type"] = "invalid"
        
        response = self.client.post("/predict", json=invalid_input)
        self.assertEqual(response.status_code, 422)
    
    def test_model_info_endpoint(self):
        """Test model info endpoint"""
        response = self.client.get("/model/info")
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        # Check response structure
        self.assertIn("model_version", data)
        self.assertIn("model_type", data)
        self.assertIn("feature_importance", data)
        self.assertIn("model_performance", data)
        self.assertIn("last_trained", data)
    
    def test_model_health_endpoint(self):
        """Test model health endpoint"""
        response = self.client.get("/model/health")
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        # Check response structure
        self.assertIn("status", data)
        self.assertIn("model_version", data)
        self.assertEqual(data["status"], "healthy")

if __name__ == '__main__':
    unittest.main()