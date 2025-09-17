import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def load_datasets():
    """Load all required datasets"""
    """Save the trained model and its performance metrics"""
    try:
        # Create directories if they don't exist
        os.makedirs('models', exist_ok=True)
        os.makedirs('models/experiments', exist_ok=True)
        
        # Generate timestamp for this experiment
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save model
        model_path = f'models/crop_yield_predictor_{timestamp}.joblib'
        joblib.dump(model, model_path)
        
        # Make predictions on test set
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'r2_score': r2_score(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'feature_importance': dict(zip(X_test.columns, model.feature_importances_))
        }
        
        # Save metrics
        metrics_path = f'models/experiments/metrics_{timestamp}.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        
        logging.info(f"Model saved to {model_path}")
        logging.info(f"Metrics saved to {metrics_path}")
        
        return model_path, metrics_path
        
    except Exception as e:
        logging.error(f"Error saving model and metrics: {str(e)}")
        raise

if __name__ == '__main__':
    try:
        # Load datasets
        icrisat_df, irrigation_df, soil_df, weather_df = load_datasets()
        
        # Preprocess data
        processed_df = preprocess_data(icrisat_df, irrigation_df, soil_df, weather_df)
        
        # Prepare features and target
        feature_cols = [col for col in processed_df.columns 
                       if col not in ['Yield', 'id', 'State', 'District']]
        X = processed_df[feature_cols]
        y = processed_df['Yield']
        
        # Train model
        model, X_test, y_test = train_model(X, y)
        
        # Save model and metrics
        model_path, metrics_path = save_model_and_metrics(model, X_test, y_test)
        
        logging.info("Training pipeline completed successfully")
        
    except Exception as e:
        logging.error(f"Training pipeline failed: {str(e)}")
        raiseLabelEncoder
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
from pathlib import Path

from model import CropYieldPredictor
from data_preprocessing import DataPreprocessor
from experiment_tracker import ExperimentTracker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, data_dir='data', models_dir='models'):
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.preprocessor = DataPreprocessor(str(data_dir))
        self.scaler = StandardScaler()
        self.experiment_tracker = ExperimentTracker(models_dir)
        
        # Create necessary directories
        self.models_dir.mkdir(exist_ok=True)
        (self.models_dir / 'experiments').mkdir(exist_ok=True)
    
    def prepare_training_data(self):
        """
        Load and prepare data for training
        """
        logger.info("Loading and preparing training data...")
        
        # Load processed data
        weather_data = self.preprocessor.load_weather_data()
        crop_data = self.preprocessor.load_crop_data()
        soil_data = self.preprocessor.load_soil_data()
        
        if any(data is None for data in [weather_data, crop_data, soil_data]):
            raise ValueError("Failed to load one or more required datasets")
        
        # Merge datasets
        merged_data = self._merge_datasets(weather_data, crop_data, soil_data)
        
        # Prepare features and target
        X = merged_data.drop(['Yield', 'Production'], axis=1)
        y = merged_data['Yield']
        
        # Handle categorical variables
        X = pd.get_dummies(X, columns=['State_Name', 'Season', 'Crop'])
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns
        X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        
        return X, y
    
    def _merge_datasets(self, weather_data, crop_data, soil_data):
        """
        Merge different datasets into a single training dataset
        """
        logger.info("Merging datasets...")
        logger.info(f"Weather data shape: {weather_data.shape if weather_data is not None else 'None'}")
        logger.info(f"Crop data shape: {crop_data.shape if crop_data is not None else 'None'}")
        logger.info(f"Soil data shape: {soil_data.shape if soil_data is not None else 'None'}")
        
        if weather_data is None or crop_data is None or soil_data is None:
            logger.error("One or more datasets are missing")
            return None
        
        # Log unique states in each dataset
        logger.info(f"Weather data states: {weather_data['State_Name'].unique().tolist()}")
        logger.info(f"Crop data states: {crop_data['State_Name'].unique().tolist()}")
        logger.info(f"Soil data states: {soil_data['State_Name'].unique().tolist()}")
        
        # Merge weather and crop data
        merged = pd.merge(
            crop_data,
            weather_data,
            on=['State_Name', 'date'],
            how='inner'
        )
        logger.info(f"After weather-crop merge shape: {merged.shape}")
        
        # Merge with soil data
        merged = pd.merge(
            merged,
            soil_data,
            on=['State_Name', 'District'],
            how='inner'
        )
        logger.info(f"After soil merge shape: {merged.shape}")
        
        logger.info(f"Final dataset shape: {merged.shape}")
        return merged
    
    def train_model(self, test_size=0.2, random_state=42):
        """
        Train the crop yield prediction model
        """
        # Prepare data
        X, y = self.prepare_training_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        logger.info(f"Training data shape: {X_train.shape}")
        logger.info(f"Test data shape: {X_test.shape}")
        
        # Initialize and train model
        model = CropYieldPredictor()
        
        # Tune hyperparameters
        logger.info("Tuning hyperparameters...")
        best_params = model.tune_hyperparameters(X_train, y_train)
        logger.info(f"Best parameters: {best_params}")
        
        # Train model
        logger.info("Training model...")
        model.train(X_train, y_train, tune_params=False)  # Already tuned
        
        # Perform cross-validation
        logger.info("Performing cross-validation...")
        cv_scores = model.cross_validate(X_train, y_train)
        logger.info(f"Cross-validation scores: {cv_scores}")
        
        # Evaluate on test set
        logger.info("Evaluating model...")
        test_metrics = model.evaluate(X_test, y_test)
        logger.info(f"Test metrics: {test_metrics}")
        
        # Save feature importance analysis
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Prepare experiment data
        experiment_data = {
            'timestamp': datetime.now().isoformat(),
            'data_shape': {
                'X_train': X_train.shape,
                'X_test': X_test.shape,
                'y_train': y_train.shape,
                'y_test': y_test.shape
            },
            'hyperparameters': best_params,
            'cv_scores': cv_scores,
            'test_metrics': test_metrics,
            'feature_importance': feature_importance.to_dict(),
            'model_params': model.model.get_params()
        }
        
        # Log experiment
        experiment_file = self.experiment_tracker.log_experiment(experiment_data)
        logger.info(f"Experiment logged to: {experiment_file}")
        
        # Generate experiment report
        report_path = self.experiment_tracker.generate_experiment_report()
        logger.info(f"Experiment report generated: {report_path}")
        
        # Save model and metadata
        model_path, metadata_path = model.save_model(str(self.models_dir))
        
        logger.info(f"Model saved to: {model_path}")
        logger.info(f"Model metadata saved to: {metadata_path}")
        
        return model, test_metrics, experiment_data

def load_datasets():
    """Load all required datasets"""
    logging.info("Loading datasets...")
    
    try:
        # Load ICRISAT data
        icrisat_df = pd.read_csv('data/raw/ICRISAT-District Level Data.csv')
        irrigation_df = pd.read_csv('data/raw/ICRISAT-District Level Data irrigation.csv')
        
        # Load soil data
        soil_df = pd.read_csv('data/raw/soil.csv')
        
        # Load weather data for all locations
        weather_files = [f for f in os.listdir('data/raw') if f.startswith('weather_data_')]
        weather_dfs = []
        
        for file in weather_files:
            df = pd.read_csv(f'data/raw/{file}')
            coords = file.split('_')[2:4]
            df['latitude'] = float(coords[0])
            df['longitude'] = float(coords[1])
            weather_dfs.append(df)
        
        weather_df = pd.concat(weather_dfs)
        
        logging.info("Successfully loaded all datasets")
        return icrisat_df, irrigation_df, soil_df, weather_df
        
    except Exception as e:
        logging.error(f"Error loading datasets: {str(e)}")
        raise

def preprocess_data(icrisat_df, irrigation_df, soil_df, weather_df):
    """Preprocess and combine all datasets"""
    logging.info("Preprocessing datasets...")
    
    try:
        # Merge ICRISAT datasets
        df = pd.merge(
            icrisat_df,
            irrigation_df,
            on=['State', 'District', 'Year'],
            how='inner'
        )
        
        # Create encoders
        encoders = {
            'state': LabelEncoder(),
            'district': LabelEncoder(),
            'season': LabelEncoder()
        }
        
        # Encode categorical variables
        df['State_encoded'] = encoders['state'].fit_transform(df['State'])
        df['District_encoded'] = encoders['district'].fit_transform(df['District'])
        
        # Handle missing values
        df = df.fillna(df.mean(numeric_only=True))
        
        # Scale numerical features
        scaler = StandardScaler()
        numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
        
        # Save preprocessors
        os.makedirs('models', exist_ok=True)
        joblib.dump(encoders, 'models/encoders.joblib')
        joblib.dump(scaler, 'models/scaler.joblib')
        
        logging.info("Data preprocessing completed")
        return df
        
    except Exception as e:
        logging.error(f"Error in data preprocessing: {str(e)}")
        raise

def train_model(X, y):
    """Train the Random Forest model"""
    logging.info("Training model...")
    
    try:
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Initialize model
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
        
        # Train model
        model.fit(X_train, y_train)
        
        # Evaluate
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        logging.info(f"Model training R² score: {train_score:.4f}")
        logging.info(f"Model testing R² score: {test_score:.4f}")
        
        # Cross-validation
        cv_scores = cross_val_score(model, X, y, cv=5)
        logging.info(f"Cross-validation scores: {cv_scores}")
        logging.info(f"Average CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return model, X_test, y_test
        
    except Exception as e:
        logging.error(f"Error in model training: {str(e)}")
        raise

def main():
    """Main function to handle the model training process"""
    try:
        trainer = ModelTrainer()
        model, metrics, experiment_data = trainer.train_model()
        
        logger.info("Training completed successfully!")
        logger.info(f"Model performance metrics: {metrics}")
        
        # Generate and display experiment summary
        experiment_summary = trainer.experiment_tracker.generate_experiment_summary()
        logger.info("\nExperiment Summary:")
        logger.info(f"Total experiments: {experiment_summary['total_experiments']}")
        logger.info(f"Best model metrics: {experiment_summary['best_model']['metrics']}")
        
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    main()