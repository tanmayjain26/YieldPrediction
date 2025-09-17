import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, LabelEncoder
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def load_datasets():
    """Load and combine all datasets"""
    try:
        logging.info("Loading datasets...")
        
        # Create data directories if they don't exist
        os.makedirs('data/raw', exist_ok=True)
        os.makedirs('data/processed', exist_ok=True)
        
        # Load crop data
        crop_files = [
            'Crops_data.csv',
            'crop_production.csv',
            'crop_statistics.csv'
        ]
        
        for file in crop_files:
            try:
                crop_df = pd.read_csv(f'data/raw/{file}')
                logging.info(f"Successfully loaded {file}")
                break
            except Exception as e:
                logging.warning(f"Could not load {file}: {str(e)}")
                continue
        
        # Load soil data
        soil_df = pd.read_csv('data/raw/soil.csv')
        logging.info("Successfully loaded soil data")
        
        # Load weather data
        weather_files = [f for f in os.listdir('data/raw') if f.startswith('weather_data_')]
        weather_dfs = []
        
        for file in weather_files:
            df = pd.read_csv(f'data/raw/{file}')
            coords = file.split('_')[2:4]
            df['latitude'] = float(coords[0])
            df['longitude'] = float(coords[1])
            weather_dfs.append(df)
        
        if weather_dfs:
            weather_df = pd.concat(weather_dfs)
            logging.info(f"Successfully loaded {len(weather_dfs)} weather files")
        
        return crop_df, soil_df, weather_df
        
    except Exception as e:
        logging.error(f"Error loading datasets: {str(e)}")
        raise

def prepare_features(df):
    """
    Prepare features for model training.
    Adds polynomial features and interaction terms.
    """
    # Select base features
    feature_cols = [
        'Year', 'Area', 'Production',
        'Zn %', 'Fe%', 'Cu %', 'Mn %', 'B %', 'S %',
        'kharif_T2M_mean', 'kharif_PRECTOTCORR_sum', 'kharif_RH2M_mean',
        'rabi_T2M_mean', 'rabi_PRECTOTCORR_sum', 'rabi_RH2M_mean',
        'annual_T2M_mean', 'annual_PRECTOTCORR_sum', 'annual_RH2M_mean'
    ]
    
    X = df[feature_cols].copy()
    
    # Add polynomial features (degree=2) for selected columns
    poly_cols = ['Area', 'Production']
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_features = poly.fit_transform(X[poly_cols])
    poly_feature_names = [f"{col}_sq" for col in poly_cols]
    X[poly_feature_names] = poly_features[:, -len(poly_cols):]
    
    # Create interaction terms for key features
    X['Area_x_Production'] = X['Area'] * X['Production']
    X['kharif_temp_x_rain'] = X['kharif_T2M_mean'] * X['kharif_PRECTOTCORR_sum']
    X['rabi_temp_x_rain'] = X['rabi_T2M_mean'] * X['rabi_PRECTOTCORR_sum']
    
    return X

def train_model(X, y):
    """Train the Random Forest model with hyperparameter tuning"""
    try:
        logging.info("Training model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Define parameter grid for better generalization
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 7, 10],
            'min_samples_split': [8, 12, 15],
            'min_samples_leaf': [6, 8, 10],
            'max_features': ['sqrt', 'log2']
        }
        
        # Initialize base model
        base_model = RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            oob_score=True  # Enable out-of-bag score estimation
        )
        
        # Initialize RandomizedSearchCV
        model = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_grid,
            n_iter=30,
            cv=5,
            scoring='neg_mean_squared_error',
            random_state=42,
            n_jobs=-1,
            verbose=2
        )
        
        # Train model with hyperparameter tuning
        model.fit(X_train, y_train)
        
        # Get best model and parameters
        best_model = model.best_estimator_
        logging.info("\nBest hyperparameters found:")
        for param, value in model.best_params_.items():
            logging.info(f"{param}: {value}")
        
        # Evaluate
        train_score = best_model.score(X_train, y_train)
        test_score = best_model.score(X_test, y_test)
        
        logging.info(f"\nModel Performance:")
        logging.info(f"Training R² score: {train_score:.4f}")
        logging.info(f"Testing R² score: {test_score:.4f}")
        logging.info(f"CV Score: {model.best_score_:.4f}")
        logging.info(f"OOB Score: {best_model.oob_score_:.4f}")
        
        # Save feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logging.info("\nTop 10 most important features:")
        logging.info(feature_importance.head(10))
        
        return model, X_test, y_test, X.columns
        
    except Exception as e:
        logging.error(f"Error in model training: {str(e)}")
        raise

def calculate_crop_specific_metrics(y_true, y_pred, crop_names):
    """Calculate performance metrics for each crop type"""
    crop_metrics = {}
    
    for crop in np.unique(crop_names):
        mask = crop_names == crop
        if sum(mask) > 0:  # Only calculate if we have samples
            crop_metrics[crop] = {
                'r2_score': r2_score(y_true[mask], y_pred[mask]),
                'rmse': np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])),
                'mae': mean_absolute_error(y_true[mask], y_pred[mask]),
                'samples': int(sum(mask))
            }
    
    return crop_metrics

def main():
    try:
        # Load datasets
        crop_df, soil_df, weather_df = load_datasets()
        
        # Preprocess data
        from data_preprocessing import preprocess_datasets
        data = preprocess_datasets()
        
        # Prepare features
        X = prepare_features(data)
        y = data['Yield']
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        logging.info(f"Training data shape - X: {X.shape}, y: {y.shape}")
        
        # Train model
        model, X_test, y_test, feature_names = train_model(X, y)
        
        # Save model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f"models/crop_yield_predictor_{timestamp}.joblib"
        joblib.dump(model.best_estimator_, model_path)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'r2_score': r2_score(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred)
        }
        
        # Calculate crop-specific metrics
        crop_metrics = calculate_crop_specific_metrics(y_test, y_pred, data.iloc[y_test.index]['Crop'])
        
        # Save metrics
        metrics_path = f"models/experiments/metrics_{timestamp}.json"
        with open(metrics_path, 'w') as f:
            json.dump({
                'overall_metrics': metrics,
                'crop_specific_metrics': crop_metrics,
                'best_params': model.best_params_,
                'feature_importance': dict(zip(feature_names, model.best_estimator_.feature_importances_.tolist()))
            }, f, indent=4)
        
        logging.info(f"\nModel saved to {model_path}")
        logging.info(f"Metrics saved to {metrics_path}")
        
        # Log overall metrics
        logging.info("\nOverall Model Performance:")
        for metric, value in metrics.items():
            logging.info(f"{metric}: {value:.4f}")
        
        # Log crop-specific metrics
        logging.info("\nCrop-Specific Performance:")
        for crop, crop_metric in crop_metrics.items():
            logging.info(f"\n{crop}:")
            logging.info(f"Samples: {crop_metric['samples']}")
            logging.info(f"R² Score: {crop_metric['r2_score']:.4f}")
            logging.info(f"RMSE: {crop_metric['rmse']:.4f}")
            logging.info(f"MAE: {crop_metric['mae']:.4f}")
        
        logging.info("Training pipeline completed successfully")
        
    except Exception as e:
        logging.error(f"Training pipeline failed: {str(e)}")
        raise

if __name__ == '__main__':
    main()