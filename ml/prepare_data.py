import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime

def load_crop_production_data():
    """Load and process the crop production dataset"""
    try:
        # Try to load the dataset with different possible names
        possible_names = ['crop_production.csv', 'agriculture_data.csv', 'crop_data.csv']
        for name in possible_names:
            try:
                df = pd.read_csv(f'data/raw/{name}')
                print(f"Successfully loaded {name}")
                break
            except FileNotFoundError:
                continue
        else:
            raise FileNotFoundError("No crop production dataset found in data/raw/")
        
        # Basic cleaning
        df = df.dropna()
        
        # Print dataset info
        print("\nCrop Production Dataset Info:")
        print("Columns:", df.columns.tolist())
        print("Shape:", df.shape)
        print("Sample:\n", df.head())
        
        # Convert area to hectares if needed
        if 'Area' in df.columns:
            df['Area_Hectares'] = df['Area']
        return df
    except Exception as e:
        print(f"Error loading crop production data: {str(e)}")
        raise

def load_climate_data():
    """Load and process the climate dataset"""
    try:
        # Try to load the dataset with different possible names
        possible_names = ['agriculture_climate.csv', 'climate_data.csv', 'weather_data.csv']
        for name in possible_names:
            try:
                df = pd.read_csv(f'data/raw/{name}')
                print(f"Successfully loaded {name}")
                break
            except FileNotFoundError:
                continue
        else:
            raise FileNotFoundError("No climate dataset found in data/raw/")
            
        # Basic cleaning
        df = df.dropna()
        
        # Print dataset info
        print("\nClimate Dataset Info:")
        print("Columns:", df.columns.tolist())
        print("Shape:", df.shape)
        print("Sample:\n", df.head())
        
        return df
    except Exception as e:
        print(f"Error loading climate data: {str(e)}")
        raise

def merge_datasets():
    """Merge all datasets into a single training dataset"""
    crop_df = load_crop_production_data()
    climate_df = load_climate_data()
    
    # Merge based on state and year
    merged_df = pd.merge(
        crop_df,
        climate_df,
        on=['State', 'Year'],
        how='inner'
    )
    
    return merged_df

def preprocess_data():
    """Main preprocessing function"""
    # Load and merge data
    df = merge_datasets()
    
    # Create label encoders for categorical variables
    le_state = LabelEncoder()
    le_crop = LabelEncoder()
    le_season = LabelEncoder()
    
    # Encode categorical variables
    df['State_Encoded'] = le_state.fit_transform(df['State'])
    df['Crop_Encoded'] = le_crop.fit_transform(df['Crop'])
    if 'Season' in df.columns:
        df['Season_Encoded'] = le_season.fit_transform(df['Season'])
    
    # Save encoders for later use
    encoders = {
        'state': le_state,
        'crop': le_crop,
        'season': le_season
    }
    
    # Normalize numerical features
    scaler = StandardScaler()
    numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns
    df[numerical_columns] = scaler.fit_transform(df[numerical_columns])
    
    # Save processed data
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/processed_data.csv', index=False)
    print("Data preprocessing complete. Processed data saved to 'data/processed/processed_data.csv'")
    
    return df, encoders

if __name__ == "__main__":
    preprocess_data()