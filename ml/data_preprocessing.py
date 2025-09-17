"""Data preprocessing functionality for the crop yield prediction model"""
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_datasets():
    """Load all required datasets"""
    try:
        logging.info("Loading datasets...")
        
        # Load crop data
        crop_df = pd.read_csv('data/raw/Crops_data.csv')
        logging.info("Successfully loaded Crops_data.csv")
        
        # Load soil data
        soil_df = pd.read_csv('data/raw/soil.csv')
        logging.info("Successfully loaded soil data")
        
        # Load weather data
        weather_files = [
            'weather_data_12.9716_77.5946_20230101_20231231.csv',  # Bangalore
            'weather_data_19.7515_75.7139_20230101_20231231.csv',  # Mumbai
            'weather_data_28.6139_77.209_20230101_20231231.csv',   # Delhi
            'weather_data_31.1471_75.3412_20230101_20231231.csv'   # Amritsar
        ]
        
        weather_dfs = []
        for file in weather_files:
            try:
                df = pd.read_csv(f'data/raw/{file}')
                coords = file.split('_')[2:4]
                df['latitude'] = float(coords[0])
                df['longitude'] = float(coords[1])
                weather_dfs.append(df)
            except Exception as e:
                logging.error(f"Error loading weather file {file}: {str(e)}")
                continue
        
        weather_df = pd.concat(weather_dfs) if weather_dfs else None
        if weather_df is not None:
            logging.info(f"Successfully loaded {len(weather_dfs)} weather files")
            
        return crop_df, soil_df, weather_df
        
    except Exception as e:
        logging.error(f"Error loading datasets: {str(e)}")
        raise

def validate_data(df, col_name, min_val, max_val, description):
    """Validate numerical column values and log potential issues"""
    outliers = df[(df[col_name] < min_val) | (df[col_name] > max_val)]
    if not outliers.empty:
        logging.warning(f"Found {len(outliers)} potential outliers in {description}:")
        logging.warning(f"Values outside range [{min_val}, {max_val}]")
        if 'State' in outliers.columns and 'District' in outliers.columns and 'Crop' in outliers.columns and 'Year' in outliers.columns:
            logging.warning(outliers[[col_name, 'State', 'District', 'Crop', 'Year']])
    
    valid_data = df[(df[col_name] >= min_val) & (df[col_name] <= max_val)]
    logging.info(f"Retained {len(valid_data)} records out of {len(df)} after validating {description}")
    return valid_data

def preprocess_datasets():
    """Main preprocessing function that combines and cleans all datasets"""
    try:
        # Load raw data
        crop_df, soil_df, weather_df = load_datasets()
        
        # Log crop data columns
        logging.info("\nCrop data columns:")
        for col in crop_df.columns:
            logging.info(col)
            
        # Clean year column
        crop_df['Year'] = pd.to_numeric(crop_df['Year'], errors='coerce')
        crop_df = crop_df[crop_df['Year'].between(2010, 2025)]  # Filter reasonable years
        logging.info(f"Year range: {crop_df['Year'].min()} to {crop_df['Year'].max()}")
        
        # Find crop-specific columns
        area_cols = [col for col in crop_df.columns if 'AREA' in col and '1000 ha' in col]
        production_cols = [col for col in crop_df.columns if 'PRODUCTION' in col and '1000 tons' in col]
        yield_cols = [col for col in crop_df.columns if 'YIELD' in col and 'Kg per ha' in col]
        
        logging.info(f"Found {len(area_cols)} crops with area data")
        logging.info(f"Found {len(production_cols)} crops with production data")
        logging.info(f"Found {len(yield_cols)} crops with yield data")
        
        # Create separate rows for each crop
        crop_rows = []
        
        for area_col in area_cols:
            crop_name = area_col.split(' AREA')[0]
            prod_col = f"{crop_name} PRODUCTION (1000 tons)"
            yield_col = f"{crop_name} YIELD (Kg per ha)"
            
            if prod_col in crop_df.columns and yield_col in crop_df.columns:
                temp_df = pd.DataFrame({
                    'Year': crop_df['Year'],
                    'State': crop_df['State Name'],
                    'District': crop_df['Dist Name'],
                    'Crop': crop_name,
                    'Area': crop_df[area_col],
                    'Production': crop_df[prod_col],
                    'Yield': crop_df[yield_col]
                })
                crop_rows.append(temp_df)
        
        # Combine all crop data
        processed_df = pd.concat(crop_rows, ignore_index=True)
        
        # Validate yields for each crop
        for crop_df in crop_rows:
            logging.info(f"Validating yields for crop_data shape: {crop_df.shape}")
            # Calculate expected yield from production and area
            calc_yield = crop_df['Production'] / crop_df['Area']
            # Update yields where the difference is significant
            significant_diff = np.abs(crop_df['Yield'] - calc_yield) > 1
            crop_df.loc[significant_diff, 'Yield'] = calc_yield[significant_diff]
        
        # Log data info
        logging.info(f"\nInitial dataset size: {len(processed_df)}")
        logging.info("\nInitial value ranges:")
        for col in ['Yield', 'Area', 'Production']:
            logging.info(f"{col}: {processed_df[col].min():.2f} to {processed_df[col].max():.2f}")
        
        # Validate numerical values
        processed_df = validate_data(processed_df, 'Yield', 0, 50000, "crop yields (kg/ha)")
        processed_df = validate_data(processed_df, 'Area', 0, 1000, "crop area (1000 ha)")
        processed_df = validate_data(processed_df, 'Production', 0, 1000, "crop production (1000 tons)")
        
        # Add soil information
        if soil_df is not None:
            processed_df = pd.merge(
                processed_df,
                soil_df,
                left_on='District',
                right_on='District ',
                how='left'
            )
            processed_df = processed_df.drop(['District '], axis=1)
        
        # Add weather features
        if weather_df is not None:
            # Map states to weather station coordinates
            state_coords = {
                'Karnataka': 12.9716,  # Bangalore
                'Maharashtra': 19.7515,  # Mumbai
                'Delhi': 28.6139,  # New Delhi
                'Punjab': 31.1471,  # Amritsar
                'Gujarat': 23.0225,  # Ahmedabad
                'Rajasthan': 26.9124,  # Jaipur
                'Madhya Pradesh': 23.2599,  # Bhopal
                'Uttar Pradesh': 26.8467,  # Lucknow
                'Bihar': 25.5941,  # Patna
                'West Bengal': 22.5726,  # Kolkata
                'Tamil Nadu': 13.0827,  # Chennai
                'Andhra Pradesh': 16.5062,  # Hyderabad
                'Kerala': 8.5241,  # Thiruvananthapuram
            }
            
            # Get mean latitude for fallback
            mean_latitude = np.mean(list(state_coords.values()))
            processed_df['latitude'] = processed_df['State'].map(state_coords).fillna(mean_latitude)
            logging.info(f"States without direct weather mapping will use average latitude: {mean_latitude}")
            
            # Calculate weather features
            weather_df.index = pd.to_datetime(weather_df.index)
            weather_df['month'] = weather_df.index.month
            
            # Define growing seasons
            seasons = {
                'kharif': [6, 7, 8, 9],  # June to September
                'rabi': [11, 12, 1, 2],  # November to February
                'annual': list(range(1, 13))  # Full year
            }
            
            # Calculate seasonal features
            for season, months in seasons.items():
                season_data = weather_df[weather_df['month'].isin(months)].groupby('latitude').agg({
                    'T2M': 'mean',
                    'PRECTOTCORR': 'sum',
                    'RH2M': 'mean'
                })
                season_data.columns = [f'{season}_{col}_{agg}' for col, agg in 
                                     zip(season_data.columns, ['mean', 'sum', 'mean'])]
                processed_df = processed_df.merge(season_data, on='latitude', how='left')
        
        # Handle missing values
        numerical_cols = processed_df.select_dtypes(include=['float64', 'int64']).columns
        processed_df[numerical_cols] = processed_df[numerical_cols].fillna(processed_df[numerical_cols].mean())
        
        # Log data quality metrics
        logging.info("\nData Quality Metrics:")
        logging.info(f"Total samples: {len(processed_df)}")
        logging.info(f"Missing values:\n{processed_df.isnull().sum()}")
        logging.info("\nValue ranges:")
        for col in ['Yield', 'Area', 'Production']:
            logging.info(f"{col}: {processed_df[col].min():.2f} to {processed_df[col].max():.2f}")
        
        logging.info(f"\nDataset shape after cleaning: {processed_df.shape}")
        
        return processed_df
        
    except Exception as e:
        logging.error(f"Error in preprocessing: {str(e)}")
        raise