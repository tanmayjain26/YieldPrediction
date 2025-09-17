import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from tqdm import tqdm

class DatasetDownloader:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.raw_dir = os.path.join(self.base_dir, 'data', 'raw')
        self.processed_dir = os.path.join(self.base_dir, 'data', 'processed')
        
        # Create directories if they don't exist
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        
        # NASA POWER API configuration
        self.power_api_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
        self.weather_params = [
            "T2M",          # Temperature at 2 Meters (°C)
            "PRECTOTCORR",  # Precipitation (mm/day)
            "RH2M",         # Relative Humidity at 2 Meters (%)
            "ALLSKY_SFC_SW_DWN"  # All Sky Surface Shortwave Downward Irradiance (W/m^2)
        ]
        
        # Define state coordinates (approximate centroids)
        self.state_coordinates = {
            'Andhra Pradesh': {'lat': 15.9129, 'lon': 79.7400},
            'Bihar': {'lat': 25.0961, 'lon': 85.3131},
            'Gujarat': {'lat': 22.2587, 'lon': 71.1924},
            'Haryana': {'lat': 29.0588, 'lon': 76.0856},
            'Karnataka': {'lat': 15.3173, 'lon': 75.7139},
            'Madhya Pradesh': {'lat': 22.9734, 'lon': 78.6569},
            'Maharashtra': {'lat': 19.7515, 'lon': 75.7139},
            'Punjab': {'lat': 31.1471, 'lon': 75.3412},
            'Rajasthan': {'lat': 27.0238, 'lon': 74.2179},
            'Tamil Nadu': {'lat': 11.1271, 'lon': 78.6569},
            'Telangana': {'lat': 17.8495, 'lon': 79.1000},
            'Uttar Pradesh': {'lat': 26.8467, 'lon': 80.9462},
            'West Bengal': {'lat': 22.9868, 'lon': 87.8550}
        }
    
    def download_weather_data(self, start_year=1997, end_year=2014):
        """Download weather data from NASA POWER API for each state"""
        print("\nDownloading weather data from NASA POWER API...")
        weather_data = []
        
        for state, coords in tqdm(self.state_coordinates.items(), desc="States"):
            params = {
                'start': f"{start_year}0101",
                'end': f"{end_year}1231",
                'latitude': coords['lat'],
                'longitude': coords['lon'],
                'parameters': ','.join(self.weather_params),
                'community': 'AG',
                'format': 'JSON'
            }
            
            try:
                response = requests.get(self.power_api_url, params=params)
                response.raise_for_status()
                data = response.json()
                
                # Extract daily data
                daily_data = data['properties']['parameter']
                dates = pd.date_range(start=f"{start_year}-01-01", end=f"{end_year}-12-31")
                
                # Create DataFrame for the state
                state_data = pd.DataFrame(index=dates)
                for param in self.weather_params:
                    state_data[param] = [daily_data[param][date.strftime("%Y%m%d")] 
                                       for date in dates]
                
                state_data['State_Name'] = state
                state_data['month'] = state_data.index.month
                state_data['year'] = state_data.index.year
                weather_data.append(state_data)
                
            except Exception as e:
                print(f"Error downloading data for {state}: {str(e)}")
                continue
        
        if weather_data:
            # Combine all states' data
            weather_df = pd.concat(weather_data, ignore_index=True)
            
            # Save to CSV
            output_path = os.path.join(self.raw_dir, 'weather_data.csv')
            weather_df.to_csv(output_path, index=False)
            print(f"Weather data saved to: {output_path}")
            print(f"Total records: {len(weather_df)}")
            return weather_df
        return None
    
    def download_icrisat_data(self):
        """Download ICRISAT district-level data"""
        print("\nChecking ICRISAT district-level data...")
        district_file = os.path.join(self.raw_dir, 'ICRISAT-District Level Data.csv')
        irrigation_file = os.path.join(self.raw_dir, 'ICRISAT-District Level Data irrigation.csv')
        
        if not os.path.exists(district_file) or not os.path.exists(irrigation_file):
            print("ICRISAT data files not found. Please ensure the following files are in the raw data directory:")
            print(f"1. {os.path.basename(district_file)}")
            print(f"2. {os.path.basename(irrigation_file)}")
            print("\nThese files can be obtained from the ICRISAT Village Dynamics in South Asia (VDSA) database.")
            return None, None
        
        try:
            # Download main district data
            district_data = pd.read_csv(district_file)
            print("District data loaded successfully")
            print(f"Records: {len(district_data)}")
            print("Features:", district_data.columns.tolist())
            
            # Download irrigation data
            irrigation_data = pd.read_csv(irrigation_file)
            print("\nIrrigation data loaded successfully")
            print(f"Records: {len(irrigation_data)}")
            print("Features:", irrigation_data.columns.tolist())
            
            # Save processed data
            district_data.to_csv(os.path.join(self.raw_dir, 'icrisat_district_data.csv'), index=False)
            irrigation_data.to_csv(os.path.join(self.raw_dir, 'icrisat_irrigation_data.csv'), index=False)
            
            print("\nICRISAT data processed and saved")
            return district_data, irrigation_data
        except Exception as e:
            print(f"Error processing ICRISAT data: {str(e)}")
            return None, None
    
    def download_crop_statistics(self):
        """Download All-India crop statistics"""
        print("\nChecking All-India crop statistics...")
        crop_file = os.path.join(self.raw_dir, 'All-India_-Crop-wise-Area,-Production-&-Yield.xlsx')
        
        if not os.path.exists(crop_file):
            print("Crop statistics file not found. Please ensure the following file is in the raw data directory:")
            print(f"1. {os.path.basename(crop_file)}")
            print("\nThis file can be obtained from the Ministry of Agriculture & Farmers Welfare website.")
            return None
        
        try:
            # Load the Excel file
            crop_data = pd.read_excel(
                crop_file,
                skiprows=4,
                na_values=['NA', 'N/A', '-']
            )
            
            # Clean column names
            crop_data.columns = [
                'Crop', 'Year', 'Area', 'Production', 'Yield',
                'Area_Previous', 'Production_Previous', 'Yield_Previous',
                'Area_Change', 'Production_Change', 'Yield_Change',
                'Area_Target', 'Production_Target', 'Yield_Target',
                'Achievement_Area', 'Achievement_Production', 'Achievement_Yield'
            ]
            
            print("Crop statistics loaded successfully")
            print(f"Records: {len(crop_data)}")
            print("Features:", crop_data.columns.tolist())
            
            # Basic data cleaning
            crop_data = crop_data.dropna(subset=['Crop', 'Year', 'Area', 'Production', 'Yield'])
            
            # Save processed data
            crop_data.to_csv(os.path.join(self.raw_dir, 'crop_statistics.csv'), index=False)
            print("\nCrop statistics processed and saved")
            return crop_data
        except Exception as e:
            print(f"Error processing crop statistics: {str(e)}")
            return None
    
    def download_soil_data(self):
        """Download and process soil data."""
        print("Processing soil data...")
        soil_data_path = os.path.join(self.raw_dir, 'soil.csv')
        
        if not os.path.exists(soil_data_path):
            print(f"Error: Soil data file not found at {soil_data_path}")
            return None
            
        try:
            soil_df = pd.read_csv(soil_data_path)
            print(f"Loaded soil data with {len(soil_df)} records and {len(soil_df.columns)} features")
            
            # Basic data cleaning
            soil_df = soil_df.dropna()
            
            # Save processed data
            processed_path = os.path.join(self.processed_dir, 'soil_data_processed.csv')
            soil_df.to_csv(processed_path, index=False)
            print(f"Processed soil data saved to {processed_path}")
            
            return soil_df
        except Exception as e:
            print(f"Error processing soil data: {str(e)}")
            return None

def main():
    downloader = DatasetDownloader()
    
    # Download weather data
    weather_data = downloader.download_weather_data()
    if weather_data is not None:
        print("\nWeather data summary:")
        print(weather_data.describe())
    
    # Download ICRISAT data
    district_data, irrigation_data = downloader.download_icrisat_data()
    if district_data is not None:
        print("\nICRISAT district data summary:")
        print(district_data.describe())
    
    # Download crop statistics
    crop_data = downloader.download_crop_statistics()
    if crop_data is not None:
        print("\nCrop statistics summary:")
        print(crop_data.describe())
    
    # Download soil data
    soil_data = downloader.download_soil_data()
    if soil_data is not None:
        print("\nSoil data summary:")
        print(soil_data.describe())

if __name__ == "__main__":
    main()