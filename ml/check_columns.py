import pandas as pd
import os

def check_columns():
    """Print column names from all datasets"""
    try:
        print("Checking Crops_data.csv:")
        df = pd.read_csv('data/raw/Crops_data.csv')
        print("Columns:", df.columns.tolist())
        print("\nFirst few rows:")
        print(df.head())
        
        print("\nChecking soil.csv:")
        df = pd.read_csv('data/raw/soil.csv')
        print("Columns:", df.columns.tolist())
        print("\nFirst few rows:")
        print(df.head())
        
        print("\nChecking weather data:")
        weather_file = next(f for f in os.listdir('data/raw') if f.startswith('weather_data_'))
        df = pd.read_csv(f'data/raw/{weather_file}')
        print("Columns:", df.columns.tolist())
        print("\nFirst few rows:")
        print(df.head())
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == '__main__':
    check_columns()