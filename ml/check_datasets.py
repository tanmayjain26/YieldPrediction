import os
import pandas as pd
import json
from datetime import datetime

def check_weather_data(file_path):
    """
    Check the quality and completeness of weather data
    """
    try:
        df = pd.read_csv(file_path)
        
        # Check for missing values
        missing_values = df.isnull().sum()
        
        # Check date coverage
        dates = pd.to_datetime(df.index)
        date_range = (dates.max() - dates.min()).days
        
        # Check for expected columns
        expected_columns = ['T2M', 'PRECTOT', 'RH2M', 'ALLSKY_SFC_SW_DWN']
        missing_columns = [col for col in expected_columns if col not in df.columns]
        
        return {
            'file_name': os.path.basename(file_path),
            'total_records': len(df),
            'missing_values': missing_values.to_dict(),
            'date_range_days': date_range,
            'missing_columns': missing_columns
        }
    except Exception as e:
        return {
            'file_name': os.path.basename(file_path),
            'error': str(e)
        }

def check_crop_data(file_path):
    """
    Check the quality and completeness of crop production data
    """
    try:
        df = pd.read_csv(file_path)
        
        # Check for missing values
        missing_values = df.isnull().sum()
        
        return {
            'file_name': os.path.basename(file_path),
            'total_records': len(df),
            'missing_values': missing_values.to_dict(),
            'columns': list(df.columns)
        }
    except Exception as e:
        return {
            'file_name': os.path.basename(file_path),
            'error': str(e)
        }

def main():
    # Get the data directory
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'raw')
    
    # Initialize results
    results = {
        'weather_data': [],
        'crop_data': [],
        'check_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Check weather data files
    weather_files = [f for f in os.listdir(data_dir) if f.startswith('weather_data_')]
    for file in weather_files:
        result = check_weather_data(os.path.join(data_dir, file))
        results['weather_data'].append(result)
    
    # Check crop production data
    crop_file = 'crop_production_statistics.csv'
    if os.path.exists(os.path.join(data_dir, crop_file)):
        result = check_crop_data(os.path.join(data_dir, crop_file))
        results['crop_data'].append(result)
    
    # Print results
    print("\nDataset Quality Check Results:")
    print("=" * 50)
    
    print("\nWeather Data Files:")
    for result in results['weather_data']:
        print(f"\nFile: {result['file_name']}")
        if 'error' in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Total Records: {result['total_records']}")
            print(f"Date Range (days): {result['date_range_days']}")
            print("\nMissing Values:")
            for col, count in result['missing_values'].items():
                print(f"  {col}: {count}")
            if result['missing_columns']:
                print("\nMissing Columns:", result['missing_columns'])
    
    print("\nCrop Production Data:")
    for result in results['crop_data']:
        print(f"\nFile: {result['file_name']}")
        if 'error' in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Total Records: {result['total_records']}")
            print("\nColumns:", result['columns'])
            print("\nMissing Values:")
            for col, count in result['missing_values'].items():
                print(f"  {col}: {count}")
    
    # Save results to a JSON file
    output_file = os.path.join(data_dir, 'dataset_quality_check.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {output_file}")

if __name__ == "__main__":
    main()