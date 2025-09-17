import pandas as pd
import numpy as np
import os

def create_directories():
    """Create necessary directories for data"""
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)

def create_crop_production_dataset():
    """Create a sample crop production dataset"""
    # Sample data
    states = ['Maharashtra', 'Punjab', 'Uttar Pradesh', 'Karnataka', 'West Bengal']
    crops = ['Rice', 'Wheat', 'Cotton', 'Sugarcane', 'Maize']
    seasons = ['Kharif', 'Rabi', 'Zaid']
    
    # Create sample data
    data = []
    for year in range(2015, 2024):
        for state in states:
            for crop in crops:
                for season in seasons:
                    # Base yield varies by crop
                    base_yield = {
                        'Rice': 3000,
                        'Wheat': 2800,
                        'Cotton': 400,
                        'Sugarcane': 70000,
                        'Maize': 2500
                    }[crop]
                    
                    # Add some random variation
                    area = np.random.uniform(1000, 5000)
                    rainfall = np.random.uniform(600, 1500)
                    temperature = np.random.uniform(20, 35)
                    
                    # Calculate yield with some random variation
                    yield_value = base_yield * (1 + np.random.uniform(-0.2, 0.2))
                    
                    data.append({
                        'Year': year,
                        'State': state,
                        'District': f'{state}_District_{np.random.randint(1,5)}',
                        'Crop': crop,
                        'Season': season,
                        'Area': area,
                        'Production': area * yield_value,
                        'Yield': yield_value,
                        'Rainfall': rainfall,
                        'Temperature': temperature,
                        'Soil_Type': np.random.choice(['Sandy', 'Clayey', 'Loamy']),
                        'pH': np.random.uniform(6.0, 8.0),
                        'Irrigation_Type': np.random.choice(['Canal', 'Rainfed', 'Well']),
                        'Fertilizer_Used': np.random.choice(['Yes', 'No']),
                        'Pesticide_Used': np.random.choice(['Yes', 'No'])
                    })
    
    return pd.DataFrame(data)

def main():
    print("Creating directories...")
    create_directories()
    
    print("Generating sample crop production dataset...")
    df = create_crop_production_dataset()
    
    # Save the dataset
    output_path = 'data/raw/crop_production.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    
    # Display sample of the data
    print("\nSample of the generated dataset:")
    print(df.head())
    
    print("\nDataset shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

if __name__ == "__main__":
    main()