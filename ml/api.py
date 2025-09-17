from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from typing import Optional

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from typing import Optional

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Load the trained model and preprocessor
import os

# Get the path relative to the current file
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

# Load the models with correct paths
model = joblib.load(os.path.join(project_root, 'models', 'crop_yield_predictor_20250917_020732.joblib'))
encoders = joblib.load(os.path.join(project_root, 'models', 'encoders.joblib'))
scaler = joblib.load(os.path.join(project_root, 'models', 'scaler.joblib'))

class PredictionInput(BaseModel):
    state_name: str
    district_name: str
    crop: str
    area: float  # in 1000 ha
    production: float  # in 1000 tons
    year: int
    
    # Optional soil parameters
    zn: Optional[float] = None
    fe: Optional[float] = None
    cu: Optional[float] = None
    mn: Optional[float] = None
    b: Optional[float] = None
    s: Optional[float] = None

class PredictionOutput(BaseModel):
    predicted_yield: float  # in kg/ha
    confidence_interval: list[float]  # [lower_bound, upper_bound]

@app.get("/")
async def read_root():
    return {"message": "Welcome to the Crop Yield Prediction API"}

@app.post("/predict", response_model=PredictionOutput)
async def predict_yield(input_data: PredictionInput):
    # Create a DataFrame with the input data
    input_df = pd.DataFrame([{
        'State Name': input_data.state_name,
        'Dist Name': input_data.district_name,
        'Crop': input_data.crop,
        'Area': input_data.area,
        'Production': input_data.production,
        'Year': input_data.year,
        'Zn %': input_data.zn if input_data.zn is not None else 0,
        'Fe%': input_data.fe if input_data.fe is not None else 0,
        'Cu %': input_data.cu if input_data.cu is not None else 0,
        'Mn %': input_data.mn if input_data.mn is not None else 0,
        'B %': input_data.b if input_data.b is not None else 0,
        'S %': input_data.s if input_data.s is not None else 0
    }])
    
    # Add polynomial features
    input_df['Area_sq'] = input_df['Area'] ** 2
    input_df['Production_sq'] = input_df['Production'] ** 2
    input_df['Area_x_Production'] = input_df['Area'] * input_df['Production']
    
    # Encode categorical variables
    input_df['State_encoded'] = encoders['state'].transform(input_df['State Name'])
    input_df['District_encoded'] = encoders['district'].transform(input_df['Dist Name'])
    input_df['Crop_encoded'] = encoders['crop'].transform(input_df['Crop'])
    
    # Scale numerical features
    features = ['Area', 'Production', 'Area_sq', 'Production_sq', 'Area_x_Production',
                'State_encoded', 'District_encoded', 'Crop_encoded', 
                'Zn %', 'Fe%', 'Cu %', 'Mn %', 'B %', 'S %']
    
    input_scaled = scaler.transform(input_df[features])
    
    # Make prediction
    prediction = model.predict(input_scaled)
    
    # Calculate confidence interval using model's trees predictions
    tree_predictions = []
    for estimator in model.estimators_:
        tree_predictions.append(estimator.predict(input_scaled)[0])
    
    confidence_interval = [
        np.percentile(tree_predictions, 2.5),  # lower bound
        np.percentile(tree_predictions, 97.5)  # upper bound
    ]
    
    return PredictionOutput(
        predicted_yield=float(prediction[0]),
        confidence_interval=confidence_interval
    )

@app.get("/crops")
async def get_crops():
    """Get list of available crops"""
    # Default list of crops until encoder is properly loaded
    return ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton"]

@app.get("/states")
async def get_states():
    """Get list of available states"""
    # Default list of states until encoder is properly loaded
    return ["Maharashtra", "Punjab", "Uttar Pradesh", "Karnataka", "Tamil Nadu"]

@app.get("/districts/{state}")
async def get_districts(state: str):
    """Get list of districts for a given state"""
    # This would need to be implemented based on your data
    # For now returning a sample
    return ["Sample District 1", "Sample District 2"]
    
    # Make prediction
    prediction = model.predict(np.array(features).reshape(1, -1))[0]
    
    # Generate recommendations based on input and prediction
    recommendations = generate_recommendations(input_data, prediction)
    
    return PredictionOutput(
        predicted_yield=prediction,
        recommendations=recommendations
    )

def generate_recommendations(input_data: PredictionInput, predicted_yield: float) -> list[str]:
    recommendations = []
    
    # Add recommendation logic based on inputs and predicted yield
    if input_data.rainfall < 700:  # Example threshold
        recommendations.append("Consider irrigation methods as rainfall is below optimal level")
    
    if predicted_yield < 2000:  # Example threshold
        recommendations.append("Yield prediction is below average. Consider soil testing and fertilization")
    
    return recommendations

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)