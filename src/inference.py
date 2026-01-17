import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from feast import FeatureStore
import os
import json
from datetime import datetime
import uvicorn

app = FastAPI(title="SentinelDrift Inference Service")

# Load model
MODEL_PATH = "models/model.joblib"
model = joblib.load(MODEL_PATH)

# Initialize Feast
fs = FeatureStore(repo_path="features")

# Logger path
LOG_DIR = "production_logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "inference_logs.jsonl")

class InferenceRequest(BaseModel):
    user_id: int

@app.post("/predict")
async def predict(request: InferenceRequest):
    try:
        # 1. Fetch online features from Feast
        feature_vector = fs.get_online_features(
            features=[
                "user_credit_features:age",
                "user_credit_features:income",
                "user_credit_features:credit_score",
                "user_credit_features:debt_ratio",
            ],
            entity_rows=[{"user_id": request.user_id}]
        ).to_dict()
        
        # 2. Prepare for prediction
        # Feast returns a dict with feature names as keys
        features_df = pd.DataFrame(feature_vector)
        # Reorder to match training (Excluding user_id if returned)
        # Note: Feast online features might need careful mapping
        input_data = features_df[['age', 'income', 'credit_score', 'debt_ratio']]
        
        # 3. Predict
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0].tolist()
        
        # 4. Log for monitoring
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "user_id": request.user_id,
            "prediction": int(prediction),
            "probability": probability,
            "features": input_data.iloc[0].to_dict()
        }
        
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
            
        return {
            "user_id": request.user_id,
            "prediction": int(prediction),
            "probability": probability
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
