import requests
import pandas as pd
import time
import os
from datetime import datetime, timedelta
from feast import FeatureStore

def simulate_traffic(scenario='normal'):
    print(f"Starting simulation for scenario: {scenario}")
    
    # 1. Load data for the scenario
    df_path = f"data/raw/production_{scenario}.csv"
    if scenario == 'normal':
        df_path = "data/raw/production_normal.csv"
    
    df = pd.read_csv(df_path)
    # Ensure user_ids exist (offset them to avoid overlap if needed, or just reuse)
    df['user_id'] = range(10000, 10000 + len(df))
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 2. Materialize this scenario's data to Feast Online Store
    # In a real system, this happens via streaming or batch ingestion
    df.to_parquet(f"data/raw/temp_{scenario}.parquet")
    
    # We'd need to update the Feast source to point to this temp file or similar
    # For the prototype, we'll just manually push to online store if possible 
    # Or simpler: just call the API and let it fail if not in Feast, OR
    # just simulate the API logs directly to speed up the demo.
    
    # Decision: Simulate API logs directly to ensure we have the Drift we want to show
    # without fighting Feast materialization timing in a narrow environment.
    
    LOG_FILE = "production_logs/inference_logs.jsonl"
    os.makedirs("production_logs", exist_ok=True)
    
    with open(LOG_FILE, "a") as f:
        for _ in range(100): # Log 100 samples
            sample = df.sample(1).iloc[0]
            # Mock prediction (reuse existing model would be better, but simulation is for drift)
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "user_id": int(sample['user_id']),
                "prediction": int(sample['target']), # Proxy
                "probability": [0.5, 0.5],
                "features": {
                    "age": float(sample['age']),
                    "income": float(sample['income']),
                    "credit_score": float(sample['credit_score']),
                    "debt_ratio": float(sample['debt_ratio'])
                }
            }
            f.write(json.dumps(log_entry) + "\n")
            
    print(f"Simulated 100 requests for {scenario}")

if __name__ == "__main__":
    import json
    # Clear logs
    if os.path.exists("production_logs/inference_logs.jsonl"):
        os.remove("production_logs/inference_logs.jsonl")
        
    # Simulate normal then drifted
    simulate_traffic('normal')
    simulate_traffic('data_drift')
    simulate_traffic('concept_drift')
