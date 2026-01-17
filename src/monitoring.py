import pandas as pd
import numpy as np
import json
import os
from scipy.stats import ks_2samp

def detect_data_drift(reference, production, threshold=0.05):
    """Detect data drift using Kolmogorov-Smirnov test."""
    drift_results = {}
    drift_detected = False
    
    features = ['age', 'income', 'credit_score', 'debt_ratio']
    
    for feature in features:
        stat, p_value = ks_2samp(reference[feature], production[feature])
        drift_results[feature] = {
            'statistic': float(stat),
            'p_value': float(p_value),
            'drift': bool(p_value < threshold)
        }
        if p_value < threshold:
            drift_detected = True
            
    return bool(drift_detected), drift_results

def run_monitoring():
    print("--- SentinelDrift Monitoring Service ---")
    
    # 1. Load Reference Data
    ref_df = pd.read_parquet("data/raw/reference.parquet")
    
    # 2. Load Production Logs
    log_file = "production_logs/inference_logs.jsonl"
    if not os.path.exists(log_file):
        print("No logs found. Run simulation first.")
        return False
        
    prod_logs = []
    with open(log_file, "r") as f:
        for line in f:
            entry = json.loads(line)
            flat_entry = entry['features']
            flat_entry['prediction'] = entry['prediction']
            prod_logs.append(flat_entry)
            
    prod_df = pd.DataFrame(prod_logs)
    
    # 3. Data Drift Detection (Statistical)
    data_drift, data_results = detect_data_drift(ref_df, prod_df)
    
    # 4. Concept Drift Detection (Performance Proxy)
    # Since we don't have true labels for production immediately, 
    # we observe the distribution of predictions vs reference
    ref_pred_ratio = ref_df['target'].mean()
    prod_pred_ratio = prod_df['prediction'].mean()
    concept_drift = bool(abs(ref_pred_ratio - prod_pred_ratio) > 0.1)
    
    print(f"Data Drift Detected: {data_drift}")
    for feat, res in data_results.items():
        if res['drift']:
            print(f"  - {feat}: Drifted (p-value={res['p_value']:.4f})")
            
    print(f"Concept Drift (Proxy) Detected: {concept_drift}")
    
    total_drift = data_drift or concept_drift
    
    # Save a simple report
    os.makedirs("metrics/reports", exist_ok=True)
    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "data_drift": data_drift,
        "data_drift_details": data_results,
        "concept_drift_proxy": concept_drift,
        "summary": "Drift Detected - Retrain Recommended" if total_drift else "No Drift"
    }
    with open("metrics/reports/drift_status.json", "w") as f:
        json.dump(report, f, indent=4)
        
    return total_drift

if __name__ == "__main__":
    run_monitoring()
