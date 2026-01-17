import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_base_data(n_samples=1000, seed=42):
    np.random.seed(seed)
    
    # Features
    age = np.random.normal(35, 10, n_samples)
    income = np.random.normal(5000, 1500, n_samples)
    credit_score = np.random.normal(650, 100, n_samples)
    debt_ratio = np.random.beta(2, 5, n_samples)
    
    # Target (Credit Default) - Logit-like relationship
    logit = -0.05 * age + 0.0002 * income + 0.005 * credit_score - 2 * debt_ratio - 1
    prob = 1 / (1 + np.exp(-logit))
    default = (prob > np.random.rand(n_samples)).astype(int)
    
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'credit_score': credit_score,
        'debt_ratio': debt_ratio,
        'target': default,
        'timestamp': [datetime.now() - timedelta(days=x) for x in range(n_samples)]
    })
    return df

def generate_drifted_data(base_df, scenario='data_drift', n_samples=500, seed=7):
    np.random.seed(seed)
    df = base_df.sample(n_samples).copy()
    
    if scenario == 'data_drift':
        # Shift income and age distribution
        df['income'] = df['income'] * 1.5 + 2000  # Significant shift
        df['age'] = df['age'] + 10
    
    elif scenario == 'concept_drift':
        # Change relationship between credit_score and target
        # New "regime": lower credit score is now less risky (artificial example)
        logit = -0.05 * df['age'] + 0.0002 * df['income'] - 0.01 * df['credit_score'] + 5 
        prob = 1 / (1 + np.exp(-logit))
        df['target'] = (prob > np.random.rand(n_samples)).astype(int)
        
    return df

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    
    # 1. Reference Data (Training)
    ref_df = generate_base_data(2000)
    ref_df.to_csv("data/raw/reference.csv", index=False)
    print("Generated data/raw/reference.csv")
    
    # 2. Production Data - Normal
    prod_normal = generate_base_data(500, seed=99)
    prod_normal.to_csv("data/raw/production_normal.csv", index=False)
    
    # 3. Production Data - Data Drift
    prod_drift = generate_drifted_data(ref_df, scenario='data_drift')
    prod_drift.to_csv("data/raw/production_data_drift.csv", index=False)
    
    # 4. Production Data - Concept Drift
    prod_concept = generate_drifted_data(ref_df, scenario='concept_drift')
    prod_concept.to_csv("data/raw/production_concept_drift.csv", index=False)
    
    print("Generated all drift scenarios in data/raw/")
