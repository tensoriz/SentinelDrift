import pandas as pd
import numpy as np
from datetime import datetime
from feast import FeatureStore
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os
import joblib

def train_model():
    # Initialize Feast Store
    fs = FeatureStore(repo_path="features")
    
    # Define entities for historical retrieval
    # In a real case, we'd have a list of user_ids and timestamps we want features for
    # Here we'll just use the reference file's user_ids and timestamps
    entity_df = pd.read_parquet("data/raw/reference.parquet")[['user_id', 'timestamp', 'target']]
    
    # Retrieve features from Feast (Offline)
    training_df = fs.get_historical_features(
        entity_df=entity_df,
        features=[
            "user_credit_features:age",
            "user_credit_features:income",
            "user_credit_features:credit_score",
            "user_credit_features:debt_ratio",
        ],
    ).to_df()
    
    print(f"Retrieved {len(training_df)} samples from Feast")
    
    # Split Data
    X = training_df.drop(columns=['user_id', 'timestamp', 'target'])
    y = training_df['target']
    
    # MLflow Setup
    mlflow.set_experiment("SentinelDrift_CreditScoring")
    
    with mlflow.start_run() as run:
        # Params
        n_estimators = 100
        max_depth = 5
        mlflow.log_params({"n_estimators": n_estimators, "max_depth": max_depth})
        
        # Model
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        clf.fit(X, y)
        
        # Evaluation
        y_pred = clf.predict(X)
        acc = accuracy_score(y, y_pred)
        mlflow.log_metric("accuracy", acc)
        print(f"Model Accuracy: {acc:.4f}")
        
        # Log Model
        mlflow.sklearn.log_model(clf, "model", registered_model_name="SentinelDriftModel")
        
        # Save local copy for inference service convenience
        os.makedirs("models", exist_ok=True)
        joblib.dump(clf, "models/model.joblib")
        print("Model saved to models/model.joblib")

if __name__ == "__main__":
    train_model()
