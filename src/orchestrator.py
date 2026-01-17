import subprocess
import os
import sys
from monitoring import run_monitoring

def check_and_retrain():
    print("--- SentinelDrift Orchestrator ---")
    
    # 1. Run Monitoring
    drift_detected = run_monitoring()
    
    # 2. Decision Logic
    if drift_detected:
        print("CRITICAL: Drift detected. Triggering automated retraining pipeline...")
        
        # In a real environment, this would be a CI/CD trigger (GitHub Action, Airflow DAG, etc.)
        # Here we run the training script directly
        try:
            result = subprocess.run([sys.executable, "src/training.py"], capture_output=True, text=True)
            if result.returncode == 0:
                print("SUCCESS: Model retrained and registered.")
                print(result.stdout)
            else:
                print("ERROR: Retraining failed.")
                print(result.stderr)
        except Exception as e:
            print(f"Exception during retraining: {e}")
    else:
        print("OK: No significant drift detected. Model performance remains stable.")

if __name__ == "__main__":
    check_and_retrain()
