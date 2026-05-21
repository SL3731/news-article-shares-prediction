import logging
import yaml
import pandas as pd

from src.data_preparation import DataPreparation
from src.model_training import ModelTraining

import os
import json
import joblib


# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def load_config(config_path="src/config.yaml"):
    """
    Load project configuration file.
    """
    
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
        
    return config

def main():
    
    # Load config
    config = load_config()
    
    logging.info("Config loaded.")
    
    # Load dataset
    df = pd.read_csv(config["data_path"])
    
    logging.info("Dataset loaded.")
    
    # Data preparation
    data_prep = DataPreparation(config)
    
    df_clean = data_prep.clean_data(df)
    
    X_train, X_val, X_test, y_train, y_val, y_test = data_prep.split_data(df_clean)
    
    preprocessor = data_prep.create_preprocessor(X_train)
    
    # Model training
    model_trainer = ModelTraining(
        config,
        preprocessor
    )
    
    results_df = model_trainer.train_baseline_models(
        X_train,
        y_train,
        X_val,
        y_val
    )
    
    print("\nBaseline Model Results")
    print(results_df)
    
    # Hyperparameter tuning
    best_model = model_trainer.tune_random_forest(
        X_train,
        y_train
    )
    
    logging.info("Best Random Forest model selected.")
    
    # Final test evaluation
    test_metrics = model_trainer.evaluate_model(
        best_model,
        X_test,
        y_test
    )
    
    print("\nFinal Test Metrics")
    print(test_metrics)
    
    # Create artifacts folder
    os.makedirs("artifacts", exist_ok=True)
    
    # Save trained model
    joblib.dump(
        best_model,
        "artifacts/best_model.pkl"
    )
    
    # Save metrics
    with open("artifacts/metrics.json", "w") as file:
        json.dump(test_metrics, file, indent=4)
        
    logging.info("Artifacts saved.")
    

if __name__ == "__main__":
    main()
    
    