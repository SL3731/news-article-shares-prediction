import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.metrics import(
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import(
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.model_selection import RandomizedSearchCV


class ModelTraining:
    """
    Handles model training, evaluation, 
    and hyperparameter tuning.
    """
    
    def __init__(self, config: Dict[str, Any], preprocessor):
        self.config = config
        self.preprocessor = preprocessor
        
    def evaluate_model(self, model, X, y) -> Dict[str, float]:
        """
        Evaluate regression model performance.
        """
        
        predictions = model.predict(X)
        
        mae = mean_absolute_error(y, predictions)
        
        rmse = np.sqrt(mean_squared_error(y, predictions))
        
        r2 = r2_score(y, predictions)
        
        return {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }
        
    def train_baseline_models(
        self,
        X_train,
        y_train, 
        X_val,
        y_val
    ) -> pd.DataFrame:
        """
        Train baseline regression models.
        """
        
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(random_state=self.config["random_state"]),
            "Gradient Boosting": GradientBoostingRegressor(random_state=self.config["random_state"]),
        }
        
        results = []
        
        for name, model in models.items(): 
            
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", self.preprocessor),
                    ("model", model),
                ]
            )
            
            logging.info(f"Training {name}") 
            
            pipeline.fit(X_train, y_train)
            
            metrics = self.evaluate_model(
                pipeline,
                X_val,
                y_val
            )
            
            results.append({
                "Model": name,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"]
            })
            
        results_df = pd.DataFrame(results)
        
        return results_df
    
    def tune_random_forest(
        self, 
        X_train, 
        y_train
    ):
        """
        Hyperparameter tuning for Random Forest using RandomizedSearchCV.
        """
        
        pipeline = Pipeline(
            steps=[
                ("preprocessor", self.preprocessor),
                ("model", RandomForestRegressor(
                    random_state=self.config["random_state"],
                    n_jobs=-1
                )),
            ]
        )
            
        param_distributions = {
            "model__n_estimators": [50, 100],
            "model__max_depth": [10, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
        
        random_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_distributions,
            n_iter=5,
            cv=3,
            scoring="r2",
            random_state=self.config["random_state"],
            n_jobs=-1
        )
        
        logging.info("Starting Random Forest randomized tuning.")
        
        random_search.fit(X_train, y_train)
        
        logging.info(f"Best parameters: {random_search.best_params_}")
        logging.info("Random Forest randomized tuning completed.")
        
        return random_search.best_estimator_ 