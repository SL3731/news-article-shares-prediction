import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class DataPreparation:
    """
    Handles data cleaning, feature preparation, train/validation/test split,
    and preprocessing pipeline creation.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.preprocessor = None
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw dataset and create log-transformed target.
        """
        logging.info("Starting data cleaning.")
        
        df = df.copy()
        
        # Drop identifier/text columns not used for modelling 
        df = df.drop(columns=self.config["drop_columns"], errors="ignore")
        
        # Create log-transformed target
        df["log_shares"] = np.log1p(df[self.config["target_column"]])
           
        logging.info("Data cleaning completed.")
        return df
        
    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Split data into train, validation and test sets.
        """
        X = df.drop(columns=[self.config["target_column"], self.config["transformed_target"]])
        y = df[self.config["transformed_target"]]
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=self.config["test_size"],
            random_state=self.config["random_state"],
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            random_state=self.config["random_state"],
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, 
            y_temp,
            test_size=0.5,
            random_state=self.config["random_state"],
        )
        
        logging.info("Train/validation/test split completed.")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
        
    def create_preprocessor(self, X_train: pd.DataFrame) -> ColumnTransformer:
        """
        Create preprocessing pipeline based on training features.
        """
        categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()
        numerical_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
        
        numerical_transformer = Pipeline(
            steps=[
              ("imputer", SimpleImputer(strategy="median")),
              ("scaler", StandardScaler()),  
            ]
        )
        
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_transformer, numerical_features),
                ("cat", categorical_transformer, categorical_features),
            ]
        )
        
        logging.info("Preprocessor created.")
        
        return self.preprocessor 