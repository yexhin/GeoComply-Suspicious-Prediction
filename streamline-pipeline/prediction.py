from pathlib import Path
import gc
import glob
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import xgboost as xgb
import catboost
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, ParameterSampler, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
import joblib
from scipy.stats import randint, uniform, loguniform

# Loading Model and Configuration
def model_load(model_path, config_path):
    # Load trained model
    loaded_model = xgb.XGBClassifier()
    loaded_model.load_model(model_path)

    # Load model configuration
    with open(config_path, "r") as f:
        model_config = json.load(f)

    best_params = model_config["best_params"]
    feature_columns = model_config["feature_columns"]

    return loaded_model, best_params, feature_columns

def predict(df, loaded_model, feature_columns, threshold):
    
    df_new = df.reindex(columns=feature_columns, fill_value=0)

    # Predict probabilities
    probabilities = loaded_model.predict_proba(df_new)[:, 1]

    # Predict labels based on threshold
    predicted_labels = (probabilities >= threshold).astype(int)

    # Create prediction output
    df_predicted = pd.DataFrame({
        "session_id": df["session_id"].values,
        "predicted_probability": probabilities,
        "predicted_label": predicted_labels
    })

    return df_predicted
