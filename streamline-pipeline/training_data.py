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

# Modeling
def prepare_X_y(df):
    columns = df.columns.tolist()
    columns.remove('label')
    columns.remove('session_id')
    columns.remove('account_id')
    columns.remove('app_version')  
    X = df[columns]
    y = df['label']
    return X,y

def modeling(X, y, model, parameters, group, early_stopping_rounds=100):
    cv = StratifiedGroupKFold(n_splits=5, 
                              shuffle=True, 
                              random_state=42)
    fold_scores = []
    fold_metrics = []
    models = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups=group), start=1):
        print(f"Training fold {fold}:")
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        fold_model = model(**parameters)
        fold_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
        )
        y_pred = fold_model.predict_proba(X_val)[:, 1]
        y_pred_binary = fold_model.predict(X_val)
        auc = roc_auc_score(y_val, y_pred)
        report = classification_report(
            y_val, y_pred_binary, 
            output_dict=True, 
            zero_division=0
        )
        metrics = {
            "ROC-AUC": auc,
            "Precision": report["1"]["precision"],
            "Recall": report["1"]["recall"],
            "F1-score": report["1"]["f1-score"]
        }


        fold_scores.append(auc)
        fold_metrics.append(metrics)
        models.append(fold_model)
        print(f"Fold {fold} - ROC-AUC: {auc:.5f}")

    
    print("\nCross Validation Results")
    metrics_df = pd.DataFrame(fold_metrics)
    print(metrics_df.mean())
    print("\n Main metrics:")
    print(f"\nMean ROC-AUC: {np.mean(fold_scores):.5f}")
    print(f"Std ROC-AUC: {np.std(fold_scores):.5f}")
    
    return models, fold_scores