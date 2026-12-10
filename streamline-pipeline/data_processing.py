from pathlib import Path
import gc
import glob
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns



# Parsing Raw Data
def ParsingData(df):
    df = df.copy()

    # Parsing event_ts
    df["event_ts"] = pd.to_datetime(
        df["event_ts"], utc=True, errors="coerce"
    )

    df["event_hour"] = df["event_ts"].dt.hour
    df["event_day"] = df["event_ts"].dt.day
    df["event_dayofweek"] = df["event_ts"].dt.dayofweek
    df["event_month"] = df["event_ts"].dt.month
    df["is_weekend"] = (df["event_dayofweek"] >= 5).astype(int)

    # Parsing sensor_payload
    def safe_json_loads(value):
        try:
            if pd.isna(value):
                return {}
            return json.loads(value)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}

    sensor_data = df["sensor_payload"].apply(safe_json_loads)

    df["sensor_payload_error"] = (
        df["sensor_payload"].notna() &
        sensor_data.apply(lambda x: x == {})
    ).astype(int)

    sensor_features = pd.json_normalize(sensor_data, sep="_")
    sensor_features.columns = [
        f"sensor_{col}" for col in sensor_features.columns
    ]

    # Parsing granted_permissions
    df["permission_count"] = df["granted_permissions"].apply(
        lambda x: len([p for p in x.split(";") if p.strip()])
        if isinstance(x, str) else 0
    )

    permission_features = df["granted_permissions"].fillna("").str.get_dummies(sep=";")
    permission_features.columns = [
        f"permission_{col}" for col in permission_features.columns
    ]

    # Parsing client_ua
    ua = df["client_ua"].fillna("").str.lower()

    df["app_version"] = ua.str.extract(
        r"gcapp[-/ ]?v?(\d+\.\d+\.\d+)", expand=False
    )

    df["os_family_ua"] = ua.str.extract(
        r"\b(os_[a-z]+)\b", expand=False
    )

    df["build_channel"] = ua.str.extract(
        r"\b(stable|beta|dev|debug|release)\b", expand=False
    )

    # Concatenate all features
    df = pd.concat(
        [df, sensor_features, permission_features],
        axis=1
    )

    return df

# Data Processing
def DataProcessing(df):
    df = df.copy()

    # Convert numeric columns
    df["retry_count"] = pd.to_numeric(df["retry_count"], errors="coerce")

    # Identify categorical columns
    categorical_cols = [
        "connection_type",
        "os_family",
        "app_build_channel",
        "app_version",
        "os_family_ua",
        "build_channel"
    ]

    # Null value handling
    print("Null values before processing:")
    null_counts = df.isnull().sum()
    null_columns = null_counts[null_counts > 0].index.tolist()

    for col in null_columns:
        if col.startswith("sensor_") and col != "sensor_consistency":
            df[f"{col}_missing"] = df[col].isnull().astype(int)
            df[col] = df[col].fillna(0)

        elif col in categorical_cols:
            df[col] = df[col].fillna("unknown")

        elif pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())

    # Convert categorical columns to category dtype
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    # Check for duplicates
    print(f"Duplicate rows before processing: {df.duplicated().sum()}")
    df = df.drop_duplicates()

    # Drop unnecessary columns
    df.drop(
        columns=[
            "event_ts",
            "sensor_payload",
            "granted_permissions",
            "client_ua"
        ],
        inplace=True,
        errors="ignore"
    )

    return df