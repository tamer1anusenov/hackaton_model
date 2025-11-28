# feature_engineering.py

import pandas as pd
import numpy as np

def fix_object_features(df, feature_cols):
    """
    Конвертация object-фичей в численные значения.
    """

    obj_cols = [c for c in feature_cols if df[c].dtype == "object"]

    for col in obj_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def select_features(df, feature_cols):
    """
    Возвращает матрицу X и таргет y.
    """

    X = df[feature_cols].astype(float).values
    y = df["is_fraud"].values

    return X, y
