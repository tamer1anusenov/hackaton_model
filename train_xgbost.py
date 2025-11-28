# train_xgboost.py

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    fbeta_score,
    confusion_matrix
)

def train_xgb_baseline(X_train, y_train, X_val, y_val, scale_pos_weight):
    """
    Обучение XGBoost baseline модели.
    """

    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False
    )

    return model


def evaluate_model(model, X, y):
    """
    Оценка модели по множеству метрик.
    """

    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc_pr = average_precision_score(y, y_proba)
    auc_roc = roc_auc_score(y, y_proba)
    acc = accuracy_score(y, y_pred)
    f2 = fbeta_score(y, y_pred, beta=2)
    cm = confusion_matrix(y, y_pred)

    return {
        "y_proba": y_proba,
        "y_pred": y_pred,
        "auc_pr": auc_pr,
        "auc_roc": auc_roc,
        "accuracy": acc,
        "f2": f2,
        "confusion_matrix": cm
    }
