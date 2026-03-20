"""
shared/model_utils.py
---------------------
MLP model build / train / evaluate / save / load helpers.
Weight extraction used by FedAvg aggregation.
"""

import os
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_auc_score,
)

# Shared architecture — ALL nodes must use identical layer sizes
# so that weight matrices are compatible for FedAvg averaging.
MLP_PARAMS = dict(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=42,
    early_stopping=True,
    n_iter_no_change=15,
    learning_rate_init=0.001,
)


def build_model():
    return MLPClassifier(**MLP_PARAMS)


def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, label=""):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
    }
    cm = confusion_matrix(y_test, y_pred)

    if label:
        w = 52
        print(f"\n  {'-'*w}")
        print(f"  Evaluation  ->  {label}")
        print(f"  {'-'*w}")
        print(f"  Accuracy : {metrics['accuracy']}")
        print(f"  Precision: {metrics['precision']}")
        print(f"  Recall   : {metrics['recall']}")
        print(f"  F1 Score : {metrics['f1']}")
        print(f"  ROC-AUC  : {metrics['roc_auc']}")
        print(f"  Confusion Matrix:\n{cm}")

    return metrics, cm


def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"  [SAV]  Saved -> {path}")


def load_model(path):
    return joblib.load(path)


# -- Weight helpers for FedAvg ------------------------------------------------

def get_weights(model):
    return [c.copy() for c in model.coefs_], \
           [i.copy() for i in model.intercepts_]


def set_weights(model, coefs, intercepts):
    for l, (c, i) in enumerate(zip(coefs, intercepts)):
        model.coefs_[l]      = c.copy()
        model.intercepts_[l] = i.copy()
    return model
