"""
Evaluates CKD classifier and saves ROC curve.
"""

import os
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from data_load import load_and_split, load_ckd

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "ckd_pipeline.joblib")

def evaluate_model(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }
    return metrics, y_proba

def plot_roc(y_test, y_proba):
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — CKD Classifier")
    plt.savefig(os.path.join(FIG_DIR, "roc_curve_ckd.png"))
    plt.close()

if __name__ == "__main__":
    pipeline = joblib.load(MODEL_PATH)
    df = load_ckd()
    X_train, X_test, y_train, y_test = load_and_split(df)
    metrics, y_proba = evaluate_model(pipeline, X_test, y_test)
    print(metrics)
    plot_roc(y_test, y_proba)
