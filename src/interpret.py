"""
Permutation Importance + PDP + ICE for CKD
"""

import os
import joblib
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from data_load import load_and_split, load_ckd

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "ckd_pipeline.joblib")

def run_importances(pipeline, X_test, y_test):
    r = permutation_importance(
        pipeline, X_test, y_test,
        n_repeats=20,
        random_state=42,
        n_jobs=-1
    )

    sorted_idx = r.importances_mean.argsort()[::-1]

    plt.figure(figsize=(8,6))
    plt.boxplot(
        r.importances[sorted_idx].T, 
        vert=False,
        labels=X_test.columns[sorted_idx]
    )
    plt.title("Permutation Importance — CKD")
    plt.savefig(os.path.join(FIG_DIR, "perm_importance_ckd.png"))
    plt.close()

def run_pdp(pipeline, X_train):
    features_to_plot = ["bgr", "sc", "hemo"]   # glucose, serum creatinine, hemoglobin

    for feat in features_to_plot:
        fig, ax = plt.subplots(figsize=(6,4))
        PartialDependenceDisplay.from_estimator(
            pipeline,
            X_train,
            [feat],
            kind="both",     # includes ICE
            subsample=100,
            n_jobs=-1,
            ax=ax
        )
        plt.title(f"PDP + ICE — {feat}")
        plt.savefig(os.path.join(FIG_DIR, f"pdp_ice_{feat}.png"))
        plt.close()

if __name__ == "__main__":
    pipeline = joblib.load(MODEL_PATH)
    df = load_ckd()
    X_train, X_test, y_train, y_test = load_and_split(df)

    run_importances(pipeline, X_test, y_test)
    run_pdp(pipeline, X_train)
