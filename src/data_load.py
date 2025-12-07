"""
Loads the Chronic Kidney Disease (CKD) dataset from Kaggle/UCI.
Handles cleanup of target labels.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "chronic_kidney_disease.csv")

def load_ckd(path=DATA_PATH):
    df = pd.read_csv(path)

    # Normalize target: ckd=1, notckd=0
    df["class"] = df["class"].replace({"ckd": 1, "notckd": 0})

    return df

def load_and_split(df=None, test_size=0.2, random_state=42, stratify_col="class"):
    if df is None:
        df = load_ckd()

    X = df.drop(columns=["class"])
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    df = load_ckd()
    print(df.head())
