from model_train import train_and_save
from interpret import run_importances, run_pdp
from evaluate import evaluate_model, plot_roc
from data_load import load_and_split, load_ckd

def run_all():
    pipeline, X_test, y_test = train_and_save()

    df = load_ckd()
    X_train, X_test, y_train, y_test = load_and_split(df)

    run_importances(pipeline, X_test, y_test)
    run_pdp(pipeline, X_train)

    metrics, y_proba = evaluate_model(pipeline, X_test, y_test)
    print("CKD Metrics:", metrics)

    plot_roc(y_test, y_proba)

if __name__ == "__main__":
    run_all()
