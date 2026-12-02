import joblib
import pandas as pd
from common import load_config, report_metrics


def test_pipeline():
    config = load_config()
    target = config["data"]["target_column"]

    test_df = pd.read_csv(config["data"]["test_path"])
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    pipeline = joblib.load(config["model"]["output_model_path"])
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    print("\n--- Evaluación Final del Pipeline (test, usado una sola vez) ---")
    report_metrics(y_test, preds, proba)


if __name__ == "__main__":
    test_pipeline()
