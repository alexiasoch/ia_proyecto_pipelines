import joblib
import pandas as pd
from common import load_config, report_metrics


def validate_pipeline():
    config = load_config()
    target = config["data"]["target_column"]

    val_df = pd.read_csv(config["data"]["val_path"])
    X_val = val_df.drop(columns=[target])
    y_val = val_df[target]

    pipeline = joblib.load(config["model"]["output_model_path"])
    preds = pipeline.predict(X_val)
    proba = pipeline.predict_proba(X_val)[:, 1]

    print("\n--- Reporte de Validación del Pipeline (val) ---")
    report_metrics(y_val, preds, proba)


if __name__ == "__main__":
    validate_pipeline()
