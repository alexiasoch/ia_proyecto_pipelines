import joblib
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report

def validate_pipeline():
    with open("config_pedestrian.yaml", "r") as f:
        config = yaml.safe_load(f)

    val_df = pd.read_csv(config["data"]["val_path"])
    target = config["data"]["target_column"]

    X_val = val_df.drop(columns=[target])
    y_val = val_df[target]

    pipeline = joblib.load(config["model"]["output_model_path"])
    preds = pipeline.predict(X_val)

    print("\n--- Reporte de Validación del Pipeline ---")
    print(f"Exactitud (Accuracy): {accuracy_score(y_val, preds):.4f}\n")
    print(classification_report(y_val, preds))

if __name__ == "__main__":
    validate_pipeline()