import os
import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def train_pipeline():
    with open("config_pedestrian.yaml", "r") as f:
        config = yaml.safe_load(f)

    train_df = pd.read_csv(config["data"]["train_path"])
    target = config["data"]["target_column"]

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    num_cols = config["features"]["numerical"]
    cat_cols = config["features"]["categorical"]

    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ])

    full_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=config["model"]["n_estimators"],
            max_depth=config["model"]["max_depth"],
            random_state=config["model"]["random_state"]
        ))
    ])

    full_pipeline.fit(X_train, y_train)

    os.makedirs(os.path.dirname(config["model"]["output_model_path"]), exist_ok=True)
    joblib.dump(full_pipeline, config["model"]["output_model_path"])
    print(f"Pipeline entrenado y persistido en: {config['model']['output_model_path']}")

if __name__ == "__main__":
    train_pipeline()