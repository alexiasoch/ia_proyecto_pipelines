import os
import pandas as pd
import yaml

def clean_data():
    with open("config_pedestrian.yaml", "r") as f:
        config = yaml.safe_load(f)

    raw_path = config["data"]["raw_path"]
    clean_path = config["data"]["clean_path"]

    df = pd.read_csv(raw_path)
    df = df.drop_duplicates()

    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False)
    print(f"Limpieza completada: {df.shape[0]} filas guardadas en {clean_path}")

if __name__ == "__main__":
    clean_data()