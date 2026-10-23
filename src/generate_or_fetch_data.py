import os
import numpy as np
import pandas as pd
import yaml

def load_config():
    with open("config_pedestrian.yaml", "r") as f:
        return yaml.safe_load(f)

def generate_base_data():
    config = load_config()
    output_path = config["data"]["raw_path"]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    np.random.seed(42)
    n_samples = 1500

    speed = np.random.normal(loc=35, scale=12, size=n_samples).clip(10, 80)
    distance = np.random.exponential(scale=25, size=n_samples).clip(2, 100)
    visibility_lux = np.random.uniform(5, 1000, size=n_samples)
    pedestrian_age = np.random.randint(5, 85, size=n_samples)

    weathers = np.random.choice(["Despejado", "Lluvia", "Niebla"], size=n_samples, p=[0.6, 0.25, 0.15])
    lighting = np.random.choice(["Dia", "Noche_Iluminada", "Noche_Oscura"], size=n_samples, p=[0.5, 0.3, 0.2])
    context = np.random.choice(["Urbano", "Suburbano", "Carretera"], size=n_samples, p=[0.6, 0.3, 0.1])

    risk_score = (speed * 0.4) - (distance * 0.3) + (1000 - visibility_lux) * 0.02
    risk_score += np.where(lighting == "Noche_Oscura", 15, 0)
    risk_score += np.where(weathers == "Niebla", 10, 0)

    target = (risk_score > np.percentile(risk_score, 65)).astype(int)

    df = pd.DataFrame({
        "speed_mph": speed,
        "distance_m": distance,
        "visibility_lux": visibility_lux,
        "pedestrian_age": pedestrian_age,
        "weather": weathers,
        "lighting_condition": lighting,
        "urban_context": context,
        config["data"]["target_column"]: target
    })

    # Simulación de nulos para probar la robustez del Pipeline
    df.loc[df.sample(frac=0.03, random_state=42).index, "visibility_lux"] = np.nan
    df.loc[df.sample(frac=0.02, random_state=42).index, "weather"] = np.nan

    df.to_csv(output_path, index=False)
    print(f"Dataset generado en: {output_path} ({df.shape[0]} filas, {df.shape[1]} columnas)")

if __name__ == "__main__":
    generate_base_data()