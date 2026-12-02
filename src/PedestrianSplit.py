import os
import pandas as pd
from sklearn.model_selection import train_test_split
from common import load_config


def split_data():
    config = load_config()
    split_cfg = config["split"]
    target = config["data"]["target_column"]

    df = pd.read_csv(config["data"]["clean_path"])

    train_val_df, test_df = train_test_split(
        df,
        test_size=split_cfg["test_size"],
        stratify=df[target],
        random_state=split_cfg["random_state"],
    )

    # val_size es fracción del total; se reescala sobre el subconjunto train+val
    val_size_relative = split_cfg["val_size"] / (1 - split_cfg["test_size"])
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_relative,
        stratify=train_val_df[target],
        random_state=split_cfg["random_state"],
    )

    parts = {
        "train_path": train_df,
        "val_path": val_df,
        "test_path": test_df,
    }
    for key, part_df in parts.items():
        path = config["data"][key]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        part_df.to_csv(path, index=False)
        print(f"{key}: {part_df.shape[0]} filas -> {path}")


if __name__ == "__main__":
    split_data()
