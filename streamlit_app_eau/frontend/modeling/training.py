import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
DATA_PATHS = [
    ROOT / "storage" / "preprocessed_water_potability.csv",
    ROOT / "storage" / "preprocessed_data.csv",
    ROOT / "storage" / "data.csv",
]

def _load_training_data():
    for path in DATA_PATHS:
        if path.exists():
            data = pd.read_csv(path)
            if "ph" in data.columns and "Ph" not in data.columns:
                data = data.rename(columns={"ph": "Ph"})
            if "Potability" not in data.columns:
                raise ValueError("Potability column not found.")
            return data.dropna()
    raise FileNotFoundError("No training CSV found in storage folder.")

def _percent(x):
    return x / 100 if x > 1 else x

def my_train_test_split(train_size, test_size):
    data = _load_training_data()
    train_size = _percent(train_size)
    test_size = _percent(test_size)
    train_x, test_x, train_y, test_y = model_selection.train_test_split(
        data.iloc[:, :-1], data.iloc[:, -1],
        test_size=test_size,
        train_size=train_size,
        random_state=42
    )
    return train_x, test_x, train_y, test_y

def training(model, test_size, train_size):
    data = _load_training_data()
    train_size = _percent(train_size)
    test_size = _percent(test_size)
    train_x, test_x, train_y, test_y = model_selection.train_test_split(
        data.iloc[:, :-1], data.iloc[:, -1],
        test_size=test_size,
        train_size=train_size,
        random_state=42
    )
    t0 = time.time()
    trained_model = model.fit(train_x, train_y)
    duration = np.round(time.time() - t0, 3)
    y_test_pred = trained_model.predict(test_x)
    test_accuracy = np.round(accuracy_score(test_y, y_test_pred), 3)
    test_f1 = np.round(f1_score(test_y, y_test_pred, average="weighted"), 3)
    return test_accuracy, test_f1, duration