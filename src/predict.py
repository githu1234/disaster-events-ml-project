from pathlib import Path

import joblib
import pandas as pd


def predict_event(input_data, model_path=None, model=None):
    if model is None:
        if model_path is None:
            model_path = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
        model = joblib.load(model_path)
    frame = input_data if isinstance(input_data, pd.DataFrame) else pd.DataFrame([input_data])
    return model.predict(frame)
