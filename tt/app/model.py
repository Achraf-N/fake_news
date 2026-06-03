from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib

from app.text_processing import preprocessor


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fake_news_pipeline.joblib"
LABELS = {
    0: "fake",
    1: "real",
}


@lru_cache(maxsize=1)
def load_model() -> Any:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run `python train_model.py --fake-csv path/to/Fake.csv --real-csv path/to/True.csv` first."
        )
    return joblib.load(MODEL_PATH)


def predict_article(text: str) -> Dict[str, Any]:
    model = load_model()
    cleaned_text = preprocessor(text)
    prediction = int(model.predict([cleaned_text])[0])

    probability = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([cleaned_text])[0]
        class_index = list(model.classes_).index(prediction)
        probability = float(probabilities[class_index])

    return {
        "prediction": prediction,
        "label": LABELS.get(prediction, str(prediction)),
        "confidence": probability,
    }
