# Fake News Classifier API

FastAPI wrapper for the notebook's TF-IDF + Logistic Regression fake-news model.

## Train the model

Download/provide the ISOT dataset files used by the notebook, then run:

```bash
python train_model.py --fake-csv path/to/Fake.csv --real-csv path/to/True.csv
```

This creates:

```text
models/fake_news_pipeline.joblib
```

## Run the API

```bash
uvicorn app.main:app --reload
```

## Predict

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"site_web\":\"example.com\",\"title\":\"News title\",\"article\":\"Article text here\"}"
```

Response:

```json
{
  "site_web": "example.com",
  "prediction": 0,
  "label": "fake",
  "is_fake": true,
  "confidence": 0.98
}
```

The API also accepts `website` instead of `site_web`, and `text` instead of `article`.
