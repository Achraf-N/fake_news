from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.model import MODEL_PATH, load_model, predict_article


app = FastAPI(
    title="Fake News Classifier API",
    description="Classifies article JSON as fake or real using the notebook's ML pipeline.",
    version="1.0.0",
)


class ArticleRequest(BaseModel):
    site_web: Optional[str] = Field(default=None, description="Website/source name or URL.")
    website: Optional[str] = Field(default=None, description="Alias for site_web.")
    title: Optional[str] = Field(default=None, description="Optional article title.")
    article: Optional[str] = Field(default=None, description="Article body text.")
    text: Optional[str] = Field(default=None, description="Alias for article.")

    def combined_text(self) -> str:
        title = self.title or ""
        body = self.article or self.text or ""
        return " ".join(part for part in (title, body) if part).strip()


class PredictionResponse(BaseModel):
    site_web: Optional[str]
    prediction: int
    label: str
    is_fake: bool
    confidence: Optional[float]


@app.get("/health")
def health() -> Dict[str, Any]:
    try:
        load_model()
        model_loaded = True
        error = None
    except FileNotFoundError as exc:
        model_loaded = False
        error = str(exc)

    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_path": str(MODEL_PATH),
        "error": error,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ArticleRequest) -> PredictionResponse:
    if not (request.article or request.text):
        raise HTTPException(status_code=422, detail="Send article text in `article` or `text`.")

    try:
        result = predict_article(request.combined_text())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return PredictionResponse(
        site_web=request.site_web or request.website,
        prediction=result["prediction"],
        label=result["label"],
        is_fake=result["label"] == "fake",
        confidence=result["confidence"],
    )
