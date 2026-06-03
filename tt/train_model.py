import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.text_processing import preprocessor, tokenizer_porter


DEFAULT_MODEL_PATH = Path("models") / "fake_news_pipeline.joblib"


def validate_csv_path(path: Path, label: str) -> None:
    if not path.exists():
        raise SystemExit(
            f"{label} not found: {path}\n"
            "Replace the example path with the real CSV location. For example:\n"
            "  python train_model.py --fake-csv Fake.csv --real-csv True.csv"
        )
    if not path.is_file():
        raise SystemExit(f"{label} is not a file: {path}")


def load_dataset(fake_csv: Path, real_csv: Path) -> pd.DataFrame:
    validate_csv_path(fake_csv, "Fake news CSV")
    validate_csv_path(real_csv, "Real news CSV")

    fake_df = pd.read_csv(fake_csv)[["title", "text"]]
    real_df = pd.read_csv(real_csv)[["title", "text"]]

    fake_df["class"] = 0
    real_df["class"] = 1

    df = pd.concat([fake_df, real_df], ignore_index=True, sort=False)
    df["title_text"] = (df["title"].fillna("") + " " + df["text"].fillna("")).apply(preprocessor)
    return df[["title_text", "class"]]


def train(fake_csv: Path, real_csv: Path) -> Pipeline:
    df = load_dataset(fake_csv, real_csv)
    x_train, _, y_train, _ = train_test_split(
        df["title_text"],
        df["class"].values,
        test_size=0.20,
        random_state=0,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    strip_accents=None,
                    lowercase=False,
                    preprocessor=None,
                    tokenizer=tokenizer_porter,
                    use_idf=True,
                    norm="l2",
                    smooth_idf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegressionCV(
                    cv=5,
                    scoring="accuracy",
                    random_state=0,
                    n_jobs=-1,
                    max_iter=300,
                ),
            ),
        ]
    )
    return pipeline.fit(x_train, y_train)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the fake news classifier.")
    parser.add_argument("--fake-csv", type=Path, required=True, help="Path to ISOT Fake.csv")
    parser.add_argument("--real-csv", type=Path, required=True, help="Path to ISOT True.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    model = train(args.fake_csv, args.real_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
