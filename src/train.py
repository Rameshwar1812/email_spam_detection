import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.preprocess import preprocess_text
from src.spam_pipeline import build_spam_pipeline

MODEL_PATH = "spam_model.joblib"


def train_model(data):
    # Expect correct columns
    required = {"text", "label"}
    if not required.issubset(data.columns):
        raise ValueError(
            f"Expected columns {required}, found {list(data.columns)}"
        )

    # Preprocess text
    data["text"] = data["text"].apply(preprocess_text)

    X = data["text"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline = build_spam_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"Training completed | Accuracy: {acc:.4f}")

    joblib.dump(pipeline, MODEL_PATH)
    print("Model saved as spam_model.joblib")

    return pipeline
