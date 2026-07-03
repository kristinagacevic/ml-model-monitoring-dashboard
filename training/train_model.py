from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"
MODEL_DIR = ROOT_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


def main():
    print("Učitavamo dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Dimenzije dataset-a:", df.shape)
    print("Raspodela ciljne promenljive:")
    print(df["Class"].value_counts())

    X = df.drop(columns=["Class"])
    y = df["Class"]

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Treniramo Logistic Regression model...")

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ]
    )

    model.fit(X_train, y_train)

    print("Evaluiramo model...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    print("Accuracy:", accuracy)
    print("Confusion matrix:")
    print(conf_matrix)

    print("Classification report:")
    print(classification_report(y_test, y_pred))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Čuvamo model u .joblib fajl...")
    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_type": "LogisticRegression with StandardScaler",
        "dataset": "creditcard.csv",
        "target_column": "Class",
        "feature_names": feature_names,
        "test_size": 0.2,
        "random_state": 42,
        "accuracy": accuracy,
        "confusion_matrix": conf_matrix.tolist(),
        "classification_report": report
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("Model je uspešno sačuvan:", MODEL_PATH)
    print("Metadata fajl je uspešno sačuvan:", METADATA_PATH)


if __name__ == "__main__":
    main()