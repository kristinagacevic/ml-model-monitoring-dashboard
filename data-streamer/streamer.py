import os
import time
from typing import Dict, Any

import pandas as pd
import requests


DATA_PATH = os.getenv("DATA_PATH", "/app/data/creditcard.csv")
ML_API_URL = os.getenv("ML_API_URL", "http://ml-api:8000/predict")
STREAM_INTERVAL_SECONDS = float(os.getenv("STREAM_INTERVAL_SECONDS", "1"))
MAX_ROWS = int(os.getenv("MAX_ROWS", "0"))
SHUFFLE_DATA = os.getenv("SHUFFLE_DATA", "true").lower() == "true"
REQUEST_TIMEOUT_SECONDS = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "5"))


def wait_for_ml_api(max_retries: int = 60, delay_seconds: int = 2) -> None:
    health_url = ML_API_URL.replace("/predict", "/health")

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(health_url, timeout=REQUEST_TIMEOUT_SECONDS)

            if response.status_code == 200:
                print("ML API servis je dostupan.")
                return

            print(
                f"ML API još nije spreman. "
                f"Pokušaj {attempt}/{max_retries}. "
                f"Status kod: {response.status_code}"
            )

        except requests.RequestException as error:
            print(
                f"ML API još nije dostupan. "
                f"Pokušaj {attempt}/{max_retries}. "
                f"Greška: {error}"
            )

        time.sleep(delay_seconds)

    raise RuntimeError("ML API servis nije postao dostupan u očekivanom vremenu.")


def prepare_payload(row: pd.Series) -> Dict[str, Any]:
    actual_class = int(row["Class"])

    features = row.drop(labels=["Class"]).to_dict()

    features = {
        feature_name: float(feature_value)
        for feature_name, feature_value in features.items()
    }

    return {
        "features": features,
        "actual_class": actual_class
    }


def load_dataset() -> pd.DataFrame:
    print(f"Učitavamo dataset iz fajla: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("Dataset je učitan.")
    print("Dimenzije dataset-a:", df.shape)

    if SHUFFLE_DATA:
        print("Mešamo redosled transakcija radi realnije simulacije toka podataka.")
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if MAX_ROWS > 0:
        print(f"Ograničavamo simulaciju na prvih {MAX_ROWS} redova.")
        df = df.head(MAX_ROWS)

    return df


def stream_transactions(df: pd.DataFrame) -> None:
    total_rows = len(df)

    print("Pokrećemo simulaciju toka podataka.")
    print("Broj transakcija za slanje:", total_rows)
    print("Interval slanja:", STREAM_INTERVAL_SECONDS, "sekundi")
    print("API endpoint:", ML_API_URL)

    for index, row in df.iterrows():
        payload = prepare_payload(row)

        try:
            response = requests.post(
                ML_API_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT_SECONDS
            )

            if response.status_code == 200:
                result = response.json()

                print(
                    f"[{index + 1}/{total_rows}] "
                    f"actual={result.get('actual_class')} "
                    f"predicted={result.get('predicted_class')} "
                    f"correct={result.get('is_correct')} "
                    f"latency_ms={result.get('latency_ms'):.2f}"
                )
            else:
                print(
                    f"[{index + 1}/{total_rows}] "
                    f"Neuspešan zahtev. "
                    f"Status={response.status_code}, "
                    f"Odgovor={response.text}"
                )

        except requests.RequestException as error:
            print(
                f"[{index + 1}/{total_rows}] "
                f"Greška pri slanju transakcije: {error}"
            )

        time.sleep(STREAM_INTERVAL_SECONDS)

    print("Simulacija toka podataka je završena.")


def main() -> None:
    wait_for_ml_api()
    df = load_dataset()
    stream_transactions(df)


if __name__ == "__main__":
    main()