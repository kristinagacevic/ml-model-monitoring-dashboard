import json
import os
import time
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response

from app.database import init_database, insert_prediction, wait_for_database
from app.metrics import (
    ERROR_COUNTER,
    LATENCY_HISTOGRAM,
    PREDICTION_COUNTER,
    REQUEST_COUNTER,
    update_accuracy,
)
from app.schemas import PredictionResponse, TransactionRequest


app = FastAPI(
    title="ML Model Monitoring API",
    description="FastAPI servis za inferenciju ML modela i izlaganje Prometheus metrika.",
    version="1.0.0"
)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/model/model.joblib"))
MODEL_METADATA_PATH = Path(os.getenv("MODEL_METADATA_PATH", "/app/model/model_metadata.json"))

model = None
feature_names: List[str] = []


def load_feature_names() -> List[str]:
    if MODEL_METADATA_PATH.exists():
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        return metadata["feature_names"]

    return ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def record_error(actual_class, latency_seconds: float, error_message: str):
    REQUEST_COUNTER.labels(status="error").inc()
    ERROR_COUNTER.labels(error_type="prediction_error").inc()
    LATENCY_HISTOGRAM.observe(latency_seconds)

    try:
        insert_prediction(
            actual_class=actual_class,
            predicted_class=None,
            is_correct=None,
            latency_ms=latency_seconds * 1000,
            status="error",
            error_message=error_message
        )
    except Exception as db_error:
        print("Greška pri upisu neuspešne obrade u bazu:", db_error)


@app.on_event("startup")
def startup_event():
    global model
    global feature_names

    print("Pokrećemo ML API servis...")

    wait_for_database()
    init_database()

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model fajl ne postoji: {MODEL_PATH}")

    print("Učitavamo model:", MODEL_PATH)
    model = joblib.load(MODEL_PATH)

    feature_names = load_feature_names()
    print("Model je uspešno učitan.")
    print("Broj ulaznih atributa:", len(feature_names))


@app.get("/")
def root():
    return {
        "service": "ML Model Monitoring API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "features": len(feature_names)
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest):
    start_time = time.perf_counter()

    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model nije učitan.")

        missing_features = [
            feature_name
            for feature_name in feature_names
            if feature_name not in transaction.features
        ]

        if missing_features:
            raise HTTPException(
                status_code=400,
                detail=f"Nedostaju ulazne kolone: {missing_features[:10]}"
            )

        ordered_features = {
            feature_name: transaction.features[feature_name]
            for feature_name in feature_names
        }

        input_df = pd.DataFrame([ordered_features], columns=feature_names)

        predicted_class = int(model.predict(input_df)[0])

        is_correct = None
        if transaction.actual_class is not None:
            is_correct = predicted_class == transaction.actual_class

        latency_seconds = time.perf_counter() - start_time
        latency_ms = latency_seconds * 1000

        insert_prediction(
            actual_class=transaction.actual_class,
            predicted_class=predicted_class,
            is_correct=is_correct,
            latency_ms=latency_ms,
            status="success"
        )

        REQUEST_COUNTER.labels(status="success").inc()
        PREDICTION_COUNTER.labels(predicted_class=str(predicted_class)).inc()
        LATENCY_HISTOGRAM.observe(latency_seconds)

        rolling_accuracy = update_accuracy(is_correct)

        return PredictionResponse(
            predicted_class=predicted_class,
            actual_class=transaction.actual_class,
            is_correct=is_correct,
            latency_ms=latency_ms,
            rolling_accuracy=rolling_accuracy
        )

    except HTTPException as error:
        latency_seconds = time.perf_counter() - start_time
        record_error(
            actual_class=transaction.actual_class,
            latency_seconds=latency_seconds,
            error_message=str(error.detail)
        )
        raise error

    except Exception as error:
        latency_seconds = time.perf_counter() - start_time
        record_error(
            actual_class=transaction.actual_class,
            latency_seconds=latency_seconds,
            error_message=str(error)
        )
        raise HTTPException(
            status_code=500,
            detail="Greška pri obradi predikcije."
        )


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )