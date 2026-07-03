import os
from collections import deque
from typing import Optional

from prometheus_client import Counter, Gauge, Histogram


REQUEST_COUNTER = Counter(
    "model_requests_total",
    "Ukupan broj zahteva ka ML modelu.",
    ["status"]
)

ERROR_COUNTER = Counter(
    "model_errors_total",
    "Ukupan broj gresaka pri obradi zahteva.",
    ["error_type"]
)

PREDICTION_COUNTER = Counter(
    "model_predictions_total",
    "Ukupan broj predikcija po klasama.",
    ["predicted_class"]
)

LATENCY_HISTOGRAM = Histogram(
    "model_prediction_latency_seconds",
    "Latencija predikcije ML modela u sekundama.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
)

ROLLING_ACCURACY = Gauge(
    "model_accuracy_rolling",
    "Tačnost modela u poslednjem posmatranom prozoru zahteva."
)

WINDOW_SIZE = int(os.getenv("ACCURACY_WINDOW_SIZE", "100"))
accuracy_window = deque(maxlen=WINDOW_SIZE)


def update_accuracy(is_correct: Optional[bool]) -> Optional[float]:
    if is_correct is None:
        return None

    accuracy_window.append(1 if is_correct else 0)

    rolling_accuracy = sum(accuracy_window) / len(accuracy_window)
    ROLLING_ACCURACY.set(rolling_accuracy)

    return rolling_accuracy