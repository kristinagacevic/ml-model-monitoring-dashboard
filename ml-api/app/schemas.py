from typing import Dict, Optional

from pydantic import BaseModel


class TransactionRequest(BaseModel):
    features: Dict[str, float]
    actual_class: Optional[int] = None


class PredictionResponse(BaseModel):
    predicted_class: int
    actual_class: Optional[int]
    is_correct: Optional[bool]
    latency_ms: float
    rolling_accuracy: Optional[float]