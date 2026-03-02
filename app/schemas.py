from pydantic import BaseModel, HttpUrl, field_validator
from typing import Dict


class URLRequest(BaseModel):
    url: str  # kept as str for broad yt-dlp compatibility (not just http/https)

    @field_validator("url")
    @classmethod
    def url_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("URL must not be empty.")
        return v.strip()


class PredictionResponse(BaseModel):
    predicted_activity: str
    confidence: float
    all_scores: Dict[str, float]


class HealthResponse(BaseModel):
    status: str
    device: str
    model: str
