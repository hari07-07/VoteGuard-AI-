"""VoteGuard AI Election Intelligence API.

This module exposes a FastAPI backend that demonstrates how election teams can
use data processing and clustering to classify areas into support categories.
The API ships with synthetic sample data so it runs out of the box.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = FastAPI(
    title="VoteGuard AI Election Intelligence API",
    description="Prototype API for support classification and heatmap insights.",
    version="1.0.0",
)

# Shared feature columns used by training and inference.
FEATURE_COLUMNS = [
    "vote_share",
    "youth_population",
    "farmer_population",
    "business_population",
    "sentiment_score",
]


# -----------------------------
# DATA AND MODEL PREPARATION
# -----------------------------

def load_sample_data(seed: int = 42) -> pd.DataFrame:
    """Create deterministic synthetic area-level election data."""
    rng = np.random.default_rng(seed)
    areas = [f"Ward{i}" for i in range(1, 21)]

    data = {
        "area_id": range(1, 21),
        "area_name": areas,
        "vote_share": rng.integers(30, 71, size=20),
        "youth_population": rng.integers(100, 500, size=20),
        "farmer_population": rng.integers(50, 300, size=20),
        "business_population": rng.integers(20, 200, size=20),
        "sentiment_score": rng.uniform(-1, 1, size=20),
    }
    return pd.DataFrame(data)


def preprocess_data(data: pd.DataFrame, scaler: StandardScaler | None = None) -> tuple[np.ndarray, StandardScaler]:
    """Select model features and scale them for clustering."""
    features = data[FEATURE_COLUMNS]
    if scaler is None:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)
    else:
        scaled = scaler.transform(features)
    return scaled, scaler


def build_cluster_label_map(model: KMeans, scaler: StandardScaler) -> dict[int, str]:
    """Map cluster IDs to business labels using vote share center ranking.

    Highest vote-share center  -> Strong Support
    Middle vote-share center   -> Swing Area
    Lowest vote-share center   -> Weak Support
    """
    centers_scaled = model.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)
    vote_share_index = FEATURE_COLUMNS.index("vote_share")
    ordered_ids = np.argsort(centers_original[:, vote_share_index])

    return {
        int(ordered_ids[0]): "Weak Support",
        int(ordered_ids[1]): "Swing Area",
        int(ordered_ids[2]): "Strong Support",
    }


def train_model(data: pd.DataFrame) -> tuple[pd.DataFrame, KMeans, StandardScaler, dict[int, str]]:
    """Fit KMeans model and enrich data with support classifications."""
    scaled, scaler = preprocess_data(data)
    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = model.fit_predict(scaled)

    label_map = build_cluster_label_map(model, scaler)
    enriched = data.copy()
    enriched["cluster_id"] = clusters
    enriched["support_level"] = enriched["cluster_id"].map(label_map)
    return enriched, model, scaler, label_map


def recommendation_for(label: str) -> str:
    """Generate actionable campaign recommendation by support level."""
    if label == "Weak Support":
        return "Increase outreach, local events, and trust-building campaigns."
    if label == "Swing Area":
        return "Prioritize targeted messaging and issue-based persuasion."
    return "Retain momentum with volunteer activation and visibility drives."


def build_heatmap_payload(data: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert area dataframe to simplified heatmap response."""
    payload = []
    for _, row in data.iterrows():
        payload.append(
            {
                "area_name": row["area_name"],
                "vote_share": float(row["vote_share"]),
                "sentiment_score": float(row["sentiment_score"]),
                "support_level": row["support_level"],
            }
        )
    return payload


raw_df = load_sample_data()
areas_df, kmeans_model, feature_scaler, cluster_label_map = train_model(raw_df)
areas_df["recommendation"] = areas_df["support_level"].apply(recommendation_for)
heatmap_cache = build_heatmap_payload(areas_df)


# -----------------------------
# REQUEST / RESPONSE MODELS
# -----------------------------

class AnalyzeRequest(BaseModel):
    area_name: str = Field(..., example="WardX")
    vote_share: float = Field(..., ge=0, le=100)
    youth_population: int = Field(..., ge=0)
    farmer_population: int = Field(..., ge=0)
    business_population: int = Field(..., ge=0)
    sentiment_score: float = Field(..., ge=-1, le=1)


# -----------------------------
# API ENDPOINTS
# -----------------------------

@app.get("/")
def root() -> dict[str, str]:
    """Health/info endpoint."""
    return {
        "message": "VoteGuard AI Election Intelligence API is running",
        "run_command": "uvicorn app:app --host 0.0.0.0 --port 8000",
    }


@app.get("/areas")
def list_areas() -> list[dict[str, Any]]:
    """Return all sample areas with their inferred support levels."""
    columns = [
        "area_id",
        "area_name",
        "vote_share",
        "sentiment_score",
        "support_level",
        "recommendation",
    ]
    return areas_df[columns].to_dict(orient="records")


@app.post("/analyze")
def analyze_area(payload: AnalyzeRequest) -> dict[str, Any]:
    """Analyze a single area using the trained KMeans clustering model."""
    input_df = pd.DataFrame(
        [
            {
                "vote_share": payload.vote_share,
                "youth_population": payload.youth_population,
                "farmer_population": payload.farmer_population,
                "business_population": payload.business_population,
                "sentiment_score": payload.sentiment_score,
            }
        ]
    )

    scaled_input, _ = preprocess_data(input_df, feature_scaler)
    cluster_id = int(kmeans_model.predict(scaled_input)[0])
    support_level = cluster_label_map[cluster_id]

    return {
        "area_name": payload.area_name,
        "cluster_id": cluster_id,
        "support_level": support_level,
        "recommendation": recommendation_for(support_level),
    }


@app.get("/heatmap")
def heatmap() -> dict[str, Any]:
    """Return simplified data that can be consumed by a map/heatmap frontend."""
    breakdown = areas_df["support_level"].value_counts().to_dict()
    return {
        "summary": {
            "total_areas": int(len(areas_df)),
            "strong_support": int(breakdown.get("Strong Support", 0)),
            "swing_area": int(breakdown.get("Swing Area", 0)),
            "weak_support": int(breakdown.get("Weak Support", 0)),
        },
        "data": heatmap_cache,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
