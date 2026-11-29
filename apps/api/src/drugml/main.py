"""Define FastAPI endpoints that handle requests and delegate processing to the service layer."""

from fastapi import FastAPI

from drugml.responses import MetricsResponse, ProfilesResponse
from drugml.service import load_metrics, load_profiles

app = FastAPI(title="Drug Consumption ML API")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/metrics", response_model=MetricsResponse)
def get_metrics():
    """Model scores for every substance."""
    return load_metrics()


@app.get("/api/profiles", response_model=ProfilesResponse)
def get_profiles():
    """Profile distances between substances."""
    return load_profiles()
