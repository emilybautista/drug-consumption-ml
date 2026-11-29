"""Define FastAPI endpoints that handle requests and delegate processing to the service layer."""

from fastapi import FastAPI

app = FastAPI(title="Drug Consumption ML API")


@app.get("/api/health")
def health():
    return {"status": "ok"}