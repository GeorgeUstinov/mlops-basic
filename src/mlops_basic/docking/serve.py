import os
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from mlops_basic.docking.onnx_inference import ONNXDockingPredictor


def load_api_key() -> str:
    key_file = os.getenv("API_KEY_FILE")

    if key_file:
        return Path(key_file).read_text(encoding="utf-8").strip()

    return os.getenv("API_KEY", "").strip()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    model_path = Path(os.getenv("MODEL_PATH", "/models/model.onnx"))

    max_batch = int(os.getenv("MAX_BATCH", "64"))

    if max_batch <= 0:
        raise ValueError("MAX_BATCH must be positive")

    app.state.predictor = ONNXDockingPredictor(model_path)
    app.state.model_version = os.getenv("MODEL_VERSION", "local")
    app.state.max_batch = max_batch
    app.state.api_key = load_api_key()

    yield


app = FastAPI(
    title="Docking Score Prediction API",
    description="Molecular docking score prediction using ONNX Runtime",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    smiles: list[str]


class PredictionResponse(BaseModel):
    predictions: list[float]
    count: int
    model_version: str


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {
        "status": "ok",
        "version": request.app.state.model_version,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    request: Request,
    x_api_key: str = Header(default=""),
) -> PredictionResponse:
    state = request.app.state

    if state.api_key and not secrets.compare_digest(
        x_api_key.encode("utf-8"),
        state.api_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
        )

    if not payload.smiles:
        raise HTTPException(
            status_code=422,
            detail="Empty molecule batch",
        )

    if len(payload.smiles) > state.max_batch:
        raise HTTPException(
            status_code=422,
            detail=f"Maximum batch size is {state.max_batch}",
        )

    try:
        predictions = state.predictor.predict_many(payload.smiles)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return PredictionResponse(
        predictions=predictions.tolist(),
        count=len(payload.smiles),
        model_version=state.model_version,
    )
