"""
Fake Job Posting Detection: FastAPI backend (bonus).

Serves the fine-tuned models of the project locally.
- /health   : service status
- /models   : models that can be used
- /predict  : classify one job posting with the chosen model
- /docs     : automatic Swagger UI

Expected folder layout (the repository layout):
    <project root>/
        api/app.py                 (this file)
        models/<ModelKey>.pt       (weights saved by the model notebooks)
        results/config.json        (shared configuration, gives max_len)
        results/<ModelKey>.json    (gives the decision threshold tuned on validation)

Run from the project root:   uvicorn api.app:app --reload
"""
import html
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# model key (file name) -> Hugging Face checkpoint used in the training notebook
HF_NAMES: Dict[str, str] = {
    "DistilBERT": "distilbert-base-uncased",
    "BERT": "bert-base-uncased",
    "RoBERTa": "roberta-base",
    "ELECTRA": "google/electra-small-discriminator",
    "ALBERT": "albert-base-v2",
    "DeBERTa": "microsoft/deberta-v3-small",
}
DEFAULT_MODEL = "DistilBERT"
PRELOAD = [m.strip() for m in os.environ.get("PRELOAD", DEFAULT_MODEL).split(",") if m.strip()]
MAX_TEXT_CHARS = 20000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIG = json.load(open(RESULTS_DIR / "config.json"))
MAX_LEN = int(CONFIG["max_len"])


def clean_text(t: str) -> str:
    """Same cleaning as the shared notebook (the models were trained on cleaned text)."""
    t = re.sub(r'#(URL|EMAIL|PHONE)_[0-9A-Za-z]*#', lambda m: f' {m.group(1)} ', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = html.unescape(t)
    t = re.sub(r'http\S+|www\.\S+', ' URL ', t)
    t = re.sub(r'\S+@\S+', ' EMAIL ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def available_models() -> List[str]:
    return [k for k in HF_NAMES if (MODELS_DIR / f"{k}.pt").exists()]


def get_threshold(key: str) -> float:
    path = RESULTS_DIR / f"{key}.json"
    if path.exists():
        return float(json.load(open(path)).get("threshold_tuned", {}).get("threshold", 0.5))
    return 0.5


# Each model is loaded once and then kept in memory (never reloaded per request).
_loaded: Dict[str, dict] = {}
_lock = threading.Lock()


def load_model(key: str) -> dict:
    with _lock:
        if key in _loaded:
            return _loaded[key]
        name = HF_NAMES[key]
        try:
            tokenizer = AutoTokenizer.from_pretrained(name)
        except Exception:                                   # SentencePiece / protobuf conflict (DeBERTa)
            tokenizer = AutoTokenizer.from_pretrained(name, use_fast=False)
        config = AutoConfig.from_pretrained(name, num_labels=2)
        model = AutoModelForSequenceClassification.from_config(config)   # architecture only; weights come from our .pt
        state = torch.load(MODELS_DIR / f"{key}.pt", map_location="cpu")
        missing, _unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing if "position_ids" not in k]
        if bad:
            raise RuntimeError(f"Weights of {key} do not match the architecture. Missing keys: {bad[:5]}")
        model.to(DEVICE).eval()
        _loaded[key] = {"tokenizer": tokenizer, "model": model, "threshold": get_threshold(key)}
        return _loaded[key]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for key in PRELOAD:                                     # load at startup, not on the first request
        if key in available_models():
            load_model(key)
    yield


app = FastAPI(
    title="Fake Job Posting Detection API",
    description="Classifies a job posting as real or fake with one of the fine-tuned models of the project.",
    version="1.0",
    lifespan=lifespan,
)

# Allow the browser client (client/client.html, opened from a file or another local port) to call the API.
# The server only listens on the local machine, so allowing every origin is acceptable here.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        max_length=MAX_TEXT_CHARS,
        description="Job posting text: title, company profile, description, requirements and benefits written one after another.",
    )
    model: str = Field(DEFAULT_MODEL, description="Model to use (see GET /models).")

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty")
        return v

    model_config = {"json_schema_extra": {"example": {
        "text": "Data Entry Clerk. We are a growing company. Work from home, no experience needed. Earn money fast. Apply using the link.",
        "model": "DistilBERT"}}}


class PredictResponse(BaseModel):
    model: str
    label: str = Field(..., description="'fake' or 'real'")
    confidence: float = Field(..., description="Probability of the returned label.")
    fake_probability: float
    threshold: float = Field(..., description="A posting is labelled fake when fake_probability >= threshold.")


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "loaded_models": sorted(_loaded), "available_models": available_models()}


@app.get("/models")
def models():
    return {"default": DEFAULT_MODEL, "available_models": available_models(),
            "all_known_models": list(HF_NAMES)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    key = req.model
    if key not in HF_NAMES:
        raise HTTPException(status_code=404, detail=f"Unknown model '{key}'. Known models: {list(HF_NAMES)}")
    if key not in available_models():
        raise HTTPException(status_code=404, detail=f"Weights for '{key}' not found in {MODELS_DIR}. "
                                                    f"Available models: {available_models()}")
    cleaned = clean_text(req.text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="The text is empty after cleaning.")

    bundle = load_model(key)
    enc = bundle["tokenizer"](cleaned, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = bundle["model"](**enc).logits
    p_fake = float(torch.softmax(logits.float(), dim=-1)[0, 1])
    is_fake = p_fake >= bundle["threshold"]
    return PredictResponse(
        model=key,
        label="fake" if is_fake else "real",
        confidence=round(p_fake if is_fake else 1 - p_fake, 4),
        fake_probability=round(p_fake, 4),
        threshold=round(bundle["threshold"], 4),
    )
