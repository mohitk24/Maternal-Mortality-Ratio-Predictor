import os
import threading
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

base_dir = Path(__file__).resolve().parent
model_path = Path(os.environ.get("MMR_MODEL_PATH", base_dir / "model.joblib"))

cat_cols = ["Continent", "Hemisphere", "Human Development Groups", "UNDP Developeing Regions"]

app = FastAPI(title="Maternal Mortality Ratio Predictor API", version="1.0")
lock = threading.Lock()
_bundle: dict | None = None
_bundle_error: str = ""

def _load_bundle() -> dict | None:
    global _bundle, _bundle_error
    if _bundle is not None:
        return _bundle
    if not model_path.exists():
        _bundle_error = f"model.joblib not found at {model_path}."
        return None
    try:
        loaded = joblib.load(model_path)
    except Exception as exc:
        _bundle_error = f"Failed to load model.joblib: {exc}"
        return None
    if not isinstance(loaded, dict) or "model" not in loaded:
        _bundle_error = "Invalid model.joblib: missing 'model' key."
        return None
    _bundle = loaded
    return _bundle

def _require_bundle() -> dict:
    bundle = _load_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail=_bundle_error)
    return bundle

def _risk_level(mmr: float) -> str:
    if mmr < 20:
        return "Very Low"
    if mmr < 100:
        return "Low"
    if mmr < 300:
        return "Medium"
    if mmr < 700:
        return "High"
    return "Very High"

def _encode_label(encoder, value: str, field_name: str) -> int:
    val = str(value).strip()
    if hasattr(encoder, "classes_"):
        classes = [str(c) for c in encoder.classes_]
        if val not in classes:
            raise ValueError(f"Invalid {field_name} '{val}'. Allowed: {classes}")
        return int(encoder.transform([val])[0])
    return int(encoder.transform([val])[0])

def _normalize_row(row: dict) -> dict:
    continent = row.get("continent") or row.get("Continent")
    hemisphere = row.get("hemisphere") or row.get("Hemisphere")
    hdg = (
        row.get("human_development_group")
        or row.get("Human Development Groups")
        or row.get("Human Development Group")
        or row.get("HDI_Group")
    )
    undp = (
        row.get("undp_region")
        or row.get("UNDP Developeing Regions")
        or row.get("UNDP Region")
        or row.get("UNDP_Region")
    )
    year = row.get("year") if row.get("year") is not None else row.get("Year")
    hdi_rank = (
        row.get("hdi_rank")
        if row.get("hdi_rank") is not None
        else (
            row.get("HDI Rank (2021)")
            if row.get("HDI Rank (2021)") is not None
            else (
                row.get("HDI Rank (2021 scale)")
                if row.get("HDI Rank (2021 scale)") is not None
                else row.get("HDI_Rank_2021")
            )
        )
    )

    missing = [
        k
        for k, v in {
            "continent": continent,
            "hemisphere": hemisphere,
            "human_development_group": hdg,
            "undp_region": undp,
            "year": year,
            "hdi_rank": hdi_rank,
        }.items()
        if v is None or str(v).strip() == ""
    ]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    return {
        "Continent": str(continent).strip(),
        "Hemisphere": str(hemisphere).strip(),
        "Human Development Groups": str(hdg).strip(),
        "UNDP Developeing Regions": str(undp).strip(),
        "Year": int(float(year)),
        "HDI Rank (2021)": float(hdi_rank),
    }


def _build_features(records: list[dict], bundle: dict) -> pd.DataFrame:
    if not records:
        raise ValueError("Input list cannot be empty.")

    norm_rows = [_normalize_row(r) for r in records]
    df = pd.DataFrame(norm_rows)

    le_dict = bundle["label_encoders"]
    le_interaction = bundle["le_interaction"]
    feature_cols = bundle["feature_cols"]

    for col in cat_cols:
        if col not in le_dict:
            raise ValueError(f"Encoder missing for '{col}'.")
        df[col + "_enc"] = df[col].map(lambda v: _encode_label(le_dict[col], v, col))

    df["Year"] = df["Year"].astype(int)
    df["HDI Rank (2021)"] = df["HDI Rank (2021)"].astype(float)
    df["decade"] = (df["Year"] // 10) * 10
    df["years_elapsed"] = df["Year"] - 1990

    df["hdi_quintile"] = np.digitize(df["HDI Rank (2021)"], bins=[40, 80, 120, 160], right=True)

    pairs = [f"{r['Continent']}_{r['Human Development Groups']}" for r in norm_rows]
    df["continent_hdg_enc"] = [
        _encode_label(le_interaction, p, "continent_hdg") for p in pairs
    ]

    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing model features: {missing_cols}")

    return df[feature_cols]

def _predict_log10_and_mmr(records: list[dict], bundle: dict) -> list[dict]:
    X = _build_features(records, bundle)
    with lock:
        raw_preds = np.asarray(bundle["model"].predict(X), dtype=float).reshape(-1)

    results = []
    target = bundle.get("target", "log10_MMR")
    for raw_val in raw_preds:
        if target == "log10_MMR":
            log10_val = float(raw_val)
            mmr_val = float(np.clip(np.power(10.0, log10_val), 0.0, None))
        else:
            mmr_val = float(np.clip(raw_val, 0.0, None))
            log10_val = float(np.log10(max(mmr_val, 1.0)))

        results.append(
            {
                "predicted_mmr": round(mmr_val, 2),
                "log10_mmr": round(log10_val, 4),
                "risk_level": _risk_level(mmr_val),
            }
        )
    return results

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    continent: str = Field(validation_alias=AliasChoices("continent", "Continent"))
    hemisphere: str = Field(validation_alias=AliasChoices("hemisphere", "Hemisphere"))
    human_development_group: str = Field(
        validation_alias=AliasChoices(
            "human_development_group",
            "Human Development Groups",
            "Human Development Group",
            "HDI_Group",
        )
    )
    undp_region: str = Field(
        validation_alias=AliasChoices(
            "undp_region",
            "UNDP Developeing Regions",
            "UNDP Region",
            "UNDP_Region",
        )
    )
    year: int = Field(..., ge=1900, le=2100, validation_alias=AliasChoices("year", "Year"))
    hdi_rank: float = Field(
        ...,
        ge=0.0,
        validation_alias=AliasChoices(
            "hdi_rank", "HDI Rank (2021)", "HDI Rank (2021 scale)", "HDI_Rank_2021"
        ),
    )

@app.get("/")
def root():
    return {"status": "ok", "message": "Maternal Mortality Ratio Predictor API is running."}

@app.get("/health")
def health():
    bundle = _load_bundle()
    return {
        "status": "ok" if bundle else "missing model.joblib",
        "model_path": str(model_path),
        "model_ok": bundle is not None,
        "error": _bundle_error or None,
    }

@app.get("/model-info")
def model_info():
    bundle = _require_bundle()
    return {
        "test_r2": bundle.get("test_r2", 0.0),
        "test_rmse_log": bundle.get("test_rmse_log", 0.0),
        "best_params": bundle.get("best_params", {}),
        "features": bundle.get("feature_cols", []),
    }

@app.post("/predict")
def predict_one(req: PredictRequest):
    bundle = _require_bundle()
    try:
        return _predict_log10_and_mmr([req.model_dump()], bundle)[0]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

@app.post("/predict-batch")
def predict_batch(rows: list[dict]):
    bundle = _require_bundle()
    try:
        return _predict_log10_and_mmr(rows, bundle)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {exc}")

if __name__ == "__main__":
    uvicorn.run(
        "backend:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        log_level="warning",
    )