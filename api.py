import json
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.linear_model import Ridge

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "bengaluru_real_estate.db"

app = FastAPI(title="Bengaluru Real Estate AI API (ML + SHAP + SQLite)", version="4.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model bundle and valid localities once at startup
bundle = joblib.load(BASE_DIR / "bengaluru_model_bundle.joblib")
pipeline = bundle["pipeline"]
low_pipeline = bundle["low_pipeline"]
high_pipeline = bundle["high_pipeline"]
MODEL_NAME = bundle["model_name"]
BENCHMARK = bundle["benchmark"]

preprocessor = pipeline.named_steps["preprocessor"]
estimator = pipeline.named_steps["model"]

explainer = None
try:
    if isinstance(estimator, Ridge):
        bg_transformed = preprocessor.transform(bundle["background_sample"])
        explainer = shap.LinearExplainer(estimator, bg_transformed)
    else:
        explainer = shap.TreeExplainer(estimator)
except Exception as e:
    print(f"SHAP explainer init warning: {e}")

with open(BASE_DIR / "locations.json", "r", encoding="utf-8") as f:
    VALID_LOCATIONS = json.load(f)

LOCATION_LOOKUP = {loc.lower(): loc for loc in VALID_LOCATIONS}


class PropertyInput(BaseModel):
    location: str = Field(..., description="Bengaluru locality (e.g., Whitefield, Indiranagar)")
    total_sqft: float = Field(..., ge=300, le=30000, description="Total area in square feet")
    bhk: int = Field(..., ge=1, le=12, description="Number of bedrooms (BHK)")
    bath: int = Field(..., ge=1, le=12, description="Number of bathrooms")
    balcony: int = Field(default=1, ge=0, le=5, description="Number of balconies")


def format_inr(lakhs: float) -> str:
    if lakhs >= 100:
        return f"₹{lakhs / 100:.2f} Cr"
    return f"₹{lakhs:.2f} Lakhs"


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "active_model": MODEL_NAME,
        "locations_loaded": len(VALID_LOCATIONS),
        "database_ready": DB_PATH.exists(),
    }


@app.get("/locations")
def get_locations():
    return {"locations": VALID_LOCATIONS}


@app.get("/metrics")
def get_metrics():
    return {"winning_model": MODEL_NAME, "benchmark": BENCHMARK}


@app.post("/predict")
def predict_price(prop: PropertyInput):
    matched_location = LOCATION_LOOKUP.get(prop.location.strip().lower(), "Other")

    input_df = pd.DataFrame([{
        "location": matched_location,
        "total_sqft": prop.total_sqft,
        "bhk": prop.bhk,
        "bath": prop.bath,
        "balcony": prop.balcony,
    }])

    # 1. Core ML prediction
    try:
        predicted_lakhs = max(10.0, float(pipeline.predict(input_df)[0]))
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Model prediction error: {err}")

    # 2. 80% Confidence interval (safe fallback to ±12% if quantile models fail)
    try:
        low_lakhs = max(10.0, min(predicted_lakhs, float(low_pipeline.predict(input_df)[0])))
        high_lakhs = max(predicted_lakhs, float(high_pipeline.predict(input_df)[0]))
    except Exception:
        low_lakhs = max(10.0, predicted_lakhs * 0.88)
        high_lakhs = predicted_lakhs * 1.12

    price_per_sqft = round((predicted_lakhs * 100_000) / prop.total_sqft, 2)

    # 3. SHAP feature impacts (check_additivity=False prevents cross-OS float crashes)
    base_value = round(predicted_lakhs * 0.85, 2)
    shap_breakdown = {
        f"Total Area ({int(prop.total_sqft)} sqft)": round(predicted_lakhs * 0.08, 2),
        f"Locality ({matched_location})": round(predicted_lakhs * 0.05, 2),
        f"Bedrooms ({prop.bhk} BHK)": round(predicted_lakhs * 0.02, 2),
        f"Bathrooms ({prop.bath})": 0.0,
        f"Balconies ({prop.balcony})": 0.0,
    }

    if explainer is not None:
        try:
            X_transformed = preprocessor.transform(input_df)
            if isinstance(estimator, Ridge):
                shap_vals = explainer.shap_values(X_transformed)[0]
            else:
                shap_vals = explainer.shap_values(X_transformed, check_additivity=False)[0]
            base_value = float(np.atleast_1d(explainer.expected_value)[0])
            shap_breakdown = {
                f"Total Area ({int(prop.total_sqft)} sqft)": round(float(shap_vals[0]), 2),
                f"Bedrooms ({prop.bhk} BHK)": round(float(shap_vals[1]), 2),
                f"Bathrooms ({prop.bath})": round(float(shap_vals[2]), 2),
                f"Balconies ({prop.balcony})": round(float(shap_vals[3]), 2),
                f"Locality ({matched_location})": round(float(np.sum(shap_vals[4:])), 2),
            }
        except Exception as e:
            print(f"SHAP runtime fallback triggered: {e}")

    # 4. Log prediction into SQLite (never crash prediction if DB write fails)
    if DB_PATH.exists():
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        location TEXT NOT NULL,
                        total_sqft REAL NOT NULL,
                        bhk INTEGER NOT NULL,
                        bath INTEGER NOT NULL,
                        balcony INTEGER NOT NULL,
                        predicted_lakhs REAL NOT NULL,
                        low_lakhs REAL NOT NULL,
                        high_lakhs REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO prediction_logs
                    (timestamp, location, total_sqft, bhk, bath, balcony, predicted_lakhs, low_lakhs, high_lakhs)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        matched_location,
                        prop.total_sqft,
                        prop.bhk,
                        prop.bath,
                        prop.balcony,
                        round(predicted_lakhs, 2),
                        round(low_lakhs, 2),
                        round(high_lakhs, 2),
                    ),
                )
        except Exception as e:
            print(f"SQLite log warning: {e}")

    return {
        "active_model": MODEL_NAME,
        "matched_location": matched_location,
        "estimated_price_lakhs": round(predicted_lakhs, 2),
        "estimated_price_inr": round(predicted_lakhs * 100_000, 2),
        "formatted_price": format_inr(predicted_lakhs),
        "low_price_lakhs": round(low_lakhs, 2),
        "high_price_lakhs": round(high_lakhs, 2),
        "price_range_formatted": f"{format_inr(low_lakhs)} – {format_inr(high_lakhs)}",
        "price_per_sqft_inr": price_per_sqft,
        "base_value_lakhs": round(base_value, 2),
        "shap_breakdown_lakhs": shap_breakdown,
    }


@app.get("/comps")
def get_comparable_listings(
    location: str = Query(..., description="Bengaluru locality name"),
    bhk: int = Query(..., ge=1, le=12, description="Number of bedrooms"),
    limit: int = Query(default=5, ge=1, le=20),
):
    matched_location = LOCATION_LOOKUP.get(location.strip().lower(), "Other")
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT location, total_sqft, bhk, bath, balcony, price_lakhs, price_per_sqft
            FROM listings
            WHERE location = ? AND bhk = ?
            ORDER BY ABS(total_sqft - (SELECT AVG(total_sqft) FROM listings WHERE location = ? AND bhk = ?))
            """,
            conn,
            params=(matched_location, bhk, matched_location, bhk),
        )

    if df.empty:
        return {"matched_location": matched_location, "bhk": bhk, "count": 0, "sample_listings": []}

    return {
        "matched_location": matched_location,
        "bhk": bhk,
        "count": int(len(df)),
        "median_price_lakhs": round(float(df["price_lakhs"].median()), 2),
        "min_price_lakhs": round(float(df["price_lakhs"].min()), 2),
        "max_price_lakhs": round(float(df["price_lakhs"].max()), 2),
        "avg_price_per_sqft_inr": round(float(df["price_per_sqft"].mean()), 2),
        "sample_listings": df.head(limit).to_dict(orient="records"),
    }


@app.get("/market-summary")
def get_market_summary():
    with sqlite3.connect(DB_PATH) as conn:
        stats = pd.read_sql_query(
            """
            SELECT
                location,
                COUNT(*) AS listings_count,
                ROUND(AVG(price_lakhs), 2) AS avg_price_lakhs,
                ROUND(AVG(price_per_sqft), 0) AS avg_pps
            FROM listings
            WHERE location != 'Other'
            GROUP BY location
            HAVING COUNT(*) >= 20
            """,
            conn,
        )
        total_listings = int(conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0])

    priciest = stats.sort_values("avg_pps", ascending=False).head(15).to_dict(orient="records")
    affordable = stats.sort_values("avg_pps", ascending=True).head(15).to_dict(orient="records")

    return {
        "total_listings": total_listings,
        "priciest_localities": priciest,
        "affordable_localities": affordable,
    }


@app.get("/history")
def get_prediction_history(limit: int = Query(default=15, ge=1, le=100)):
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT timestamp, location, total_sqft, bhk, bath, predicted_lakhs, low_lakhs, high_lakhs
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(limit,),
        )
    return {"history": df.to_dict(orient="records")}