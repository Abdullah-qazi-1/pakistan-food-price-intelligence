import sys
import os
import httpx
import numpy as np
import pandas as pd
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, List

from pakistan_food_price.exception.exception import PakistanFoodException
from pakistan_food_price.logging.logger import logger
from pakistan_food_price.utils.main_utils.utils import load_object
from pakistan_food_price.utils.ml_utils.model.time_series_models import ARIMAForecast, LSTMForecast, TimeSeriesEnsemble

# ── App initialize ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Pakistan Food Price Predictor",
    description="Predict food commodity prices across major Pakistani cities",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Artifact directory helper ─────────────────────────────────────────────────
def get_latest_artifact_dir() -> str:
    artifact_base = "artifacts"
    if not os.path.isdir(artifact_base):
        raise FileNotFoundError(f"artifacts/ folder nahi mila: {artifact_base}")
    
    dirs = [
        d for d in os.listdir(artifact_base)
        if os.path.isdir(os.path.join(artifact_base, d))
    ]
    if not dirs:
        raise FileNotFoundError("artifacts/ mein koi directory nahi hai")
    
    latest = sorted(dirs)[-1]
    return os.path.join(artifact_base, latest)


# ── Models load ────────────────────────────────────────────────────────────────
FOOD_ITEMS = ["ghee_price", "cooking_oil_price", "lentils_price", "rice_price", "wheat_price"]
models = {}

@app.on_event("startup")
async def load_models():
    global models
    for item in FOOD_ITEMS:
        path = f"final_model/{item}_model.pkl"
        try:
            models[item] = load_object(path)
            logger.info(f"Model loaded successfully for {item}: {path}")
        except Exception as e:
            logger.warning(f"Model load failed for {item} at {path}: {e}")
            try:
                latest_art = get_latest_artifact_dir()
                fallback_path = os.path.join(latest_art, "model_trainer", "trained_model", f"{item}_model.pkl")
                models[item] = load_object(fallback_path)
                logger.info(f"Model loaded from fallback path for {item}: {fallback_path}")
            except Exception as ex:
                logger.error(f"Fallback model load failed for {item}: {ex}")
                raise PakistanFoodException(ex, sys)

# ── City Map ──────────────────────────────────────────────────────────────────
CITY_MAP = {
    "Karachi": 0,
    "Lahore": 1,
    "Multan": 2,
    "Peshawar": 3,
    "Quetta": 4
}

# ── Ramadan months (approximate) ─────────────────────────────────────────────
RAMADAN_MONTHS_2024 = [3]
RAMADAN_MONTHS_2025 = [3]
RAMADAN_MONTHS_2026 = [2, 3]

def is_ramadan_month(month: int, year: int) -> int:
    if year == 2024 and month in RAMADAN_MONTHS_2024:
        return 1
    if year == 2025 and month in RAMADAN_MONTHS_2025:
        return 1
    if year == 2026 and month in RAMADAN_MONTHS_2026:
        return 1
    return 0

def month_to_quarter(month: int) -> int:
    if month in [1, 2, 3]:
        return 1
    elif month in [4, 5, 6]:
        return 2
    elif month in [7, 8, 9]:
        return 3
    else:
        return 4

# ── Input Schema ──────────────────────────────────────────────────────────────
class PredictionInput(BaseModel):
    city: str = Field(..., description="City name", example="Lahore")
    month: int = Field(..., ge=1, le=12, description="Month (1-12)")
    year: int = Field(..., ge=2010, le=2030, description="Year")
    quarter: int = Field(..., ge=1, le=4, description="Quarter (1-4)")
    is_ramadan: int = Field(..., ge=0, le=1, description="Is Ramadan month (0 or 1)")
    usd_pkr: float = Field(..., description="USD to PKR rate", example=280.0)
    brent_oil: float = Field(..., description="Brent crude oil price (USD)", example=85.0)
    inflation_rate: float = Field(..., description="Inflation rate (%)", example=20.0)
    gdp_growth: float = Field(..., description="GDP growth rate (%)", example=3.0)
    petrol_price: float = Field(..., description="Petrol price (PKR/liter)", example=280.0)
    temp_lahore: float = Field(..., description="Temperature Lahore (°C)", example=25.0)
    rainfall_lahore: float = Field(..., description="Rainfall Lahore (mm)", example=50.0)
    lentils_price: float = Field(..., description="Lentils price (PKR/kg)", example=250.0)
    cooking_oil_price: float = Field(..., description="Cooking oil price (PKR/liter)", example=400.0)
    rice_price: float = Field(..., description="Rice price (PKR/kg)", example=150.0)
    wheat_price: float = Field(..., description="Wheat price (PKR/kg)", example=80.0)

# ── Output Schema ─────────────────────────────────────────────────────────────
class PredictionOutput(BaseModel):
    city: str
    month: int
    year: int
    predicted_ghee_price: float
    predicted_lentils_price: float
    predicted_cooking_oil_price: float
    predicted_rice_price: float
    predicted_wheat_price: float
    food_basket_price: float
    affordability_index: float
    prediction_methods: dict
    input_summary: dict

# ── Live Data Schema ──────────────────────────────────────────────────────────
class LiveDataResponse(BaseModel):
    usd_pkr: float
    brent_oil: float
    inflation_rate: float
    gdp_growth: float
    petrol_price: float
    temp_lahore: float
    rainfall_lahore: float
    month: int
    year: int
    quarter: int
    is_ramadan: int
    sources: dict
    fetched_at: str

# ── Time-Series Forecast Schema ────────────────────────────────────────────
class ForecastPoint(BaseModel):
    date: str
    price: float
    confidence_lower: float
    confidence_upper: float

class TimeSeriesForecastResponse(BaseModel):
    city: str
    product: str
    model_type: str
    forecast_months: int
    forecast_data: List[ForecastPoint]
    forecast_summary: dict

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serve main dashboard"""
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "models_loaded": {item: (item in models and models[item] is not None) for item in FOOD_ITEMS}
    }

# ── Live Data Endpoint ───────────────────────────────────────────────────────
@app.get("/live-data", response_model=LiveDataResponse)
async def get_live_data():
    now = datetime.now()
    month = now.month
    year = now.year
    quarter = month_to_quarter(month)
    is_ramadan = is_ramadan_month(month, year)

    sources = {}

    # ── 1. USD/PKR Rate ───────────────────────────────────────────────────────
    usd_pkr = 278.50
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get("https://api.exchangerate-api.com/v4/latest/USD")
            if r.status_code == 200:
                data = r.json()
                usd_pkr = round(data["rates"].get("PKR", 278.50), 2)
                sources["usd_pkr"] = "exchangerate-api.com (live)"
            else:
                sources["usd_pkr"] = "fallback (API unavailable)"
    except Exception:
        sources["usd_pkr"] = "fallback (network error)"

    # ── 2. Brent Oil Price ────────────────────────────────────────────────────
    brent_oil = 82.0
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(
                "https://api.api-ninjas.com/v1/commodityprice?name=crude_oil_brent",
                headers={"X-Api-Key": os.getenv("API_NINJAS_KEY", "")},
            )
            if r.status_code == 200 and os.getenv("API_NINJAS_KEY"):
                data = r.json()
                if data and "price" in data[0]:
                    brent_oil = round(float(data[0]["price"]), 2)
                    sources["brent_oil"] = "api-ninjas.com (live)"
                else:
                    sources["brent_oil"] = "fallback (no data)"
            else:
                r2 = await client.get(
                    "https://query1.finance.yahoo.com/v8/finance/chart/BZ=F?interval=1d&range=1d"
                )
                if r2.status_code == 200:
                    d = r2.json()
                    price = d["chart"]["result"][0]["meta"]["regularMarketPrice"]
                    brent_oil = round(float(price), 2)
                    sources["brent_oil"] = "Yahoo Finance (live)"
                else:
                    sources["brent_oil"] = "fallback (API unavailable)"
    except Exception:
        sources["brent_oil"] = "fallback (network error)"

    # ── 3. Weather - Lahore ───────────────────────────────────────────────────
    temp_lahore = 28.0
    rainfall_lahore = 30.0
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": 31.5204,
                    "longitude": 74.3587,
                    "current": "temperature_2m,precipitation",
                    "timezone": "Asia/Karachi"
                }
            )
            if r.status_code == 200:
                data = r.json()
                current = data.get("current", {})
                temp_lahore = round(current.get("temperature_2m", 28.0), 1)
                rainfall_lahore = round(current.get("precipitation", 0.0), 1)
                sources["weather"] = "open-meteo.com (live)"
            else:
                sources["weather"] = "fallback (API unavailable)"
    except Exception:
        sources["weather"] = "fallback (network error)"

    # ── 4. Pakistan Inflation Rate ────────────────────────────────────────────
    inflation_rate = 23.0
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.get(
                "https://api.worldbank.org/v2/country/PK/indicator/FP.CPI.TOTL.ZG"
                "?format=json&mrv=2&per_page=5"
            )
            if r.status_code == 200:
                data = r.json()
                if len(data) > 1 and data[1]:
                    for entry in data[1]:
                        if entry.get("value") is not None:
                            inflation_rate = round(float(entry["value"]), 2)
                            sources["inflation"] = f"World Bank (year: {entry.get('date', 'latest')})"
                            break
                    else:
                        sources["inflation"] = "fallback (no recent data)"
                else:
                    sources["inflation"] = "fallback (empty response)"
            else:
                sources["inflation"] = "fallback (API unavailable)"
    except Exception:
        sources["inflation"] = "fallback (network error)"

    # ── 5. GDP Growth ─────────────────────────────────────────────────────────
    gdp_growth = 2.5
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.get(
                "https://api.worldbank.org/v2/country/PK/indicator/NY.GDP.MKTP.KD.ZG"
                "?format=json&mrv=2&per_page=5"
            )
            if r.status_code == 200:
                data = r.json()
                if len(data) > 1 and data[1]:
                    for entry in data[1]:
                        if entry.get("value") is not None:
                            gdp_growth = round(float(entry["value"]), 2)
                            sources["gdp_growth"] = f"World Bank (year: {entry.get('date', 'latest')})"
                            break
                    else:
                        sources["gdp_growth"] = "fallback (no recent data)"
                else:
                    sources["gdp_growth"] = "fallback (empty response)"
            else:
                sources["gdp_growth"] = "fallback (API unavailable)"
    except Exception:
        sources["gdp_growth"] = "fallback (network error)"

    # ── 6. Petrol Price ───────────────────────────────────────────────────────
    petrol_price = 255.63
    sources["petrol_price"] = "estimated (OGRA data not available via API)"

    logger.info(f"Live data fetched: USD/PKR={usd_pkr}, Brent={brent_oil}, Temp={temp_lahore}°C")

    return LiveDataResponse(
        usd_pkr=usd_pkr,
        brent_oil=brent_oil,
        inflation_rate=inflation_rate,
        gdp_growth=gdp_growth,
        petrol_price=petrol_price,
        temp_lahore=temp_lahore,
        rainfall_lahore=rainfall_lahore,
        month=month,
        year=year,
        quarter=quarter,
        is_ramadan=is_ramadan,
        sources=sources,
        fetched_at=now.strftime("%Y-%m-%d %H:%M:%S")
    )


@app.post("/predict", response_model=PredictionOutput)
async def predict(data: PredictionInput):
    try:
        for item in FOOD_ITEMS:
            if item not in models or models[item] is None:
                raise HTTPException(status_code=503, detail=f"Model for {item} not loaded")

        city_encoded = CITY_MAP.get(data.city)
        if city_encoded is None:
            raise HTTPException(
                status_code=400,
                detail=f"City '{data.city}' not found. Valid: {list(CITY_MAP.keys())}"
            )

        quarter = data.quarter if data.quarter else month_to_quarter(data.month)

        # ✅ FIX: 11 features — year REMOVED (was causing shape mismatch)
        # Order must match model_trainer.py:
        # city, usd_pkr, brent_oil, temp_lahore, rainfall_lahore,
        # inflation_rate, gdp_growth, month, quarter, is_ramadan, petrol_price
        input_array = np.array([[
            city_encoded,
            data.usd_pkr,
            data.brent_oil,
            data.temp_lahore,
            data.rainfall_lahore,
            data.inflation_rate,
            data.gdp_growth,
            data.month,
            quarter,
            data.is_ramadan,
            data.petrol_price,
        ]])

        # ── Predictions ───────────────────────────────────────────────────────
        predicted_ghee    = round(float(models["ghee_price"].predict(input_array)[0]), 2)
        predicted_oil     = round(float(models["cooking_oil_price"].predict(input_array)[0]), 2)
        predicted_lentils = round(float(models["lentils_price"].predict(input_array)[0]), 2)
        predicted_rice    = round(float(models["rice_price"].predict(input_array)[0]), 2)
        predicted_wheat   = round(float(models["wheat_price"].predict(input_array)[0]), 2)

        prediction_methods = {
            "ghee_price":         "ML Regressor (Economic Factors)",
            "cooking_oil_price":  "ML Regressor (Economic Factors)",
            "lentils_price":      "ML Regressor (Economic Factors)",
            "rice_price":         "ML Regressor (Economic Factors)",
            "wheat_price":        "ML Regressor (Economic Factors)",
        }

        food_basket   = round(predicted_ghee + predicted_lentils + predicted_oil + predicted_rice + predicted_wheat, 2)
        affordability = round(food_basket / 40000 * 100, 2)

        logger.info(
            f"Prediction: {data.city} {data.month}/{data.year} "
            f"→ Ghee={predicted_ghee} Lentils={predicted_lentils} "
            f"Oil={predicted_oil} Rice={predicted_rice} "
            f"Wheat={predicted_wheat} Basket={food_basket}"
        )

        return PredictionOutput(
            city=data.city,
            month=data.month,
            year=data.year,
            predicted_ghee_price=predicted_ghee,
            predicted_lentils_price=predicted_lentils,
            predicted_cooking_oil_price=predicted_oil,
            predicted_rice_price=predicted_rice,
            predicted_wheat_price=predicted_wheat,
            food_basket_price=food_basket,
            affordability_index=affordability,
            prediction_methods=prediction_methods,
            input_summary={
                "usd_pkr":        data.usd_pkr,
                "inflation_rate": data.inflation_rate,
                "petrol_price":   data.petrol_price,
                "brent_oil":      data.brent_oil,
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise PakistanFoodException(e, sys)


@app.get("/cities")
async def get_cities():
    return {"cities": list(CITY_MAP.keys())}


@app.get("/ranges")
async def get_ranges():
    return {
        "usd_pkr":         {"min": 83,   "max": 310,  "default": 280},
        "brent_oil":       {"min": 25,   "max": 130,  "default": 85},
        "inflation_rate":  {"min": 2,    "max": 35,   "default": 20},
        "gdp_growth":      {"min": -2,   "max": 7,    "default": 3},
        "petrol_price":    {"min": 66,   "max": 300,  "default": 280},
        "temp_lahore":     {"min": 8,    "max": 35,   "default": 25},
        "rainfall_lahore": {"min": 0,    "max": 325,  "default": 50},
        "lentils_price":   {"min": 80,   "max": 400,  "default": 250},
        "cooking_oil":     {"min": 170,  "max": 700,  "default": 400},
        "rice_price":      {"min": 38,   "max": 280,  "default": 150},
        "wheat_price":     {"min": 25,   "max": 160,  "default": 80},
    }


# ── Time-Series Forecasting Routes ────────────────────────────────────────────

@app.get("/forecast/lstm", response_model=TimeSeriesForecastResponse)
async def forecast_lstm(city: str = "Lahore", product: str = "ghee_price", months: int = 6):
    try:
        if months < 1 or months > 24:
            raise HTTPException(status_code=400, detail="Months must be between 1 and 24")
        
        if product not in models or models[product] is None:
            raise HTTPException(status_code=404, detail=f"ML Model not found for {product}")
        
        city_encoded = CITY_MAP.get(city, 0)
        
        usd_pkr        = 280.0
        brent_oil      = 85.0
        inflation_rate = 20.0
        gdp_growth     = 3.0
        petrol_price   = 280.0
        temp_lahore    = 25.0
        rainfall_lahore = 50.0

        now = datetime.now()
        forecast_data = []
        forecast = []
        
        for i in range(months):
            future_month = now.month + i + 1
            future_year  = now.year
            if future_month > 12:
                future_year  += future_month // 12
                future_month  = future_month % 12 or 12
                
            future_quarter = month_to_quarter(future_month)
            future_ramadan = is_ramadan_month(future_month, future_year)
            
            # ✅ FIX: 11 features — year REMOVED
            input_array = np.array([[
                city_encoded,
                usd_pkr,
                brent_oil,
                temp_lahore,
                rainfall_lahore,
                inflation_rate,
                gdp_growth,
                future_month,
                future_quarter,
                future_ramadan,
                petrol_price,
            ]])
            
            pred = round(float(models[product].predict(input_array)[0]), 2)
            forecast.append(pred)
            
            margin = pred * 0.05
            
            forecast_data.append(ForecastPoint(
                date=f"{future_year}-{future_month:02d}",
                price=pred,
                confidence_lower=round(pred - margin, 2),
                confidence_upper=round(pred + margin, 2)
            ))
        
        logger.info(f"ML-based forecast: {city} {product} for {months} months")
        
        return TimeSeriesForecastResponse(
            city=city,
            product=product,
            model_type="ML Model",
            forecast_months=months,
            forecast_data=forecast_data,
            forecast_summary={
                "avg_price": round(float(np.mean(forecast)), 2),
                "min_price": round(float(np.min(forecast)), 2),
                "max_price": round(float(np.max(forecast)), 2),
                "trend": "increasing" if forecast[-1] > forecast[0] else "decreasing"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"ML forecast failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/forecast/ensemble", response_model=TimeSeriesForecastResponse)
async def forecast_ensemble(city: str = "Lahore", product: str = "ghee_price", months: int = 6):
    return await forecast_lstm(city=city, product=product, months=months)


@app.get("/forecast/products")
async def forecast_products():
    return {
        "products": [
            "ghee_price",
            "lentils_price",
            "cooking_oil_price",
            "rice_price",
            "wheat_price"
        ]
    }