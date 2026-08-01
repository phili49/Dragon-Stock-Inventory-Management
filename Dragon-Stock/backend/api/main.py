"""
FastAPI application entry point for the Dragon Stock backend.

This module wires together the FastAPI app, configures CORS for the Flask
frontend (running on port 4000), and defines the lifespan context manager
that preloads the trained XGBoost model and feature-engineered DataFrame
into ``app.state`` on startup. The lifespan also rebuilds the parquet
feature cache so disk state cannot silently shadow fresh database rows.

Responsibilities
----------------
- Construct the FastAPI application and register the API router under ``/api``.
- Load data once at startup via ``_build_state`` and populate ``app.state.data``,
  ``app.state.df``, ``app.state.features`` and ``app.state.forecast_cache``.
- Load the pre-trained XGBoost model from disk if present, otherwise train a
  new one and persist it so subsequent cold starts are fast.
- Configure CORS to allow the Flask frontend at ``http://localhost:4000`` and
  ``http://127.0.0.1:4000`` to call the backend directly.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from pathlib import Path

from backend.api.routes import router
from backend.data.loader import load_all_data
from backend.data.features import run_features_pipeline, build_feature_list
from backend.utils.constants import TARGET

import backend.models.trainer as trainer
import pandas as pd

DF_CACHE = Path(__file__).resolve().parents[2] / "data" / "processed" / "features_cache.parquet"

def _build_state(app: FastAPI) -> None:
    '''
    Loads data from SQLite, runs the feature pipeline, and populates app.state.
    Deletes the parquet cache before reloading so it is always rebuilt from the current
    database contents.
    Called once on startup and again by POST /api/admin/refresh.
    '''

    # Always delete the parquet cache before rebuilding so stale disk state 
    # never silently shadows new database rows
    if DF_CACHE.exists():
        DF_CACHE.unlink()
        
    data = load_all_data()
    df, features, _ = run_features_pipeline(data['sales'])
    df.to_parquet(DF_CACHE, index=False)
    
    app.state.data = data
    app.state.df = df
    app.state.features = features
    app.state.forecast_cache = {} # clear stale forecasts on every rebuild
    
    
@asynccontextmanager
async def lifespan(app: FastAPI):
    '''
    Loads data and model once on startup, 
    and caches them in app.state for use in request handlers.
    '''
  
    _build_state(app)
    app.state.writes_since_retrain = 0
    app.state.is_retraining = False # flag to prevent concurrent manual retrains
    
    try:
        app.state.model = trainer.load_model()
        print("XGBoost model successfully loaded from disk.")
    except FileNotFoundError:
        new_model = trainer.train_model(app.state.df, app.state.features, TARGET)
        trainer.save_model(new_model)
        app.state.model = new_model
        print("No pre-trained model found - new model trained and saved to disk.")
        
    yield
    
'''
FastAPI app setup with CORS middleware and route registration.
'''
app = FastAPI(title="Cardiff Takeaway Demand API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4000", "http://127.0.0.1:4000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


# On startup: load data once and cache the trained model in memory
