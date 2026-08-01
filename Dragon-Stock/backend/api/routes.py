'''
HTTP endpoints for the Dragon Stock FastAPI backend.

This module is a thin HTTP layer. It delegates to the model and data packages
and returns JSON-serialisable responses. No business logic lives here.

Endpoints exposed
-----------------
- ``GET  /api/forecast/week``        weekly XGBoost demand predictions per dish.
- ``POST /api/forecast/scenario``    baseline + scenario predictions with feature
                                     overrides (weather, Six Nations, matchday,
                                     etc.) and a Newsvendor order plan for the
                                     scenario, so the frontend can diff.
- ``GET  /api/order-plan``           Newsvendor order plan for the coming week
                                     driven by the XGBoost forecast.
- ``GET  /api/metrics``              train/validate/test MAE, RMSE, MAPE, R2 and
                                     per-dish MAE.
- ``GET  /api/feature-importance``   XGBoost gain importance and mean absolute
                                     SHAP values over the validation split.
- ``GET  /api/forecast/history``     actual vs predicted units over the test
                                     window, optionally filtered by dish.
- ``POST /api/admin/refresh``        rebuilds ``app.state`` from SQLite and bumps
                                     the writes counter; once the counter hits
                                     ``RETRAIN_THRESHOLD`` an XGBoost retrain is
                                     scheduled as a FastAPI background task and
                                     the new model is hot-swapped into
                                     ``app.state.model``.
- ``POST /api/admin/retrain``        manual retrain trigger, bypasses the
                                     writes-based threshold.
'''
from fastapi import APIRouter, HTTPException, Request, BackgroundTasks
from datetime import date, timedelta
import numpy as np
import pandas as pd

import backend.models.trainer as trainer
from backend.models.predictor import predict_week, build_default_context
from backend.models.newsvendor import (
    estimate_underage_costs,
    portions_to_ingredient_demand,
    build_order_plan,
)
from backend.models.evaluator import evaluate_all_splits, per_dish_mae
from backend.models.explainer import gain_importance, compute_shap
from backend.utils.constants import TARGET, DISH_NAMES, RETRAIN_THRESHOLD

router = APIRouter()

def _date_splits(df):
    '''Helper function which employs 12-month rolling splits based on the latest date in the df.
    Defaults to hard-coded yearly splits if the data is insufficient to do a rolling split.
    Uses 24 month threshold since at least 12 months are needed for a full validate window, otherwise
    val_df would be empty.
    '''
    
    max_date = df["date"].max()
    min_date = df["date"].min()
    months_of_data = (max_date.year - min_date.year) * 12 + (max_date.month - min_date.month)
    
    if months_of_data < 24:
        # Not enough data for rolling splits - default to hard-coded splits
        if 'split' in df.columns:
            return (
                df[df["split"] == "train"],
                df[df["split"] == "validate"],
                df[df["split"] == "test"],
            )
        raise ValueError(
            f"Only {months_of_data} months of data available (need >= 24)."
            "Cannot splilt into train/validate/test."
        )
    
    # Rolling splits based on latest date in the data, with 12 months for each split.
    test_start = max_date - pd.DateOffset(months=12)
    validate_start = max_date - pd.DateOffset(months=24)
    
    train_df = df[df["date"] <= validate_start]
    val_df = df[(df["date"] > validate_start) & (df["date"] <= test_start)]
    test_df = df[df["date"] > test_start]
    
    return train_df, val_df, test_df


def _retrain_background(app) -> None:
    '''
    Runs in a thread pool - retrains the XGBoost model and hot-swaps the app.state.model
    '''
    app.state.is_retraining = True # flag to prevent multiple concurrent manual model retrains
    try:
        new_model = trainer.train_model(app.state.df, app.state.features, TARGET)
        trainer.save_model(new_model)
        app.state.model = new_model
        app.state.writes_since_retrain = 0
        app.state.forecast_cache = {} #stale predictions from old model
        print("Background retraining complete - model hot-swapped")
    except Exception as e:
        print(f"Background retraining failed: {e}")
    finally:
        app.state.is_retraining = False # always cleared, even on error

@router.get("/training/metadata")
def get_training_metadata(request: Request):
    '''
    Returns training diagnostics captured during the last model train
    '''
    try:
        meta = trainer.load_metadata()
        return meta
    except FileNotFoundError:
        return {"available": False, "message": "No training metadata found. Retrain the model to generate it."}
        # raise HTTPException(
        #     status_code=404,
        #     detail="No training metadata found. Retrain the model to generate it."
        # )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

def _get_next_monday() -> date:
    today = date.today()
    days_ahead = 7 - today.weekday()
    return today + timedelta(days=days_ahead)


@router.get("/forecast/week")
def get_weekly_forecast(request: Request, start_date: date | None = None):
    '''
    Returns predicted portions per dish for the requested week.
    Defaults to the coming Monday if start_date is not supplied.
    '''
    try:
        

        model, df, data, FEATURES = request.app.state.model, request.app.state.df, request.app.state.data, request.app.state.features
        start           = start_date or _get_next_monday()
        week_dates      = [start + timedelta(days=i) for i in range(7)]
        context         = build_default_context(week_dates)

        cache_key = str(start)
        if cache_key not in request.app.state.forecast_cache:
            request.app.state.forecast_cache[cache_key] = predict_week(model, df, week_dates, context, FEATURES)
        predictions = request.app.state.forecast_cache[cache_key]
        
        return predictions.assign(
            date=predictions["date"].astype(str)
        ).to_dict(orient="records")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
@router.post("/forecast/scenario")
def post_scenario_forecast(request: Request, scenario: dict):
    """Run XGBoost with overridden feature values (e.g. weather=Rainy, is_six_nations=1) for the coming week, and re-run Newsvendor on the scenario predictions. Returns baseline + scenario + scenario_order_plan so the frontend can diff before/after."""
    try:
        model    = request.app.state.model
        df       = request.app.state.df
        data     = request.app.state.data
        FEATURES = request.app.state.features

        start      = _get_next_monday()
        week_dates = [start + timedelta(days=i) for i in range(7)]

        # Baseline: default context (real weather, real calendar)
        baseline_ctx = build_default_context(week_dates)
        baseline = predict_week(model, df, week_dates, baseline_ctx, FEATURES)

        # Scenario: apply overrides to every day
        scenario_ctx = {d: {**baseline_ctx[d], **scenario} for d in week_dates}
        scenario_pred = predict_week(model, df, week_dates, scenario_ctx, FEATURES)

        # Run Newsvendor on the scenario predictions to build a scenario order plan
        scenario_ing_demand = portions_to_ingredient_demand(scenario_pred, data["recipes"])
        cu_estimate         = estimate_underage_costs(data["stock"])
        scenario_order_plan = build_order_plan(
            scenario_ing_demand,
            cu_estimate,
            data["master"],
            data["stock"],
            data.get("inventory"),
        )

        return {
            "baseline": baseline.assign(date=baseline["date"].astype(str)).to_dict(orient="records"),
            "scenario": scenario_pred.assign(date=scenario_pred["date"].astype(str)).to_dict(orient="records"),
            "scenario_order_plan": scenario_order_plan.to_dict(orient="records") if hasattr(scenario_order_plan, 'to_dict') else scenario_order_plan,
            "overrides_applied": scenario,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/order-plan")
def get_order_plan(request: Request, start_date: date | None = None):
    '''
    Returns the Newsvendor order plan for the requested week,
    using the XGBoost forecast as the demand estimate.
    '''
    try:
        model, df, data, FEATURES = request.app.state.model, request.app.state.df, request.app.state.data, request.app.state.features
        start           = start_date or _get_next_monday()
        week_dates      = [start + timedelta(days=i) for i in range(7)]
        context         = build_default_context(week_dates)
        
        cache_key = str(start)
        if cache_key not in request.app.state.forecast_cache:
            request.app.state.forecast_cache[cache_key] = predict_week(model, df, week_dates, context, FEATURES)
        predictions = request.app.state.forecast_cache[cache_key]
        
        weekly_ing_demand = portions_to_ingredient_demand(predictions, data["recipes"])
        cu_estimate       = estimate_underage_costs(data["stock"])
        order_plan        = build_order_plan(
            weekly_ing_demand, cu_estimate, data["master"], data["stock"], data.get("inventory")
        )
        return order_plan

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics")
def get_model_metrics(request: Request):
    '''
    Returns train/validate/test MAE, RMSE, MAPE, R2 and per-dish MAE.
    '''
    try:
        model, df, data, FEATURES = request.app.state.model, request.app.state.df, request.app.state.data, request.app.state.features

        # train_df = df[df["year"] == 2023]
        # val_df   = df[df["year"] == 2024]
        # test_df  = df[df["year"] == 2025]
        train_df, val_df, test_df = _date_splits(df)

        X_train, y_train = train_df[FEATURES], train_df[TARGET]
        X_val,   y_val   = val_df[FEATURES],   val_df[TARGET]
        X_test,  y_test  = test_df[FEATURES],  test_df[TARGET]

        splits   = evaluate_all_splits(model, X_train, y_train, X_val, y_val, X_test, y_test)
        dish_mae = per_dish_mae(model, test_df, FEATURES, TARGET)

        return {"splits": splits, "per_dish_mae": dish_mae}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/feature-importance")
def get_feature_importance(request: Request):
    '''
    Returns top features by XGBoost gain and SHAP summary values.
    '''
    try:
        model, df, _, FEATURES = request.app.state.model, request.app.state.df, request.app.state.data, request.app.state.features

        # val_df = df[df["year"] == 2024]
        _, val_df, _ = _date_splits(df)
        X_val  = val_df[FEATURES]

        gain = gain_importance(model, FEATURES)
        shap = compute_shap(model, X_val)

        return {
            "gain": gain,
            "shap": {
                "features":      shap["features"],
                "mean_abs_shap": shap["mean_abs_shap"],
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/forecast/history")
def get_historical_vs_predicted(request: Request, dish_id: int | None = None):
    '''
    Returns actual vs predicted units for the test year (2025),
    optionally filtered to a single dish. Used for trend charts.
    '''
    try:
        model, df, _, FEATURES = request.app.state.model, request.app.state.df, request.app.state.data, request.app.state.features

        # test_df = df[df["year"] == 2025].copy()
        _, _, test_df = _date_splits(df)
        test_df = test_df.copy()
        if dish_id is not None:
            test_df = test_df[test_df["dish_id"] == dish_id]
            if test_df.empty:
                raise HTTPException(status_code=404, detail=f"dish_id {dish_id} not found")

        preds = np.clip(model.predict(test_df[FEATURES]), 0, None)
        test_df["predicted"] = preds.round().astype(int)
        test_df["dish_name"] = test_df["dish_id"].map(DISH_NAMES)

        return (
            test_df[["date", "dish_id", "dish_name", TARGET, "predicted"]]
            .rename(columns={TARGET: "actual"})
            .assign(date=test_df["date"].astype(str))
            .to_dict(orient="records")
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@router.post("/admin/refresh")
def refresh_state(request: Request, background_tasks: BackgroundTasks):
    '''
    Reloads all data from SQLite, rebuilts the feature-engineered DataFrame,
    rewrites the parquet cache, and clears the forecast cache. 
    Does NOT retrain the XGBoost modek - existing weights are preserved.
    Called by the Flask frontend after any write operations.
    '''
    try:
        # Late import to avoid circular dependency (main imports router from routes.py)
        from backend.api.main import _build_state
        _build_state(request.app)
        request.app.state.writes_since_retrain += 1
        if request.app.state.writes_since_retrain >= RETRAIN_THRESHOLD:
            background_tasks.add_task(_retrain_background, request.app)
            return {"status": "ok", "message": "State refreshed - retraining triggered in background"}
        
        return {"status": "ok", "message": f"State refreshed ({request.app.state.writes_since_retrain}/{RETRAIN_THRESHOLD} writes to retrain)"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    
@router.post("/admin/retrain")
def trigger_retrain(request: Request, background_tasks: BackgroundTasks):
    '''
    Endpoint to manually trigger a retrain, bypassing the writes_since_retrain counter.
    '''
    request.app.state.is_retraining = True # set so it polls before task starts
    background_tasks.add_task(_retrain_background, request.app)
    return {"status": "ok", "message": "Retraining started in background"}
    
        
@router.get("/admin/retrain/status")
def retrain_status(request: Request):
    '''
    Endpoint for retrieving status on if the model is being retrained from manual user trigger
    '''
    return {"is_retraining": getattr(request.app.state, "is_retraining", False)}
    
# app = FastAPI(lifespan=lifespan, title="Cardiff Takeaway Demand API")