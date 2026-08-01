'''
Stateless evaluation functions - each takes a model and data and returns
plain Python / dict results (easy to serialise for the API).
'''
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from backend.utils.constants import DISH_NAMES


def evaluate_split(model, X, y, label: str = "") -> dict:
    '''
    Returns {'label', 'mae', 'rmse', 'mape', 'r2'} for one split.
    Predictions are floor-clipped to 0 (portions cannot be negative).
    '''
    preds = np.clip(model.predict(X), 0, None)
    y_arr = np.array(y)

    mae  = mean_absolute_error(y_arr, preds)
    rmse = np.sqrt(mean_squared_error(y_arr, preds))
    r2   = r2_score(y_arr, preds)

    # MAPE — avoid divide-by-zero on zero-sales rows
    mask = y_arr > 0
    mape = float(np.mean(np.abs((y_arr[mask] - preds[mask]) / y_arr[mask])) * 100) if mask.any() else None

    return {
        "label": label,
        "mae":   round(float(mae),  3),
        "rmse":  round(float(rmse), 3),
        "mape":  round(mape, 2) if mape is not None else None,
        "r2":    round(float(r2),   4),
    }


def evaluate_all_splits(model, X_train, y_train, X_val, y_val,
                        X_test, y_test) -> list[dict]:
    '''
    Calls evaluate_split for train, validate and test.
    Returns a list of dicts.
    '''
    return [
        evaluate_split(model, X_train, y_train, label="train"),
        evaluate_split(model, X_val,   y_val,   label="validate"),
        evaluate_split(model, X_test,  y_test,  label="test"),
    ]


def per_dish_mae(model, test_df: pd.DataFrame,
                 features: list[str], target: str) -> list[dict]:
    '''
    Returns a list of {'dish_id', 'dish_name', 'mae'} dicts,
    one per dish, sorted by dish_id.
    '''
    results = []
    for dish_id, group in test_df.groupby("dish_id"):
        X     = group[features]
        y     = group[target]
        preds = np.clip(model.predict(X), 0, None)
        mae   = mean_absolute_error(y, preds)
        results.append({
            "dish_id":   int(dish_id),
            "dish_name": DISH_NAMES.get(int(dish_id), f"Dish {dish_id}"),
            "mae":       round(float(mae), 3),
        })
    return sorted(results, key=lambda x: x["dish_id"])