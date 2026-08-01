'''
SHAP and gain importance, returned as serialisable structures.
'''
import shap
import numpy as np
import pandas as pd


def gain_importance(model, features: list[str]) -> list[dict]:
    '''
    Returns [{'feature': str, 'importance': float}, ...] sorted descending by gain.
    '''
    scores = model.get_booster().get_score(importance_type="gain")
    results = [
        {"feature": f, "importance": round(float(scores.get(f, 0.0)), 4)}
        for f in features
    ]
    return sorted(results, key=lambda x: x["importance"], reverse=True)


def compute_shap(model, X_val: pd.DataFrame) -> dict:
    '''
    Computes SHAP values on the validation set.
    Returns {'features': [...], 'mean_abs_shap': [...], 'shap_values': [[...], ...]}.
    Limits to 500 rows for performance — sufficient for the dashboard.
    '''
    sample = X_val.iloc[:500] if len(X_val) > 500 else X_val

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    mean_abs = np.abs(shap_values).mean(axis=0).tolist()
    features  = list(X_val.columns)

    # Sort by mean absolute SHAP descending
    paired          = sorted(zip(features, mean_abs), key=lambda x: x[1], reverse=True)
    features_sorted = [p[0] for p in paired]
    mean_abs_sorted = [round(p[1], 4) for p in paired]

    return {
        "features":      features_sorted,
        "mean_abs_shap": mean_abs_sorted,
        "shap_values":   shap_values.tolist(),
    }