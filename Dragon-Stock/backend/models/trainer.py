'''
Owns train/val/test splits, baseline training, and Optuna tuning.

Training pipeline
-----------------
1. ``split_data`` partitions the feature-engineered sales DataFrame by the
   ``split`` column, a year-based chronological split (2023 train / 2024
   validate / 2025 test) to prevent temporal data leakage.
2. ``train_baseline`` fits an XGBRegressor with sensible defaults and early
   stopping on the validation split.
3. ``tune_model`` runs Optuna Bayesian hyperparameter optimisation over the
   XGB search space, then refits the final model on train + validate
   combined using the tuned parameters and the baseline's
   ``best_iteration`` count.
4. ``save_model`` / ``load_model`` persist the tuned model as a ``.ubj`` file
   so subsequent cold starts skip the expensive tuning stage.
'''
import os
import pandas as pd
import xgboost as xgb
import optuna
import warnings
import json
from datetime import datetime
from sklearn.metrics import mean_absolute_error
from backend.utils.constants import TARGET, LAG_COLS, MODEL_PATH, METADATA_PATH

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

def split_data(sales, features, target=TARGET):
    '''
    Splits by the 'split' column (train=2023 / validate=2024 / test=2025).
    Drops rows with NaN lags. Returns (X_train, y_train, X_val, y_val, X_test, y_test).
    '''
    train = sales[sales['split'] == 'train'].copy() #2023
    val = sales[sales['split'] == 'validate'].copy() #2024
    test = sales[sales['split'] == 'test'].copy() #2025

    # Drop first 28 rows of each dish as they have NaN lags.
    train = train.dropna(subset=LAG_COLS)
    val = val.dropna(subset=LAG_COLS)
    test = test.dropna(subset=LAG_COLS)

    X_train, y_train = train[features], train[target]
    X_val, y_val = val[features], val[target]
    X_test, y_test = test[features], test[target]

    print(f" Train : {len(X_train):,} rows (year 2023)")
    print(f" Val : {len(X_val):,} rows (year 2024)")
    print(f" Test : {len(X_test):,} rows (year 2025)")

    return X_train, y_train, X_val, y_val, X_test, y_test

def train_baseline(X_train, y_train, X_val, y_val) -> xgb.XGBRegressor:
    '''
    Trains a baseline XGBRegressor with sensible defaults and early stopping.
    '''
    baseline = xgb.XGBRegressor(
        # ----Tree Structure ------------------------
        n_estimators=500, # max trees to build; early stopping cuts this short 
        early_stopping_rounds=30,
        max_depth=6, # how deep each tree can grow (deeper = more complex)
        min_child_weight=10, # minimum data points in a leaf node; higher = less overfit
                             # useful because rare combos e.g. (Six Nations + bank holiday + rain)
                            # have very few examples
        
        # ----Learning Rate--------------------------
        learning_rate=0.05, # how much each new tree corrects the previous error
                            # lower = slower learning = safer, pairs with early stopping 
        
        #----Sampling--------------------------------
        subsample=0.8, # use 80% of rows per trees (add randomness, reduce overfit)
        colsample_bytree=0.8, # use 80% of features per tree 
        
        #----Regularisation--------------------------
        reg_alpha=0.1, # L1 regularization - pushes unused feature weights towards 0
        reg_lambda=1.0, # L2 regularization - keeps all weights small and smooth
       
        #----Objective and Performance---------------
        objective='reg:squarederror', # regression (predicting a continuous number)
        eval_metric='mae', # metric to monitor on the validation set
        tree_method='hist', # fastest algorithm for tabular data
        random_state=42,
        n_jobs=-1, # use all CPU cores
    )

    baseline.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )

    mae_hist = list(baseline.evals_result().get('validation_0', {}).get('mae', []))
    intervals = {}
    for i in range(0, len(mae_hist), 100):
        intervals[i] = round(mae_hist[i], 4)
    best_iter = baseline.best_iteration
    if best_iter not in intervals and best_iter < len(mae_hist):
        intervals[best_iter] = round(mae_hist[best_iter], 4)
        
    baseline_meta = {
        "best_iteration": best_iter,
        "best_val_mae": round(baseline.best_score, 4),
        "val_mae_at_intervals": {str(k): v for k, v in sorted(intervals.items())},
    }

    print(f" Baseline stopped at iteration: {baseline.best_iteration}")
    print(f" Baseline validation MAE (mean absolute error): {baseline.best_score:.3f} portions/dish/day")
   
    return baseline, baseline_meta

def tune_model(X_train, y_train, X_val, y_val,
               best_iteration: int, n_trials: int = 50) -> xgb.XGBRegressor:
    '''
    Runs Optuna Bayesian Optimisation over the XGB hyperparameters.
    Retrains the final model on train+val combined using best_params and
    best_iteration from the baseline's early stopping.
    Returns the trained final model.
    '''
    def optuna_objective(trial):
        params = {
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 30),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            'n_estimators': 500,
            'objective': 'reg:squarederror',
            'eval_metric': 'mae',
            'tree_method': 'hist',
            'random_state': 42,
            'n_jobs': -1,
        }

        params['early_stopping_rounds'] = 20
        m = xgb.XGBRegressor(**params)
        m.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return mean_absolute_error(y_val, m.predict(X_val))
    
    study = optuna.create_study(direction='minimize')
    study.optimize(optuna_objective, n_trials=50, show_progress_bar=True)

    print(f" Best validation MAE: {study.best_value:.3f} portions/dish/day")
    print(f" Best parameters: {study.best_params}")

    tune_meta = {
        "best_trial_number": study.best_trial.number+1,
        "best_val_mae": round(study.best_value, 4),
        "best_params": {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in study.best_params.items()
        },
    }

    final_model = xgb.XGBRegressor(
        **study.best_params,
        n_estimators=best_iteration, # iteration count from early stopping
        objective='reg:squarederror',
        tree_method='hist',
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(pd.concat([X_train, X_val]), 
                    pd.concat([y_train, y_val]),)
    return final_model, tune_meta

def train_model(sales: pd.DataFrame, FEATURES: list, TARGET: str) -> xgb.XGBRegressor:
    '''
    Convenience wrapper function that runs the whole model
    training pipeline: split -> baseline -> tune -> retrain
    final model on train + val. Returns the trained final model
    without saving to disk.
    '''
    print("=" * 50)
    print("\n [4/8] Training new XGBoost model with Optuna tuning...")

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(sales, FEATURES, TARGET)
    baseline, baseline_meta = train_baseline(X_train, y_train, X_val, y_val)
    final_model, tune_meta = tune_model(X_train, y_train, X_val, y_val, 
                             baseline.best_iteration, n_trials=50)
    
    
    meta = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "split_sizes": {
            "train": int(len(X_train)), 
            "validate": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "baseline": baseline_meta,
        "optuna": tune_meta,
    }
    save_metadata(meta)
    return final_model

def save_metadata(meta: dict, path: str=METADATA_PATH) -> None:
    with open(path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\nTraining metadata saved -> {path}")
    
def load_metadata(path: str=METADATA_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Training metadata not found at {path}.")
    with open(path, 'r') as f:
        return json.load(f)
    

def save_model(model: xgb.XGBRegressor, path: str=MODEL_PATH) -> None:
    '''
    Persists the model to disk as a .ubj file.
    '''
    model.save_model(path)
    print(f" Final model saved -> {path}")
    print(f'(Reload later: m = xgb.XGBRegressor(); m.load_model({path}))')

def load_model(path: str=MODEL_PATH) -> xgb.XGBRegressor:
    '''
    Loads a previously saved model from disk.
    '''
    print("=" * 50)
    print(f"\n [4/8] Attempting to load XGBoost model from {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at {path}.")
    
    m = xgb.XGBRegressor()
    m.load_model(path)
    return m