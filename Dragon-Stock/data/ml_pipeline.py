"""
ml_pipeline.py
Group 18 - CM3202 Emerging Technologies
Cardiff Chinese Takeaway - Demand Forecasting & Stock Ordering

Full implementation: XGBoost demand forecasting + Newsvendor stock ordering.
Run this file top-to-bottom. All four CSVs must be in the same directory.

Required packages:
    pip install xgboost scikit-learn pandas numpy matplotlib optuna shap scipy

Notes: 
    AI generated, to be used as reference
"""

# NOTE: Superseded by modular implementation in backend/models/ and backend/data/. Kept as reference only.

# ==============================================================================
# SECTION 1 — IMPORTS
# ==============================================================================

import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import optuna
import shap
import warnings
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


from datetime import date, timedelta
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import norm

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

print("=" * 60)
print("Cardiff Chinese Takeaway - ML Pipeline")
print("=" * 60)


# ==============================================================================
# SECTION 2 — LOAD DATA
# ==============================================================================
# What's actually in dish_sales.csv (31 columns, confirmed from generate_data.py):
#
#   date, year, day_of_week, day_of_week_num, is_weekend, month, month_name,
#   season, week_of_year, temperature_celsius, weather_condition, is_raining,
#   is_bank_holiday, is_school_holiday, is_payday_week, is_student_finance,
#   sporting_event, is_sporting_event,
#   split, dish_id, dish_name, dish_category, unit_price, unit_cost,
#   is_promotion, discount_percentage, effective_price,
#   portions_sold, revenue, cost_of_goods, gross_profit
#
# IMPORTANT — the brief mentioned 'is_six_nations' and 'is_cardiff_city_matchday'
# as column names, but those columns do NOT exist in the CSV. The generator
# writes a single 'sporting_event' string column ("six_nations", "cardiff_city",
# or "none") and 'is_sporting_event' (0/1 for any event).
# We derive the two separate flags from 'sporting_event' in Section 3.

print("\n[1/8] Loading data...")

sales   = pd.read_csv(os.path.join(BASE_DIR, "synthetic/dish_sales.csv"),         parse_dates=["date"])
stock   = pd.read_csv(os.path.join(BASE_DIR, "synthetic/ingredient_stock.csv"))
recipes = pd.read_csv(os.path.join(BASE_DIR, "synthetic/recipes.csv"))
master  = pd.read_csv(os.path.join(BASE_DIR, "synthetic/ingredients_master.csv"))

# The target column in the CSV is 'portions_sold' (generate_data.py line 457).
# Rename it to 'units_sold' to match the task brief.
sales = sales.rename(columns={"portions_sold": "units_sold"})

print(f"  dish_sales shape : {sales.shape}")
print(f"  Columns          : {list(sales.columns)}")
print(f"  Year split       :\n{sales.groupby('year')['date'].nunique().rename('unique_days')}")
print(f"  Split labels     : {sales['split'].unique().tolist()}")
print(f"  units_sold stats : min={sales['units_sold'].min()}  "
      f"max={sales['units_sold'].max()}  "
      f"mean={sales['units_sold'].mean():.1f}")


# ==============================================================================
# SECTION 3 — DERIVE MISSING FLAGS & ENGINEER FEATURES
# ==============================================================================
# Why we derive flags first:
#   'is_six_nations' and 'is_cardiff_city_matchday' were described in the brief
#   but are NOT written as separate columns by generate_data.py. Instead the
#   generator writes 'sporting_event' (string) and 'is_sporting_event' (0/1).
#   We split 'sporting_event' into two binary columns here before doing anything
#   else, so the rest of the pipeline can treat them as normal 0/1 features.

print("\n[2/8] Deriving flags and engineering features...")

# ── Derive the two sporting event flags from the string column ───────────────
# sporting_event values: "six_nations", "cardiff_city", "none"
sales["is_six_nations"]           = (sales["sporting_event"] == "six_nations").astype(int)
sales["is_cardiff_city_matchday"] = (sales["sporting_event"] == "cardiff_city").astype(int)

# ── Sort before computing lags — critical step ───────────────────────────────
# Lags are computed within each dish group. If the data is not sorted by
# [dish_id, date] first, lag_7 for dish 2 might accidentally pick up a value
# from dish 1, producing completely wrong features.
sales = sales.sort_values(["dish_id", "date"]).reset_index(drop=True)

grp = sales.groupby("dish_id")["units_sold"]

# ── Lag features ─────────────────────────────────────────────────────────────
# shift(N) looks back N rows within the same dish group.
# lag_7 answers: "how many of this dish did we sell exactly 7 days ago?"
# This is powerful because day-of-week patterns repeat weekly.
sales["lag_7"]  = grp.shift(7)    # same day last week
sales["lag_14"] = grp.shift(14)   # two weeks ago
sales["lag_28"] = grp.shift(28)   # same day last month

# ── Rolling averages ─────────────────────────────────────────────────────────
# shift(1) is applied first so today's own value is never included in its
# rolling window. Without shift(1) we would be leaking today's sales into
# today's feature — the model would appear to perform well but would fail
# in production where today's sales aren't known yet.
sales["roll7_mean"]  = grp.shift(1).transform(lambda x: x.rolling(7,  min_periods=1).mean())
sales["roll14_mean"] = grp.shift(1).transform(lambda x: x.rolling(14, min_periods=1).mean())
sales["roll7_std"]   = grp.shift(1).transform(lambda x: x.rolling(7,  min_periods=1).std().fillna(0))

# ── Same-weekday mean per dish ────────────────────────────────────────────────
# "How many of this dish do we typically sell on a Saturday?"
# Computed as an expanding mean of all previous Saturdays for that dish.
# Very effective because the Friday/Saturday/Sunday uplifts in the generator
# are consistent and this feature captures them dish-by-dish.
sales["dow_dish_mean"] = (
    sales.groupby(["dish_id", "day_of_week_num"])["units_sold"]
         .transform(lambda x: x.shift(1).expanding().mean())
)

# ── Day of year ───────────────────────────────────────────────────────────────
# Continuous 1–365 position within the year. Gives the model a smooth seasonal
# signal that complements the discrete 'month' and 'week_of_year' columns.
sales["day_of_year"] = sales["date"].dt.dayofyear

# ── Interaction feature ───────────────────────────────────────────────────────
# Six Nations always falls on weekends, so combining the two flags gives the
# model a single feature that fires only on the biggest demand spike days.
# (six_nations: +0.80 multiplier) + (Saturday: +0.50) = +1.30 on top of baseline.
sales["six_nations_weekend"] = sales["is_six_nations"] * sales["is_weekend"]

print("  Derived: is_six_nations, is_cardiff_city_matchday")
print("  Engineered: lag_7, lag_14, lag_28, roll7_mean, roll14_mean, "
      "roll7_std, dow_dish_mean, day_of_year, six_nations_weekend")


# ==============================================================================
# SECTION 4 — ENCODE CATEGORICALS & DEFINE FEATURE SET
# ==============================================================================
# XGBoost requires all inputs to be numeric. Three columns in the CSV are strings:
#   day_of_week      — "Monday", "Tuesday" ... "Sunday"
#   weather_condition — "rainy", "cloudy", "cold", "sunny"
#   dish_category    — "main", "side", "starter"
#
# LabelEncoder assigns each unique string an integer. We fit on the full dataset
# so all three splits (train/val/test) get the same integer mapping.

print("\n[3/8] Encoding categoricals and defining features...")

le_encoders = {}  # store fitted encoders in case we need to re-encode at prediction time
for col in ["day_of_week", "weather_condition", "dish_category"]:
    le = LabelEncoder()
    sales[col] = le.fit_transform(sales[col].astype(str))
    le_encoders[col] = le
    print(f"  Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ── Columns to DROP ───────────────────────────────────────────────────────────
#
# LEAKAGE — these columns either encode the answer directly, or are only known
# after the day's service has ended. Using any of them means the model learns
# to read the answer rather than predict it. Performance on training data would
# look perfect, but the model would be completely useless in production.
#
#   revenue        = effective_price × portions_sold   → contains the target
#   cost_of_goods  = unit_cost × portions_sold         → contains the target
#   gross_profit   = revenue − cost_of_goods           → contains the target
#   waste_units    → only exists after service ends
#   stockout_flag  → only exists after service ends
#   actual_order_qty → only exists after ordering is done
#
# REDUNDANT — string or derived versions of columns already present numerically
#
#   date           → replaced by day_of_year + existing numeric fields
#   dish_name      → string label for dish_id
#   month_name     → string label for month
#   season         → derived from month; adds no new information
#   sporting_event → string we've already split into is_six_nations and
#                    is_cardiff_city_matchday above
#   split          → metadata column, not a predictive feature

LEAKAGE   = ["revenue", "cost_of_goods", "gross_profit",
             "waste_units", "stockout_flag", "actual_order_qty"]
REDUNDANT = ["date", "dish_name", "month_name", "season",
             "sporting_event", "split"]

TARGET   = "units_sold"
DROP_ALL = LEAKAGE + REDUNDANT + [TARGET]

# Only drop columns that actually exist in the dataframe.
# LEAKAGE columns (waste_units, stockout_flag, actual_order_qty) may not be
# present in the CSV if the generator didn't write them — this handles that safely.
DROP_ALL = [c for c in DROP_ALL if c in sales.columns]
FEATURES = [c for c in sales.columns if c not in DROP_ALL]

print(f"\n  Target  : {TARGET}")
print(f"  Dropped : {DROP_ALL}")
print(f"  Features ({len(FEATURES)}): {FEATURES}")


# ==============================================================================
# SECTION 5 — YEAR-BASED SPLIT
# ==============================================================================
# The 'split' column was set by generate_data.py and must be used as-is.
# The validation year uses the label 'validate' — NOT 'val'.
# Never call sklearn's train_test_split() here: random shuffling would let
# the model see future dates during training, which destroys evaluation validity.

print("\n[4/8] Splitting by year...")

train = sales[sales["split"] == "train"].copy()     # 2023
val   = sales[sales["split"] == "validate"].copy()  # 2024
test  = sales[sales["split"] == "test"].copy()      # 2025

# The first 28 rows per dish (within 2023) have NaN lags because there is no
# historical data to look back to before 2023-01-01. Drop them from training.
# Val and test should already be clean (2024/2025 have 2023/2024 history behind them),
# but we drop any NaN lags from those sets too just in case.
LAG_COLS = ["lag_7", "lag_14", "lag_28"]
train = train.dropna(subset=LAG_COLS)
val   = val.dropna(subset=LAG_COLS)
test  = test.dropna(subset=LAG_COLS)

X_train, y_train = train[FEATURES], train[TARGET]
X_val,   y_val   = val[FEATURES],   val[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

print(f"  Train : {len(X_train):,} rows  (year 2023)")
print(f"  Val   : {len(X_val):,} rows  (year 2024)")
print(f"  Test  : {len(X_test):,} rows  (year 2025)")


# ==============================================================================
# SECTION 6 — TRAIN XGBOOST (BASELINE)
# ==============================================================================
# We train a baseline model first with sensible defaults.
# early_stopping_rounds watches the validation MAE after every round and stops
# automatically if it doesn't improve for 30 consecutive rounds — this prevents
# overfitting without needing to guess the right n_estimators upfront.

print("\n[5/8] Training baseline XGBoost model...")

baseline = xgb.XGBRegressor(
    # ── Tree structure ────────────────────────────────────────────────
    n_estimators     = 500,    # max trees to build; early stopping cuts this short
    early_stopping_rounds = 30,
    max_depth        = 6,      # how deep each tree can grow (deeper = more complex)
    min_child_weight = 10,     # minimum data points in a leaf node; higher = less overfit
                               # useful here because rare combos (e.g. Six Nations +
                               # bank holiday + rain) have very few examples

    # ── Learning rate ─────────────────────────────────────────────────
    learning_rate    = 0.05,   # how much each new tree corrects the previous error
                               # lower = slower learning = safer, pairs with early stopping

    # ── Sampling ──────────────────────────────────────────────────────
    subsample        = 0.8,    # use 80% of rows per tree (adds randomness, reduces overfit)
    colsample_bytree = 0.8,    # use 80% of features per tree

    # ── Regularisation ────────────────────────────────────────────────
    reg_alpha        = 0.1,    # L1 — pushes unused feature weights toward zero
    reg_lambda       = 1.0,    # L2 — keeps all weights small and smooth

    # ── Objective and performance ─────────────────────────────────────
    objective        = "reg:squarederror",  # regression (predicting a continuous number)
    eval_metric      = "mae",               # metric to monitor on the validation set
    tree_method      = "hist",              # fastest algorithm for tabular data
    random_state     = 42,
    n_jobs           = -1,                  # use all CPU cores
)

baseline.fit(
    X_train, y_train,
    eval_set = [(X_val, y_val)],
    verbose  = 100,
)

print(f"  Baseline stopped at iteration: {baseline.best_iteration}")
print(f"  Baseline validation MAE (mean absolute error): {baseline.best_score:.3f} portions/dish/day")


# ==============================================================================
# SECTION 7 — HYPERPARAMETER TUNING WITH OPTUNA
# ==============================================================================
# Optuna uses Bayesian optimisation: each trial learns from previous results and
# focuses on promising regions of the hyperparameter space. This is much smarter
# than grid search (which blindly tries every combination) or random search.
#
# We minimise validation MAE. The test set is never touched during tuning.
# Reduce n_trials to 20 for faster runs during development.

print("\n[6/8] Tuning hyperparameters with Optuna (50 trials)...")

def optuna_objective(trial):
    params = {
        "max_depth":        trial.suggest_int(  "max_depth",        3,    9         ),
        "learning_rate":    trial.suggest_float("learning_rate",    0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample",        0.5,  1.0       ),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5,  1.0       ),
        "min_child_weight": trial.suggest_int(  "min_child_weight", 1,    30        ),
        "reg_alpha":        trial.suggest_float("reg_alpha",        1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda",       1e-4, 10.0, log=True),
        # Fixed settings not included in the search
        "n_estimators":  500,
        "objective":     "reg:squarederror",
        "eval_metric":   "mae",
        "tree_method":   "hist",
        "random_state":  42,
        "n_jobs":        -1,
    }
    params["early_stopping_rounds"] = 20    # ← add this line before XGBRegressor()
    m = xgb.XGBRegressor(**params)
    m.fit(
        X_train, y_train,
        eval_set = [(X_val, y_val)],
        verbose  = False,
    )
    return mean_absolute_error(y_val, m.predict(X_val))

study = optuna.create_study(direction="minimize")
study.optimize(optuna_objective, n_trials=50, show_progress_bar=True)

print(f"  Best validation MAE: {study.best_value:.3f} portions/dish/day")
print(f"  Best params        : {study.best_params}")

# Retrain the final model with the best params found.
# We train on train+validate combined now because tuning is finished —
# the test set still hasn't been touched.
final_model = xgb.XGBRegressor(
    **study.best_params,
    n_estimators = baseline.best_iteration,  # iteration count from early stopping
    objective    = "reg:squarederror",
    tree_method  = "hist",
    random_state = 42,
    n_jobs       = -1,
)
final_model.fit(
    pd.concat([X_train, X_val]),
    pd.concat([y_train, y_val]),
)

final_model.save_model("takeaway_xgb.ubj")
print("  Final model saved → takeaway_xgb.ubj")
print("  (Reload later: m = xgb.XGBRegressor(); m.load_model('takeaway_xgb.ubj'))")


# ==============================================================================
# SECTION 8 — EVALUATE
# ==============================================================================
# We look at three splits to understand model health:
#
#   Train  — should be lowest error; if much lower than val → overfitting
#   Val    — the metric we tuned against; what we expect in deployment
#   Test   — the true held-out 2025 result; the number to report
#
# Three error metrics:
#   MAE  — "on average we miss by X portions per dish per day". Most readable. - Mean Absolute Error
#   RMSE — like MAE but large misses are penalised harder. Relevant for waste.
#           because a 20-portion overestimate is much worse than two 10-portion ones. - Root Mean Squared Error
#   MAPE — percentage error. Useful to compare dishes with different volumes,
#           BUT misleading for dish 8 (BBQ Spare Ribs, base demand = 5 portions)
#           where even a 2-portion miss becomes a 40% error. Use MAE for that dish. - Mean Absolute Percentage Error

print("\n[7/8] Evaluating model performance...")

def evaluate(model, X, y, label=""):
    preds = np.maximum(0, model.predict(X))       # portions can't be negative
    mae   = mean_absolute_error(y, preds)
    rmse  = np.sqrt(mean_squared_error(y, preds))
    mask = (y > 0)  # only calculate MAPE where actual demand is > 0 to avoid divide-by-zero
    mape = np.mean(np.abs((y[mask] - preds[mask]) / y[mask])) * 100
    r2    = r2_score(y, preds)
    print(f"  [{label}]  MAE={mae:.2f}  RMSE={rmse:.2f}  MAPE={mape:.1f}%  R²={r2:.3f}")
    return preds

evaluate(final_model, X_train, y_train, "Train   ")
evaluate(final_model, X_val,   y_val,   "Validate")
evaluate(final_model, X_test,  y_test,  "Test    ")

# Per-dish MAE on test set — check whether specific dishes are problematic.
test_copy              = test.copy()
test_copy["predicted"] = np.maximum(0, final_model.predict(X_test))
test_copy["abs_err"]   = (test_copy["units_sold"] - test_copy["predicted"]).abs()

dish_names = {1: "Sweet & Sour Chicken", 2: "Chicken Chow Mein",
              3: "Egg Fried Rice",        4: "Chicken Curry",
              5: "Crispy Shredded Beef",  6: "Kung Po Chicken",
              7: "Spring Rolls",          8: "BBQ Spare Ribs"}

print("\n  Per-dish MAE on test set (2025):")
per_dish = test_copy.groupby("dish_id")["abs_err"].mean().round(2)
for dish_id, mae_val in per_dish.items():
    print(f"    Dish {dish_id} — {dish_names[dish_id]:25s}  MAE={mae_val:.2f}")


# ==============================================================================
# SECTION 9 — FEATURE IMPORTANCE
# ==============================================================================
# Two methods, saved as PNG files:
#
#   feature_importance.png — built-in gain importance: which features are used
#                            most across all trees. Fast but doesn't show direction.
#
#   shap_summary.png       — SHAP (SHapley Additive exPlanations): shows both
#                            the magnitude AND direction of each feature's effect.
#                            E.g. is_six_nations=1 should show a strong positive SHAP.
#                            Run on validation set (faster than full test set).

print("\n[8/8] Feature importance...")

imp = pd.Series(final_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\n  Top 10 features by gain:")
for feat, score in imp.head(10).items():
    print(f"    {feat:30s}  {score:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
imp.head(20).sort_values().plot(kind="barh", ax=ax, color="#b8620a")
ax.set_title("Top 20 Feature Importances (Gain)")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("  Saved feature_importance.png")
plt.close()

print("  Computing SHAP values on validation set...")
explainer   = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_val)
shap.summary_plot(shap_values, X_val, max_display=20, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
print("  Saved shap_summary.png")
plt.close()


# ==============================================================================
# SECTION 10 — NEWSVENDOR STOCK ORDERING MODEL
# ==============================================================================
# The Newsvendor model finds the optimal weekly order quantity per ingredient.
#
# Core idea: you're ordering before you know exactly how much you'll need.
# Order too much → waste (cost = ingredient unit cost).
# Order too little → stockout (cost = lost revenue).
# The model finds the order quantity that minimises the expected total cost.
#
# Formula:
#   optimal_order = mu + z * sigma
#   where:
#     mu    = expected weekly demand
#     sigma = standard deviation of weekly demand
#     z     = norm.ppf(CR)   ← the z-score at the critical ratio quantile
#     CR    = Cu / (Cu + Co) ← critical ratio
#     Cu    = underage cost per unit (lost revenue from a stockout)
#     Co    = overage cost per unit (ingredient unit cost — it gets wasted)
#
# Data source: ingredient_stock.csv
#   Use 'demand_shortfall' — NOT 'wastage'.
#   demand_shortfall = max(0, weekly_consumption - opening_stock)
#   This is unmet demand: how much more customers wanted than we had.
#   wastage = surplus stock binned at week end. These are opposite problems.

print("\n" + "=" * 60)
print("NEWSVENDOR STOCK ORDERING MODEL")
print("=" * 60)

# Estimate Cu (underage cost) from lost_revenue and demand_shortfall in stock CSV.
# lost_revenue was pre-calculated in generate_data.py as:
#   demand_shortfall × avg_revenue_per_unit_of_that_ingredient
# So dividing gives us the revenue lost per unit of each ingredient that stocked out.
# We only use weeks where there was actually a shortfall to avoid divide-by-zero.
cu_estimates = (
    stock[stock["demand_shortfall"] > 0]
    .groupby("ingredient_id")
    .apply(lambda df: df["lost_revenue"].sum() / df["demand_shortfall"].sum())
    .rename("cu_per_unit")
    .reset_index()
)

def newsvendor_order_qty(ingredient_id, cu, mu_override=None):
    """
    Returns optimal weekly order quantity for one ingredient.

    ingredient_id : int
    cu            : underage cost per unit (revenue lost per unit of shortfall)
    mu_override   : if given, use this as expected demand instead of the
                    historical average. Pass in the XGBoost weekly forecast here
                    to get the best possible result (see Section 11).
    """
    ing_data = stock[stock["ingredient_id"] == ingredient_id]
    co       = master[master["ingredient_id"] == ingredient_id]["unit_cost"].values[0]

    CR    = cu / (cu + co)        # critical ratio (optimal service level)
    mu    = mu_override if mu_override is not None else ing_data["weekly_consumption"].mean()
    sigma = ing_data["weekly_consumption"].std()
    z     = norm.ppf(CR)          # how many standard deviations above the mean to order

    return round(max(0, mu + z * sigma), 3)

# Run Newsvendor using historical average demand (no XGBoost yet)
print("\nNewsvendor results (historical average as demand estimate):")
print(f"  {'Ingredient':30s}  {'CR':>5}  {'Order qty':>10}  Unit")
print("  " + "-" * 58)

newsvendor_results = []
for _, row in cu_estimates.iterrows():
    ing_id = int(row["ingredient_id"])
    cu     = row["cu_per_unit"]
    qty    = newsvendor_order_qty(ing_id, cu)
    name   = master[master["ingredient_id"] == ing_id]["ingredient_name"].values[0]
    unit   = master[master["ingredient_id"] == ing_id]["unit"].values[0]
    co     = master[master["ingredient_id"] == ing_id]["unit_cost"].values[0]
    CR     = cu / (cu + co)
    newsvendor_results.append({"ingredient_id": ing_id, "ingredient_name": name,
                                "unit": unit, "critical_ratio": round(CR, 3),
                                "historical_order_qty": qty})
    print(f"  {name:30s}  {CR:5.2f}  {qty:>10.3f}  {unit}")


# ==============================================================================
# SECTION 11 — LINK DISH PREDICTIONS TO INGREDIENT QUANTITIES
# ==============================================================================
# XGBoost predicts portions per dish. To feed the Newsvendor we need to convert
# that into ingredient quantities using the recipe join:
#
#   dish_sales.csv  ── dish_id ──►  recipes.csv  ── ingredient_id ──►  ingredients_master.csv
#
# recipes.csv has one row per dish-ingredient pair with 'quantity_per_portion'.
# Multiply predicted portions by quantity_per_portion, then sum by ingredient
# to get total weekly ingredient demand.

def portions_to_ingredient_demand(dish_predictions_df):
    """
    Converts weekly dish portion predictions into ingredient quantities.

    dish_predictions_df : DataFrame with columns ['dish_id', 'predicted_units']
                          where predicted_units is the WEEKLY total for that dish.
    Returns : DataFrame with ['ingredient_id', 'ingredient_name', 'unit', 'total_qty_needed']
    """
    merged = dish_predictions_df.merge(recipes, on="dish_id")
    merged["total_qty"] = merged["predicted_units"] * merged["quantity_per_portion"]
    summary = (
        merged.groupby(["ingredient_id", "ingredient_name", "unit"])["total_qty"]
              .sum()
              .reset_index()
              .rename(columns={"total_qty": "total_qty_needed"})
    )
    return summary.round(3)


# ==============================================================================
# SECTION 12 — PREDICT A FUTURE WEEK
# ==============================================================================
# To predict a future week we need to build a feature row for each dish for each
# day, then call model.predict(). The trickiest part is the lag and rolling
# features — these must come from historical data, not the future.
#
# We demo this with the first week of 2026 using all of 2025 as history.
# In production, 'context_by_date' would come from a weather API, fixture
# calendars, the school holiday calendar, etc.

def predict_week(model, full_history, week_dates, context_by_date):
    """
    Predicts units_sold for all 8 dishes for each date in week_dates.

    model           : trained XGBRegressor
    full_history    : complete dish_sales DataFrame (all dates before week_dates[0])
                      Must already have lag/rolling columns computed.
    week_dates      : list of datetime.date objects for the 7 days to predict
    context_by_date : dict mapping each date to a dict of known future values:
                      {
                        date(2026, 1, 6): {
                          'weather_condition': 0,        # label-encoded integer
                          'is_bank_holiday': 0,
                          'is_school_holiday': 0,
                          'is_payday_week': 0,
                          'is_six_nations': 0,
                          'is_cardiff_city_matchday': 0,
                          'is_sporting_event': 0,
                          'is_raining': 1,
                          'temperature_celsius': 7.0,
                          'is_promotion': 0,
                          'discount_percentage': 0,
                          'effective_price': 6.90,
                          'is_student_finance': 0,
                        }
                      }
    Returns : DataFrame with columns [date, dish_id, predicted_units]
    """
    all_rows = []

    for target_date in week_dates:
        td  = pd.Timestamp(target_date)
        ctx = context_by_date.get(target_date, {})

        for dish_id in range(1, 9):
            hist = full_history[full_history["dish_id"] == dish_id].sort_values("date")
            if len(hist) < 28:
                continue  # need at least 28 days of history for lag_28

            past = hist["units_sold"].values

            row = {"dish_id": dish_id}
            row.update(ctx)

            # Pull dish-level constants from history — these don't change per date
            dish_row = hist.iloc[-1]
            row["dish_category"] = dish_row["dish_category"]   # already label-encoded
            row["unit_price"]    = dish_row["unit_price"]
            row["unit_cost"]     = dish_row["unit_cost"]

            # Date-derived features (same as training)
            row["year"]            = td.year
            row["month"]           = td.month
            row["week_of_year"]    = int(td.isocalendar()[1])
            row["day_of_week_num"] = td.weekday()
            row["day_of_year"]     = td.day_of_year
            row["is_weekend"]      = int(td.weekday() >= 5)
            row["day_of_week"]     = td.weekday()  # numeric proxy for label-encoded string

            # Lag features from historical records
            row["lag_7"]   = float(past[-7])  if len(past) >= 7  else 0.0
            row["lag_14"]  = float(past[-14]) if len(past) >= 14 else 0.0
            row["lag_28"]  = float(past[-28]) if len(past) >= 28 else 0.0

            # Rolling features from historical records
            row["roll7_mean"]  = float(np.mean(past[-7:]))
            row["roll14_mean"] = float(np.mean(past[-14:]))
            row["roll7_std"]   = float(np.std(past[-7:]))

            # Same-weekday mean for this dish
            dow_hist = hist[hist["day_of_week_num"] == td.weekday()]["units_sold"]
            row["dow_dish_mean"] = float(dow_hist.mean()) if len(dow_hist) > 0 else float(np.mean(past[-7:]))

            # Interaction
            row["six_nations_weekend"] = row.get("is_six_nations", 0) * row["is_weekend"]

            all_rows.append({"_date": target_date, **row})

    pred_df   = pd.DataFrame(all_rows)
    dates_col = pred_df.pop("_date")

    # Align columns to exactly what the model was trained on
    X = pred_df[FEATURES]

    preds = np.maximum(0, np.round(model.predict(X))).astype(int)

    result = pd.DataFrame({
        "date":            dates_col.values,
        "dish_id":         pred_df["dish_id"].values,
        "predicted_units": preds,
    })
    return result


print("\n" + "=" * 60)
print("COMBINED XGBOOST + NEWSVENDOR ORDER PLAN")
print("=" * 60)

# Predict the first week of 2026 using all historical data as context
next_monday = date(2026, 1, 5)
week_ahead  = [next_monday + timedelta(days=i) for i in range(7)]

# Build context for each day — replace with real data in production
context_by_date = {}
for d in week_ahead:
    td = pd.Timestamp(d)
    context_by_date[d] = {
        "weather_condition":        0,    # 0 = cloudy (from LabelEncoder fit above)
        "is_bank_holiday":          int(d == date(2026, 1, 1)),  # New Year's if applicable
        "is_school_holiday":        0,
        "is_payday_week":           int(d.day <= 3),  # first 3 days of Jan = payday window
        "is_six_nations":           0,    # Six Nations starts late Jan/Feb
        "is_cardiff_city_matchday": 0,
        "is_sporting_event":        0,
        "is_raining":               1,    # January Cardiff — statistically likely
        "temperature_celsius":      6.0,
        "is_promotion":             0,
        "discount_percentage":      0,
        "effective_price":          6.90,
        "is_student_finance":       1,    # Jan 1–14 = student finance week in generator
    }

print(f"\nPredicting week of {next_monday} to {week_ahead[-1]}...")
weekly_preds = predict_week(final_model, sales, week_ahead, context_by_date)

# Sum across the week for each dish
weekly_dish_totals = (
    weekly_preds.groupby("dish_id")["predicted_units"]
                .sum()
                .reset_index()
)

print("\n  Weekly dish demand forecast:")
for _, row in weekly_dish_totals.iterrows():
    did = int(row["dish_id"])
    print(f"    {did}. {dish_names[did]:25s} → {int(row['predicted_units'])} portions")

# Convert portions to ingredient demand via recipe join
weekly_ing_demand = portions_to_ingredient_demand(weekly_dish_totals)
print("\n  Ingredient demand derived from dish forecasts:")
print(weekly_ing_demand.to_string(index=False))

# Run combined Newsvendor: XGBoost forecast replaces the naive historical mean
print("\n  Final order plan (XGBoost forecast as Newsvendor mu):")
print(f"  {'Ingredient':30s}  {'CR':>5}  {'XGB demand':>11}  {'Order qty':>10}  Unit")
print("  " + "-" * 70)

final_orders = []
for _, ing_row in weekly_ing_demand.iterrows():
    ing_id   = int(ing_row["ingredient_id"])
    xgb_mu   = float(ing_row["total_qty_needed"])

    cu_match = cu_estimates[cu_estimates["ingredient_id"] == ing_id]
    if cu_match.empty:
        continue  # ingredient never stocked out — skip Newsvendor, order the forecast
    cu = float(cu_match["cu_per_unit"].values[0])
    co = float(master[master["ingredient_id"] == ing_id]["unit_cost"].values[0])
    CR = cu / (cu + co)

    order_qty = newsvendor_order_qty(ing_id, cu, mu_override=xgb_mu)

    print(f"  {ing_row['ingredient_name']:30s}  {CR:5.2f}  {xgb_mu:>11.3f}  "
          f"{order_qty:>10.3f}  {ing_row['unit']}")

    final_orders.append({
        "ingredient_id":   ing_id,
        "ingredient_name": ing_row["ingredient_name"],
        "unit":            ing_row["unit"],
        "xgb_forecast":    round(xgb_mu, 3),
        "order_qty":       order_qty,
    })

order_df = pd.DataFrame(final_orders)
order_df.to_csv("weekly_order_plan.csv", index=False)
print("\n  Order plan saved → weekly_order_plan.csv")


# ==============================================================================
# SUMMARY
# ==============================================================================

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
print("""
Output files:
  takeaway_xgb.ubj       — trained XGBoost model
  feature_importance.png — top 20 features by gain
  shap_summary.png       — SHAP values (direction + magnitude)
  weekly_order_plan.csv  — recommended order quantities

Key facts to remember:
  Target column in CSV    : 'portions_sold'  (renamed to 'units_sold' on load)
  Validation split label  : 'validate'       (not 'val')
  Sporting event columns  : derive 'is_six_nations' and 'is_cardiff_city_matchday'
                            from the 'sporting_event' string column — these do NOT
                            exist as separate columns in the CSV
  Newsvendor column       : 'demand_shortfall' in ingredient_stock.csv
                            (NOT 'wastage' — that is leftover surplus, not unmet demand)
  Leakage columns to drop : revenue, cost_of_goods, gross_profit,
                            waste_units, stockout_flag, actual_order_qty
""")