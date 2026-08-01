'''
The predict_week logic isolated and testable.
'''
import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import date, timedelta

from backend.utils.constants import DISH_NAMES


def build_default_context(week_dates: list[date]) -> dict:
    '''
    Builds context for each date in the forecast week using:
    - Real Cardiff weather from Open-Meteo API
    - Real bank holidays and school holidays from calendar.py
    - Real Six Nations dates from calendar.py
    Falls back to seasonal averages if the weather API is unavailable.
    '''
    from backend.utils.weather import get_cardiff_forecast
    from backend.utils.calendar import (
        is_bank_holiday, is_school_holiday, is_six_nations,
        is_payday_week, is_student_finance
    )

    weather = get_cardiff_forecast(week_dates)
    context = {}

    for d in week_dates:
        w = weather.get(d, {
            "temperature_celsius": 12,
            "weather_condition":   2,
            "is_raining":          1,
        })

        six_nations      = int(is_six_nations(d))
        bank_hol         = int(is_bank_holiday(d))
        school_hol       = int(is_school_holiday(d))
        payday           = int(is_payday_week(d))
        student_finance  = int(is_student_finance(d))

        context[d] = {
            "temperature_celsius":      w["temperature_celsius"],
            "weather_condition":        w["weather_condition"],
            "is_raining":               w["is_raining"],
            "is_bank_holiday":          bank_hol,
            "is_school_holiday":        school_hol,
            "is_payday_week":           payday,
            "is_student_finance":       student_finance,
            "is_sporting_event":        six_nations,
            "is_six_nations":           six_nations,
            "is_cardiff_city_matchday": 0,
            "six_nations_weekend":      six_nations,
            "is_promotion":             0,
            "discount_percentage":      0.0,
        }

    return context


def predict_week(model: xgb.XGBRegressor,
                 full_history: pd.DataFrame,
                 week_dates: list[date],
                 context_by_date: dict,
                 features: list[str]) -> pd.DataFrame:
    '''
    Predicts units_sold for all 8 dishes for each date in week_dates.
    Builds lag/rolling features from full_history; context_by_date supplies
    weather, holidays, promotions, etc. for the future days.
    Returns DataFrame with columns [date, dish_id, dish_name, predicted_units].
    '''
    dish_ids = sorted(full_history["dish_id"].unique())
    rows = []

    for d in week_dates:
        ctx = context_by_date.get(d, build_default_context([d])[d])
        dow = d.weekday()
        # Alphabetical label encoding used during training:
        # Friday=0, Monday=1, Saturday=2, Sunday=3, Thursday=4, Tuesday=5, Wednesday=6
        DOW_ENCODING = {0: 1, 1: 5, 2: 6, 3: 4, 4: 0, 5: 2, 6: 3}
        dow_encoded = DOW_ENCODING[dow]

        for dish_id in dish_ids:
            dish_hist = full_history[full_history["dish_id"] == dish_id].copy()
            dish_hist = dish_hist.sort_values("date")

            hist_sales = dish_hist["units_sold"].values
            lag_7  = float(hist_sales[-7])  if len(hist_sales) >= 7  else float(np.mean(hist_sales))
            lag_14 = float(hist_sales[-14]) if len(hist_sales) >= 14 else float(np.mean(hist_sales))
            lag_28 = float(hist_sales[-28]) if len(hist_sales) >= 28 else float(np.mean(hist_sales))

            roll7_mean  = float(np.mean(hist_sales[-7:]))  if len(hist_sales) >= 7  else float(np.mean(hist_sales))
            roll14_mean = float(np.mean(hist_sales[-14:])) if len(hist_sales) >= 14 else float(np.mean(hist_sales))
            roll7_std   = float(np.std(hist_sales[-7:]))   if len(hist_sales) >= 7  else 1.0

            dow_dish_mean = float(
                dish_hist[dish_hist["day_of_week_num"] == dow]["units_sold"].mean()
            ) if not dish_hist.empty else roll7_mean

            last_row = dish_hist.iloc[-1]

            row = {
                "year":                     d.year,
                "day_of_week":              dow_encoded,
                "day_of_week_num":          dow,
                "is_weekend":               1 if dow >= 5 else 0,
                "month":                    d.month,
                "week_of_year":             int(d.strftime("%W")),
                "temperature_celsius":      ctx["temperature_celsius"],
                "weather_condition":        ctx["weather_condition"],
                "is_raining":               ctx["is_raining"],
                "is_bank_holiday":          ctx["is_bank_holiday"],
                "is_school_holiday":        ctx["is_school_holiday"],
                "is_payday_week":           ctx["is_payday_week"],
                "is_student_finance":       ctx["is_student_finance"],
                "is_sporting_event":        ctx["is_sporting_event"],
                "dish_id":                  dish_id,
                "dish_category":            int(last_row.get("dish_category", 0)),
                "unit_price":               float(last_row.get("unit_price", 6.0)),
                "unit_cost":                float(last_row.get("unit_cost", 1.0)),
                "is_promotion":             ctx["is_promotion"],
                "discount_percentage":      ctx["discount_percentage"],
                "effective_price":          float(last_row.get("unit_price", 6.0)) * (1 - ctx["discount_percentage"] / 100),                "is_six_nations":           ctx["is_six_nations"],
                "is_cardiff_city_matchday": ctx["is_cardiff_city_matchday"],
                "lag_7":                    lag_7,
                "lag_14":                   lag_14,
                "lag_28":                   lag_28,
                "roll7_mean":               roll7_mean,
                "roll14_mean":              roll14_mean,
                "roll7_std":                roll7_std,
                "dow_dish_mean":            dow_dish_mean,
                "day_of_year":              d.timetuple().tm_yday,
                "six_nations_weekend":      ctx["six_nations_weekend"],
            }
            rows.append(row)

    pred_df = pd.DataFrame(rows)
    X = pred_df[features]
    preds = np.clip(model.predict(X), 0, None)

    pred_df["predicted_units"] = np.round(preds).astype(int)
    pred_df["date"]             = [d for d in week_dates for _ in dish_ids]
    pred_df["dish_name"]        = pred_df["dish_id"].map(DISH_NAMES)

    return pred_df[["date", "dish_id", "dish_name", "predicted_units"]]