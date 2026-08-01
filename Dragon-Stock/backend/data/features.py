'''
Pure data-transformation logic. No model code, no I/O.
'''
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from backend.utils.constants import TARGET, LEAKAGE, REDUNDANT, LAG_COLS

def derive_flags(sales: pd.DataFrame) -> pd.DataFrame:
    '''
    Derives 'is_six_nations' and 'is_cardiff_city_matchday' from the
    'sporting_event' string column.
    '''
    sales['is_six_nations'] = (sales['sporting_event'] == 'six_nations').astype(int)
    sales['is_cardiff_city_matchday'] = (sales['sporting_event'] == 'cardiff_city').astype(int)

    return sales

def engineer_lag_and_rolling(sales: pd.DataFrame) -> pd.DataFrame:
    '''
    Adds lag_7, lag_14, lag_28, roll7_mean, roll14_mean, roll7_std,
    dow_dish_mean, day_of_year, and six_nations_weekend to the DataFrame.
    Sorts by [dish_id, date] before computing lags.
    '''
    sales = sales.sort_values(['dish_id', 'date']).reset_index(drop=True)
    grp = sales.groupby('dish_id')['units_sold']

    # Lag features
    # shift(n) looks back N rows within the same dish group
    # lag_7 is the units_sold value from 7 days ago for the same dish_id
    for lag, index in zip(LAG_COLS, [7, 14, 28]):
        sales[lag] = grp.shift(index)
   

    # Rolling averages
    # Apply shift(1) to exclude the current day from the rolling window
    sales['roll7_mean'] = grp.shift(1).transform(lambda x: x.rolling(7, min_periods=1).mean())
    sales['roll14_mean'] = grp.shift(1).transform(lambda x: x.rolling(14, min_periods=1).mean())
    sales['roll7_std'] = grp.shift(1).transform(lambda x: x.rolling(7, min_periods=1).std().fillna(0))

    # Same weekday mean per dish
    # Computed as an expanding mean of all previous instances of said day-of-week
    sales['dow_dish_mean'] = (
        sales.groupby(['dish_id', 'day_of_week'])['units_sold']
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    # Day of year
    # Continuous 1-365 position within the year. Gives the model a smooth seasonal 
    # signal that complements the discrete 'month' and 'week-of-year' columns.
    sales['day_of_year'] = sales['date'].dt.dayofyear

    # Six Nations weekend flag
    # Six Nations always falls on weekends, so combining the two flags gives the model
    # a single feature that fires only on the biggest demand spike days.
    # (six_nations: +0.80 multiplier) + (Saturday: +0.50) = +1.30 on top of baseline.
    sales['six_nations_weekend'] = sales['is_six_nations'] * sales['is_weekend']

    return sales

def encode_categoricals(sales: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    '''
    Label-encodes day_of_week, weather_condition, dish_category in-place.
    Returns the modified DataFrame and a dict of fitted encoders 
    (needed to encode the same columns at prediction time).
    '''
    le_encoders = {}
    for col in ['day_of_week', 'weather_condition', 'dish_category']:
        le = LabelEncoder()
        sales[col] = le.fit_transform(sales[col].astype(str))
        le_encoders[col] = le
        print(f" Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    return sales, le_encoders

def build_feature_list(sales: pd.DataFrame) -> list[str]:
    '''
    Returns the list of feature column names after dropping leakage,
    redundant, and target columns.
    '''
    # Columns to DROP:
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

    # LEAKAGE = ['revenue', 'cost_of_goods', 'gross_profit', 
    #            'waste_units', 'stockout_flag', 'actual_order_qty']
    
    # REDUNDANT = ['date', 'dish_name', 'month_name', 'season',
    #              'sporting_event', 'split']
    
    # TARGET = 'units_sold'
    DROP_ALL = LEAKAGE + REDUNDANT + [TARGET]

    DROP_ALL = [col for col in DROP_ALL if col in sales.columns]
    FEATURES = [col for col in sales.columns if col not in DROP_ALL]

    print(f"\n  Target  : {TARGET}")
    print(f"  Dropped : {DROP_ALL}")
    print(f"  Features ({len(FEATURES)}): {FEATURES}")

    return FEATURES

def run_features_pipeline(sales: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    '''
    Convenience wrapper function:
        Derive flags -> engineer features -> encode categoricals.
        Returns (processed_sales, feature_list, encoders).
        Complete with error handling
    '''
    print("=" * 50)
    print("\n[2/8] Deriving flags and engineering features...")

    sales = derive_flags(sales)
    derived = [col for col in ('is_six_nations', 'is_cardiff_city_matchday') if col in sales.columns]
    if len(derived) == 2:
        print(f"\n  Derived: is_six_nations, is_cardiff_city_matchday")
    else:
        missing = {'is_six_nations', 'is_cardiff_city_matchday'} - set(derived)
        raise RuntimeError(f"\nFlag derivation failed - Missing columns: {missing}")
    
    sales = engineer_lag_and_rolling(sales)
    expected_engineered = LAG_COLS + ['roll7_mean', 'roll14_mean', 'roll7_std', 
                                    'dow_dish_mean', 'day_of_year', 'six_nations_weekend']
    engineered = [col for col in expected_engineered if col in sales.columns]
    missing_engineered = set(expected_engineered) - set(engineered)
    if missing_engineered:
        raise RuntimeError(f"\nFeature engineering failed - Missing columns: {missing_engineered}")
    print(f"\n  Engineered: {', '.join(engineered)}")

    print("=" * 50)
    print("\n[3/8] Encoding categoricals and defining features...")
    sales, encoders = encode_categoricals(sales)
    FEATURES = build_feature_list(sales)
    
    return sales, FEATURES, encoders