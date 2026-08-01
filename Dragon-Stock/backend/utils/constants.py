'''
This module centralises all magic values that are used across the codebase. 
'''
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "..", "data", "synthetic")
DB_PATH = os.path.join(BASE_DIR, "..", "..", "inventory.db")

DISH_NAMES = {
    1: "Sweet & Sour Chicken", 2: "Chicken Chow Mein",
    3: "Egg Fried Rice", 4: "Chicken Curry", 
    5: "Crispy Shredded Beef", 6: "Kung Po Chicken",
    7: "Spring Rolls",  8: "BBQ Spare Ribs",
}

TARGET = "units_sold"
LAG_COLS = ["lag_7", "lag_14", "lag_28"]

LEAKAGE = ["revenue", "cost_of_goods", "gross_profit", 
           "waste_units", "stockout_flag", "actual_order_qty"]

REDUNDANT = ["id", "date", "dish_name", "month_name", "season",
             "sporting_event", "split"]

MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "takeaway_xgb.ubj")
METADATA_PATH = os.path.join(BASE_DIR, "..", "models", "training_metadata.json")

RETRAIN_THRESHOLD = 50 # writes before background retrain is triggered
# FEATURES = [
#     'year', 'day_of_week', 'day_of_week_num', 'is_weekend', 'month',
#     'week_of_year', 'temperature_celsius', 'weather_condition', 'is_raining',
#     'is_bank_holiday', 'is_school_holiday', 'is_payday_week', 'is_student_finance',
#     'is_sporting_event', 'dish_id', 'dish_category', 'unit_price', 'unit_cost',
#     'is_promotion', 'discount_percentage', 'effective_price', 'is_six_nations',
#     'is_cardiff_city_matchday', 'lag_7', 'lag_14', 'lag_28', 'roll7_mean',
#     'roll14_mean', 'roll7_std', 'dow_dish_mean', 'day_of_year', 'six_nations_weekend'
# ]
