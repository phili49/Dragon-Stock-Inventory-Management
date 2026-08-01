"""
Synthetic data generator for the Cardiff Chinese takeaway.

Generates three years (2023 to 2025) of synthetic dish sales and ingredient
stock CSVs to stand in for the real point-of-sale data the takeaway could
not share. The generator is deliberately realistic: daily demand is shaped
by overlapping patterns that a Cardiff takeaway actually sees:

- Weekend lift (Friday and Saturday evenings).
- Cardiff City FC home matchday spikes (Principality Stadium / Cardiff City
  Stadium events push orders up in the hours around kick-off).
- Six Nations Saturday surge (rugby weekends bring a large additional lift
  when England or Wales play at home in Cardiff).
- School holiday / half-term periods and weather-driven swings (rain and
  snow increase takeaway orders; very hot days reduce them).
- Payday weeks, student loan instalment weeks and end-of-month effects that
  shift discretionary spend.
- Occasional promotions (2-for-1, free delivery, etc.) that inflate orders
  on specific dates.

Random seeds are fixed so the generated CSVs are reproducible across the team.
Run this script once to produce all four CSV files needed by the ML pipeline
and frontend.

Output files (saved to same directory as this script):
    dish_sales.csv         - daily dish sales, used to train XGBoost demand forecaster
    ingredient_stock.csv   - weekly stock levels, orders, wastage and shortfalls
    recipes.csv            - maps each dish to its ingredients and quantities
    ingredients_master.csv - ingredient metadata (costs, shelf life, etc.)
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta
import os
import random
from pathlib import Path

# fix seed so everyone on the team gets the same data when they run this
np.random.seed(42)
random.seed(42)

# 3 years of data - 2023 train, 2024 validate, 2025 test
START_DATE = date(2023, 1, 1)
END_DATE   = date(2025, 12, 31)

# Build a list of every date in the range
all_dates = [START_DATE + timedelta(days=i)
            for i in range((END_DATE - START_DATE).days + 1)]

print(f"Generating data for {len(all_dates)} days...")

# output goes in the same folder as this script
OUTPUT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))

# SECTION 2 - REFERENCE DATA

dishes = [
    {"dish_id": 1, "dish_name": "Sweet & Sour Chicken", "dish_category": "main", "unit_price": 6.90},
    {"dish_id": 2, "dish_name": "Chicken Chow Mein", "dish_category": "main","unit_price": 6.60},
    {"dish_id": 3, "dish_name": "Egg Fried Rice", "dish_category": "side", "unit_price": 3.60},
    {"dish_id": 4, "dish_name": "Chicken Curry", "dish_category": "main", "unit_price": 6.60},
    {"dish_id": 5, "dish_name": "Crispy Shredded Beef", "dish_category": "main", "unit_price": 6.80},
    {"dish_id": 6, "dish_name": "Kung Po Chicken", "dish_category": "main", "unit_price": 6.80},
    {"dish_id": 7, "dish_name": "Spring Rolls", "dish_category": "starter", "unit_price": 4.60},
    {"dish_id": 8, "dish_name": "BBQ Spare Ribs", "dish_category": "starter", "unit_price": 7.50},
]

ingredients = [
    {"ingredient_id": 1, "ingredient_name": "Chicken Breast", "unit": "kg", "unit_cost": 5.50, "is_frozen": True, "shelf_life_days": 90, "frozen_shelf_life_days": 90, "defrosted_shelf_life_days": 3, "starting_stock": 10.0},
    {"ingredient_id": 2, "ingredient_name": "Beef Strips", "unit": "kg", "unit_cost": 8.00, "is_frozen": True, "shelf_life_days": 90, "frozen_shelf_life_days": 90, "defrosted_shelf_life_days": 3, "starting_stock": 5.0},
    {"ingredient_id": 3, "ingredient_name": "Pork Mince", "unit": "kg", "unit_cost": 4.50, "is_frozen": True, "shelf_life_days": 90, "frozen_shelf_life_days": 90, "defrosted_shelf_life_days": 3, "starting_stock": 4.0},
    {"ingredient_id": 4, "ingredient_name": "Pork Ribs", "unit": "kg", "unit_cost": 5.00, "is_frozen": True, "shelf_life_days": 90, "frozen_shelf_life_days": 90, "defrosted_shelf_life_days": 3, "starting_stock": 5.0},
    {"ingredient_id": 5, "ingredient_name": "Egg Noodles", "unit": "kg", "unit_cost": 1.20, "is_frozen": False, "shelf_life_days": 365, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 8.0},
    {"ingredient_id": 6, "ingredient_name": "Rice", "unit": "kg", "unit_cost": 0.80, "is_frozen": False, "shelf_life_days": 365, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 10.0},
    {"ingredient_id": 7, "ingredient_name": "Mixed Veg", "unit": "kg", "unit_cost": 2.50, "is_frozen": False, "shelf_life_days": 7, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 6.0},
    {"ingredient_id": 8, "ingredient_name": "Beansprouts", "unit": "kg", "unit_cost": 1.50, "is_frozen": False, "shelf_life_days": 4, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 3.0},
    {"ingredient_id": 9, "ingredient_name": "Eggs", "unit": "units", "unit_cost": 0.20, "is_frozen": False, "shelf_life_days": 21, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 120.0},
    {"ingredient_id": 10, "ingredient_name": "Spring Roll Wrappers", "unit": "units", "unit_cost": 0.10, "is_frozen": False, "shelf_life_days": 180, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 500.0},
    {"ingredient_id": 11, "ingredient_name": "Soy Sauce", "unit": "L", "unit_cost": 2.00, "is_frozen": False, "shelf_life_days": 730, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 5.0},
    {"ingredient_id": 12, "ingredient_name": "Sweet & Sour Sauce", "unit": "L", "unit_cost": 3.00, "is_frozen": False, "shelf_life_days": 365, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 4.0},
    {"ingredient_id": 13, "ingredient_name": "BBQ Sauce", "unit": "L", "unit_cost": 2.50, "is_frozen": False, "shelf_life_days": 365, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 4.0},
    {"ingredient_id": 14, "ingredient_name": "Curry Sauce", "unit": "L", "unit_cost": 2.50, "is_frozen": False, "shelf_life_days": 365, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 4.0},
    {"ingredient_id": 15, "ingredient_name": "Peanuts", "unit": "kg", "unit_cost": 4.00, "is_frozen": False, "shelf_life_days": 180, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 2.0},
    {"ingredient_id": 16, "ingredient_name": "Vegetable Oil", "unit": "L", "unit_cost": 1.50, "is_frozen": False, "shelf_life_days": 730, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 5.0},
    {"ingredient_id": 17, "ingredient_name": "Plain Flour", "unit": "kg", "unit_cost": 0.80, "is_frozen": False, "shelf_life_days": 365, "frozen_shelf_life_days": None, "defrosted_shelf_life_days": None, "starting_stock": 4.0},
]

# Recipe Matrix
# how much of each ingredient goes into one portion of each dish
# quantities match the ingredient unit (kg, L, or units)
recipes = {
    1: {1: 0.150, 12: 0.080, 11: 0.020, 16: 0.020, 17: 0.030},         # Sweet & Sour Chicken
    2: {1: 0.120, 5: 0.120, 7: 0.080, 8: 0.050, 11: 0.020, 16: 0.015}, # Chicken Chow Mein
    3: {6: 0.150, 9: 1.000, 11: 0.015, 16: 0.015},                     # Egg Fried Rice
    4: {1: 0.150, 7: 0.060, 14: 0.100, 11: 0.010, 16: 0.015},          # Chicken Curry
    5: {2: 0.180, 11: 0.020, 16: 0.020, 17: 0.030},                    # Crispy Shredded Beef
    6: {1: 0.150, 7: 0.060, 15: 0.020, 11: 0.020, 16: 0.015},          # Kung Po Chicken
    7: {3: 0.060, 10: 10.00, 7: 0.080, 8: 0.030, 11: 0.010, 16: 0.020},# Spring Rolls (10)
    8: {4: 0.400, 13: 0.060, 11: 0.030, 16: 0.015},                    # BBQ Spare Ribs
}

# work out the cost per portion for each dish based on ingredients used
ing_cost_lookup = {i["ingredient_id"]: i["unit_cost"] for i in ingredients}

def calculate_dish_cost(dish_id):
    """Sum ingredient costs for one portion."""
    total = 0.0
    for ingredient_id, qty in recipes[dish_id].items():
        total += qty * ing_cost_lookup[ingredient_id]
    return round(total, 2)

# Attach derived unit_cost to each dish
for dish in dishes:
    dish["unit_cost"] = calculate_dish_cost(dish["dish_id"])

print("Reference data loaded.")
print("Dishes:")
for d in dishes:
    print(f" {d['dish_name']} - sell: £{d['unit_price']} | cost: £{d['unit_cost']}")

# SECTION 3 - HELPER FUNCTIONS

# UK/Wales bank holidays 2023-2025 (from GOV.UK)
bank_holidays = {
    # 2023
    date(2023, 1, 2),   # New Year's (substitute)
    date(2023, 4, 7),   # Good Friday
    date(2023, 4, 10),  # Easter Monday
    date(2023, 5, 1),   # Early May bank holiday
    date(2023, 5, 8),   # Bank holiday for the coronation of King Charles III
    date(2023, 5, 29),  # Spring bank holiday
    date(2023, 8, 28),  # Summer bank holiday
    date(2023, 12, 25), # Christmas Day
    date(2023, 12, 26), # Boxing Day
    # 2024
    date(2024, 1, 1),   # New Year's Day
    date(2024, 3, 29),  # Good Friday
    date(2024, 4, 1),   # Easter Monday
    date(2024, 5, 6),   # Early May bank holiday
    date(2024, 5, 27),  # Spring bank holiday
    date(2024, 8, 26),  # Summer bank holiday
    date(2024, 12, 25), # Christmas Day
    date(2024, 12, 26), # Boxing Day
    # 2025
    date(2025, 1, 1),   # New Year's Day
    date(2025, 4, 18),  # Good Friday
    date(2025, 4, 21),  # Easter Monday
    date(2025, 5, 5),   # Early May bank holiday
    date(2025, 5, 26),  # Spring bank holiday
    date(2025, 8, 25),  # Summer bank holiday
    date(2025, 12, 25), # Christmas Day
    date(2025, 12, 26), # Boxing Day
}

# Cardiff school holidays - from Welsh Government term dates
_school_holiday_ranges = [
    # Academic year 2022/23 (Cardiff)
    (date(2023, 2, 20), date(2023, 2, 24)),   # Spring half term
    (date(2023, 4, 1),  date(2023, 4, 16)),   # Easter
    (date(2023, 5, 29), date(2023, 6, 2)),    # Summer half term
    (date(2023, 7, 25), date(2023, 9, 3)),    # Summer holiday
    # Academic year 2023/24 (Cardiff)
    (date(2023, 10, 30), date(2023, 11, 3)),  # Autumn half term
    (date(2023, 12, 23), date(2024, 1, 7)),   # Christmas
    (date(2024, 2, 12), date(2024, 2, 16)),   # Spring half term
    (date(2024, 3, 23), date(2024, 4, 7)),    # Easter
    (date(2024, 5, 27), date(2024, 5, 31)),   # Summer half term
    (date(2024, 7, 23), date(2024, 9, 1)),    # Summer holiday
    # Academic year 2024/25 (Cardiff)
    (date(2024, 10, 28), date(2024, 11, 1)),  # Autumn half term
    (date(2024, 12, 21), date(2025, 1, 5)),   # Christmas
    (date(2025, 2, 24), date(2025, 2, 28)),   # Spring half term
    (date(2025, 4, 12), date(2025, 4, 27)),   # Easter
    (date(2025, 5, 26), date(2025, 5, 30)),   # Summer half term
    (date(2025, 7, 22), date(2025, 8, 31)),   # Summer holiday
    # Academic year 2025/26 (Cardiff)
    (date(2025, 10, 27), date(2025, 10, 31)), # Autumn half term
    (date(2025, 12, 20), date(2026, 1, 4)),   # Christmas
]

# Expand all ranges into a set of individual dates
school_holidays = set()
for start, end in _school_holiday_ranges:
    d = start
    while d <= end:
        school_holidays.add(d)
        d += timedelta(days=1)

# Six Nations match days - big demand spike in Cardiff
# most are Sat/Sun but note two Friday night games:
#   Feb 2 2024 and Jan 31 2025
six_nations_dates = {
    # 2023 (Feb 4 - Mar 18) - 9 dates, all Sat/Sun
    date(2023, 2, 4), date(2023, 2, 5),
    date(2023, 2, 11), date(2023, 2, 12),
    date(2023, 2, 25), date(2023, 2, 26),
    date(2023, 3, 11), date(2023, 3, 12),
    date(2023, 3, 18),
    # 2024 (Feb 2 - Mar 16) - 9 dates, Feb 2 is a Friday night opener
    date(2024, 2, 2), date(2024, 2, 3),
    date(2024, 2, 10), date(2024, 2, 11),
    date(2024, 2, 24), date(2024, 2, 25),
    date(2024, 3, 9), date(2024, 3, 10),
    date(2024, 3, 16),
    # 2025 (Jan 31 - Mar 15) - 9 dates, Jan 31 is a Friday night opener
    date(2025, 1, 31), date(2025, 2, 1),
    date(2025, 2, 8), date(2025, 2, 9),
    date(2025, 2, 22), date(2025, 2, 23),
    date(2025, 3, 8), date(2025, 3, 9),
    date(2025, 3, 15),
}

# Cardiff City FC Home Match Days
# Approximate heuristic only - roughly every other Saturday during the season
# Real fixtures deviate due to international breaks, cup weekends, broadcaster changes
# Used as a rough demand signal, not precise fixture data
cardiff_city_dates = set()
for year in [2023, 2024, 2025]:
    d = date(year, 8, 15) # season typically starts mid-August
    while d <= date(year, 12, 31):
        if d.weekday() == 5: # Saturday
            cardiff_city_dates.add(d)
            d += timedelta(days=14)
        else:
            d += timedelta(days=1)
    if year < 2025:
        d = date(year + 1, 1, 1)
        while d <= date(year + 1, 5, 15):
            if d.weekday() == 5:
                cardiff_city_dates.add(d)
                d += timedelta(days=14)
            else:
                d += timedelta(days=1)


def get_sporting_event(d):
    """Returns sporting event on this date, or 'none'."""
    if d in six_nations_dates:
        return "six_nations"
    if d in cardiff_city_dates:
        return "cardiff_city"
    return "none"


def get_weather(d):
    """Synthetic Cardiff weather based on Met Office averages. It rains a lot."""
    m = d.month
    if m in (12, 1, 2):
        temp = np.random.normal(5.0, 2.5)
        rain_prob = 0.55
    elif m in (3, 4, 5):
        temp = np.random.normal(11.0, 3.0)
        rain_prob = 0.45
    elif m in (6, 7, 8):
        temp = np.random.normal(18.0, 3.5)
        rain_prob = 0.35 # Cardiff rains roughly 1 in 3 days even in summer
    else:
        temp = np.random.normal(13.0, 3.0)
        rain_prob = 0.50

    is_raining = np.random.random() < rain_prob

    if is_raining:
        condition = "rainy"
    elif temp > 20:
        condition = "sunny"
    elif temp < 8:
        condition = "cold"
    else:
        condition = "cloudy"

    return round(float(temp), 1), condition, bool(is_raining)


def is_payday_week(d):
    """
    Last Friday of the month plus the first 3 days of the next month.
    Most salaried workers in the UK are paid on the last working Friday.
    """
    if d.day <= 3:
        return True
    if d.weekday() == 4:  # Friday
        next_friday = d + timedelta(days=7)
        if next_friday.month != d.month:
            return True
    return False


def is_student_finance_week(d):
    """
    Student finance drops 3 times per year:
    - Early October (start of academic year)
    - Early January (start of second term)
    - Early April (start of third term)
    Cardiff has a large student population so these weeks
    cause a noticeable uplift in takeaway orders.
    """
    if d.month == 10 and 1 <= d.day <= 14:
        return True
    if d.month == 1 and 1 <= d.day <= 14:
        return True
    if d.month == 4 and 1 <= d.day <= 14:
        return True
    return False


def get_season(d):
    """Return the season for a given date."""
    m = d.month
    if m in (12, 1, 2): return "winter"
    if m in (3, 4, 5): return "spring"
    if m in (6, 7, 8): return "summer"
    return "autumn"


print("Helper functions loaded.")

# SECTION 4 - DEMAND LOGIC

# baseline portions on a quiet weekday (~70-80 total across all dishes)
base_demand = {
    1: 12,  # Sweet & Sour Chicken in Batter (most popular main)
    2: 10,  # Chicken Chow Mein
    3: 15,  # Egg Fried Rice (ordered as a side with most mains)
    4: 9,   # Chicken Curry
    5: 7,   # Crispy Shredded Beef
    6: 8,   # Kung Po Chicken
    7: 10,  # Spring Rolls (popular starter)
    8: 5,   # BBQ Spare Ribs (premium price, lower volume)
}

def get_demand_multiplier(d, weather_condition, is_raining, temp):
    """
    Demand multiplier for a given date and weather.
    Starts at 1.0, adds/subtracts based on day, events, weather, season.
    Roughly: quiet summer Tuesday ~0.75x, busy rainy Friday ~1.90x, Six Nations Saturday ~2.60x
    """
    multiplier = 1.0

    # Day of week
    dow = d.weekday() # 0=Mon, 6=Sun
    if dow == 4: # Friday
        multiplier += 0.40
    elif dow == 5: # Saturday
        multiplier += 0.50
    elif dow == 6: # Sunday
        multiplier += 0.20
    elif dow == 0: # Monday - slightly slower, people cooked at weekend
        multiplier -= 0.10

    # Sporting events
    # Six Nations is massive in Cardiff - stacks on top of the weekend boost
    event = get_sporting_event(d)
    if event == "six_nations":
        multiplier += 0.80
    elif event == "cardiff_city":
        multiplier += 0.20

    # Bank holidays
    # people stay home and treat themselves
    if d in bank_holidays:
        multiplier += 0.45

    # School holidays
    # families order more when kids are off
    if d in school_holidays:
        multiplier += 0.15

    # Weather
    # rain is the biggest single driver - nobody wants to go out
    if is_raining:
        multiplier += 0.20
    if temp < 5:
        multiplier += 0.15
    elif temp > 23:
        multiplier -= 0.12

    # Seasonal baseline shifts
    season = get_season(d)
    if season == "summer":
        multiplier -= 0.10 # people eat out more, go on holiday
    elif season == "winter" and d.month in (11, 12):
        multiplier += 0.10 # pre-Christmas, darker evenings, comfort food

    # January slump: post-Christmas, people watching spending + dieting
    if d.month == 1:
        multiplier -= 0.15

    # Payday & student finance
    if is_payday_week(d):
        multiplier += 0.10
    if is_student_finance_week(d):
        multiplier += 0.12

    # floor at 0.40, ceiling at 3.00
    return round(max(0.40, min(3.00, multiplier)), 4)


print("Demand logic loaded.")

# SECTION 5 - GENERATE dish_sales.csv

rows = []

for single_date in (START_DATE + timedelta(n) for n in range((END_DATE - START_DATE).days + 1)):

    # same context for all 8 dishes on this date
    temp, condition, is_raining = get_weather(single_date)
    multiplier = get_demand_multiplier(single_date, condition, is_raining, temp)
    event = get_sporting_event(single_date)
    dow = single_date.weekday()

    date_context = {
        "date": single_date.strftime("%Y-%m-%d"),
        "year": single_date.year,
        "day_of_week": single_date.strftime("%A"),
        "day_of_week_num": dow,
        "is_weekend": int(dow >= 5),
        "month": single_date.month,
        "month_name": single_date.strftime("%B"),
        "season": get_season(single_date),
        "week_of_year": single_date.isocalendar()[1],
        "temperature_celsius": temp,
        "weather_condition": condition,
        "is_raining": int(is_raining),
        "is_bank_holiday": int(single_date in bank_holidays),
        "is_school_holiday": int(single_date in school_holidays),
        "is_payday_week": int(is_payday_week(single_date)),
        "is_student_finance": int(is_student_finance_week(single_date)),
        "sporting_event": event,
        "is_sporting_event": int(event != "none"),
    }

    # year-based split
    year = single_date.year
    if year == 2023:
        split = "train"
    elif year == 2024:
        split = "validate"
    else:
        split = "test"

    # One row per dish
    for dish in dishes:
        did = dish["dish_id"]

        # ~8% chance of a daily special
        is_promo = int(np.random.random() < 0.08)
        discount_pct = round(np.random.choice([10, 15, 20]) if is_promo else 0)
        effective_price = round(dish["unit_price"] * (1 - discount_pct / 100), 2)

        # base demand scaled by context + a bit of random noise
        noise = np.random.normal(0, 3.0)
        raw_demand = base_demand[did] * multiplier + noise
        portions = max(0, int(round(raw_demand)))

        # revenue uses effective price (post-discount), cogs uses ingredient cost
        revenue = round(effective_price * portions, 2)
        cogs = round(dish["unit_cost"] * portions, 2)
        gross_profit = round(revenue - cogs, 2)

        row = {
            **date_context,
            "split": split,
            "dish_id": did,
            "dish_name": dish["dish_name"],
            "dish_category": dish["dish_category"],
            "unit_price": dish["unit_price"],
            "unit_cost": round(dish["unit_cost"], 4),
            "is_promotion": is_promo,
            "discount_percentage": discount_pct,
            "effective_price": effective_price,
            "units_sold": portions,
            "revenue": revenue,
            "cost_of_goods": cogs,
            "gross_profit": gross_profit,
        }
        rows.append(row)

dish_sales_df = pd.DataFrame(rows)
output_path = OUTPUT_DIR / "dish_sales.csv"
dish_sales_df.to_csv(output_path, index=False)

# 8,768 rows = 3 years × 8 dishes (366 days in 2024)
print(f"dish_sales.csv written → {len(dish_sales_df)} rows")
print(f" Dates: {dish_sales_df['date'].min()} to {dish_sales_df['date'].max()}")
print(f" Split counts:\n{dish_sales_df.groupby('split')['date'].nunique().rename('unique_days')}")

# SECTION 6 - GENERATE recipes.csv AND ingredients_master.csv

# recipes.csv - one row per dish-ingredient pair
# used downstream to convert predicted portions into ingredient quantities needed

recipe_rows = []
for dish in dishes:
    did = dish["dish_id"]
    for ing_id, qty in recipes[did].items():
        ing = next(i for i in ingredients if i["ingredient_id"] == ing_id)
        recipe_rows.append({
            "dish_id": did,
            "dish_name": dish["dish_name"],
            "ingredient_id": ing_id,
            "ingredient_name": ing["ingredient_name"],
            "quantity_per_portion": qty,
            "unit": ing["unit"],
        })

recipes_df = pd.DataFrame(recipe_rows)
recipes_path = OUTPUT_DIR / "recipes.csv"
recipes_df.to_csv(recipes_path, index=False)

print(f"recipes.csv written → {len(recipes_df)} rows")


# recipes.csv - one row per dish-ingredient pair
# used downstream to convert predicted portions into ingredient quantities needed

ingredients_master_rows = []
for ing in ingredients:
    ingredients_master_rows.append({
        "ingredient_id": ing["ingredient_id"],
        "ingredient_name": ing["ingredient_name"],
        "unit": ing["unit"],
        "unit_cost": ing["unit_cost"],
        "is_frozen": int(ing["is_frozen"]),
        "shelf_life_days": ing["shelf_life_days"],
        "frozen_shelf_life_days": ing.get("frozen_shelf_life_days", None),
        "defrosted_shelf_life_days": ing.get("defrosted_shelf_life_days", None),
        "is_perishable": int((ing["defrosted_shelf_life_days"] or ing["shelf_life_days"]) <= 7),
        "starting_stock": ing["starting_stock"],
    })

ingredients_master_df = pd.DataFrame(ingredients_master_rows)
ingredients_master_path = OUTPUT_DIR / "ingredients_master.csv"
ingredients_master_df.to_csv(ingredients_master_path, index=False)

print(f"ingredients_master.csv written → {len(ingredients_master_df)} rows")
print(f"  Perishable ingredients: {ingredients_master_df['is_perishable'].sum()}")
print(f"  Frozen ingredients: {ingredients_master_df['is_frozen'].sum()}")

# owner places one order every Monday morning
# perishables (shelf_life <= 7 days) get wasted at week end if unused
# everything else carries over

# average revenue generated per unit of each ingredient
# used to estimate lost revenue from stockouts

# Cu (cost of underage) estimation: revenue generated per unit of ingredient
# consumed, computed from historical dish sales and recipes.
#
# For each ingredient, this equals:
#   (total revenue from all dishes using this ingredient)
#   / (total quantity of this ingredient consumed)
#
# For bulk ingredients (chicken, beef) this maps cleanly to lost revenue per
# unit of shortfall. For low-quantity ingredients (soy sauce at ~0.01L per
# portion) values are dramatic (£300+/L) because 1 unit "enables" many
# portions worth of revenue, even though in reality partial shortages
# wouldn't lose whole dish sales. We treat Cu here as an upper-bound
# priority signal for Newsvendor safety stocking rather than a literal
# expected loss.

revenue_numerator = {ing["ingredient_id"]: 0.0 for ing in ingredients}
consumption_denominator = {ing["ingredient_id"]: 0.0 for ing in ingredients}

# Revenue contribution per ingredient: portions * price only. qty cancels because
# it appears in both numerator and denominator when computing the allocation
# ratio later.
for _, row in dish_sales_df.iterrows():
    did = row["dish_id"]
    portions = row["units_sold"]
    price = row["unit_price"]
    if did in recipes:
        for ing_id, qty in recipes[did].items():
            revenue_numerator[ing_id] += portions * price 
            consumption_denominator[ing_id] += portions * qty

avg_revenue_per_unit = {
    ing_id: (revenue_numerator[ing_id] / consumption_denominator[ing_id])
    if consumption_denominator[ing_id] > 0 else 0.0
    for ing_id in revenue_numerator
}

# owner's ordering baseline - just the long-run weekly average
# no awareness of upcoming events or seasonal patterns


avg_daily_consumption = {ing["ingredient_id"]: 0.0 for ing in ingredients}
for _, row in dish_sales_df.iterrows():
    did = row["dish_id"]
    portions = row["units_sold"]
    if did in recipes:
        for ing_id, qty in recipes[did].items():
            avg_daily_consumption[ing_id] += qty * portions

total_days = dish_sales_df["date"].nunique()
avg_weekly_consumption = {
    ing_id: (total / total_days) * 7
    for ing_id, total in avg_daily_consumption.items()
}

daily_consumption = {}

for _, row in dish_sales_df.iterrows():
    d = date.fromisoformat(row["date"])
    did = row["dish_id"]
    portions = row["units_sold"]

    if d not in daily_consumption:
        daily_consumption[d] = {ing["ingredient_id"]: 0.0 for ing in ingredients}

    if did in recipes:
        for ing_id, qty_per_portion in recipes[did].items():
            daily_consumption[d][ing_id] += qty_per_portion * portions

# starting stock levels
current_stock = {ing["ingredient_id"]: ing["starting_stock"] for ing in ingredients}

ing_meta = {ing["ingredient_id"]: ing for ing in ingredients}

all_week_dates = [START_DATE + timedelta(n) for n in range((END_DATE - START_DATE).days + 1)]
mondays = [d for d in all_week_dates if d.weekday() == 0]

stock_rows = []

for monday in mondays:

    # Dates in this week (capped at end_date for the final partial week if any)
    week_dates = [monday + timedelta(i) for i in range(7)]
    week_dates = [d for d in week_dates if d <= END_DATE]

    # Aggregate this week's consumption from dish_sales
    weekly_consumption = {ing["ingredient_id"]: 0.0 for ing in ingredients}
    for d in week_dates:
        if d in daily_consumption:
            for ing_id in weekly_consumption:
                weekly_consumption[ing_id] += daily_consumption[d].get(ing_id, 0.0)

    # naive ordering - fixed weekly average, no forward planning

    weekly_order = {}
    for ing in ingredients:
        ing_id = ing["ingredient_id"]
        fixed_order = avg_weekly_consumption[ing_id]

        is_perishable = (ing["defrosted_shelf_life_days"] or ing["shelf_life_days"]) <= 7 and not ing["is_frozen"]

        if is_perishable:
            # small buffer above average but not enough for busy weeks
            order_qty = fixed_order * 1.10
        else:
            # top up to ~1.3 weeks of stock, limited by storage space
            target_stock = fixed_order * 1.3
            order_qty = max(0.0, target_stock - current_stock[ing_id])

        weekly_order[ing_id] = round(order_qty, 3)

    # order lands Monday morning
    for ing_id in current_stock:
        current_stock[ing_id] += weekly_order[ing_id]

    # Record opening stock after the order lands
    opening_stock = {ing_id: round(qty, 3) for ing_id, qty in current_stock.items()}

    # consume across the week
    for ing_id in current_stock:
        current_stock[ing_id] = max(0.0, current_stock[ing_id] - weekly_consumption[ing_id])

    # perishables left over at week end get binned
    wastage = {}
    for ing in ingredients:
        ing_id = ing["ingredient_id"]
        if (ing["defrosted_shelf_life_days"] or ing["shelf_life_days"]) <= 7 and not ing["is_frozen"]:
            wastage[ing_id] = round(max(0.0, current_stock[ing_id]), 3)
            current_stock[ing_id] = 0.0 # cannot carry over to next week
        else:
            wastage[ing_id] = 0.0 # non-perishables carry over as-is

    # One row per ingredient for this week
    for ing in ingredients:
        ing_id       = ing["ingredient_id"]
        consumed     = round(weekly_consumption[ing_id], 3)
        end_stock    = round(max(0.0, opening_stock[ing_id] - consumed), 3)
        wasted       = wastage[ing_id]
        closing      = round(current_stock[ing_id], 3)
        wastage_cost = round(wasted * ing_meta[ing_id]["unit_cost"], 4)

        # how much demand we couldn't meet even after the order arrived
        demand_shortfall = round(max(0.0, consumed - opening_stock[ing_id]), 3)

        stock_rows.append({
            "week_start_date": monday.strftime("%Y-%m-%d"),
            "year": monday.year,
            "week_of_year": monday.isocalendar()[1],
            "ingredient_id": ing_id,
            "ingredient_name": ing_meta[ing_id]["ingredient_name"],
            "unit": ing_meta[ing_id]["unit"],
            "unit_cost": ing_meta[ing_id]["unit_cost"],
            "is_perishable": int((ing["defrosted_shelf_life_days"] or ing["shelf_life_days"]) <= 7),
            "opening_stock": opening_stock[ing_id],
            "weekly_order_qty": round(weekly_order[ing_id], 3),
            "weekly_consumption": consumed,
            "end_of_week_stock": end_stock,
            "demand_shortfall": demand_shortfall,
            "wastage": wasted,
            "closing_stock": closing,
            "wastage_cost": wastage_cost,
            "lost_revenue": round(demand_shortfall * avg_revenue_per_unit[ing_id], 2),
        })

stock_df = pd.DataFrame(stock_rows)
stock_path = OUTPUT_DIR / "ingredient_stock.csv"
stock_df.to_csv(stock_path, index=False)

print(f"ingredient_stock.csv written → {len(stock_df)} rows")
print(f"  Weeks covered: {stock_df['week_start_date'].nunique()}")
print(f"  Total wastage cost: £{stock_df['wastage_cost'].sum():.2f}")
print(f"  Total COGS: £{dish_sales_df['cost_of_goods'].sum():.2f}")

total_shortfall = stock_df["demand_shortfall"].sum()
shortfall_weeks = (stock_df["demand_shortfall"] > 0).sum()
print(f"  Total demand shortfall: {total_shortfall:.1f} units across {shortfall_weeks} ingredient-weeks")


total_lost = stock_df["lost_revenue"].sum()
print(f"  Total lost revenue: £{total_lost:.2f}")

# RUNNER (generation runs at top level above; this block prints the summary)

if __name__ == "__main__":

    print("=" * 60)
    print("Cardiff Chinese Takeaway - Synthetic Data Generator")
    print("Group 18 | CM3202 Emerging Technologies")
    print("=" * 60)

    print("\n[1/4] Generating dish_sales.csv...")
    # (Section 5 loop runs here - already executed above if run top to bottom)

    print("\n[2/4] Generating recipes.csv...")
    # (Section 6 - recipes block)

    print("\n[3/4] Generating ingredients_master.csv...")
    # (Section 6 - ingredients_master block)

    print("\n[4/4] Generating ingredient_stock.csv...")
    # (Section 7 loop)

    print("\n" + "=" * 60)
    print("All files written to:", OUTPUT_DIR.resolve())
    print("-" * 60)
    print(f"  dish_sales.csv → {len(dish_sales_df):,} rows")
    print(f"  recipes.csv → {len(recipes_df):,} rows")
    print(f"  ingredients_master.csv → {len(ingredients_master_df):,} rows")
    print(f"  ingredient_stock.csv → {len(stock_df):,} rows")
    print("-" * 60)
    print(f"  Date range: {dish_sales_df['date'].min()} → {dish_sales_df['date'].max()}")
    print(f"  Total revenue:£{dish_sales_df['revenue'].sum():,.2f}")
    print(f"  Total COGS:£{dish_sales_df['cost_of_goods'].sum():,.2f}")
    print(f"  Gross profit: £{dish_sales_df['gross_profit'].sum():,.2f}")
    print(f"  Total wastage: £{stock_df['wastage_cost'].sum():,.2f}")
    print(f"  Total lost revenue: £{stock_df['lost_revenue'].sum():,.2f}")
    print(f"Total avoidable loss: £{stock_df['lost_revenue'].sum() + stock_df['wastage_cost'].sum():,.2f}")
    print("=" * 60)
    print("Done. Ready to push to feature/data-generation.")
