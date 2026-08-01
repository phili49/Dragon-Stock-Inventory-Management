"""
seed_db.py
===========
Run once from your project root to:
  1. Load the four CSV files from the data directory
  2. Seed the SQLite database (inventory.db)
  3. Build derived tables from the loaded data for frontend use

Usage:
    python seed_db.py
"""

import sqlite3
import os
from datetime import date, timedelta, datetime

import pandas as pd

BASE_DIR     = os.path.abspath(os.path.dirname(__file__))
DB_PATH      = os.path.join(BASE_DIR, "inventory.db")
DATA_DIR     = os.path.join(BASE_DIR, "data", "synthetic")

DISHES = []
DISH_NAMES = {}
INGREDIENTS = []
RECIPES = []


def is_six_nations(d: date) -> bool:
    """Approximates a Six Nations Saturday: any Saturday in February or March."""
    return d.month in (2, 3) and d.weekday() == 5


def is_cardiff_city(d: date) -> bool:
    """
    Approximates a Cardiff City home matchday. Saturdays outside the summer
    close-season (June and July) on a rough fortnightly cadence, mirroring the
    synthetic sales generator so seeded predictions line up with training data.
    """
    if d.month in (6, 7):
        return False
    return d.weekday() == 5 and d.day % 14 < 7


def demand_multiplier(d: date) -> float:
    """
    Returns the multiplicative demand uplift for a given date, layering
    weekday, Six Nations, Cardiff City matchday, festive and January/February
    quiet-season effects. Used by ``seed_predictions`` to seed realistic
    forecast rows before the XGBoost model has produced any predictions.
    """
    m = 1.0
    if d.weekday() == 4:
        m *= 1.40
    if d.weekday() == 5:
        m *= 1.60
    if d.weekday() == 6:
        m *= 1.25
    if is_six_nations(d):
        m *= 1.80
    if is_cardiff_city(d):
        m *= 1.30
    if d.month == 12 and d.day >= 20:
        m *= 1.50
    if d.month in (1, 2):
        m *= 0.85
    return m


def load_metadata(sales_df: pd.DataFrame | None = None,
                  recipes_df: pd.DataFrame | None = None,
                  master_df: pd.DataFrame | None = None) -> None:
    """
    Populates the module-level ``DISHES``, ``DISH_NAMES``, ``INGREDIENTS`` and
    ``RECIPES`` lookups from the three supplied DataFrames, validating that
    the required columns are present. All three DataFrames are required;
    raises ``ValueError`` if any is missing or malformed.
    """
    global DISHES, DISH_NAMES, INGREDIENTS, RECIPES

    if sales_df is None or recipes_df is None or master_df is None:
        raise ValueError("load_metadata requires sales_df, recipes_df, and master_df from real CSV data.")

    if not {"dish_id", "dish_name", "dish_category", "unit_price", "unit_cost"}.issubset(sales_df.columns):
        raise ValueError("dish_sales.csv must include dish_id, dish_name, dish_category, unit_price, unit_cost columns.")
    unique_dishes = sales_df[["dish_id", "dish_name", "dish_category", "unit_price", "unit_cost"]].drop_duplicates("dish_id")
    DISHES = [tuple(row) for row in unique_dishes.sort_values("dish_id").itertuples(index=False, name=None)]

    if not {"ingredient_id", "ingredient_name", "unit", "unit_cost"}.issubset(master_df.columns):
        raise ValueError("ingredients_master.csv must include ingredient_id, ingredient_name, unit, unit_cost columns.")
    unique_ingredients = master_df[["ingredient_id", "ingredient_name", "unit", "unit_cost"]].drop_duplicates("ingredient_id")
    INGREDIENTS = [tuple(row) for row in unique_ingredients.sort_values("ingredient_id").itertuples(index=False, name=None)]

    if not {"dish_id", "ingredient_id", "ingredient_name", "quantity_per_portion", "unit"}.issubset(recipes_df.columns):
        raise ValueError("recipes.csv must include dish_id, ingredient_id, ingredient_name, quantity_per_portion, unit columns.")
    RECIPES = [tuple(row) for row in recipes_df[["dish_id", "ingredient_id", "ingredient_name", "quantity_per_portion", "unit"]].itertuples(index=False, name=None)]

    DISH_NAMES = {d[0]: d[1] for d in DISHES}


CSV_FILES = [
    "dish_sales.csv",
    "ingredient_stock.csv",
    "recipes.csv",
    "ingredients_master.csv",
]

os.makedirs(DATA_DIR, exist_ok=True)
USE_REAL_CSV = all(os.path.exists(os.path.join(DATA_DIR, fname)) for fname in CSV_FILES)
if not USE_REAL_CSV:
    missing = [fname for fname in CSV_FILES if not os.path.exists(os.path.join(DATA_DIR, fname))]
    raise FileNotFoundError(f"seed_db.py requires real CSV files in data/. Missing: {missing}")

print(f"[0/5] Using data directory: {DATA_DIR}")
print(f"[0/5] Using SQLite DB path: {DB_PATH}")




def seed_predictions(cursor: sqlite3.Cursor, conn: sqlite3.Connection, today: date) -> None:
    """
    Seeds the ``predictions`` table with a full week of forecasts starting on
    the coming Monday, using historical same-day-of-week averages per dish
    and applying ``demand_multiplier`` so the seeded rows resemble what the
    XGBoost model would later produce. Used so the UI has something to show
    on first launch before the model has been trained.
    """
    next_monday = today + timedelta(days=(7 - today.weekday()))
    week_dates = [next_monday + timedelta(days=i) for i in range(7)]

    dish_ids = [row[0] for row in DISHES] if DISHES else [row[0] for row in conn.execute("SELECT DISTINCT dish_id FROM dish_sales").fetchall()]

    hist_avgs = {}
    dow_avgs = {}
    for dish_id in dish_ids:
        rows_avg = conn.execute("SELECT AVG(units_sold) FROM dish_sales WHERE dish_id=?", (dish_id,)).fetchone()
        hist_avgs[dish_id] = float(rows_avg[0]) if rows_avg and rows_avg[0] else 20.0
        for dow in range(7):
            dow_row = conn.execute(
                "SELECT AVG(units_sold) FROM dish_sales WHERE dish_id=? AND day_of_week_num=?",
                (dish_id, dow),
            ).fetchone()
            dow_avgs[(dish_id, dow)] = float(dow_row[0]) if dow_row and dow_row[0] else hist_avgs[dish_id]

    cursor.execute("DELETE FROM demand_predictions")
    predictions = []
    for d in week_dates:
        dow = d.weekday()
        for dish_id in dish_ids:
            base = dow_avgs.get((dish_id, dow), hist_avgs[dish_id])
            multiplier = demand_multiplier(d)
            predicted_units = max(int(round(base * multiplier)), 1)
            surge = 1 if multiplier > 1.5 else 0
            confidence = round(min(0.95, 0.70 + 0.05 * min(5.0, base / max(1.0, hist_avgs[dish_id]))), 2)
            cursor.execute(
                "INSERT INTO demand_predictions(prediction_date,dish_id,dish_name,predicted_units,confidence,surge_flag) VALUES (?,?,?,?,?,?)",
                (d.strftime("%Y-%m-%d"), dish_id, DISH_NAMES.get(dish_id, f"Dish {dish_id}"), predicted_units, confidence, surge),
            )
            predictions.append((dish_id, predicted_units))

    cursor.execute("DELETE FROM order_plan")
    ingredient_totals = {}
    for dish_id, predicted_units in predictions:
        for ing_row in cursor.execute(
            "SELECT ingredient_id, ingredient_name, unit, quantity_per_portion FROM recipes WHERE dish_id=?",
            (dish_id,),
        ).fetchall():
            ing_id, ing_name, unit, qty_per = ing_row
            ingredient_totals.setdefault(ing_id, {"name": ing_name, "unit": unit, "qty": 0.0})
            ingredient_totals[ing_id]["qty"] += qty_per * predicted_units

    for ing_id, data in ingredient_totals.items():
        master_row = conn.execute(
            "SELECT unit_cost, reorder_point FROM ingredients_master WHERE ingredient_id=?",
            (ing_id,),
        ).fetchone()
        unit_cost = float(master_row[0]) if master_row and master_row[0] is not None else 1.0
        reorder_point = float(master_row[1]) if master_row and master_row[1] is not None else 0.0
        forecast_qty = round(data["qty"], 2)
        order_qty = round(max(forecast_qty * 1.1, forecast_qty, reorder_point), 2)
        critical_ratio = round(min(0.95, max(0.25, forecast_qty / max(forecast_qty + unit_cost, 1.0))), 4)
        cursor.execute(
            "INSERT INTO order_plan(ingredient_id,ingredient_name,unit,forecast_demand,order_qty,critical_ratio,unit_cost,estimated_cost) VALUES (?,?,?,?,?,?,?,?)",
            (ing_id, data["name"], data["unit"], forecast_qty, order_qty, critical_ratio, unit_cost, round(order_qty * unit_cost, 2)),
        )

    conn.commit()
    print(f"  Weekly demand predictions and order plan written.")


print("[1/5] Loading real CSV files from", DATA_DIR)
sales_df = pd.read_csv(os.path.join(DATA_DIR, "dish_sales.csv"), parse_dates=["date"])
stock_df = pd.read_csv(os.path.join(DATA_DIR, "ingredient_stock.csv"))
recipes_df = pd.read_csv(os.path.join(DATA_DIR, "recipes.csv"))
master_df = pd.read_csv(os.path.join(DATA_DIR, "ingredients_master.csv"))

if "portions_sold" in sales_df.columns:
    sales_df = sales_df.rename(columns={"portions_sold": "units_sold"})

if "week_start_date" in stock_df.columns:
    stock_df = stock_df.rename(columns={"week_start_date": "week_start"})
    print("  Renamed ingredient_stock week_start_date → week_start")

stock_expected = [
    "week_start",
    "ingredient_id",
    "ingredient_name",
    "unit",
    "opening_stock",
    "weekly_consumption",
    "closing_stock",
    "demand_shortfall",
    "lost_revenue",
    "wastage_cost",
    "unit_cost",
]
extra_stock_cols = [col for col in stock_df.columns if col not in stock_expected]
if extra_stock_cols:
    print(f"  Dropping extra ingredient_stock columns: {extra_stock_cols}")
    stock_df = stock_df[[col for col in stock_df.columns if col in stock_expected]]

sales_expected = [
    "date", "year", "month", "month_name", "week_of_year", "day_of_week",
    "day_of_week_num", "is_weekend", "season", "temperature_celsius",
    "weather_condition", "is_raining", "is_bank_holiday", "is_school_holiday",
    "is_payday_week", "is_student_finance", "sporting_event", "is_sporting_event",
    "dish_id", "dish_name", "dish_category", "unit_price", "unit_cost",
    "is_promotion", "discount_percentage", "effective_price", "units_sold",
    "revenue", "cost_of_goods", "gross_profit", "waste_units", "stockout_flag",
    "actual_order_qty", "split",
]
for missing_col in ["waste_units", "stockout_flag", "actual_order_qty"]:
    if missing_col not in sales_df.columns:
        sales_df[missing_col] = 0
        print(f"  Added missing dish_sales column: {missing_col} (default 0)")

extra_sales_cols = [col for col in sales_df.columns if col not in sales_expected]
if extra_sales_cols:
    print(f"  Dropping extra dish_sales columns: {extra_sales_cols}")
    sales_df = sales_df[[col for col in sales_df.columns if col in sales_expected]]

recipes_expected = [
    "dish_id", "ingredient_id", "ingredient_name", "unit", "quantity_per_portion",
]
extra_recipes_cols = [col for col in recipes_df.columns if col not in recipes_expected]
if extra_recipes_cols:
    print(f"  Dropping extra recipes columns: {extra_recipes_cols}")
    recipes_df = recipes_df[[col for col in recipes_df.columns if col in recipes_expected]]

master_expected = [
    "ingredient_id", "ingredient_name", "unit", "unit_cost", "reorder_point", "supplier",
]
if "reorder_point" not in master_df.columns:
    master_df["reorder_point"] = master_df["unit_cost"].fillna(0) * 5
    print("  Added missing ingredients_master column: reorder_point")
if "supplier" not in master_df.columns:
    master_df["supplier"] = "Wing Yip Wholesale"
    print("  Added missing ingredients_master column: supplier")
extra_master_cols = [col for col in master_df.columns if col not in master_expected]
if extra_master_cols:
    print(f"  Dropping extra ingredients_master columns: {extra_master_cols}")
    master_df = master_df[[col for col in master_df.columns if col in master_expected]]

load_metadata(sales_df=sales_df, recipes_df=recipes_df, master_df=master_df)

sales_df["date"] = pd.to_datetime(sales_df["date"])

print("[2/5] Building SQLite database:", DB_PATH)
conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

c.executescript("""
    DROP TABLE IF EXISTS dish_sales;
    DROP TABLE IF EXISTS ingredient_stock;
    DROP TABLE IF EXISTS recipes;
    DROP TABLE IF EXISTS ingredients_master;
    DROP TABLE IF EXISTS demand_predictions;
    DROP TABLE IF EXISTS order_plan;
    DROP TABLE IF EXISTS profit_summary;
    DROP TABLE IF EXISTS current_inventory;
    DROP TABLE IF EXISTS stock_transactions;

    CREATE TABLE dish_sales (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        date                TEXT,
        year                INTEGER,
        month               INTEGER,
        month_name          TEXT,
        week_of_year        INTEGER,
        day_of_week         TEXT,
        day_of_week_num     INTEGER,
        is_weekend          INTEGER,
        season              TEXT,
        temperature_celsius REAL,
        weather_condition   TEXT,
        is_raining          INTEGER,
        is_bank_holiday     INTEGER,
        is_school_holiday   INTEGER,
        is_payday_week      INTEGER,
        is_student_finance  INTEGER,
        sporting_event      TEXT,
        is_sporting_event   INTEGER,
        dish_id             INTEGER,
        dish_name           TEXT,
        dish_category       TEXT,
        unit_price          REAL,
        unit_cost           REAL,
        is_promotion        INTEGER,
        discount_percentage REAL,
        effective_price     REAL,
        units_sold          INTEGER,
        revenue             REAL,
        cost_of_goods       REAL,
        gross_profit        REAL,
        waste_units         INTEGER,
        stockout_flag       INTEGER,
        actual_order_qty    INTEGER,
        split               TEXT
    );

    CREATE TABLE IF NOT EXISTS ingredient_stock (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        week_start          TEXT,
        ingredient_id       INTEGER,
        ingredient_name     TEXT,
        unit                TEXT,
        opening_stock       REAL,
        weekly_consumption  REAL,
        closing_stock       REAL,
        demand_shortfall    REAL,
        lost_revenue        REAL,
        wastage_cost        REAL,
        unit_cost           REAL
    );

    CREATE TABLE IF NOT EXISTS recipes (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        dish_id             INTEGER,
        ingredient_id       INTEGER,
        ingredient_name     TEXT,
        unit                TEXT,
        quantity_per_portion REAL
    );

    CREATE TABLE IF NOT EXISTS ingredients_master (
        ingredient_id       INTEGER PRIMARY KEY,
        ingredient_name     TEXT,
        unit                TEXT,
        unit_cost           REAL,
        reorder_point       REAL,
        supplier            TEXT
    );

    CREATE TABLE IF NOT EXISTS demand_predictions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_date TEXT,
        dish_id         INTEGER,
        dish_name       TEXT,
        predicted_units INTEGER,
        confidence      REAL,
        surge_flag      INTEGER DEFAULT 0,
        generated_at    TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS order_plan (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        ingredient_id   INTEGER,
        ingredient_name TEXT,
        unit            TEXT,
        forecast_demand REAL,
        order_qty       REAL,
        critical_ratio  REAL,
        unit_cost       REAL,
        estimated_cost  REAL,
        generated_at    TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS profit_summary (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        date        TEXT UNIQUE,
        revenue     REAL,
        cogs        REAL,
        waste_cost  REAL,
        net_profit  REAL
    );

    CREATE TABLE IF NOT EXISTS current_inventory (
        ingredient_id   INTEGER PRIMARY KEY,
        ingredient_name TEXT,
        unit            TEXT,
        quantity        REAL,
        min_stock       REAL,
        unit_cost       REAL,
        updated_at      TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS stock_transactions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        ingredient_id   INTEGER,
        ingredient_name TEXT,
        type        TEXT,
        quantity    REAL,
        unit        TEXT,
        note        TEXT,
        ip_address  TEXT,
        created_at  TEXT DEFAULT (datetime('now'))
    );
""")
conn.commit()
print("  Tables created.")

print("[3/5] Loading CSV data into SQLite...")

c.execute("DELETE FROM dish_sales")
c.execute("DELETE FROM ingredient_stock")
c.execute("DELETE FROM recipes")
c.execute("DELETE FROM ingredients_master")
conn.commit()

sales_df.to_sql("dish_sales", conn, if_exists="append", index=False)
stock_df.to_sql("ingredient_stock", conn, if_exists="append", index=False)
recipes_df.to_sql("recipes", conn, if_exists="append", index=False)
master_df.to_sql("ingredients_master", conn, if_exists="append", index=False)
print(f"  dish_sales loaded       : {len(sales_df):,} rows")
print(f"  ingredient_stock loaded : {len(stock_df):,} rows")
print(f"  recipes loaded          : {len(recipes_df):,} rows")
print(f"  ingredients_master      : {len(master_df):,} rows")

print("[4/5] Building derived tables...")

c.execute("DELETE FROM profit_summary")

# Step 1: Build daily revenue/cogs from dish_sales (waste starts at 0)
c.execute("""
    INSERT INTO profit_summary (date, revenue, cogs, waste_cost, net_profit)
    SELECT
        date,
        SUM(revenue)          AS revenue,
        SUM(cost_of_goods)    AS cogs,
        0.0                   AS waste_cost,
        SUM(gross_profit)     AS net_profit
    FROM dish_sales
    GROUP BY date
    ON CONFLICT(date) DO UPDATE SET
        revenue    = excluded.revenue,
        cogs       = excluded.cogs,
        waste_cost = excluded.waste_cost,
        net_profit = excluded.net_profit
""")

# Step 2: Figure out the latest day in profit_summary so any orphan-week
# wastage (where week_start + 6 days exceeds the DB's date range) can
# land on it instead of disappearing.
max_date_row = c.execute(
    "SELECT substr(MAX(date), 1, 10) FROM profit_summary"
).fetchone()
max_date = max_date_row[0] if max_date_row and max_date_row[0] else None

# Step 3: Allocate weekly wastage from ingredient_stock onto the Sunday
# of each week (week_start + 6 days). Matches real behaviour: perishables
# with shelf_life <= 7 days get binned at week-end. Orphan weeks fall
# back to the latest date in profit_summary.
# Allocate weekly wastage_cost onto the Sunday of each week (week_start + 6
# days). If week_start + 6 days falls after the latest profit_summary date
# (an 'orphan week'), fallback to max_date so the cost is not silently dropped.
c.execute("""
    UPDATE profit_summary
    SET
        waste_cost = IFNULL((
            SELECT ROUND(SUM(s.wastage_cost), 2)
            FROM ingredient_stock s
            WHERE CASE
                WHEN date(s.week_start, '+6 days') > :max_date THEN :max_date
                ELSE date(s.week_start, '+6 days')
            END = substr(profit_summary.date, 1, 10)
        ), 0.0),
        net_profit = profit_summary.net_profit - IFNULL((
            SELECT ROUND(SUM(s.wastage_cost), 2)
            FROM ingredient_stock s
            WHERE CASE
                WHEN date(s.week_start, '+6 days') > :max_date THEN :max_date
                ELSE date(s.week_start, '+6 days')
            END = substr(profit_summary.date, 1, 10)
        ), 0.0)
""", {"max_date": max_date})

print("  profit_summary built with weekly wastage allocated to week-end.")

c.execute("DELETE FROM current_inventory")
c.execute("""
    INSERT INTO current_inventory (ingredient_id, ingredient_name, unit, quantity, min_stock, unit_cost)
    SELECT
        s.ingredient_id,
        s.ingredient_name,
        s.unit,
        s.closing_stock                              AS quantity,
        m.reorder_point                              AS min_stock,
        s.unit_cost
    FROM ingredient_stock s
    JOIN ingredients_master m ON m.ingredient_id = s.ingredient_id
    WHERE s.week_start = (
        SELECT MAX(week_start) FROM ingredient_stock
        WHERE ingredient_id = s.ingredient_id
    )
""")
print("  current_inventory built.")

c.execute("DELETE FROM stock_transactions")
today = date.today()
txn_seed = [
    (10, "Spring Roll Wrappers", "IN",     20,   "units", "Weekly delivery"),
    (6,  "Rice",                 "IN",     10.0, "kg",    "Weekly delivery"),
    (5,  "Egg Noodles",          "OUT",    2.5,  "kg",    "Evening service"),
    (4,  "Pork Ribs",            "OUT",    3.0,  "kg",    "Lunch service"),
    (9,  "Eggs",                 "IN",     60,   "units", "Weekly delivery"),
    (1,  "Chicken Breast",       "OUT",    4.5,  "kg",    "Dinner service"),
    (2,  "Beef Strips",          "OUT",    2.0,  "kg",    "Dinner service"),
    (7,  "Mixed Veg",            "WASTE",  0.3,  "kg",    "Unsold portions"),
    (13, "BBQ Sauce",            "IN",     2.0,  "L",     "Supplier delivery"),
    (11, "Soy Sauce",            "ADJUST", 0.5,  "L",     "Stock count correction"),
]
for i, (ing_id, ing_name, typ, qty, unit, note) in enumerate(txn_seed):
    ts = (datetime.now() - timedelta(hours=i*3)).strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT INTO stock_transactions(ingredient_id,ingredient_name,type,quantity,unit,note,created_at) VALUES (?,?,?,?,?,?,?)",
        (ing_id, ing_name, typ, qty, unit, note, ts),
    )
print("  stock_transactions seeded.")
conn.commit()

print("[5/5] Seeding demand predictions and order plan from CSV history...")
seed_predictions(c, conn, today)

conn.close()
print("✓ Database build complete:", DB_PATH)
print("  Run:  python frontend/app.py   to start the Flask server")
