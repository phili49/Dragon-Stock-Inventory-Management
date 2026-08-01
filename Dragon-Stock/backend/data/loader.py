'''
This module owns all database I/O operations. Nothing here knows about features or models.

Public entry points: ``load_all_data`` returns the four core tables plus the
``current_inventory`` snapshot as a dict of DataFrames, and ``print_overview``
prints a terse shape / column summary for debugging.
'''
import sqlite3
import pandas as pd
from backend.utils.constants import DB_PATH


def load_all_data() -> dict[str, pd.DataFrame]:
    '''
    Loads the 4 tables from the SQLite database and returns them as a dict.
    Renames portions_sold -> units_sold on the sales frame for consistency.

    The stock Dataframe is the historical ingredient_stock CSV data augmented 
    with weekly consumption aggregated from stock_transactions (user-logged
    OUT and WASTE movements). This keeps sigma estimates current as real usage
    data accumulates without discarding the historical baseline.

    Returns:
        {
        "sales":   dish_sales DataFrame,
        "stock":   ingredient_stock DataFrame,
        "recipes": recipes DataFrame,
        "master":  ingredients_master DataFrame,
        }
    '''
    print("=" * 50)
    print("[1/8] Loading data from SQLite database...")

    conn = sqlite3.connect(DB_PATH)

    sales   = pd.read_sql("SELECT * FROM dish_sales", conn, parse_dates=["date"]
                ).rename(columns={"portions_sold": "units_sold"})
    stock   = pd.read_sql("SELECT * FROM ingredient_stock", conn)
    recipes = pd.read_sql("SELECT * FROM recipes", conn)
    master  = pd.read_sql("SELECT * FROM ingredients_master", conn)
    inventory = pd.read_sql(
        "SELECT ingredient_id, ingredient_name, quantity FROM current_inventory", conn
    )
    
    

    txns = pd.read_sql(
        "SELECT ingredient_id, ingredient_name, unit, type, quantity, created_at "
        "FROM stock_transactions",
        conn,
        parse_dates=["created_at"],
    )

    conn.close()

    # Aggregate user-logged OUT and WASTE movements into weekly consumption rows
    # and append them to the historical stock DataFrame so that the Newsvendor
    # model's sigma estimate improves as real usage data accumulates.
    
    if not txns.empty:
        consumed = txns[txns["type"].isin(["OUT", "WASTE"])].copy()
        if not consumed.empty:
            consumed["week_start"] = (
                consumed["created_at"]
                .dt.to_period("W")
                .dt.start_time
                .dt.strftime("%Y-%m-%d")
            )
            weekly_txn = consumed.groupby(
                ["ingredient_id", "ingredient_name", "unit", "week_start"],
                as_index=False,
            ).agg(weekly_consumption=("quantity", "sum"))

            # demand shortfall and lost_revenue are unknown for user transactions.
            # (We only know consumption, not whether a shortfall occurred), so
            # set them to 0. They are excluded from Cu estimation but their 
            # weekly consumption data still improves the sigma calculation.
            weekly_txn["demand_shortfall"] = 0.0
            weekly_txn["lost_revenue"] = 0.0
            
            stock = pd.concat([stock, weekly_txn], ignore_index=True)
            print(f" Appended {len(weekly_txn)} weekly consumption rows from stock_transactions")
            
    print("\nData successfully loaded from SQLite database.")

    return {
        "sales":   sales,
        "stock":   stock,
        "recipes": recipes,
        "master":  master,
        "inventory": inventory,
    }


def print_overview(data: dict[str, pd.DataFrame]) -> None:
    '''Print shape and column names of each loaded DataFrame.'''
    print(f"  dish_sales shape: {data['sales'].shape}")
    print(f"  Columns: {list(data['sales'].columns)}")
    print(f"  Year split:\n{data['sales'].groupby('year')['date'].nunique().rename('unique_days')}")
    print(f"  Split labels: {data['sales']['split'].unique().tolist()}")
    print(f"  units_sold stats: min={data['sales']['units_sold'].min()}"
          f" max={data['sales']['units_sold'].max()}"
          f" mean={data['sales']['units_sold'].mean():.1f}")