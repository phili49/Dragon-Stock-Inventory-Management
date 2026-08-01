'''
All Newsvendor and recipe-join logic in one place.

The classical Newsvendor model chooses an order quantity Q* so that the
probability of meeting demand equals the critical ratio ``Cu / (Cu + Co)``,
where ``Cu`` is the per-unit underage cost (revenue lost when we run out)
and ``Co`` is the per-unit overage cost (here, the ingredient's unit cost,
since unused stock is assumed to spoil over the week).

This module also joins the recipe table onto the dish-level XGBoost
predictions to produce weekly ingredient demand, then feeds those
quantities into the Newsvendor calculation to build a per-ingredient
order plan, subtracting current on-hand stock so the returned ``order_qty``
is the NET amount to order.
'''
import pandas as pd
import numpy as np
from scipy.stats import norm


def estimate_underage_costs(stock: pd.DataFrame) -> pd.DataFrame:
    '''
    Estimates Cu (revenue lost per unit of shortfall) per ingredient
    from the stock DataFrame's 'demand_shortfall' and 'lost_revenue' columns.
    Returns a DataFrame with columns ['ingredient_id', 'cu_per_unit'].
    '''
    grouped = stock[stock["demand_shortfall"] > 0].groupby("ingredient_id").agg(
        total_shortfall=("demand_shortfall", "sum"),
        total_lost_revenue=("lost_revenue", "sum"),
    ).reset_index()

    grouped["cu_per_unit"] = grouped["total_lost_revenue"] / grouped["total_shortfall"]
    return grouped[["ingredient_id", "cu_per_unit"]]


def newsvendor_order_qty(ingredient_id: int, cu: float,
                         stock: pd.DataFrame, master: pd.DataFrame,
                         mu_override: float | None = None) -> float:
    '''
    Optimal weekly order quantity for one ingredient using the Newsvendor model.
    Critical ratio = Cu / (Cu + Co)
    where Co = unit cost (overage cost from master) and Cu = underage cost.
    Pass mu_override to inject an XGBoost forecast as the demand mean.
    Returns the optimal order quantity rounded to 2dp.
    '''
    master_row = master[master["ingredient_id"] == ingredient_id]
    if master_row.empty:
        return 0.0

    co = float(master_row["unit_cost"].values[0])

    if cu + co == 0:
        return 0.0

    critical_ratio = cu / (cu + co)

    ing_stock = stock[stock["ingredient_id"] == ingredient_id]["weekly_consumption"]
    if ing_stock.empty:
        return 0.0

    mu    = mu_override if mu_override is not None else float(ing_stock.mean())
    sigma = float(ing_stock.std()) if len(ing_stock) > 1 else mu * 0.2

    optimal_qty = norm.ppf(critical_ratio, loc=mu, scale=max(sigma, 0.01))
    return round(max(float(optimal_qty), 0.0), 2)


def portions_to_ingredient_demand(dish_predictions_df: pd.DataFrame,
                                  recipes: pd.DataFrame) -> pd.DataFrame:
    '''
    Converts a weekly dish-level predictions DataFrame (dish_id, predicted_units)
    into ingredient quantities via the recipes join.
    Returns columns: ['ingredient_id', 'ingredient_name', 'unit', 'total_qty_needed'].
    '''
    weekly_totals = dish_predictions_df.groupby("dish_id")["predicted_units"].sum().reset_index()
    weekly_totals.columns = ["dish_id", "total_portions"]

    merged = recipes.merge(weekly_totals, on="dish_id", how="inner")
    merged["total_qty_needed"] = merged["quantity_per_portion"] * merged["total_portions"]

    result = merged.groupby(
        ["ingredient_id", "ingredient_name", "unit"], as_index=False
    )["total_qty_needed"].sum()

    return result.sort_values("ingredient_id").reset_index(drop=True)


def build_order_plan(weekly_ing_demand: pd.DataFrame, cu_estimate: pd.DataFrame,
                     master: pd.DataFrame, stock: pd.DataFrame,
                     inventory: pd.DataFrame | None = None)-> list[dict]:
    '''
    Runs the full Newsvendor model for every ingredient using XGBoost-derived mu.
    Subtracts current on-hand stock so order-qty is the NET quantity to order.
    Returns a list of order-plan dicts suitable for JSON serialisation.
    '''
    cu_map = dict(zip(cu_estimate["ingredient_id"], cu_estimate["cu_per_unit"]))
    on_hand_map: dict[int, float] = {}
    if inventory is not None and not inventory.empty:
        on_hand_map = {
            int(r["ingredient_id"]): float(r["quantity"])
            for _, r in inventory.iterrows()
        }
        
    order_plan = []

    for _, row in weekly_ing_demand.iterrows():
        ing_id = int(row["ingredient_id"])
        mu     = float(row["total_qty_needed"])
        cu     = cu_map.get(ing_id, 5.0)

        master_row = master[master["ingredient_id"] == ing_id]
        co         = float(master_row["unit_cost"].values[0]) if not master_row.empty else 1.0
        cr         = round(cu / (cu + co), 4) if (cu + co) > 0 else 0.5

        target_level = newsvendor_order_qty(
            ingredient_id=ing_id,
            cu=cu,
            stock=stock,
            master=master,
            mu_override=mu,
        )
        
        on_hand  = on_hand_map.get(ing_id, 0.0)
        net_qty = round(max(0.0, target_level - on_hand), 2)

        order_plan.append({
            "ingredient_id":   ing_id,
            "ingredient_name": str(row["ingredient_name"]),
            "unit":            str(row["unit"]),
            "forecast_demand": round(mu, 2),
            "target_level":    target_level, # Newsvendor Q* (optimal stocking level)
            "on_hand":         round(on_hand, 2), # Current inventory at time of refresh
            "order_qty":       net_qty, # Net order = max(0, target_level - on_hand)
            "critical_ratio":  cr,
            "unit_cost":       round(co, 2),
            "estimated_cost":  round(net_qty * co, 2), # Cost of net order, not target level
        })

    return sorted(order_plan, key=lambda x: x["ingredient_id"])