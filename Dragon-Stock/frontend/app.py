"""
Dragon Stock Flask frontend server.

This is the user-facing web application for the Dragon Stock demand-forecasting
and stock-ordering system. It renders the HTML UI (dashboard, demand views,
inventory, scenario simulator, login and settings pages), handles user
authentication and inventory CRUD against the shared SQLite database
(``inventory.db``), and delegates all ML queries (weekly demand predictions,
Newsvendor order plans, scenario simulation, metrics, SHAP values) to the
FastAPI backend on port 8000 over HTTP.

Setup:
    python seed_db.py    - populates inventory.db
    python app.py        - starts server on http://localhost:4000
"""

import sqlite3
import json
import os
import re
import requests

from datetime import datetime, date, timedelta
from functools import wraps
from flask import Flask, render_template, redirect, url_for, request, flash, session
from concurrent.futures import ThreadPoolExecutor
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import date

FASTAPI_BASE = "http://localhost:8000"
HCAPTCHA_SECRET = "ES_e5809f86f7774356a2a33f6aab5bbb60"

def validate_password(pw: str) -> list[str]:
    """
    Validates a sign-up password against the length, character class, and
    symbol rules shown on the sign-up form.

    Returns a list of human-readable error strings describing which rules the
    password fails. An empty list means the password is acceptable.
    """
    errors = []
    if not (8 <= len(pw) <= 20):        errors.append("8–20 characters")
    if not re.search(r"[A-Z]", pw):     errors.append("one uppercase letter")
    if not re.search(r"[a-z]", pw):     errors.append("one lowercase letter")
    if not re.search(r"[0-9]", pw):     errors.append("one number")
    if not re.search(r"[?,.\-!]", pw):  errors.append("one symbol (? , . ! -)")
    return errors

def verify_hcaptcha(token: str) -> bool:
    """
    Verifies an hCaptcha response token with the hCaptcha ``siteverify``
    endpoint using the server-side secret. Returns True only if hCaptcha
    confirms the challenge was solved. Any network or parse error returns
    False so the login/signup flow fails closed.
    """
    if not token:
        return False
    try:
        resp = requests.post(
            "https://api.hcaptcha.com/siteverify",
            data={"secret": HCAPTCHA_SECRET, "response": token},
            timeout=5,
        )
        return resp.json().get("success", False)
    except requests.RequestException:
        return False

app = Flask(__name__)
app.config["SECRET_KEY"] = "supersecretkey"

def login_required(f):
    """
    Decorator for Flask route handlers that requires a logged-in user.

    Redirects to the public landing page if ``session['user_profile']`` is
    absent, otherwise delegates to the wrapped view.
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_profile"):
            return redirect(url_for("about"))
        return f(*args, **kwargs)
    return decorated

@app.context_processor
def inject_globals():
    """
    Flask context processor: injects the current user profile and a small set
    of topbar KPI values (stock value, latest net profit, latest wastage cost)
    into every rendered template so the shared navbar can display them
    without each route re-querying the database.
    """
    stats = {"topbar_stock_value": 0, "topbar_net_profit": 0, "topbar_waste": 0}
    if session.get("user_profile"):
        try:
            conn = get_db()
            sv = conn.execute(
                "SELECT COALESCE(SUM(quantity * unit_cost), 0) FROM current_inventory"
            ).fetchone()[0]
            latest_day = conn.execute(
                "SELECT MAX(substr(date,1,10)) FROM profit_summary"
            ).fetchone()[0]
            pl = conn.execute(
                "SELECT net_profit, waste_cost FROM profit_summary WHERE substr(date,1,10) = ?",
                (latest_day,)
            ).fetchone()
            conn.close()
            stats = {
                "topbar_stock_value": round(float(sv), 2),
                "topbar_net_profit":  round(float(pl["net_profit"]), 2) if pl else 0,
                "topbar_waste":       round(float(pl["waste_cost"]), 2) if pl else 0,
            }
        except Exception:
            pass
    return dict(current_user=session.get("user_profile"), **stats)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "inventory.db"))

METADATA_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "backend", "models", "training_metadata.json"))


def get_db():
    """
    Opens a new SQLite connection to ``inventory.db`` with a 10-second lock
    timeout and row factory set to ``sqlite3.Row`` so query results behave
    like dicts. Callers are responsible for closing the connection.
    """
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

def ensure_users_table():
    """
    Creates the ``users`` and ``activity_log`` tables if they do not already
    exist, and back-fills the ``ip_address`` column on ``stock_transactions``
    for older databases that predate the audit columns. Safe to call at
    startup; idempotent.
    """
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            email         TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            first_name    TEXT DEFAULT '',
            last_name     TEXT DEFAULT '',
            business_name TEXT DEFAULT 'My Business',
            industry      TEXT DEFAULT 'takeaway',
            team_size     TEXT DEFAULT '2-5',
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS activity_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email  TEXT NOT NULL,
            event_type  TEXT NOT NULL,
            description TEXT,
            ip_address  TEXT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(stock_transactions)")}
    if cols and "ip_address" not in cols:
        conn.execute("ALTER TABLE stock_transactions ADD COLUMN ip_address TEXT")
    conn.commit()
    conn.close()

ensure_users_table()


def log_activity(event_type, description, email=None):
    """
    Writes an audit row into ``activity_log`` for the current (or supplied)
    user, capturing event type, a short description, and the best-guess
    client IP from the ``X-Forwarded-For`` header or ``request.remote_addr``.
    Silently no-ops if no user can be identified.
    """
    user_email = email or (session.get("user_profile") or {}).get("email")
    if not user_email:
        return
    try:
        ip = request.headers.get("X-Forwarded-For", request.remote_addr) or "unknown"
        ip = ip.split(",")[0].strip()
    except RuntimeError:
        ip = "unknown"
    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO activity_log(user_email, event_type, description, ip_address) VALUES (?,?,?,?)",
            (user_email, event_type, description, ip)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        app.logger.warning("log_activity failed: %s", e)

def _fastapi_get(path: str, params: dict = None):
    """ Call the FastAPI backend. Returns parsed JSON or None on failure."""
    try:
        resp = requests.get(f"{FASTAPI_BASE}{path}", params=params, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None

def _fastapi_post(path: str) -> bool:
    ''' POST to the FastAPI backend. Returns True on success, False on failure.
    '''
    try:
        resp = requests.post(f"{FASTAPI_BASE}{path}", timeout=30)
        resp.raise_for_status()
        return True
    except requests.RequestException as e:
        app.logger.warning("FastAPI POST %s failed: %s", path, e)
        return False


def get_dashboard_data() -> dict:
    """
    Builds the combined payload rendered by the main dashboard view.

    Reads inventory KPIs (total items, low stock, stock value) and latest
    P&L numbers directly from SQLite, then enriches them with FastAPI
    responses (weekly forecast, metrics, order plan) fetched in parallel.
    Returns a dict keyed by the template variable names consumed by
    ``index.html``.
    """
    conn = get_db()

    # ── KPIs from current_inventory ──────────────────────────────────────────
    total_items = conn.execute(
        "SELECT COUNT(*) FROM current_inventory"
    ).fetchone()[0]

    low_stock = conn.execute(
        "SELECT COUNT(*) FROM current_inventory WHERE quantity <= min_stock"
    ).fetchone()[0]

    stock_value = float(conn.execute(
        "SELECT COALESCE(SUM(quantity * unit_cost), 0) FROM current_inventory"
    ).fetchone()[0])

    # ── Latest P&L from profit_summary  ────────────────
    latest_day = conn.execute(
        "SELECT MAX(substr(date,1,10)) FROM profit_summary"
    ).fetchone()[0]

    pl_row = conn.execute(
        "SELECT revenue, net_profit, waste_cost FROM profit_summary "
        "WHERE substr(date,1,10) = ?", (latest_day,)
    ).fetchone()
    latest_revenue    = round(float(pl_row["revenue"]),    2) if pl_row else 0.0
    net_profit_latest = round(float(pl_row["net_profit"]), 2) if pl_row else 0.0
    waste_latest      = round(float(pl_row["waste_cost"]), 2) if pl_row else 0.0

# --- ThreadPoolExecutor() to fetch /forecast/week, /api/order-plan, and /api/metrics endpoints in parallel, halving wait time on dashboard load -----
    with ThreadPoolExecutor() as ex:
        f_forecast = ex.submit(_fastapi_get, "/api/forecast/week", {"start_date": date.today().isoformat()})
        f_order_plan = ex.submit(_fastapi_get, "/api/order-plan")
        f_metrics = ex.submit(_fastapi_get, "/api/metrics")
    forecast = f_forecast.result()
    order_plan_raw = f_order_plan.result() or []
    metrics = f_metrics.result() or {}

    # Map per-dish MAE for confidence calculation
    per_dish_mae = {
        r["dish_name"]: float(r["mae"])
        for r in (metrics.get("per_dish_mae") or [])
        if r.get("mae") is not None
    }
    
    # ── Surge items from XGBoost demand_predictions ───────────────────────────
    # Use next available prediction date (predictions are for future week)
    surge_items = []
    if forecast:
        avg_pred = sum(p["predicted_units"] for p in forecast) / len(forecast)
        surge_threshold = avg_pred * 1.3
        first_date = min(p["date"] for p in forecast)
        surge_items = sorted(
            [
                {"dish_name": p["dish_name"], "predicted_units": p["predicted_units"]}
                for p in forecast
                if p["date"] == first_date and p["predicted_units"] > surge_threshold
            ],
            key=lambda x: x["predicted_units"], reverse=True
        )

    # Aggregate weekly forecast per dish for dashboard display
    weekly_forecast = []
    if forecast:
        by_dish = {}
        for p in forecast:
            name = p["dish_name"]
            by_dish.setdefault(name, {"dish_name": name, "total": 0.0, "days": 0})
            by_dish[name]["total"] += p["predicted_units"]
            by_dish[name]["days"]  += 1

        def _confidence(dish_name, avg_daily):
            """Confidence based on how accurately the model predicts THIS dish."""
            mae = per_dish_mae.get(dish_name)
            if not mae or avg_daily <= 0:
                return 80
            relative_error = mae / avg_daily
            conf = 100 - (relative_error * 100)
            return max(70, min(97, round(conf)))

        weekly_forecast = sorted(
            [
                {
                    "dish_name":   d["dish_name"],
                    "total_units": round(d["total"]),
                    "avg_units":   round(d["total"] / d["days"], 1) if d["days"] else 0.0,
                    "confidence":  _confidence(d["dish_name"], d["total"] / d["days"] if d["days"] else 0),
                }
                for d in by_dish.values()
            ],
            key=lambda x: x["total_units"], reverse=True
        )

    # Fetch current stock levels keyed by ingredient name
    stock_rows = conn.execute(
        "SELECT ingredient_name, quantity FROM current_inventory"
    ).fetchall()
    current_stock_by_name = {r["ingredient_name"]: float(r["quantity"]) for r in stock_rows}

    def _priority(cr):
        if cr >= 0.90: return "HIGH"
        if cr >= 0.75: return "MED"
        return "LOW"

# ── Newsvendor order suggestions from order_plan ──────────────────────────
    order_suggestions = []
    for o in sorted(order_plan_raw, key=lambda x: x["estimated_cost"], reverse=True)[:6]:
        name          = o["ingredient_name"]
        forecast_dem  = float(o["forecast_demand"])
        order_qty     = float(o["order_qty"])
        target_level  = float(o.get("target_level", order_qty)) # Already net (target_level - on_hand)
        cr            = float(o["critical_ratio"])
        current_stock = float(o.get("on_hand", current_stock_by_name.get(name, 0.0)))

        # Estimate days of stock remaining (weekly forecast / 7 = daily burn)
        daily_burn = forecast_dem / 7.0 if forecast_dem > 0 else 0.0
        days_left  = round(current_stock / daily_burn, 1) if daily_burn > 0 else None

        # Safety buffer over pure forecast
        safety_buffer_pct = round((target_level / forecast_dem - 1.0) * 100, 0) if forecast_dem > 0 else 0

        # Order = target stock level minus what we already have in stock
        new_order_qty = max(0.0, order_qty - current_stock)

        order_suggestions.append({
            "name":              name,
            "unit":              o["unit"],
            "suggested_qty":     round(order_qty, 1),
            "target_stock":      round(target_level, 1),
            "estimated_cost":    o["estimated_cost"],
            "critical_ratio":    cr,
            "priority":          _priority(cr),
            "priority_pct":      round(cr * 100),
            "current_stock":     round(current_stock, 1),
            "days_left":         days_left,
            "forecast_demand":   round(forecast_dem, 1),
            "safety_buffer_pct": int(safety_buffer_pct),
        })
        
        
    # ── Stock levels — most critical first ────────────────────────────────────
    stock_rows = conn.execute("""
        SELECT ingredient_name AS name,
               unit,
               quantity,
               min_stock
        FROM current_inventory
        ORDER BY (quantity - min_stock) ASC
    """).fetchall()
    stock_levels = [dict(r) for r in stock_rows]

    # ── Recent stock transactions ─────────────────────────────────────────────
    txn_rows = conn.execute("""
        SELECT ingredient_name AS name,
               type,
               quantity,
               unit,
               note,
               created_at
        FROM stock_transactions
        ORDER BY created_at DESC
        LIMIT 8
    """).fetchall()
    recent_txns = [dict(r) for r in txn_rows]

    # ── 14-day profit trend for sparkline ────────────────────────────────────
    trend_rows = conn.execute("""
        SELECT substr(date,1,10)  AS date,
               SUM(revenue)       AS revenue,
               SUM(net_profit)    AS net_profit,
               SUM(waste_cost)    AS waste_cost
        FROM profit_summary
        GROUP BY substr(date,1,10)
        ORDER BY date DESC
        LIMIT 14
    """).fetchall()
    profit_trend = list(reversed([dict(r) for r in trend_rows]))

    # ── Best-selling dishes (test split = 2025) ───────────────────────────────
    top_dishes = conn.execute("""
        SELECT dish_name, SUM(units_sold) AS total_sold, SUM(revenue) AS total_rev
        FROM dish_sales
        WHERE split = 'test'
        GROUP BY dish_name
        ORDER BY total_sold DESC
    """).fetchall()

    # ── Revenue by category (last 30 days of data) ───────────────────────────
    cat_rows = conn.execute("""
        SELECT dish_category AS category, SUM(revenue) AS revenue
        FROM dish_sales
        WHERE substr(date,1,10) >= date(?, '-30 days')
        GROUP BY dish_category
        ORDER BY revenue DESC
    """, (latest_day,)).fetchall()
    revenue_by_cat = [dict(r) for r in cat_rows]

    conn.close()

    return dict(
        total_skus       = total_items,
        low_stock        = low_stock,
        stock_value      = round(stock_value, 2),
        net_profit_today = net_profit_latest,
        waste_today      = waste_latest,
        latest_revenue   = latest_revenue,
        latest_day       = latest_day,
        surge_items      = surge_items,
        weekly_forecast  = weekly_forecast,
        order_suggestions= order_suggestions,
        stock_levels     = stock_levels,
        recent_txns      = recent_txns,
        profit_trend     = profit_trend,
        top_dishes       = [dict(r) for r in top_dishes],
        revenue_by_cat   = revenue_by_cat,
    )


def get_inventory_data() -> dict:
    """
    Builds the payload for ``inventory.html``: the current inventory rows,
    recent stock-transaction log, 8-week flow aggregates (received vs
    consumed), and the latest Newsvendor order plan from the FastAPI backend.
    """
    conn = get_db()

    items = conn.execute("""
        SELECT ingredient_id  AS id,
               ingredient_name AS name,
               unit,
               quantity,
               min_stock,
               unit_cost,
               unit_cost * 1.5 AS sell_price,
               updated_at
        FROM current_inventory
        ORDER BY (quantity - min_stock) ASC
    """).fetchall()
    items_list = [dict(r) for r in items]

    critical = sum(1 for i in items_list if i["quantity"] <= 0)
    low      = sum(1 for i in items_list if 0 < i["quantity"] <= i["min_stock"])
    value    = sum(i["quantity"] * i["unit_cost"] for i in items_list)

    log_rows = conn.execute("""
        SELECT id, ingredient_name AS name,
               type, quantity, unit, note, created_at, ip_address
        FROM stock_transactions
        ORDER BY created_at DESC
        LIMIT 20
    """).fetchall()

    weekly_rows = conn.execute("""
        SELECT strftime('%Y-W%W', created_at)                                  AS week,
               SUM(CASE WHEN type = 'IN'              THEN quantity ELSE 0 END) AS received,
               SUM(CASE WHEN type IN ('OUT','WASTE')  THEN quantity ELSE 0 END) AS consumed
        FROM stock_transactions
        GROUP BY week
        ORDER BY week DESC
        LIMIT 8
    """).fetchall()
    weekly_flow = list(reversed([dict(r) for r in weekly_rows]))

    conn.close()

    order_plan = _fastapi_get("/api/order-plan") or []

    return dict(
        items         = items_list,
        recent_log    = [dict(r) for r in log_rows],
        total_items   = len(items_list),
        critical_count= critical,
        low_count     = low,
        total_value   = round(value, 2),
        weekly_flow   = weekly_flow,
        order_plan    = order_plan,
    )


def get_pl_data(start: str = None, end: str = None) -> dict:
    """
    Builds the payload for ``profits_losses.html`` covering the supplied
    date window (defaults to the last 30 days ending at the most recent
    ``profit_summary`` date). Returns daily revenue, net profit and wastage
    series plus headline totals.
    """
    from datetime import datetime as dt2
    conn = get_db()

    max_day = conn.execute(
        "SELECT MAX(substr(date,1,10)) FROM profit_summary"
    ).fetchone()[0]
    min_day = conn.execute(
        "SELECT MIN(substr(date,1,10)) FROM profit_summary"
    ).fetchone()[0]

    if not end:
        end = max_day
    if not start:
        start = str((dt2.strptime(end, "%Y-%m-%d") - timedelta(days=29)).date())

    daily_rows = conn.execute("""
        SELECT substr(date,1,10) AS date,
               SUM(revenue)      AS revenue,
               SUM(net_profit)   AS net_profit,
               SUM(waste_cost)   AS waste_cost,
               SUM(cogs)         AS cogs
        FROM profit_summary
        WHERE substr(date,1,10) >= ? AND substr(date,1,10) <= ?
        GROUP BY substr(date,1,10)
        ORDER BY date ASC
    """, (start, end)).fetchall()
    daily_list = [dict(r) for r in daily_rows]

    days_range = (dt2.strptime(end, "%Y-%m-%d") - dt2.strptime(start, "%Y-%m-%d")).days + 1

    # Shorten x-axis labels for longer ranges
    chart_daily = [{
        "date":    d["date"][5:] if days_range <= 90 else d["date"][:7],
        "revenue": round(d["revenue"],   2),
        "profit":  round(d["net_profit"], 2),
        "waste":   round(d["waste_cost"], 2),
    } for d in daily_list]

    period_revenue = sum(d["revenue"]    for d in daily_list)
    period_profit  = sum(d["net_profit"] for d in daily_list)
    period_waste   = sum(d["waste_cost"] for d in daily_list)
    profit_margin  = round(period_profit / period_revenue * 100, 1) if period_revenue else 0
    avg_daily      = round(period_profit / len(daily_list), 2) if daily_list else 0

    # Weekly or monthly breakdown depending on range
    if days_range <= 90:
        period_rows = conn.execute("""
            SELECT strftime('%Y-W%W', date) AS period,
                   MIN(substr(date,1,10))   AS period_start,
                   MAX(substr(date,1,10))   AS period_end,
                   SUM(revenue)             AS rev,
                   SUM(cogs)                AS cogs,
                   SUM(waste_cost)          AS waste,
                   SUM(net_profit)          AS profit
            FROM profit_summary
            WHERE substr(date,1,10) >= ? AND substr(date,1,10) <= ?
            GROUP BY period
            ORDER BY period ASC
        """, (start, end)).fetchall()
        breakdown_label = "Weekly"
        breakdown = [{
            "week":       f"{r['period_start'][5:]} – {r['period_end'][5:]}",
            "revenue":    round(float(r["rev"]),    2),
            "cogs":       round(float(r["cogs"]),   2),
            "waste":      round(float(r["waste"]),  2),
            "net_profit": round(float(r["profit"]), 2),
        } for r in period_rows if r["rev"]]
    else:
        period_rows = conn.execute("""
            SELECT substr(date,1,7) AS period,
                   SUM(revenue)     AS rev,
                   SUM(cogs)        AS cogs,
                   SUM(waste_cost)  AS waste,
                   SUM(net_profit)  AS profit
            FROM profit_summary
            WHERE substr(date,1,10) >= ? AND substr(date,1,10) <= ?
            GROUP BY period
            ORDER BY period ASC
        """, (start, end)).fetchall()
        breakdown_label = "Monthly"
        breakdown = [{
            "week":       r["period"],
            "revenue":    round(float(r["rev"]),    2),
            "cogs":       round(float(r["cogs"]),   2),
            "waste":      round(float(r["waste"]),  2),
            "net_profit": round(float(r["profit"]), 2),
        } for r in period_rows if r["rev"]]

    # Waste by dish
    waste_rows = conn.execute("""
        SELECT dish_name AS name,
               SUM(waste_units * unit_cost) AS waste_cost
        FROM dish_sales
        WHERE substr(date,1,10) >= ? AND substr(date,1,10) <= ?
        GROUP BY dish_name
        ORDER BY waste_cost DESC
    """, (start, end)).fetchall()

    # Revenue by category
    cat_rows = conn.execute("""
        SELECT dish_category AS category, SUM(revenue) AS revenue
        FROM dish_sales
        WHERE substr(date,1,10) >= ? AND substr(date,1,10) <= ?
        GROUP BY dish_category
        ORDER BY revenue DESC
    """, (start, end)).fetchall()

    # Top dishes by revenue (full 2025 test split — independent of date filter)
    top_dish_rows = conn.execute("""
        SELECT dish_name, dish_category,
               SUM(units_sold)   AS total_sold,
               SUM(revenue)      AS total_revenue,
               SUM(gross_profit) AS total_profit
        FROM dish_sales
        WHERE split = 'test'
        GROUP BY dish_name
        ORDER BY total_revenue DESC
        LIMIT 15
    """).fetchall()

    conn.close()
    return dict(
        period_revenue   = round(period_revenue, 2),
        period_profit    = round(period_profit,  2),
        period_waste     = round(period_waste,   2),
        profit_margin    = profit_margin,
        avg_daily_profit = avg_daily,
        daily            = chart_daily,
        weekly_breakdown = breakdown,
        breakdown_label  = breakdown_label,
        waste_by_product = [dict(r) for r in waste_rows],
        revenue_by_cat   = [dict(r) for r in cat_rows],
        top_dishes       = [dict(r) for r in top_dish_rows],
        min_date         = min_day,
        max_date         = max_day,
        current_start    = start,
        current_end      = end,
    )

def get_forecast_data() -> dict:
    """
    Builds the payload for the demand pages by calling the FastAPI forecast
    and metrics endpoints in parallel, then deriving a per-day surge flag
    and a confidence score from the raw predictions before grouping them
    by date for the chart templates.
    """

# --- Use ThreadPoolExecutor() to fetch endpoints in parallel, halving wait time on dashboard load -----
    with ThreadPoolExecutor() as ex:
        f_predictions = ex.submit(_fastapi_get, "/api/forecast/week", {"start_date": date.today().isoformat()})
        f_metrics = ex.submit(_fastapi_get, "/api/metrics")
    predictions = f_predictions.result() or []
    metrics = f_metrics.result()

    # Derive surge flag and confidence from raw predictions
    avg_pred = (
        sum(p["predicted_units"] for p in predictions) / len(predictions)
        if predictions else 0
    )
    surge_threshold = avg_pred * 1.3
    for p in predictions:
        p["surge_flag"] = 1 if p["predicted_units"] > surge_threshold else 0
        p["confidence"] = round(
            min(0.97, 0.70 + (p["predicted_units"] / (avg_pred * 2)) * 0.27), 2
        ) if avg_pred else 0.80

    # Group by date
    from collections import defaultdict
    by_date = defaultdict(list)
    for p in predictions:
        by_date[p["date"]].append(p)

    first_date = min(by_date.keys()) if by_date else None
    today_fc = by_date.get(first_date, [])

    surges_today = sum(1 for p in today_fc if p["surge_flag"])
    avg_conf = (
        sum(p["confidence"] for p in today_fc) / len(today_fc)
        if today_fc else 0.80
    )

    predictions_by_date = {}
    for d_str in sorted(by_date.keys()):
        formatted = datetime.strptime(d_str, "%Y-%m-%d").strftime("%a %d %b")
        predictions_by_date[formatted] = sorted(
            [
                {
                    "dish_name": p["dish_name"],
                    "predicted_units": round(p["predicted_units"]),
                    "confidence": round(p["confidence"] * 100),
                    "surge_flag": p["surge_flag"],
                }
                
                for p in by_date[d_str]
            ],
            key=lambda x: x["predicted_units"], reverse=True
        )

    # Week summary table
    week_list = []
    for d_str in sorted(by_date.keys()):
        day_preds = by_date[d_str]
        d = datetime.strptime(d_str, "%Y-%m-%d")
        week_list.append({
            "date": d.strftime("%a %d %b"),
            "total_qty": round(sum(p["predicted_units"] for p in day_preds), 0),
            "avg_confidence": round(
                sum(p["confidence"] for p in day_preds) / len(day_preds), 2
            ),
            "surge_count": sum(p["surge_flag"] for p in day_preds),
        })

    # MAE from /metrics (test split)
    # splits is a list[dict] from evaluate_all_splits, each entry has a 'label' key
    mae = 2.0
    if metrics and 'splits' in metrics:
        splits = metrics['splits']
        if isinstance(splits, list):
            test_split = next((s for s in splits if s.get('label') == 'test'), {})
            test_mae = test_split.get('mae')
        else:
            test_mae = splits.get('test', {}).get('mae')
        if test_mae:
            mae = test_mae

    # Trend series - historical actual sales per top dish (stays in SQLite)
    conn = get_db()
    trend_series = []
    for td in sorted(today_fc, key=lambda x: x["predicted_units"], reverse=True)[:4]:
        rows = conn.execute("""
                            SELECT SUM(units_sold) AS daily_total
                            FROM dish_sales
                            WHERE dish_id = ?
                            GROUP BY substr(date,1,10)
                            ORDER BY substr(date,1,10) DESC
                            LIMIT 7
                            """, (td["dish_id"],)).fetchall()
        trend_series.append({
            "name": td["dish_name"],
            "data": list(reversed([int(r[0]) for r in rows])),
        })
    conn.close()

    try:
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        last_trained = meta.get("trained_at", "Unknown")
    except (FileNotFoundError, json.JSONDecodeError):
        last_trained = "Unknown"
        print("Metadata file not found. Retrain model to generate.")

    return dict(
        model_accuracy = round(max(50, 100 - mae * 4), 1),
        surges_today = surges_today,
        items_tracked = len(today_fc),
        last_trained = last_trained,
        avg_confidence = round(avg_conf * 100, 1),
        predictions_by_date = predictions_by_date,
        today_forecasts = today_fc,
        week_forecast = week_list,
        trend_series = trend_series,
        today_label = date.today().strftime("%a %d %b"),
    )

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    data = get_dashboard_data()
    return render_template("index.html", **data, data_json=json.dumps(data))


@app.route("/inventory", methods=["GET"])
@login_required
def inventory():
    data = get_inventory_data()
    return render_template("inventory.html", **data, inv_json=json.dumps(data))


@app.route("/inventory/log", methods=["POST"])
@login_required
def inventory_log():
    ing_id   = request.form.get("product_id")
    txn_type = request.form.get("type")
    qty      = float(request.form.get("quantity", 0))
    note     = request.form.get("note", "")

    conn = get_db()
    ing = conn.execute(
        "SELECT ingredient_name, unit FROM current_inventory WHERE ingredient_id = ?",
        (ing_id,)
    ).fetchone()
    name = ing["ingredient_name"] if ing else "Unknown"
    unit = ing["unit"]            if ing else ""

    try:
        ip = request.headers.get("X-Forwarded-For", request.remote_addr) or "unknown"
        ip = ip.split(",")[0].strip()
    except RuntimeError:
        ip = "unknown"
    conn.execute(
        "INSERT INTO stock_transactions(ingredient_id,ingredient_name,type,quantity,unit,note,ip_address) "
        "VALUES (?,?,?,?,?,?,?)",
        (ing_id, name, txn_type, qty, unit, note, ip)
    )
    if txn_type == "IN":
        conn.execute(
            "UPDATE current_inventory SET quantity=quantity+?, updated_at=datetime('now') "
            "WHERE ingredient_id=?", (qty, ing_id)
        )
    elif txn_type in ("OUT", "WASTE"):
        conn.execute(
            "UPDATE current_inventory SET quantity=MAX(0,quantity-?), updated_at=datetime('now') "
            "WHERE ingredient_id=?", (qty, ing_id)
        )
    conn.commit()
    conn.close()
    _fastapi_post("/api/admin/refresh") # notify FastAPI of inventory change for data refresh
    type_labels = {"IN": "Restocked", "OUT": "Used", "WASTE": "Wasted"}
    event_map   = {"IN": "stock_in", "OUT": "stock_out", "WASTE": "stock_waste"}
    label = type_labels.get(txn_type, txn_type)
    log_activity(event_map.get(txn_type, "stock_move"),
                 f"{label} {qty:g} {unit} of {name}" + (f" — {note}" if note else ""))
    flash("Stock movement logged", "success")
    return redirect(url_for("inventory"))


@app.route("/inventory/add", methods=["POST"])
@login_required
def inventory_add():
    conn = get_db()
    max_id = conn.execute("SELECT MAX(ingredient_id) FROM ingredients_master").fetchone()[0] or 0
    new_id = max_id + 1
    name   = request.form["name"]
    unit   = request.form["unit"]
    cost   = float(request.form.get("cost_price", 0))
    min_s  = float(request.form.get("min_stock",  0))
    qty    = float(request.form.get("quantity",   0))

    conn.execute(
        "INSERT INTO ingredients_master(ingredient_id,ingredient_name,unit,unit_cost,reorder_point,supplier) "
        "VALUES (?,?,?,?,?,'Manual entry')",
        (new_id, name, unit, cost, min_s)
    )
    conn.execute(
        "INSERT INTO current_inventory(ingredient_id,ingredient_name,unit,quantity,min_stock,unit_cost) "
        "VALUES (?,?,?,?,?,?)",
        (new_id, name, unit, qty, min_s, cost)
    )
    conn.commit()
    conn.close()
    _fastapi_post("/api/admin/refresh") #  notify FastAPI of inventory change for data refresh
    log_activity("stock_new_item", f"Added new item: {name} ({qty:g} {unit} @ £{cost}/unit)")
    flash("Ingredient added", "success")
    return redirect(url_for("inventory"))


@app.route("/inventory/update/<int:ingredient_id>", methods=["POST"])
@login_required
def inventory_update(ingredient_id):
    name = request.form["name"]
    unit = request.form["unit"]
    cost = float(request.form.get("cost_price", 0))
    min_s = float(request.form.get("min_stock", 0))
    qty = float(request.form.get("quantity", 0))
    
    conn = get_db()
    conn.execute(
        "UPDATE current_inventory "
        "SET ingredient_name=?, unit=?, quantity=?, min_stock=?, unit_cost=?, updated_at=datetime('now') "
        "WHERE ingredient_id=?",
        (name, unit, qty, min_s, cost, ingredient_id)
    )
    conn.execute(
        "UPDATE ingredients_master "
        "SET ingredient_name=?, unit=?, unit_cost=?, reorder_point=? "
        "WHERE ingredient_id=?",
        (name, unit, cost, min_s, ingredient_id)
    )
    conn.commit()
    conn.close()
    _fastapi_post("/api/admin/refresh")
    log_activity("stock_edit", f"Updated ingredient #{ingredient_id}: {name}")
    flash("Ingredient updated.", "success")
    return redirect(url_for("inventory"))


@app.route("/inventory/delete/<int:ingredient_id>", methods=["POST"])
@login_required
def inventory_delete(ingredient_id):
    conn = get_db()
    row = conn.execute(
        "SELECT ingredient_name FROM current_inventory WHERE ingredient_id=?",
        (ingredient_id,)
    ).fetchone()
    name = row["ingredient_name"] if row else f"#{ingredient_id}"
    conn.execute("DELETE FROM current_inventory WHERE ingredient_id=?", (ingredient_id,))
    conn.execute("DELETE FROM ingredients_master WHERE ingredient_id=?", (ingredient_id,))
    conn.commit()
    conn.close()
    _fastapi_post("/api/admin/refresh")
    log_activity("stock_delete", f"Deleted ingredient: {name}")
    flash(f"'{name}' removed from inventory.", "success")
    return redirect(url_for("inventory"))

@app.route("/retrain", methods=["POST"])
@login_required
def retrain():
    ok = _fastapi_post("/api/admin/retrain")
    if ok:
        return app.response_class(
            json.dumps({"status": "ok", "message": "Retraining triggered"}),
            mimetype="application/json"
        )
        
    return app.response_class(
        json.dumps({"status": "error", "message": "Backend unreachable"}),
        mimetype="application/json",
        status=502
    )
    
    
@app.route("/retrain/status")
@login_required
def retrain_status():
    data = _fastapi_get("/api/admin/retrain/status") or {"is_retraining": False}
    return app.response_class(
        json.dumps(data),
        mimetype="application/json"
    )
    
    
@app.route("/inventory/transaction/delete/<int:txn_id>", methods=["POST"])
@login_required
def transaction_delete(txn_id):
    conn = get_db()
    txn = conn.execute(
        "SELECT ingredient_id, type, quantity FROM stock_transactions WHERE id=?",
        (txn_id,)
    ).fetchone()
    if txn:
        # Reverse the quantity effect on current_inventory
        if txn["type"] == "IN":
            conn.execute(
                "UPDATE current_inventory SET quantity=MAX(0, quantity-?), updated_at=datetime('now') "
                "WHERE ingredient_id=?", 
                (txn["quantity"], txn["ingredient_id"])
            )
        elif txn["type"] in ("OUT", "WASTE"):
            conn.execute(
                "UPDATE current_inventory SET quantity=quantity+?, updated_at=datetime('now') "
                "WHERE ingredient_id=?",
                (txn["quantity"], txn["ingredient_id"])
            )
            
        conn.execute("DELETE FROM stock_transactions WHERE id=?", (txn_id,))
        conn.commit()
    conn.close()
    _fastapi_post("/api/admin/refresh")
    log_activity("stock_txn_delete", f"Deleted and reversed transaction #{txn_id}")
    flash("Transaction removed and stock level reversed.", "success")
    return redirect(url_for("inventory"))


@app.route("/profits_losses")
@login_required
def profits_losses():
    from datetime import datetime as _dt
    preset = request.args.get("days")   # '7','30','90','180','365','all'
    start  = request.args.get("start") or None
    end    = request.args.get("end")   or None

    if preset:
        conn = get_db()
        max_day = conn.execute("SELECT MAX(substr(date,1,10)) FROM profit_summary").fetchone()[0]
        min_day = conn.execute("SELECT MIN(substr(date,1,10)) FROM profit_summary").fetchone()[0]
        conn.close()
        end = max_day
        if preset == "all":
            start = min_day
        else:
            start = str((_dt.strptime(max_day, "%Y-%m-%d") - timedelta(days=int(preset) - 1)).date())

    data = get_pl_data(start, end)
    data['active_preset'] = preset or ''
    return render_template("profits_losses.html", **data, pl_json=json.dumps(data))


@app.route("/demand")
@login_required
def demand():
    data = get_forecast_data()
    return render_template("demand.html", **data, fc_json=json.dumps(data))


@app.route("/demand/week")
@login_required
def demand_week():
    data = get_forecast_data()
    return render_template("demand_week.html", **data, fc_json=json.dumps(data))


@app.route("/demand/trends")
@login_required
def demand_trends():
    conn = get_db()

    # Bounds of available data
    bounds = conn.execute(
        "SELECT MIN(substr(date,1,10)), MAX(substr(date,1,10)) FROM dish_sales"
    ).fetchone()
    min_date = bounds[0] or "2023-01-01"
    max_date = bounds[1] or date.today().isoformat()

    # Defaults: last 7 days of data
    max_dt       = datetime.strptime(max_date, "%Y-%m-%d")
    default_end  = max_date
    default_start = (max_dt - timedelta(days=6)).strftime("%Y-%m-%d")

    start = request.args.get("start", default_start)
    end   = request.args.get("end",   default_end)

    # Clamp to data bounds
    start = max(start, min_date)
    end   = min(end,   max_date)

    # All dishes for the selected range
    dishes = conn.execute(
        "SELECT DISTINCT dish_id, dish_name FROM dish_sales ORDER BY dish_name"
    ).fetchall()

    trend_series = []
    for d in dishes:
        rows = conn.execute("""
            SELECT substr(date,1,10) AS day, SUM(units_sold) AS daily_total
            FROM dish_sales
            WHERE dish_id = ? AND substr(date,1,10) BETWEEN ? AND ?
            GROUP BY day ORDER BY day ASC
        """, (d["dish_id"], start, end)).fetchall()
        if rows:
            trend_series.append({
                "name":   d["dish_name"],
                "data":   [int(r["daily_total"]) for r in rows],
                "labels": [r["day"] for r in rows],
            })

    trend_series.sort(key=lambda x: sum(x["data"]), reverse=True)
    conn.close()

    return render_template(
        "demand_trends.html",
        trend_series=trend_series,
        fc_json=json.dumps({"trend_series": trend_series}),
        start=start, end=end,
        min_date=min_date, max_date=max_date,
        default_start=default_start, default_end=default_end,
    )


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        profile = session.get("user_profile") or {}
        profile.update({
            "first_name":    request.form.get("first_name",    profile.get("first_name", "")),
            "last_name":     request.form.get("last_name",     profile.get("last_name", "")),
            "email":         request.form.get("email",         profile.get("email", "")),
            "business_name": request.form.get("business_name", profile.get("business_name", "")),
            "industry":      request.form.get("industry",      profile.get("industry", "")),
            "team_size":     request.form.get("team_size",     profile.get("team_size", "")),
        })
        conn = get_db()
        conn.execute(
            "UPDATE users SET first_name=?, last_name=?, business_name=?, industry=?, team_size=? "
            "WHERE email=?",
            (profile["first_name"], profile["last_name"], profile["business_name"],
             profile["industry"], profile["team_size"], profile["email"])
        )
        conn.commit()
        conn.close()
        session["user_profile"] = profile
        log_activity("settings_update", "Updated business profile")
        flash("Account updated successfully.", "success")
        return redirect(url_for("settings"))
    profile = session.get("user_profile") or {}
    conn = get_db()
    logs = conn.execute(
        "SELECT event_type, description, ip_address, created_at "
        "FROM activity_log WHERE user_email=? ORDER BY created_at DESC LIMIT 40",
        (profile.get("email", ""),)
    ).fetchall()
    conn.close()
    return render_template("settings.html", user=profile, activity_log=[dict(r) for r in logs])


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if not verify_hcaptcha(request.form.get("h-captcha-response", "")):
            flash("Please complete the CAPTCHA.", "error")
            return render_template("login.html")
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        conn = get_db()
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()
        if row and check_password_hash(row["password_hash"], password):
            session["user_profile"] = {
                "email": row["email"], "first_name": row["first_name"],
                "last_name": row["last_name"], "business_name": row["business_name"],
                "industry": row["industry"], "team_size": row["team_size"],
            }
            log_activity("login", "Signed in", email=email)
            return redirect(url_for("index"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        if not verify_hcaptcha(request.form.get("h-captcha-response", "")):
            flash("Please complete the CAPTCHA.", "error")
            return render_template("signup.html")
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        conn = get_db()
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        pw_errors = validate_password(password)
        if pw_errors:
            conn.close()
            flash("Password must include: " + ", ".join(pw_errors) + ".", "error")
            return render_template("signup.html")
        if existing:
            conn.close()
            flash("An account with that email already exists.", "error")
            return render_template("signup.html")
        conn.execute(
            "INSERT INTO users (email, password_hash, first_name, last_name, business_name, industry, team_size) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                email,
                generate_password_hash(password),
                request.form.get("first_name", ""),
                request.form.get("last_name", ""),
                request.form.get("business_name", "My Business"),
                request.form.get("industry", "takeaway"),
                request.form.get("team_size", "2-5"),
            )
        )
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()
        session["user_profile"] = {
            "email": row["email"], "first_name": row["first_name"],
            "last_name": row["last_name"], "business_name": row["business_name"],
            "industry": row["industry"], "team_size": row["team_size"],
        }
        log_activity("signup", "Created account", email=email)
        flash("Account created — welcome!", "success")
        return redirect(url_for("index"))
    return render_template("signup.html")


@app.route("/about")
def about():
    if session.get("user_profile"):
        return redirect(url_for("index"))
    return render_template("landing.html")

@app.route("/terms")
def terms():
    return render_template("terms.html")

@app.route("/privacy")
def privacy():
    return render_template("privacy.html")

@app.route("/forecast-info")
@login_required
def forecast_info():
    return render_template("forecast_info.html")

@app.route("/logout", methods=["POST", "GET"])
def logout():
    session.clear()
    return redirect(url_for("about"))


# ─────────────────────────────────────────────────────────────────────────────
# JSON API ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/predictions")
def api_predictions():
    conn = get_db()
    rows = conn.execute(
        "SELECT prediction_date,dish_id,dish_name,predicted_units,confidence,surge_flag "
        "FROM demand_predictions ORDER BY prediction_date, dish_id"
    ).fetchall()
    conn.close()
    return app.response_class(
        json.dumps([dict(r) for r in rows], default=str),
        mimetype="application/json"
    )


@app.route("/api/order-plan")
def api_order_plan():
    conn = get_db()
    rows = conn.execute(
        "SELECT ingredient_id,ingredient_name,unit,forecast_demand,"
        "order_qty,critical_ratio,unit_cost,estimated_cost FROM order_plan ORDER BY ingredient_id"
    ).fetchall()
    conn.close()
    return app.response_class(
        json.dumps([dict(r) for r in rows], default=str),
        mimetype="application/json"
    )


@app.route("/api/metrics")
def api_metrics():
    conn = get_db()
    splits = {}
    for split in ("train", "validate", "test"):
        row = conn.execute("""
            SELECT AVG(ABS(CAST(units_sold AS REAL) - CAST(actual_order_qty AS REAL))) AS mae,
                   SQRT(AVG((CAST(units_sold AS REAL)-CAST(actual_order_qty AS REAL))*
                            (CAST(units_sold AS REAL)-CAST(actual_order_qty AS REAL)))) AS rmse
            FROM dish_sales WHERE split=?
        """, (split,)).fetchone()
        splits[split] = {
            "mae":  round(float(row["mae"]),  2) if row["mae"]  else None,
            "rmse": round(float(row["rmse"]), 2) if row["rmse"] else None,
        }
    per_dish = conn.execute("""
        SELECT dish_name,
               AVG(ABS(CAST(units_sold AS REAL)-CAST(actual_order_qty AS REAL))) AS mae
        FROM dish_sales WHERE split='test'
        GROUP BY dish_name ORDER BY mae
    """).fetchall()
    conn.close()
    return app.response_class(
        json.dumps({"splits": splits, "per_dish_mae": [dict(r) for r in per_dish]}, default=str),
        mimetype="application/json"
    )
    
    
@app.route("/api/training/metadata")
@login_required
def api_training_metadata():
    data = _fastapi_get("/api/training/metadata")
    return app.response_class(
        json.dumps(data or {}),
        mimetype="application/json"
    )

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    if not os.path.exists(DB_PATH) or os.path.getsize(DB_PATH) == 0:
        print(f"ERROR: '{DB_PATH}' not found or empty.")
        print("Run:  python seed_db.py first.")
    else:
        print(f"Dragon Stock running → http://localhost:4000")
        app.run(debug=True, port=4000)
