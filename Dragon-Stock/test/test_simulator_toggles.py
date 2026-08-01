"""
Scenario simulator diagnostic test (v2 - correct encoding).

Hits POST /api/forecast/scenario once per override and computes
per-dish weekly totals for baseline vs scenario.

Weather encoding (from sklearn LabelEncoder on training data):
    cloudy = 0
    cold   = 1
    rainy  = 2
    sunny  = 3

Usage:
    python test_simulator_toggles.py
    python test_simulator_toggles.py --url http://localhost:8000
    python test_simulator_toggles.py --save report.txt
"""

import argparse
import json
import sys
import urllib.request
import urllib.error
from collections import defaultdict


DEFAULT_URL = "http://localhost:8000"

# Every override we want to test, paired with the payload that triggers it.
# Weather codes use the REAL model encoding: cloudy=0, cold=1, rainy=2, sunny=3.
OVERRIDES = [
    # --- Weather family (using model encoding) ---
    ("weather=cloudy (0)",         {"weather_condition": 0, "is_raining": 0}),
    ("weather=cold (1)",           {"weather_condition": 1, "is_raining": 0}),
    ("weather=rainy (2)",          {"weather_condition": 2, "is_raining": 1}),
    ("weather=sunny (3)",          {"weather_condition": 3, "is_raining": 0}),

    # --- Is raining toggle alone ---
    ("is_raining=1",               {"is_raining": 1}),

    # --- Temperature ---
    ("temperature=0C",             {"temperature_celsius": 0}),
    ("temperature=5C",             {"temperature_celsius": 5}),
    ("temperature=25C",            {"temperature_celsius": 25}),
    ("temperature=30C",            {"temperature_celsius": 30}),

    # --- Sporting events ---
    ("is_six_nations=1",           {"is_six_nations": 1, "six_nations_weekend": 1, "is_sporting_event": 1}),
    ("is_cardiff_city_matchday=1", {"is_cardiff_city_matchday": 1, "is_sporting_event": 1}),

    # --- Calendar events ---
    ("is_school_holiday=1",        {"is_school_holiday": 1}),
    ("is_bank_holiday=1",          {"is_bank_holiday": 1}),
    ("is_payday_week=1",           {"is_payday_week": 1}),
    ("is_student_finance=1",       {"is_student_finance": 1}),

    # --- Promotions ---
    ("is_promotion=1, 10% off",    {"is_promotion": 1, "discount_percentage": 0.10}),
    ("is_promotion=1, 25% off",    {"is_promotion": 1, "discount_percentage": 0.25}),
    ("is_promotion=1, 50% off",    {"is_promotion": 1, "discount_percentage": 0.50}),
]


def post_scenario(url, overrides):
    """POST to /api/forecast/scenario, return parsed JSON response."""
    req = urllib.request.Request(
        f"{url}/api/forecast/scenario",
        data=json.dumps(overrides).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")[:300]
        return {"error": f"HTTP {e.code}: {body}"}
    except urllib.error.URLError as e:
        print(f"Connection failed: {e}", file=sys.stderr)
        print(f"Is FastAPI running on {url}?", file=sys.stderr)
        sys.exit(1)


def weekly_totals(predictions):
    """Collapse a list of per-day per-dish records into {dish_name: total_units}."""
    totals = defaultdict(int)
    for row in predictions:
        totals[row["dish_name"]] += row["predicted_units"]
    return dict(totals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL, help="FastAPI base URL")
    parser.add_argument("--save", help="Save full report to file")
    args = parser.parse_args()

    output_lines = []

    def emit(line=""):
        print(line)
        output_lines.append(line)

    emit("=" * 110)
    emit("SCENARIO SIMULATOR DIAGNOSTIC v2 (correct encoding)")
    emit(f"Target: {args.url}/api/forecast/scenario")
    emit("Weather encoding: cloudy=0, cold=1, rainy=2, sunny=3")
    emit("=" * 110)
    emit()

    # --- Get baseline (empty overrides) ---
    emit("Fetching baseline (empty overrides)...")
    baseline_resp = post_scenario(args.url, {})

    if "error" in baseline_resp:
        emit(f"ERROR on baseline: {baseline_resp['error']}")
        sys.exit(1)
    if "baseline" not in baseline_resp:
        emit(f"ERROR: response has no 'baseline' key. Keys: {list(baseline_resp.keys())}")
        sys.exit(1)

    baseline_totals = weekly_totals(baseline_resp["baseline"])
    dish_order = sorted(baseline_totals.keys())

    # Short labels for table
    short_labels = {
        "Sweet & Sour Chicken": "S&S",
        "Chicken Chow Mein":    "Chow",
        "Egg Fried Rice":       "EFR",
        "Chicken Curry":        "Curry",
        "Crispy Shredded Beef": "Beef",
        "Kung Po Chicken":      "Kung",
        "Spring Rolls":         "Sprng",
        "BBQ Spare Ribs":       "BBQ",
    }
    header_cells = "  ".join(f"{short_labels.get(d, d[:4]):>5s}" for d in dish_order)
    emit()
    emit(f"{'':<32s} {header_cells}  | TOTAL")
    emit("-" * 110)

    # Baseline row
    cells = "  ".join(f"{baseline_totals.get(d, 0):5d}" for d in dish_order)
    base_total = sum(baseline_totals.values())
    emit(f"{'BASELINE':<32s} {cells}  | {base_total:5d}")
    emit("-" * 110)

    # --- Test each override ---
    dead = []
    weak = []
    working = []
    errored = []

    for label, payload in OVERRIDES:
        resp = post_scenario(args.url, payload)
        if "error" in resp:
            emit(f"{label:<32s} ERROR: {resp['error'][:60]}")
            errored.append(label)
            continue

        scenario_totals = weekly_totals(resp["scenario"])
        deltas = {d: scenario_totals.get(d, 0) - baseline_totals.get(d, 0) for d in dish_order}
        total_delta = sum(deltas.values())

        # Verify backend echoed our overrides
        echo = resp.get("overrides_applied", {})
        missing_keys = [k for k in payload if k not in echo]
        flag = ""
        if missing_keys:
            flag = f"[!!backend ignored: {missing_keys}]"

        if total_delta == 0 and all(v == 0 for v in deltas.values()):
            flag = flag or "[DEAD]"
            dead.append(label)
        elif abs(total_delta) < 3:
            flag = flag or "[weak]"
            weak.append((label, total_delta))
        else:
            working.append((label, total_delta))

        cells = "  ".join(f"{deltas.get(d, 0):+5d}" for d in dish_order)
        emit(f"{label:<32s} {cells}  | {total_delta:+5d}  {flag}")

    emit("-" * 110)
    emit()
    emit("SUMMARY")
    emit("=" * 110)
    emit(f"Baseline weekly total: {base_total} units")
    emit()
    emit(f"DEAD toggles (no effect) — {len(dead)}:")
    for t in dead:
        emit(f"    - {t}")
    emit()
    emit(f"WEAK toggles (<3 unit delta) — {len(weak)}:")
    for t, d in weak:
        emit(f"    - {t}  (Δ={d:+d})")
    emit()
    emit(f"WORKING toggles — {len(working)}:")
    for t, d in sorted(working, key=lambda x: abs(x[1]), reverse=True):
        emit(f"    - {t}  (Δ={d:+d})")
    if errored:
        emit()
        emit(f"ERRORED — {len(errored)}:")
        for t in errored:
            emit(f"    - {t}")
    emit("=" * 110)

    if args.save:
        with open(args.save, "w") as f:
            f.write("\n".join(output_lines))
        print(f"\nReport saved to {args.save}")


if __name__ == "__main__":
    main()