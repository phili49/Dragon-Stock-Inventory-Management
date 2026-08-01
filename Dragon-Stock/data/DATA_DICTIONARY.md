# Data Dictionary - Synthetic Sales Dataset

This document explains every column in `dish_sales.csv`. The ML team should use this to understand what features are available for training.

## Date/Time Features

| Column            | Type       | Description                       |
| ----------------- | ---------- | --------------------------------- |
| `date`            | date       | Calendar date, e.g. 2023-03-15    |
| `day_of_week`     | string     | Name of the day, e.g. Friday      |
| `day_of_week_num` | int (0-6)  | Monday=0, Sunday=6                |
| `is_weekend`      | bool       | Saturday or Sunday                |
| `month`           | int (1-12) | Month number                      |
| `month_name`      | string     | Month name, e.g. March            |
| `season`          | string     | spring / summer / autumn / winter |
| `week_of_year`    | int (1-52) | ISO week number                   |

---

## Product

| Column          | Type   | Description                              |
| --------------- | ------ | ---------------------------------------- |
| `dish_name`     | string | Name of the dish, e.g. Chicken Chow Mein |
| `dish_category` | string | main / side / starter                    |

## Sales

| Column          | Type | Description                                                     |
| --------------- | ---- | --------------------------------------------------------------- |
| `portions_sold` | int  | Portions sold that day. **This is what the ML model predicts.** |

## Pricing

| Column                | Type  | Description                                                                    |
| --------------------- | ----- | ------------------------------------------------------------------------------ |
| `unit_price`          | float | Selling price per portion in £, e.g. 6.60                                      |
| `unit_cost`           | float | Derived cost price per portion in £, calculated from recipe x ingredient costs |
| `is_promotion`        | bool  | Was the dish on promotion that day                                             |
| `discount_percentage` | int   | Discount applied, 0 if no promo, e.g. 15                                       |

## Financials (derived)

| Column          | Type  | Description                                                |
| --------------- | ----- | ---------------------------------------------------------- |
| `revenue`       | float | Income from sales in £ = portions_sold x effective_price   |
| `cost_of_goods` | float | Cost of ingredients used in £ = portions_sold x unit_cost  |
| `gross_profit`  | float | Revenue minus cost of goods in £ = revenue - cost_of_goods |

## Weather

| Column                | Type   | Description                                                |
| --------------------- | ------ | ---------------------------------------------------------- |
| `temperature_celsius` | float  | Daily average temp in degrees C, based on Cardiff averages |
| `is_raining`          | bool   | Was it raining. Higher probability in winter               |
| `weather_condition`   | string | sunny / cloudy / rainy / overcast                          |

## External Factors

| Column               | Type   | Description                                                                |
| -------------------- | ------ | -------------------------------------------------------------------------- |
| `is_bank_holiday`    | bool   | UK/Wales bank holiday                                                      |
| `is_school_holiday`  | bool   | Welsh school holidays (half terms, Easter, summer, Christmas)              |
| `is_payday_week`     | bool   | End of month pay period (days 25-31 and 1-3 of next month)                 |
| `is_student_finance` | bool   | Student loan payment week (early October and early January)                |
| `sporting_event`     | string | Type of event or "none", e.g. six_nations / cardiff_city / rugby_world_cup |
| `is_sporting_event`  | bool   | Whether any sporting event is on that day                                  |

## Key Patterns in the Data

The ML model should be able to pick up these correlations:

- Friday/Saturday demand is 1.4-1.5x the weekday average
- Six Nations days are the biggest spike (~1.8x)
- Winter demand is higher than summer (comfort food)
- Rain increases demand ~20% (people order in)
- January has a post-Christmas slump (~15% drop)
- Payday and student finance weeks see a ~10-12% uplift
- Cold weather increases demand for curry and hot dishes
- Hot weather decreases heavy mains

## For the ML Team

**Target variable:** `portions_sold`

**Suggested features for XGBoost:**

- `day_of_week_num`, `is_weekend`, `month`, `week_of_year`
- `temperature_celsius`, `is_raining`
- `is_bank_holiday`, `is_school_holiday`, `is_payday_week`, `is_student_finance`
- `is_sporting_event`, `sporting_event` (one-hot encode this)
- `is_promotion`, `discount_percentage`
- Lag features: `portions_sold` yesterday, 7-day rolling average, same day last week
- Product encoding: one-hot or label encode `dish_name`

**Train/validation/test split:**

| Split      | Year | Purpose                                         |
| ---------- | ---- | ----------------------------------------------- |
| Train      | 2023 | Model learns from this                          |
| Validation | 2024 | Model tunes itself, avoids overfitting          |
| Test       | 2025 | Final evaluation, never touched during training |

**Total dataset:** 3 years x 365 days x 8 dishes = **8,760 rows**
