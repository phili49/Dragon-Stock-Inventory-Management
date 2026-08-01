# Group 18 - AI-Powered Inventory Assistant for Small Food Businesses

**CM3202 Emerging Technologies Project**

**Theme:** Financial Technologies for Social Impact

**Emerging Technologies Used:** Machine Learning / NLP, Industry 5.0

---

## Overview

An application targeted at small-to-medium food-industry businesses (Chinese Takeaway for our test-case). Uses Machine Learning (XGBoost) to produce demand surge/fall forecasts for menu items, alongside the Newsvendor Model (industry-standard inventory model) and informs the user on how much stock to order. This reduces waste via optimised inventory management and promotes more ethical and sustainable business practices.

The system uses the Newsvendor model to optimise ordering by weighing overstock (waste) against understock (lost sales) costs.

---

## Tech Stack

| Layer         | Technology                        |
| ------------- | --------------------------------- |
| Frontend      | Flask with Jinja2 and JavaScript  |
| Backend       | Python, FastAPI                   |
| ML Model      | XGBoost, Optuna                   |
| Database      | SQLite (dev)                      |
| External APIs | Open-Meteo (weather forecast) |

---

## Project Structure

```
group_18_project/
│
├── backend/                    # Python backend API
│   ├── api/                    # API route handlers / endpoints & app initialisation
│   ├── models/                 # Helper modules for the ML pipeline
│   ├── data/                   # Data loading utilities & feature engineering module
│   ├── utils/                  # Utility modules for api calls & constant variables
│   └── tests/                  # unused
│
├── frontend/                   # Flask frontend
│   └── templates/              # jinja2 templates, complete with javascript and css 
│
├── ml/                         # unused
│   ├── models/                 # unused
│   ├── notebooks/              # unused
│   └── scripts/                # unused
│
├── data/                       # All data lives here
|   |-- ml_pipeline.py          # Redundant script, contains original draft pipeline before code refactoring
│   ├── raw/                    # unused
│   ├── processed/              # parquet cache file
│   └── synthetic/              # Generated synthetic training data
│       ├── generate_data.py    # Script to generate all synthetic datasets
│       ├── dish_sales.csv      # XGBoost training data
│       ├── ingredient_stock.csv# Newsvendor model + frontend
│       ├── recipes.csv         # Dish to ingredient mapping
│       └── ingredients_master.csv # Ingredient metadata
│
|-- seed_db.py                  # Script for generating and populating the inventory.db file
|-- inventory.db                # Locally stored SQLite Database file, contains all processed synthetic data, user accounts, session data
├── docs/                       # unused
├── scripts/                    # unused
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Setup

**1. Clone the repo or install zipped codebase**

```bash
git clone <GITLAB_URL>
cd group_18_project
```

**2. Install Python dependencies**

```bash
pip install -r requirements.txt
```

**3. Generate synthetic data (if not already in data/synthetic/)**

```bash
python data/synthetic/generate_data.py


```

**4. Run the backend in a dedicated terminal**

```bash
uvicorn backend.api.main:app --reload
```

**5. Run the frontend in a separate terminal**

```bash
python frontend/app.py
```

---

## Team Roles

| Role                   | Responsibility                                           | Files                             |
| ---------------------- | -------------------------------------------------------- | --------------------------------- |
| Data Generation        | Synthetic dataset with realistic demand patterns         | `data/synthetic/`                 |
| ML Engineer            | Train XGBoost model, feature engineering, evaluation     | `ml/`                             |
| Backend Developer      | API endpoints, weather API integration, Newsvendor logic | `backend/`                        |
| Frontend Developer 1   | Dashboard and demand visualisation pages                 | `frontend/`                       |
| Frontend Developer 2   | Inventory page, P&L page, report display                 | `frontend/`                       |
| NLP / Report Generator | Natural language report from ML predictions              | `backend/utils/` or `ml/scripts/` |

---

## Data Pipeline

```
Synthetic CSV -> Database generation + Population -> ML Model Training -> Saved Model (backend/models/.ubj)
                                                            |
                                                User requests prediction
                                                            |
                                    Backend fetches weather forecast (Open-Meteo API)
                                    Backend gathers known features (day, events, holidays, etc.)
                                                            |
                                        Feeds features into trained XGBoost model
                                                            |
                                        Model returns demand prediction per product
                                                            |
                                    Newsvendor model calculates optimal order quantity
                                                            |
                                    NLP layer generates natural language weekly report
                                                            |
                                    Frontend displays predictions, charts, report, P&L
```

---

## Key Features

- **Dashboard** - Dashboard containing Profits/Waste, Ingredient Stock levels, XGBoost Dish Demand forecast, Recent Stock Movements, Best-selling dishes and Revenue-by-category
- **Demand Forecast Page** - visualise predicted demand by product, day, week
- **Stock Inventory Page** - current stock levels, recommended orders, waste alerts
- **Profit and Loss Page** - revenue, costs, waste cost breakdown
- **Weekly Order Report** - NLP-generated plain English report containing next order suggestions (Newsvendor Model)
- **External Data Integration** - live weather forecast, sporting events calendar, bank holidays

---
```

**Rules:**

- Never push directly to `main`
- Merge to `dev` first, test, then merge `dev` -> `main`
- Write a short commit message explaining what you changed
