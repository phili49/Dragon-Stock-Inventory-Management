"""
weather.py
Group 18 - CM3202 Emerging Technologies

Fetches real Cardiff weather forecasts from Open-Meteo.
Free, no API key needed.
"""

import urllib.request
import json
from datetime import date

# Cardiff coordinates
LAT = 51.4816
LON = -3.1791

def get_cardiff_forecast(dates: list[date]) -> dict[date, dict]:
    """
    Fetches daily weather forecast for Cardiff for the given dates.
    Returns dict keyed by date with temperature and rain data.
    Falls back to seasonal averages if the API call fails.
    """
    try:
        start = min(dates).isoformat()
        end   = max(dates).isoformat()

        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={LAT}&longitude={LON}"
            f"&daily=temperature_2m_max,precipitation_sum"
            f"&start_date={start}&end_date={end}"
            f"&timezone=Europe/London"
        )

        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode())["daily"]

        result = {}
        for i, date_str in enumerate(data["time"]):
            d            = date.fromisoformat(date_str)
            temp         = float(data["temperature_2m_max"][i])
            precip       = float(data["precipitation_sum"][i])
            is_raining   = int(precip > 1.0)

            if is_raining:
                condition = 2   # rainy
            elif temp > 20:
                condition = 3   # sunny
            elif temp < 8:
                condition = 1   # cold
            else:
                condition = 0   # cloudy

            result[d] = {
                "temperature_celsius": temp,
                "weather_condition":   condition,
                "is_raining":          is_raining,
            }

        return result

    except Exception:
        # fall back to seasonal averages if API fails
        return _seasonal_fallback(dates)


def _seasonal_fallback(dates: list[date]) -> dict[date, dict]:
    """Seasonal Cardiff averages as a fallback if Open-Meteo is unavailable."""
    base_temp = {
        12: 5, 1: 4, 2: 5, 3: 8, 4: 11, 5: 14,
        6: 17, 7: 19, 8: 19, 9: 16, 10: 12, 11: 8
    }
    result = {}
    for d in dates:
        temp = base_temp.get(d.month, 12)
        result[d] = {
            "temperature_celsius": temp,
            "weather_condition":   2,   # default rainy - Cardiff
            "is_raining":          1,
        }
    return result