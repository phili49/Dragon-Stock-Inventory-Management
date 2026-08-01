"""
calendar.py

Known future dates for Cardiff demand context.
Used by the forecaster to build accurate weekly context
without needing to hardcode assumptions in predictor.py.
"""

from datetime import date

# UK/Wales bank holidays
BANK_HOLIDAYS = {
    # 2026
    date(2026, 1, 1),
    date(2026, 4, 3),   # Good Friday
    date(2026, 4, 6),   # Easter Monday
    date(2026, 5, 4),   # Early May bank holiday
    date(2026, 5, 25),  # Spring bank holiday
    date(2026, 8, 31),  # Summer bank holiday
    date(2026, 12, 25), # Christmas Day
    date(2026, 12, 26), # Boxing Day
}

# Cardiff school holidays 2026 
_SCHOOL_HOLIDAY_RANGES = [
    (date(2026, 1, 1),  date(2026, 1, 4)),   # Christmas carry-over
    (date(2026, 2, 23), date(2026, 2, 27)),  # Spring half term
    (date(2026, 4, 4),  date(2026, 4, 19)),  # Easter
    (date(2026, 5, 25), date(2026, 5, 29)),  # Summer half term
    (date(2026, 7, 21), date(2026, 9, 1)),   # Summer holiday
    (date(2026, 10, 26), date(2026, 10, 30)),# Autumn half term
    (date(2026, 12, 19), date(2027, 1, 3)),  # Christmas
]

from datetime import timedelta

SCHOOL_HOLIDAYS = set()
for _start, _end in _SCHOOL_HOLIDAY_RANGES:
    _d = _start
    while _d <= _end:
        SCHOOL_HOLIDAYS.add(_d)
        _d += timedelta(days=1)

# Six Nations 2026 match days
SIX_NATIONS_DATES = {
    date(2026, 2, 7),  date(2026, 2, 8),
    date(2026, 2, 14), date(2026, 2, 15),
    date(2026, 2, 28), date(2026, 3, 1),
    date(2026, 3, 14), date(2026, 3, 15),
    date(2026, 3, 21),
}


def is_bank_holiday(d: date) -> bool:
    """True if ``d`` is a UK/Wales bank holiday in the ``BANK_HOLIDAYS`` set."""
    return d in BANK_HOLIDAYS


def is_school_holiday(d: date) -> bool:
    """True if ``d`` falls inside any Cardiff school holiday range."""
    return d in SCHOOL_HOLIDAYS


def is_six_nations(d: date) -> bool:
    """True if ``d`` is one of the Six Nations match days in ``SIX_NATIONS_DATES``."""
    return d in SIX_NATIONS_DATES


def is_payday_week(d: date) -> bool:
    """
    True if ``d`` sits inside a payday window.

    Covers the first three days of the month, and the last Friday of a month
    (identified by checking whether the following Friday rolls into the next
    month), which approximates the usual UK end-of-month salary payment.
    """
    if d.day <= 3:
        return True
    if d.weekday() == 4:
        from datetime import timedelta
        next_friday = d + timedelta(days=7)
        if next_friday.month != d.month:
            return True
    return False


def is_student_finance(d: date) -> bool:
    """
    True if ``d`` falls in a Student Finance instalment window.

    Three annual windows (October, January, April), each spanning the first
    fortnight of the month. Captures the demand bump Cardiff sees when
    student loan instalments land.
    """
    if d.month == 10 and 1 <= d.day <= 14:
        return True
    if d.month == 1 and 1 <= d.day <= 14:
        return True
    if d.month == 4 and 1 <= d.day <= 14:
        return True
    return False