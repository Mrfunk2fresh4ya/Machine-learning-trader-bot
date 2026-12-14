"""CME Globex trading hours and US Eastern time, without a timezone database.

Globex (metals, FX, equity index, energy): Sunday 18:00 ET to Friday 17:00 ET, with a daily
maintenance break 17:00-18:00 ET. Exchange holidays are not modelled; the engine also
refuses to enter when the last quote is stale, which covers them.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd


def _nth_sunday(year: int, month: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    first_sunday = first + dt.timedelta(days=(6 - first.weekday()) % 7)
    return first_sunday + dt.timedelta(weeks=n - 1)


def eastern_offset_hours(utc: pd.Timestamp) -> int:
    """-4 during US daylight saving time (2nd Sunday March 07:00 UTC to 1st Sunday Nov 06:00 UTC), else -5."""
    y = utc.year
    start = pd.Timestamp(_nth_sunday(y, 3, 2)) + pd.Timedelta(hours=7)
    end = pd.Timestamp(_nth_sunday(y, 11, 1)) + pd.Timedelta(hours=6)
    return -4 if start <= utc < end else -5


def to_eastern(utc: pd.Timestamp) -> pd.Timestamp:
    return utc + pd.Timedelta(hours=eastern_offset_hours(utc))


def to_eastern_series(utc: pd.Series) -> pd.Series:
    years = utc.dt.year.unique()
    offset = pd.Series(-5, index=utc.index)
    for y in years:
        start = pd.Timestamp(_nth_sunday(int(y), 3, 2)) + pd.Timedelta(hours=7)
        end = pd.Timestamp(_nth_sunday(int(y), 11, 1)) + pd.Timedelta(hours=6)
        offset[(utc >= start) & (utc < end)] = -4
    return utc + pd.to_timedelta(offset, unit="h")


def globex_status(utc: pd.Timestamp) -> tuple:
    """(is_open, minutes until the next close or -1 if closed, minutes since the last open or -1)."""
    et = to_eastern(utc)
    wd, minutes = et.weekday(), et.hour * 60 + et.minute + et.second / 60
    open_m, close_m = 18 * 60, 17 * 60
    if wd == 5 or (wd == 4 and minutes >= close_m) or (wd == 6 and minutes < open_m):
        return False, -1.0, -1.0
    if close_m <= minutes < open_m:
        return False, -1.0, -1.0
    if minutes >= open_m:  # evening session: closes 17:00 tomorrow
        to_close = (24 * 60 - minutes) + close_m
        since_open = minutes - open_m
    else:
        to_close = close_m - minutes
        since_open = minutes + (24 * 60 - open_m)
    return True, float(to_close), float(since_open)


def is_friday_session(utc: pd.Timestamp) -> bool:
    """True during the session that ends at the weekend close (Thu 18:00 ET - Fri 17:00 ET)."""
    et = to_eastern(utc)
    m = et.hour * 60 + et.minute
    return (et.weekday() == 4 and m < 17 * 60) or (et.weekday() == 3 and m >= 18 * 60)


def entry_allowed(utc: pd.Timestamp, avoid_close_min: float, avoid_open_min: float) -> tuple:
    """Whether a new position may be opened now, and why not."""
    is_open, to_close, since_open = globex_status(utc)
    if not is_open:
        return False, "market closed"
    if to_close < avoid_close_min:
        return False, f"{to_close:.0f} min to the session close"
    if since_open < avoid_open_min:
        return False, f"{since_open:.0f} min after the session open"
    return True, ""


def time_features(close_time_utc: pd.Series) -> pd.DataFrame:
    """Cyclical time-of-day (Eastern, session-aligned) and day-of-week features."""
    et = to_eastern_series(close_time_utc)
    minute = et.dt.hour * 60 + et.dt.minute
    # Shift so the Globex open (18:00 ET) is 0: one smooth cycle per trading session.
    session_minute = (minute - 18 * 60) % (24 * 60)
    angle = 2 * np.pi * session_minute / (24 * 60)
    out = pd.DataFrame(index=close_time_utc.index)
    out["tod_sin"] = np.sin(angle)
    out["tod_cos"] = np.cos(angle)
    out["us_cash"] = ((minute >= 9 * 60 + 30) & (minute < 16 * 60)).astype(float)  # NY cash hours
    out["london"] = ((minute >= 3 * 60) & (minute < 11 * 60 + 30)).astype(float)  # London hours in ET
    out["dow"] = et.dt.weekday.astype(float) / 4.0
    return out
