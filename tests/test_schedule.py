"""Unit tests for the IST schedule evaluator and boundary transitions."""

from datetime import datetime
from zoneinfo import ZoneInfo

from app.schedule import evaluate_schedule

IST = ZoneInfo("Asia/Kolkata")


def test_sleep_hours_late_night():
    dt = datetime(2026, 12, 4, 23, 30, tzinfo=IST)  # Friday 11:30 PM
    ctx = evaluate_schedule(dt)
    assert ctx.state == "sleep"
    assert ctx.is_available is False


def test_sleep_hours_early_morning():
    dt = datetime(2026, 12, 4, 6, 45, tzinfo=IST)  # Friday 6:45 AM
    ctx = evaluate_schedule(dt)
    assert ctx.state == "sleep"


def test_office_hours_weekday():
    dt = datetime(2026, 12, 4, 10, 15, tzinfo=IST)  # Friday 10:15 AM
    ctx = evaluate_schedule(dt)
    assert ctx.state == "office"
    assert ctx.is_office_day is True


def test_evening_commute_on_office_day():
    dt = datetime(2026, 12, 4, 18, 20, tzinfo=IST)  # Friday 6:20 PM
    ctx = evaluate_schedule(dt)
    assert ctx.state == "evening_commute"


def test_odd_week_saturday_is_holiday():
    # 2026-12-05 is Saturday in ISO week 49 (odd)
    dt = datetime(2026, 12, 5, 11, 0, tzinfo=IST)
    ctx = evaluate_schedule(dt)
    assert ctx.iso_week % 2 == 1
    assert ctx.week_parity == "odd"
    assert ctx.is_odd_week_saturday_holiday is True
    assert ctx.is_office_day is False
    assert ctx.state == "odd_saturday_holiday"


def test_even_week_saturday_is_office_day():
    # 2026-12-12 is Saturday in ISO week 50 (even)
    dt = datetime(2026, 12, 12, 11, 0, tzinfo=IST)
    ctx = evaluate_schedule(dt)
    assert ctx.iso_week % 2 == 0
    assert ctx.week_parity == "even"
    assert ctx.is_odd_week_saturday_holiday is False
    assert ctx.is_office_day is True
    assert ctx.state == "office"


def test_sunday_state():
    dt = datetime(2026, 12, 6, 14, 0, tzinfo=IST)  # Sunday 2:00 PM
    ctx = evaluate_schedule(dt)
    assert ctx.state == "sunday"
    assert ctx.is_office_day is False


def test_other_hours_morning_before_office():
    dt = datetime(2026, 12, 4, 8, 0, tzinfo=IST)  # Friday 8:00 AM
    ctx = evaluate_schedule(dt)
    assert ctx.state == "other"


def test_boundary_sleep_to_other():
    assert evaluate_schedule(datetime(2026, 12, 4, 6, 59, tzinfo=IST)).state == "sleep"
    assert evaluate_schedule(datetime(2026, 12, 4, 7, 0, tzinfo=IST)).state == "other"


def test_boundary_other_to_office():
    assert evaluate_schedule(datetime(2026, 12, 4, 8, 59, tzinfo=IST)).state == "other"
    assert evaluate_schedule(datetime(2026, 12, 4, 9, 0, tzinfo=IST)).state == "office"


def test_boundary_office_to_commute():
    assert evaluate_schedule(datetime(2026, 12, 4, 17, 59, tzinfo=IST)).state == "office"
    assert evaluate_schedule(datetime(2026, 12, 4, 18, 0, tzinfo=IST)).state == "evening_commute"


def test_boundary_commute_to_other():
    assert evaluate_schedule(datetime(2026, 12, 4, 18, 59, tzinfo=IST)).state == "evening_commute"
    assert evaluate_schedule(datetime(2026, 12, 4, 19, 0, tzinfo=IST)).state == "other"


def test_boundary_other_to_sleep():
    assert evaluate_schedule(datetime(2026, 12, 4, 22, 59, tzinfo=IST)).state == "other"
    assert evaluate_schedule(datetime(2026, 12, 4, 23, 0, tzinfo=IST)).state == "sleep"
