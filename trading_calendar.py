"""Lịch giao dịch tương lai của HOSE/HNX: bỏ thứ Bảy, Chủ nhật và ngày lễ Việt Nam.

Ngày lễ lấy từ thư viện `holidays` (gồm Tết Âm lịch, Giỗ Tổ, nghỉ bù), đã đối
chiếu khớp với các phiên sàn nghỉ trong năm 2026. Sàn đôi khi công bố lịch nghỉ
riêng, nên ngày tương lai chỉ là dự kiến.
"""
import holidays
import pandas as pd


def future_sessions(last_date, calendar_days):
    """Các phiên giao dịch trong (last_date, last_date + calendar_days]."""
    last = pd.Timestamp(last_date).normalize()
    days = pd.date_range(last + pd.Timedelta(days=1), last + pd.Timedelta(days=calendar_days))
    off = holidays.Vietnam(years=sorted({last.year, days[-1].year}))
    return pd.DatetimeIndex([d for d in days if d.weekday() < 5 and d.date() not in off])
