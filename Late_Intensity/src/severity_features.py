"""Build point-in-time features for the delay severity notebook."""
import numpy as np
import pandas as pd


def historical_severity(rows, groups):
    """Summarize delay among late deliveries completed in the previous 30 days."""
    completed = rows.loc[rows["delay_minutes"].gt(0)].sort_values("delivery_datetime")
    result = pd.DataFrame(index=rows.index)
    for name in groups:
        history = completed.groupby(groups[name]).indices
        count = pd.Series(0, index=rows.index)
        average = pd.Series(np.nan, index=rows.index)
        for key, bookings in rows.groupby(groups[name]):
            if key not in history:
                continue
            past = completed.iloc[history[key]]
            times = past["delivery_datetime"].to_numpy(dtype="datetime64[ns]")
            booked = bookings["booking_datetime"].to_numpy(dtype="datetime64[ns]")
            start = times.searchsorted(booked - np.timedelta64(30, "D"))
            end = times.searchsorted(booked, side="left")
            cumulative = np.r_[0, past["delay_minutes"].to_numpy().cumsum()]
            n = end - start
            count.loc[bookings.index] = n
            average.loc[bookings.index] = np.divide(
                cumulative[end] - cumulative[start], n, out=np.full(len(n), np.nan), where=n > 0
            )
        result[f"{name}_prior_late_count"] = np.log1p(count)
        result[f"{name}_prior_mean_late_minutes"] = np.log1p(average)
    return result

