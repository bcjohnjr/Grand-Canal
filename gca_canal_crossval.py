#!/usr/bin/env python3
"""gca_canal_crossval.py -- leave-one-month-out check of the canal temperature reconstruction (gca_prepare_data.river_temp)
and the reconstructed third-quarter maxima of 2018-2020.  Output: gca_canal_crossval.csv, gca_canal_q3_maxima.csv."""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent


def fit(ta, m):
    best = None
    for tau in range(3, 41):
        ema = ta.ewm(alpha=1 / tau).mean()
        x = ema.groupby(ema.index.to_period("M")).mean().reindex(m.month).to_numpy()
        A = np.c_[np.ones_like(x), x]; coef, *_ = np.linalg.lstsq(A, m.t_mean_c.to_numpy(), rcond=None)
        rmse = float(np.sqrt(np.mean((A @ coef - m.t_mean_c.to_numpy()) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, tau, coef)
    return best


if __name__ == "__main__":
    e = pd.read_csv(HERE / "gca_era5_cell_47p75_7p50.csv.gz", usecols=["time_utc", "temperature_2m"])
    ta = e.set_index(pd.to_datetime(e.time_utc)).temperature_2m.resample("D").mean()
    m = pd.read_csv(HERE / "gca_edf_gca_temperature_monthly.csv"); m["month"] = pd.PeriodIndex(m["month"], freq="M")
    rows = []
    for i in range(len(m)):
        tr = m.drop(index=m.index[i]); _, tau, (a, b) = fit(ta, tr)
        tw = a + b * ta.ewm(alpha=1 / tau).mean()
        pred = tw.groupby(tw.index.to_period("M")).mean().get(m.month.iloc[i])
        rows.append(dict(left_out=str(m.month.iloc[i]), tau=tau, a=round(a, 3), b=round(b, 3), edf_mean=m.t_mean_c.iloc[i],
                         predicted_mean=round(float(pred), 2), error_c=round(float(pred - m.t_mean_c.iloc[i]), 2)))
    cv = pd.DataFrame(rows); cv.to_csv(HERE / "gca_canal_crossval.csv", index=False)
    t = pd.read_csv(HERE / "gca_river_temp_gca.csv", parse_dates=["date"]).set_index("date").t_mean_c
    q3 = [dict(year=y, q3_max_daily_mean_c=float(t[f"{y}-07-01":f"{y}-09-30"].max()), date=str(t[f"{y}-07-01":f"{y}-09-30"].idxmax().date()))
          for y in (2018, 2019, 2020)]
    pd.DataFrame(q3).to_csv(HERE / "gca_canal_q3_maxima.csv", index=False)
    print(cv.to_string()); print(pd.DataFrame(q3).to_string())
    print("LOO RMSE", round(float(np.sqrt((cv.error_c ** 2).mean())), 2))
