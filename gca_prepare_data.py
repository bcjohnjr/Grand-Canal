#!/usr/bin/env python3
"""gca_prepare_data.py - turns the files from gca_fetch_data.py into the model's inputs (run once after downloading).

Writes:
  gca_communities.csv          29 communes of CC Alsace Rhin Brisach: INSEE population, IT = 4.6 kW per resident,
                               facility MW, distance and return pipe to the Grand Canal d'Alsace
  gca_river_flow_rhine.csv     daily Rhine discharge at Breisach (Hub'Eau A040000101, observed 2024-2025) on 2010-2025,
                               other days filled from that record's day-of-year climatology (flag column)
  gca_river_temp_gca.csv       daily water temperature of the Grand Canal d'Alsace, 2010-2025, reconstructed from ERA5
                               air temperature (exponential smoothing) calibrated to EDF's monthly after-mixing
                               temperatures at Fessenheim (gca_edf_gca_temperature_monthly.csv)
  gca_grid_hourly.csv.gz       hourly French grid carbon intensity 2012-2025 (UTC): RTE direct (taux_co2) and life-cycle
                               (eCO2mix production mix x IPCC AR5 Annex III median life-cycle factors)
  gca_prepare_report.json      calibration and coverage diagnostics
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "gca_parameters.json").read_text())
IT_KW_PER_RESIDENT = P["gca"]["it_kw_per_resident"]["v"]
IT_SHARE = P["gca"]["it_share_of_facility"]["v"]
# Grand Canal d'Alsace centre line (lat, lon), Kembs to Marckolsheim, read from the IGN map (screening accuracy ~0.5 km)
CANAL = np.array([(47.64, 7.505), (47.79, 7.528), (47.86, 7.552), (47.903, 7.563), (47.96, 7.570), (48.02, 7.577), (48.17, 7.580)])
# IPCC AR5 WGIII Annex III (Schlomer et al. 2014) median life-cycle factors, g CO2e/kWh; oil: author assumption
LCA = {"nucleaire": 12, "gaz": 490, "charbon": 820, "fioul": 650, "eolien": 11, "solaire": 48, "hydraulique": 24, "bioenergies": 230}


def communes():
    c = pd.read_csv(HERE / "gca_communes.csv")
    lon_c = np.interp(c.lat, CANAL[:, 0], CANAL[:, 1])
    km = np.abs(lon_c - c.lon) * 111.32 * np.cos(np.radians(c.lat))
    cells = pd.read_csv(HERE / "gca_commune_era5_cells.csv").set_index("commune").era5_point
    it_mw = c.population * IT_KW_PER_RESIDENT / 1000
    out = pd.DataFrame(dict(community=c.commune, insee=c.insee, population=c.population, it_mw=it_mw.round(3),
                            facility_mw=(it_mw / IT_SHARE).round(3), surface_ha=c.surface_ha, lat=c.lat, lon=c.lon,
                            era5_point=c.commune.map(cells), receiving_water="Grand Canal d'Alsace (Rhine)",
                            km_to_receiving_water=km.round(2), return_pipe_km=np.maximum(km - 0.5, 0).round(2),
                            zone=np.where(km < 3, "Rhine bank", np.where(c.lat < 47.96, "Hardt plain", "Ried / Brisach"))))
    out.to_csv(HERE / "gca_communities.csv.new", index=False)
    return out


def days():
    return pd.date_range("2010-01-01", "2025-12-31", freq="D")


def river_flow():
    q = pd.read_csv(HERE / "gca_hubeau_q_A040000101.csv"); q["date"] = pd.to_datetime(q["date"])
    s = (q.set_index("date").q_l_per_s / 1000).groupby(level=0).mean()
    D = days(); obs = s.reindex(D)
    clim = s.groupby(s.index.dayofyear).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
    clim = pd.concat([clim.iloc[-15:], clim, clim.iloc[:15]]).rolling(31, center=True).mean().iloc[15:-15]; clim.index = range(1, 367)
    filled = obs.fillna(pd.Series(clim.reindex(D.dayofyear).to_numpy(), index=D))
    df = pd.DataFrame(dict(date=D, q_m3s=filled.round(1).to_numpy(), observed=obs.notna().astype(int).to_numpy()))
    df.to_csv(HERE / "gca_river_flow_rhine.csv", index=False)
    return dict(observed_days=int(obs.notna().sum()), first=str(s.index.min().date()), last=str(s.index.max().date()),
                observed_mean_m3s=float(s.mean()), observed_min_m3s=float(s.min()), filled_mean_m3s=float(filled.mean()))


def river_temp():
    e = pd.read_csv(HERE / "gca_era5_cell_47p75_7p50.csv.gz", usecols=["time_utc", "temperature_2m"])
    ta = e.set_index(pd.to_datetime(e.time_utc)).temperature_2m.resample("D").mean()
    m = pd.read_csv(HERE / "gca_edf_gca_temperature_monthly.csv"); m["month"] = pd.PeriodIndex(m["month"], freq="M")
    best = None
    for tau in range(3, 41):
        ema = ta.ewm(alpha=1 / tau).mean()
        x = ema.groupby(ema.index.to_period("M")).mean().reindex(m.month).to_numpy()
        A = np.c_[np.ones_like(x), x]; coef, *_ = np.linalg.lstsq(A, m.t_mean_c.to_numpy(), rcond=None)
        rmse = float(np.sqrt(np.mean((A @ coef - m.t_mean_c.to_numpy()) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, tau, coef)
    rmse, tau, (a, b) = best
    tw = np.maximum(a + b * ta.ewm(alpha=1 / tau).mean(), 2.0)
    # daily-maximum check against EDF's monthly maxima of daily means
    mx = tw.groupby(tw.index.to_period("M")).max().reindex(m.month).to_numpy()
    mn = tw.groupby(tw.index.to_period("M")).min().reindex(m.month).to_numpy()
    mm = tw.groupby(tw.index.to_period("M")).mean().reindex(m.month).to_numpy()
    df = pd.DataFrame(dict(date=tw.index.date, t_mean_c=tw.round(2).to_numpy()))
    df = df[(pd.to_datetime(df.date) >= "2010-01-01") & (pd.to_datetime(df.date) <= "2025-12-31")]
    df.to_csv(HERE / "gca_river_temp_gca.csv", index=False)
    comp = m.assign(model_mean=np.round(mm, 2), model_max=np.round(mx, 2), model_min=np.round(mn, 2))
    comp["month"] = comp["month"].astype(str); comp.to_csv(HERE / "gca_river_temp_calibration.csv", index=False)
    return dict(tau_days=tau, intercept_c=float(a), slope=float(b), rmse_monthly_mean_c=rmse, n_months=int(len(m)),
                annual_mean_c=float(tw["2010":"2025"].mean()), max_daily_c=float(tw["2010":"2025"].max()),
                days_ge_25c_per_year=float((tw["2010":"2025"] >= 25).sum() / 16), days_ge_28c_per_year=float((tw["2010":"2025"] >= 28).sum() / 16),
                max_bias_vs_edf_monthly_max_c=float(np.nanmax(np.abs(mx - m.t_max_c.to_numpy()))))


def grid():
    d = pd.read_csv(HERE / "gca_eco2mix_national_def.csv.gz")
    d["t"] = pd.to_datetime(d["date_heure"], utc=True)
    d = d.dropna(subset=["consommation"]).set_index("t").sort_index()
    cols = list(LCA)
    prod = d[cols].clip(lower=0)
    lca = (prod * pd.Series(LCA)).sum(axis=1) / prod.sum(axis=1)
    h = pd.DataFrame(dict(direct_g_per_kwh=d["taux_co2"], lca_g_per_kwh=lca)).resample("1h").mean().interpolate(limit=6)
    h = h["2012-01-01":"2025-12-31"]
    h.index = h.index.tz_convert(None); h.index.name = "time_utc"
    h.round(2).to_csv(HERE / "gca_grid_hourly.csv.gz", compression="gzip")
    y = h.groupby(h.index.year).mean()
    return dict(hours=int(len(h)), mean_direct=float(h.direct_g_per_kwh.mean()), mean_lca=float(h.lca_g_per_kwh.mean()),
                by_year_direct={int(k): round(v, 1) for k, v in y.direct_g_per_kwh.items()},
                by_year_lca={int(k): round(v, 1) for k, v in y.lca_g_per_kwh.items()})


if __name__ == "__main__":
    rep = dict(communes=None)
    c = communes(); rep["communes"] = dict(n=len(c), population=int(c.population.sum()), it_mw=float(c.it_mw.sum()), facility_mw=float(c.facility_mw.sum()))
    rep["river_flow"] = river_flow(); rep["river_temp"] = river_temp(); rep["grid"] = grid()
    (HERE / "gca_prepare_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
