#!/usr/bin/env python3
"""gca_validation.py -- observational checks on the Grand Canal d'Alsace model's weather and river inputs.

1. Wind and solar timing: the calibrated ERA5 wind fleet and the modelled PV profile against RTE eCO2mix Grand Est
   regional wind and solar output (hourly, UTC). Installed capacity is approximated by a rolling 30-day 99.5th
   percentile of output, as in gca_model._rte_cf. Correlations are reported hourly, daily, monthly, by hour of day and
   by month of year, together with calm statistics (CF < 0.05).
2. Canal temperature: the reconstructed daily after-mixing temperature of the Grand Canal d'Alsace
   (T_w = a + b * EMA_tau(T_air), gca_prepare_data.py) against EDF Fessenheim monthly environmental reports
   (monthly mean, minimum and maximum after mixing). Days at or above 25 C and 28 C are counted.
3. Consequence: supply-portfolio cost and carbon for every wind case the model re-optimised (gca_results.json).

Inputs (repository root): gca_era5_*.csv.gz, gca_wind_sites.csv, gca_communities.csv, gca_eco2mix_grand_est_*.csv.gz,
gca_river_temp_gca.csv, gca_river_temp_calibration.csv, gca_results.json (run gca_model.py first).
Outputs: gca_validation_wind.csv, gca_validation_solar.csv, gca_validation_monthly.csv, gca_validation_diurnal.csv,
gca_validation_river.csv, gca_validation_wind_cases.csv, FigS_validation.png.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CALM = 0.05


def model_profiles():
    import gca_model as M
    P = M.load_params(); nodes = M.load_nodes(); sites = pd.read_csv(HERE / "gca_wind_sites.csv"); y0, y1 = P["years"]
    wx, missing = M.load_weather(nodes, sites, y0, y1)
    if wx is None:
        raise SystemExit(f"ERA5 files missing: {missing[:5]}")
    beta = json.loads((HERE / "gca_results.json").read_text())["wind_calibration"]["speed_scale"]
    weights = sites.set_index("wind_site").max_gw / sites.max_gw.sum()
    wcf = sum(M.wind_cf_from_era5(wx["wind"][s], losses=P["gca.wind_losses"], beta=beta) * weights[s] for s in sites.wind_site)
    pw = (nodes.facility_mw / nodes.facility_mw.sum()).to_numpy()
    pcf = sum(M.pv_cf_from_era5(wx["nodes"][c], P["gca.pv_dc_ac_derate"], P["gca.pv_temp_coeff_per_c"]) * w for c, w in zip(nodes.community, pw))
    t = pd.DatetimeIndex(wx["time"])
    w = pd.Series(np.asarray(wcf, float), index=t); p = pd.Series(np.asarray(pcf, float), index=t)
    return w[~w.index.duplicated()], p[~p.index.duplicated()], beta, M


def calm_runs(x):
    lo = (x < CALM).astype(int); g = (lo.diff() != 0).cumsum()
    r = lo.groupby(g).agg(["first", "size"])
    return r.loc[r["first"] == 1, "size"]


def compare(mod, obs, label):
    j = pd.concat([mod.rename("model"), obs.rename("rte")], axis=1, join="inner").dropna()
    loc = j.copy(); loc.index = loc.index + pd.Timedelta(hours=1)          # CET hour of day
    m = dict(series=label, hours=len(j), first=str(j.index.min()), last=str(j.index.max()),
             r_hourly=j.corr().iloc[0, 1], r_daily=j.resample("D").mean().corr().iloc[0, 1],
             r_monthly=j.resample("ME").mean().corr().iloc[0, 1],
             r_diurnal=loc.groupby(loc.index.hour).mean().corr().iloc[0, 1],
             r_month_of_year=j.groupby(j.index.month).mean().corr().iloc[0, 1],
             mean_cf_model=j.model.mean(), mean_cf_rte_proxy=j.rte.mean())
    return m, j, loc


def wind_solar():
    w, p, beta, M = model_profiles()
    ow, op = M._rte_cf("eolien"), M._rte_cf("solaire")
    if ow is None or op is None:
        raise SystemExit("RTE Grand Est files missing (gca_eco2mix_grand_est_*.csv.gz)")
    mw, jw, lw = compare(w, ow, "wind"); ms, js, ls = compare(p, op, "solar")
    rM, rR = calm_runs(jw.model), calm_runs(jw.rte)
    mw.update(speed_scale=beta, calm_share_model=(jw.model < CALM).mean(), calm_share_rte=(jw.rte < CALM).mean(),
              longest_calm_h_model=int(rM.max()), longest_calm_h_rte=int(rR.max()),
              share_hours_in_calms_ge24h_model=rM[rM >= 24].sum() / len(jw), share_hours_in_calms_ge24h_rte=rR[rR >= 24].sum() / len(jw),
              ramp_p99_model=jw.model.diff().abs().quantile(0.99), ramp_p99_rte=jw.rte.diff().abs().quantile(0.99))
    pd.DataFrame([dict(metric=k, value=v) for k, v in mw.items()]).to_csv(HERE / "gca_validation_wind.csv", index=False)
    pd.DataFrame([dict(metric=k, value=v) for k, v in ms.items()]).to_csv(HERE / "gca_validation_solar.csv", index=False)
    mo = pd.concat([jw.groupby(jw.index.month).mean().add_prefix("wind_"), js.groupby(js.index.month).mean().add_prefix("solar_")], axis=1)
    mo.rename_axis("month").to_csv(HERE / "gca_validation_monthly.csv")
    di = pd.concat([lw.groupby(lw.index.hour).mean().add_prefix("wind_"), ls.groupby(ls.index.hour).mean().add_prefix("solar_")], axis=1)
    di.rename_axis("hour_cet").to_csv(HERE / "gca_validation_diurnal.csv")
    return mw, ms, jw, mo, di, rM, rR


def river():
    c = pd.read_csv(HERE / "gca_river_temp_calibration.csv")
    d = pd.read_csv(HERE / "gca_river_temp_gca.csv", parse_dates=["date"]).set_index("date")["t_mean_c"]
    c["err_mean_c"] = c.model_mean - c.t_mean_c
    c["err_max_c"] = c.model_max - c.t_max_c
    c["err_min_c"] = c.model_min - c.t_min_c
    yrs = d.index.year.nunique()
    summ = dict(months=len(c), rmse_mean_c=float(np.sqrt((c.err_mean_c ** 2).mean())), bias_mean_c=float(c.err_mean_c.mean()),
                max_abs_err_max_c=float(c.err_max_c.abs().max()), model_annual_mean_c=float(d.mean()), model_max_daily_c=float(d.max()),
                days_ge_25c_per_year=float((d >= 25).sum() / yrs), days_ge_28c_total=int((d >= 28).sum()),
                headroom_to_28c_at_max_c=float(28 - d.max()), years=yrs)
    c.to_csv(HERE / "gca_validation_river.csv", index=False)
    return c, summ, d


def wind_cases():
    r = json.loads((HERE / "gca_results.json").read_text())
    lw = r["gca_low_wind_reoptimised"]; c0 = lw["central_annual_cost_usd"]; d0 = r["gca_dispatch"]
    rows = [dict(case=f"ERA5 calibrated to {100*r['wind_calibration']['target_cf']:.0f}% CF (central)", wind_gw=d0["wind_gw"], pv_gw=d0["pv_gw"],
                 battery_gwh=d0["battery_gwh"], annual_cost_musd=c0 / 1e6, cost_change_pct=0.0, carbon_mt=d0["carbon_total_mt"], feasible=True),
            dict(case=f"ERA5 calibrated to {100*r['wind_calibration']['low_target_cf']:.0f}% CF", wind_gw=lw["wind_gw"], pv_gw=lw["pv_gw"],
                 battery_gwh=lw["battery_gwh"], annual_cost_musd=(lw["annual_cost_usd"] or np.nan) / 1e6,
                 cost_change_pct=100 * ((lw["annual_cost_usd"] or np.nan) / c0 - 1), carbon_mt=lw["carbon_total_mt"], feasible=lw["feasible"])]
    for k, v in r.get("wind_profiles", {}).items():
        rows.append(dict(case=k, wind_gw=v["wind_gw"], pv_gw=v["pv_gw"], battery_gwh=v["battery_gwh"],
                         annual_cost_musd=(v["annual_cost_usd"] or np.nan) / 1e6, cost_change_pct=100 * ((v["annual_cost_usd"] or np.nan) / c0 - 1),
                         carbon_mt=v["carbon_mt"], feasible=v["feasible"]))
    out = pd.DataFrame(rows); out.to_csv(HERE / "gca_validation_wind_cases.csv", index=False)
    return out


def figure(mo, di, rM, rR, nh, c, d):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlelocation": "left", "savefig.dpi": 400})
    C = ["#1f5aa6", "#b3591d"]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2))
    a = ax[0, 0]
    a.plot(mo.index, mo.wind_model, "-o", color=C[0], ms=3, label="Wind, ERA5 model fleet")
    a.plot(mo.index, mo.wind_rte, "--s", color=C[1], ms=3, label="Wind, RTE Grand Est")
    a.plot(mo.index, mo.solar_model, "-^", color=C[0], ms=3, alpha=0.6, label="Solar, model")
    a.plot(mo.index, mo.solar_rte, "--v", color=C[1], ms=3, alpha=0.6, label="Solar, RTE Grand Est")
    a.set_xticks(range(1, 13)); a.set_xticklabels(list("JFMAMJJASOND")); a.set_ylabel("Capacity factor")
    a.set_title("Seasonal cycle"); a.set_ylim(0, 0.55); a.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    a = ax[0, 1]
    a.plot(di.index, di.wind_model, "-", color=C[0]); a.plot(di.index, di.wind_rte, "--", color=C[1])
    a.plot(di.index, di.solar_model, "-", color=C[0], alpha=0.6); a.plot(di.index, di.solar_rte, "--", color=C[1], alpha=0.6)
    a.set_xticks([0, 6, 12, 18, 23]); a.set_xlabel("Hour of day (CET)"); a.set_ylabel("Capacity factor"); a.set_title("Diurnal shape"); a.set_ylim(0, 0.75)
    a = ax[1, 0]
    for r, col, ls in ((rM, C[0], "-"), (rR, C[1], "--")):
        L = np.arange(1, int(r.max()) + 1); a.plot(L, [r[r >= x].sum() / nh for x in L], ls, color=col)
    a.set_yscale("log"); a.set_ylim(5e-4, 0.6); a.set_xlim(0, max(int(rM.max()), int(rR.max())) + 10)
    a.set_xlabel("Wind calm length (h, CF < 0.05)"); a.set_ylabel("Share of hours in calms\nat least this long"); a.set_title("Wind lulls")
    a = ax[1, 1]
    dd = d[d.index >= "2024-01-01"]
    a.plot(dd.index, dd.values, "-", color="#4d4d4d", lw=0.8, label="Reconstructed daily mean")
    mid = pd.to_datetime(c.month) + pd.Timedelta(days=14)
    a.errorbar(mid, c.t_mean_c, yerr=[c.t_mean_c - c.t_min_c, c.t_max_c - c.t_mean_c], fmt="o", color=C[1], ms=3, capsize=2,
               label="EDF monthly mean (range)")
    a.axhline(28, color="#888888", lw=0.8, ls=":", label="ASN limit, 28 °C")
    a.set_ylim(0, 31); a.set_ylabel("Canal temperature after mixing (°C)"); a.set_title("Grand Canal d'Alsace temperature")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1)
    a.tick_params(axis="x", rotation=30)
    for k, l in zip(ax.flat, "abcd"):
        k.text(-0.24, 1.04, l, transform=k.transAxes, fontweight="bold", fontsize=10, va="bottom")
    fig.tight_layout(h_pad=2.2); fig.savefig(HERE / "FigS_validation.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    mw, ms, jw, mo, di, rM, rR = wind_solar()
    for m in (mw, ms):
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    c, summ, d = river(); print(summ)
    print(wind_cases().round(3).to_string())
    figure(mo, di, rM, rR, len(jw), c, d)
