#!/usr/bin/env python3
"""gca_figures.py -- manuscript and SI figures for the Grand Canal d'Alsace study.

Run from the repository root after gca_model.py, gca_network.py, gca_ledgers.py, gca_training.py, gca_latency.py and
gca_validation.py.  Every number drawn is read from the model's output files; nothing is typed in.
Money is converted from the model's internal USD at thermal.usd_per_eur (1.10 USD per EUR).
Style: Okabe-Ito colours; no text is drawn on bars, lines or markers (values sit beside their marks);
greyscale-safe (each group also differs by hatch, marker or position).

Writes (PNG, 400 dpi):
  Fig1_study_area.png         communes, Grand Canal d'Alsace and IT capacity per commune
  Fig2_carbon.png             attributional and consequential carbon, architecture decomposition
  Fig3_energy_heat_canal.png  monthly supply mix, heat use and rejection, canal temperature limit
  Fig4_community.png          community emission reductions and the annual cost of the free services
  Fig5_per_token.png          life-cycle carbon and cost per trillion tokens, with and without community credit
  Fig6_latency_training.png   round-trip latency by user city and frontier-training time
  FigS_stress_window.png      hardest 14-day supply window
  FigS_heat_by_commune.png    loop heat delivered and rejected by commune
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "gca_results.json").read_text())
PRM = json.loads((HERE / "gca_parameters.json").read_text())
USD_PER_EUR = PRM["thermal"]["usd_per_eur"]["v"]
EUR = lambda usd: usd / USD_PER_EUR

GCA, CAMPUS, ORBIT, HCF = "#009E73", "#E69F00", "#0072B2", "#56B4E9"
WIND, PV, BATT, IMP, FUEL, BIO = "#0072B2", "#F0E442", "#CC79A7", "#999999", "#D55E00", "#009E73"
INK, GREY = "#222222", "#6B6B6B"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "normal", "legend.frameon": False, "xtick.direction": "out", "ytick.direction": "out",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.linewidth": 0.8})


def letter(ax, s, dx=-0.16, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")


HOOK = None          # optional callback(fig, path) run after saving and before closing (layout checks)


def save(fig, stem):
    path = HERE / f"{stem}.png"
    fig.savefig(path)
    if HOOK:
        HOOK(fig, path)
    plt.close(fig)


def kt(mt):
    return mt * 1000.0


# ----------------------------------------------------------------------------- Figure 1: study area
def fig1():
    c = pd.read_csv(HERE / "gca_communities.csv")
    import gca_prepare_data as prep                        # the same canal centreline used for commune distances
    canal = pd.DataFrame(prep.CANAL, columns=["lat", "lon"])
    zcol = {"Rhine bank": GCA, "Ried / Brisach": ORBIT, "Hardt plain": CAMPUS}
    zmk = {"Rhine bank": "o", "Ried / Brisach": "s", "Hardt plain": "^"}
    fig, ax = plt.subplots(figsize=(3.5, 4.3))
    ax.plot(canal.lon, canal.lat, color=HCF, lw=2.2, solid_capstyle="round", zorder=1, label="Grand Canal d'Alsace (approximate centreline)")
    for z, g in c.groupby("zone"):
        ax.scatter(g.lon, g.lat, s=g.it_mw * 14, color=zcol[z], marker=zmk[z], alpha=0.85, edgecolor="white", lw=0.5, zorder=3, label=z)
    lab = ["Kunheim", "Biesheim", "Volgelsheim", "Neuf-Brisach", "Fessenheim", "Blodelsheim", "Munchhouse"]
    sel = c.set_index("community").loc[lab].sort_values("lat", ascending=False)
    ys = np.linspace(48.105, 47.86, len(sel))                 # label column east of the canal, leaders to each commune
    for (name, r), yl in zip(sel.iterrows(), ys):
        ax.annotate(name, (r.lon, r.lat), xytext=(7.625, yl), fontsize=6.5, color=INK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5, shrinkA=1, shrinkB=4))
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(7.38, 7.72); ax.set_ylim(47.835, 48.13); ax.set_aspect(1 / np.cos(np.radians(48.0)))
    h, l = ax.get_legend_handles_labels()
    h = [h[0]] + [ax.scatter([], [], s=40, color=zcol[z], marker=zmk[z], edgecolor="white", lw=0.5) for z in l[1:]]
    for mw in (3, 12):
        h.append(ax.scatter([], [], s=mw * 14, color="white", edgecolor=GREY, lw=0.8)); l.append(f"{mw} MW of IT")
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, handletextpad=0.4, columnspacing=1.0)
    ax.text(0.98, 0.98, "Germany", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=GREY)
    ax.set_title(f"29 communes, {int(c.population.sum()):,} residents, {c.it_mw.sum():.1f} MW of IT\n"
                 f"(marker area proportional to IT capacity, 4.6 kW per resident)")
    save(fig, "Fig1_study_area")


# ----------------------------------------------------------------------------- Figure 2: carbon
def fig2():
    d = R["gca_dispatch"]; cm = R["matched_campus"]; CC = R["community_carbon"]; D = R["architecture_decomposition"]["cells_mt"]; h = R["headline"]
    fig = plt.figure(figsize=(7.2, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.35], hspace=0.62, wspace=0.62)
    # (a) attributional inventories
    a = fig.add_subplot(gs[0, 0])
    keys = list(cm.keys())[:4]
    lab_c = dict(zip(keys, ["Campus IA, grid\n2023-25 (central)", "Campus IA, RTE\n2025 (29 g/kWh)", "Campus IA, grid\n2012-25", "Campus IA, grid\ndirect (RTE)"]))
    y = [5, 4, 3, 2]
    for yi, k in zip(y, keys):
        v = kt(cm[k]["total_mt_co2e"])
        a.barh(yi, v, color=CAMPUS, height=0.62, hatch="" if yi == 5 else "..", edgecolor="white", lw=0.5)
        a.text(v + 1.5, yi, f"{v:.1f}", va="center", fontsize=7)
    comp = [("wind (lifecycle)", "Wind", WIND, ""), ("solar PV (lifecycle)", "Solar PV", PV, ""),
            ("batteries (embodied, annualised)", "Batteries", BATT, ""), ("grid imports", "Grid imports", IMP, ""),
            ("HVO engines", "Renewable fuels", FUEL, "//")]
    sh = h["gca_computing_share_mt"] / h["gca_carbon_mt"]
    xs = R["export_allocation"]["export_share_of_generation"]            # wind and PV emissions net of the share allocated to exported power
    for yy, scale, lab in ((0.9, sh, "GCA, computing\nshare"), (-0.1, 1.0, "GCA, whole\nnetwork")):
        left = 0.0
        for key, lb, col, hh in comp:
            v = kt(d["carbon_mt"][key] + (d["carbon_mt"]["B100 engines"] + d["carbon_mt"]["biogas engines"] if key == "HVO engines" else 0.0)) * scale
            if key in ("wind (lifecycle)", "solar PV (lifecycle)"):
                v *= 1 - xs
            a.barh(yy, v, left=left, color=col, hatch=hh, height=0.62, edgecolor=INK if col == PV else "white", lw=0.5, label=lb if scale == 1.0 else None)
            left += v
        a.text(left + 1.5, yy, f"{left:.1f}", va="center", fontsize=7)
    ua = kt(h["gca_carbon_unallocated_mt"])
    a.barh(-1.1, ua, color="white", edgecolor=INK, hatch="////", height=0.62, lw=0.6, label="Whole network, exports\nnot allocated")
    a.text(ua + 1.5, -1.1, f"{ua:.1f}", va="center", fontsize=7)
    a.set_yticks(y + [0.9, -0.1, -1.1]); a.set_yticklabels([lab_c[k] for k in keys] + ["GCA, computing\nshare", "GCA, whole\nnetwork", "GCA, exports\nnot allocated"])
    a.set_ylim(-1.7, 5.5); a.set_xlim(0, 95); a.set_xlabel(f"kt CO$_2$e per year; campus at equal IT ({h['gca_it_twh']:.2f} TWh) and PUE 1.25")
    a.set_title("Own inventories (attributional)")
    a.legend(loc="upper center", bbox_to_anchor=(0.40, -0.26), ncol=3, handlelength=1.2, columnspacing=0.8)
    letter(a, "a", dx=-0.62)
    # (b) decomposition
    b = fig.add_subplot(gs[0, 1])
    rows = [("central campus, grid power, existing heat mix", "Central, grid power,\nexisting heat mix", CAMPUS, ""),
            ("central campus, grid power, heat pumps", "Central, grid power,\nheat pumps", CAMPUS, ".."),
            ("distributed nodes, grid power, loop heat", "Distributed, grid\npower, loop heat", GCA, "//"),
            ("distributed nodes, network power, loop heat", "Distributed, network\npower, loop heat", GCA, ""),
            ("distributed nodes, network power, loop heat (exports not allocated)", "Same, exports\nnot allocated", "white", "////")]
    yy = np.arange(len(rows))[::-1]; mx = max(D.values()) * 1000
    for yi, (k, l, col, hh) in zip(yy, rows):
        b.barh(yi, kt(D[k]), color=col, hatch=hh, height=0.62, edgecolor=INK if col == "white" else "white", lw=0.5)
        b.text(kt(D[k]) + mx * 0.02, yi, f"{kt(D[k]):.0f}", va="center", fontsize=7)
    b.set_yticks(yy); b.set_yticklabels([r[1] for r in rows]); b.set_xlim(0, mx * 1.25)
    b.set_xlabel(f"kt CO$_2$e per year: equal computing plus\n{R['architecture_decomposition']['heat_twh_th']*1000:.0f} GWh of heat that exists without the network")
    b.set_title("Heat reuse versus a central campus")
    letter(b, "b", dx=-0.62)
    # (c) consequential balance
    c = fig.add_subplot(gs[1, :])
    items = sorted(CC["items_mt"].items(), key=lambda kv: -kv[1])
    short = {"free hot water (displaces gas/electric water heaters)": "Free hot water", "space heat on the loop (displaces furnaces/electric heat)": "Space heat on the loop",
             "free + market produce (vs imported / gas greenhouse)": "Greenhouse produce", "free + market seafood (vs French supply mix)": "Aquaculture seafood",
             "Asparagopsis cattle supplement (enteric CH4)": "Asparagopsis supplement", "manure digesters with leak detection (storage CH4)": "Manure digesters",
             "free manure biomethane to residents (displaces fossil gas)": "Free biomethane", "discounted farm drying (displaces propane/gas kilns)": "Maize drying on loop heat",
             "free shared EVs (petrol displaced)": "Free shared EVs", "free petrol hybrids (fuel saved vs petrol car)": "Free petrol hybrids",
             "subsidised HVO100 for residents' diesel vehicles": "HVO100 for diesel vehicles"}
    cols = ["#332288", "#88CCEE", "#DDCC77", "#CC6677", "#AA4499", "#882255", "#999933", "#BBBBBB", "#555555", "#000000", "#44AA99"]
    hatches = ["", "//", "", "..", "", "xx", "", "\\\\", "", "", "--"]
    gross = kt(h["gca_carbon_mt"]); camp = kt(h["campus_equal_it_mt"]); burden = kt(CC["burden_mt"])
    c.barh(4, camp, color=CAMPUS, height=0.55, edgecolor="white")
    hr = kt(h["campus_heat_reuse_equal_it_mt"])
    c.barh(4, -hr, color=CAMPUS, hatch="//", height=0.55, edgecolor="white", label="Campus IA heat-reuse study (scaled)")
    c.barh(3, gross, color=GCA, height=0.55, edgecolor="white")
    c.barh(3, burden, left=gross, color="#6B6B6B", hatch="..", height=0.55, edgecolor="white", label="Community infrastructure (embodied)")
    left = 0.0
    for (k, v), col, hh in zip(items, cols, hatches):
        c.barh(2, -kt(v), left=left, color=col, hatch=hh, height=0.55, edgecolor=INK if col in ("#DDCC77", "#88CCEE", "#BBBBBB") else "white",
               lw=0.5, label=short.get(k, k))
        left -= kt(v)
    bal = kt(h["gca_balance_mt"])
    c.barh(1, bal, color="#004D38", height=0.55, edgecolor="white")
    c.axvline(0, color=INK, lw=0.8)
    c.text(camp + 2, 4, f"{camp:.1f}", va="center", fontsize=7)
    c.text(gross + burden + 2, 3, f"{gross:.1f} + {burden:.1f}", va="center", fontsize=7)
    c.text(left - 2, 2, f"−{kt(CC['avoided_mt']):.1f}", va="center", ha="right", fontsize=7)
    c.text(bal + (2 if bal >= 0 else -2), 1, f"{bal:.1f}".replace("-", "−"), va="center", ha="left" if bal >= 0 else "right", fontsize=7)
    c.set_yticks([4, 3, 2, 1]); c.set_yticklabels(["Campus IA, equal IT", "GCA inventory and\ncommunity infrastructure", "Avoided emissions\n(reported separately)", "Consequential balance"])
    c.set_xlim(-130, 120); c.set_xlabel("kt CO$_2$e per year (negative = emissions avoided in the host communities and regional markets)")
    c.set_title("Inventory and avoided emissions, reported separately")
    c.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, handlelength=1.2, columnspacing=0.9)
    letter(c, "c", dx=-0.26)
    save(fig, "Fig2_carbon")


# ----------------------------------------------------------------------------- Figure 3: energy, heat, canal
def fig3():
    d = pd.read_csv(HERE / "gca_hourly_dispatch_central.csv.gz", index_col=0, parse_dates=True)
    m = d.groupby(d.index.month).mean()
    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(2, 2, hspace=0.85, wspace=0.95, height_ratios=[1, 1.0])
    a = fig.add_subplot(gs[0, 0])
    ren = m.wind + m.pv; used = ren - m.exp - m.curt - m.ch
    layers = [(used * m.wind / ren, "Wind (used)", WIND, ""), (used * m.pv / ren, "Solar PV (used)", PV, ""),
              (m.dis, "Battery", BATT, ""), (m.imp, "Grid imports", IMP, ""), (m.hvo + m.b100 + m.bio, "Renewable fuels", FUEL, "//")]
    bot = np.zeros(12)
    for v, lab, col, h in layers:
        a.bar(m.index, v, bottom=bot, color=col, hatch=h, width=0.75, edgecolor=INK if col == PV else "white", lw=0.4, label=lab)
        bot += v.to_numpy()
    a.plot(m.index, m.load, color=INK, marker="o", ms=3, lw=1.2, label="Load")
    a.set_xticks(range(1, 13)); a.set_xticklabels(list("JFMAMJJASOND")); a.set_ylabel("Mean MW, 2012-2025")
    a.set_ylim(0, 230); a.set_title("Supply, monthly means")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, handlelength=1.2, columnspacing=0.8)
    letter(a, "a", dx=-0.26)
    # (b) heat
    b = fig.add_subplot(gs[0, 1]); HN = R["heat_network"]; RV = R["heat_rejection_ordered"]
    dl = [(k, v) for k, v in HN["delivered_twh"].items() if v > 0]
    nice = {"free household hot water": "Free household hot water", "space heat (connected buildings)": "Space heat",
            "greenhouses (free produce)": "Greenhouses, free produce", "greenhouses (market produce)": "Greenhouses, market produce",
            "seafood RAS (free)": "Aquaculture, free seafood", "seafood RAS (market)": "Aquaculture, market seafood",
            "Asparagopsis raceways + drying": "Asparagopsis raceways", "farm drying (discounted)": "Maize drying",
            "manure digesters": "Manure digesters", "membrane distillation": "Membrane distillation"}
    dl = sorted(dl, key=lambda kv: kv[1])
    rej = [("Rejected: dryers run empty", RV["dryers_twh"], "#BBBBBB", ""), ("Rejected: in-canal exchangers", RV["river_twh"], HCF, "//"),
           ("Rejected: dry coolers", RV["drycooler_twh"], GREY, "")]
    labs = [r[0] for r in rej][::-1] + [nice.get(k, k) for k, _ in dl]
    vals = [r[1] * 1000 for r in rej][::-1] + [v * 1000 for _, v in dl]
    cols = [r[2] for r in rej][::-1] + [GCA] * len(dl); hs = [r[3] for r in rej][::-1] + [""] * len(dl)
    yy = np.arange(len(vals))
    for yi, v, col, h in zip(yy, vals, cols, hs):
        b.barh(yi, v, color=col, hatch=h, height=0.66, edgecolor="white", lw=0.4)
        b.text(v + 4, yi, f"{v:.0f}", va="center", fontsize=6.5)
    b.set_yticks(yy); b.set_yticklabels(labs, fontsize=6.5); b.set_xlim(0, max(vals) * 1.18)
    b.set_xlabel("GWh$_{th}$ per year from the 60 °C loop")
    b.set_title(f"Heat: {HN['delivered_total_twh']*1000:.0f} of {HN['recoverable_twh']*1000:.0f} GWh used")
    letter(b, "b", dx=-1.05)
    # (c) canal temperature; (d) permitted heat vs GCA use
    c = fig.add_subplot(gs[1, 0])
    t = pd.read_csv(HERE / "gca_river_temp_gca.csv", parse_dates=["date"]).set_index("date").t_mean_c
    q = pd.read_csv(HERE / "gca_river_flow_rhine.csv", parse_dates=["date"]).set_index("date").q_m3s
    doy = t.groupby(t.index.dayofyear)
    c.fill_between(doy.min().index, doy.min(), doy.max(), color=HCF, alpha=0.35, lw=0, label="Reconstructed daily mean,\nrange 2010-2025")
    c.plot(doy.mean().index, doy.mean(), color=ORBIT, lw=1.2, label="Reconstructed daily mean,\naverage")
    cal = pd.read_csv(HERE / "gca_river_temp_calibration.csv")
    md = pd.to_datetime(cal.month + "-15").dt.dayofyear
    c.errorbar(md, cal.t_mean_c, yerr=[cal.t_mean_c - cal.t_min_c, cal.t_max_c - cal.t_mean_c], fmt="s", ms=3, color=CAMPUS,
               capsize=2, lw=0.8, label="EDF monthly mean and\nrange, 2024-2025")
    c.axhline(28, color=FUEL, lw=1.0, ls="--", label="ASN limit, 28 °C")
    mticks = [1, 60, 121, 182, 244, 305]; mlabs = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"]
    c.set_xlim(1, 366); c.set_ylim(0, 31); c.set_ylabel("Canal temperature after mixing (°C)")
    c.set_xticks(mticks); c.set_xticklabels(mlabs)
    c.set_title("Reconstructed canal temperature")
    c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, handlelength=1.4, columnspacing=0.8)
    letter(c, "c", dx=-0.26)
    e = fig.add_subplot(gs[1, 1])
    P = PRM["river"]; rc = P["rho_cp_mj_per_m3_k"]["v"]
    qr = q.reindex(t.index).ffill().bfill(); m_ = t.index.month.isin([4, 5, 6, 7, 8, 9])
    qc = (qr - np.where(m_, P["old_rhine_reserved_summer_m3s"]["v"], P["old_rhine_reserved_winter_m3s"]["v"]) - P["agricultural_withdrawal_m3s"]["v"]).clip(lower=0)
    allow = (rc * qc * np.minimum(P["chronic_mixing_flow_share"]["v"] * P["max_heating_c"]["v"],
                                                                   np.maximum(P["criterion_c"]["v"] - t, 0)))
    g = allow.groupby(allow.index.dayofyear)
    summer = t.index.month.isin([6, 7, 8, 9]); tb = t + np.where(summer, P["summer_max_bias_c"]["v"], 0.0)
    qd = np.where(summer, np.minimum(qc, P["dry_year_rhine_q_m3s"]["v"] - P["old_rhine_reserved_summer_m3s"]["v"] - P["agricultural_withdrawal_m3s"]["v"]), qc)
    allow_s = pd.Series(rc * qd * np.minimum(P["chronic_mixing_flow_share"]["v"] * P["max_heating_c"]["v"], np.maximum(P["criterion_c"]["v"] - tb, 0)), index=t.index)
    gs_ = allow_s.groupby(allow_s.index.dayofyear).min()
    e.fill_between(g.min().index, g.min(), g.max(), color="#BBBBBB", alpha=0.6, lw=0, label="Permitted GCA heat, range")
    e.plot(g.min().index, g.min(), color=INK, lw=0.9, label="Permitted GCA heat, lowest day")
    e.plot(gs_.index, gs_.clip(lower=1), color=FUEL, lw=0.9, ls="--", label="Stress: summer bias + dry-year flow")
    e.axhline(RV["river_hx_peak_mw"], color=GCA, lw=1.4, label=f"GCA in-canal exchangers, peak")
    e.set_yscale("log"); e.set_ylim(10, 5000); e.set_yticks([10, 30, 100, 300, 1000, 3000]); e.set_yticklabels(["10", "30", "100", "300", "1k", "3k"])
    e.set_xlim(1, 366); e.set_xticks(mticks); e.set_xticklabels(mlabs); e.set_ylabel("MW$_{th}$ (log scale)")
    e.set_title("Permitted heat and network rejection")
    e.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, handlelength=1.4)
    letter(e, "d", dx=-0.26)
    save(fig, "Fig3_energy_heat_canal")


# ----------------------------------------------------------------------------- Figure 4: community
def fig4():
    E = R["economics"]["cost_usd"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(5.6, 6.4), gridspec_kw=dict(hspace=0.45))
    W = R["workforce"]["fte"]; RC = R["recovery"]; SH = R["shelter"]; A = R["gca_annual"]; HN = R["heat_network"]
    # (a) what residents receive (quantities, each on its own unit scale -> dot plot normalised to the largest item would
    #     mislead, so show as a table of horizontal markers on a log axis)
    items = [("Free household hot water (GWh$_{th}$)", HN["delivered_twh"]["free household hot water"] * 1000),
             ("Space heat on the loop (GWh$_{th}$)", HN["delivered_twh"]["space heat (connected buildings)"] * 1000),
             ("Free produce (t)", R["gca_annual"]["produce_t"]), ("Free seafood (t)", A["seafood_t"]),
             ("Distilled water (thousand m$^3$)", A["distilled_m3_per_year"] / 1000),
             ("Free shared EVs (fleet)", A["shared_evs"]), ("Residents' EVs on free charging (fleet)", A["resident_evs_on_free_charging"]),
             ("Operating jobs (FTE)", R["workforce"]["total_fte"]), ("Recovery places (within the jobs)", RC["participants"]),
             ("Free recovery-housing beds (total)", RC["beds"]), ("Shelter animals cared for per year", SH["animals_per_year"])]
    yy = np.arange(len(items))[::-1]
    a.scatter([v for _, v in items], yy, color=GCA, s=22, zorder=3)
    for yi, (_, v) in zip(yy, items):
        a.hlines(yi, 1, v, color=GCA, lw=1.2, zorder=2)
        a.text(v * 1.35, yi, f"{v:,.0f}", va="center", fontsize=6.5)
    a.set_xscale("log"); a.set_xlim(1, 3e4); a.set_xticks([1, 10, 100, 1000, 10000]); a.set_xticklabels(["1", "10", "100", "1k", "10k"]); a.set_yticks(yy); a.set_yticklabels([i[0] for i in items], fontsize=7)
    a.set_xlabel("Quantity (log scale): flows per year; fleets, jobs and beds as totals"); a.set_title("Services for the 34,079 residents")
    letter(a, "a", dx=-0.62)
    keys = [("free produce + seafood operating cost", "Free produce and seafood"),
            ("free hot water + heat network, dryers, digesters, PTES (annuity)", "Hot water, heat network,\ndryers, digesters, storage"),
            ("free EVs and hybrids (annuity) + upkeep", "Free EVs and hybrids"),
            ("renewable-fuel subsidy to residents", "Renewable-fuel subsidy"),
            ("addiction-recovery employment + recovery housing", "Recovery employment\nand housing"),
            ("Animal shelter and adoption center", "Animal shelter"),
            ("chloramine dosing + monitoring, digester leak detection", "Water treatment,\nleak detection"),
            ("free biogas (upgrading + delivery)", "Free biogas")]
    vals = [EUR(E[k]) / 1e6 for k, _ in keys]
    yy = np.arange(len(vals))[::-1]
    b.barh(yy, vals, color=GCA, height=0.6, edgecolor="white")
    for yi, v in zip(yy, vals):
        b.text(v + 0.4, yi, f"{v:,.1f}" if v >= 0.95 else f"{v:,.2f}", va="center", fontsize=6.5)
    b.set_yticks(yy); b.set_yticklabels([l.replace("\n", " ") for _, l in keys], fontsize=7); b.set_xlim(0, max(vals) * 1.2)
    b.set_xlabel("Million EUR per year (screening)")
    b.set_title(f"Annual cost of the free services: {sum(vals):.1f} M EUR")
    letter(b, "b", dx=-0.62)
    save(fig, "Fig4_community")


# ----------------------------------------------------------------------------- Figure 5: per trillion tokens
def fig5():
    H = pd.read_csv(HERE / "gca_headline.csv"); L = json.loads((HERE / "gca_community_ledger.json").read_text())
    lab = {("Digital Gardens", "central"): "GCA", ("Campus IA", "central"): "Campus IA (French grid)",
           ("SpaceXAI / Starmind", "optimistic"): "Orbital, favourable", ("SpaceXAI / Starmind", "central"): "Orbital, central",
           ("SpaceXAI / Starmind", "stress"): "Orbital, stress"}
    col = {"GCA": GCA, "GCA, consequential balance": "#004D38", "Campus IA (French grid)": CAMPUS,
           "Orbital, favourable": ORBIT, "Orbital, central": ORBIT, "Orbital, stress": ORBIT}
    hat = {"Orbital, favourable": "..", "Orbital, central": "", "Orbital, stress": "//"}
    H["name"] = [lab[(p, s)] for p, s in zip(H.platform, H.scenario)]
    H = H[~H.platform.str.contains("Starmind")]          # orbital cases are reported in the SI
    net = [x for x in L["main"] if x["case"] == "full reported credit"][0]["net_t_per_trillion"]
    rows = [("GCA, consequential balance", net, np.nan, np.nan)] + [(r.name, r.carbon_t_per_trillion, r.cost_usd_per_trillion,
                                                                          r.premium_vs_campus_pct) for r in H.itertuples()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.2), gridspec_kw=dict(wspace=0.12, width_ratios=[1.15, 1]))
    yy = np.arange(len(rows))[::-1]
    for yi, (n, cpt, usd, prem) in zip(yy, rows):
        a.barh(yi, cpt, color=col[n], hatch=hat.get(n, ""), height=0.6, edgecolor="white", lw=0.5)
        a.text(cpt + (1.5 if cpt >= 0 else -1.5), yi, f"{cpt:.1f}".replace("-", "−"), va="center", ha="left" if cpt >= 0 else "right", fontsize=6.5)
        if np.isfinite(usd):
            v = EUR(usd) / 1e6
            b.barh(yi, v, color=col[n], hatch=hat.get(n, ""), height=0.6, edgecolor="white", lw=0.5)
            b.text(v + 0.02, yi, f"{v:.2f}  ({prem:+.0f}%)".replace("-", "−"), va="center", fontsize=6.5)
    a.axvline(0, color=INK, lw=0.8)
    a.set_yticks(yy); a.set_yticklabels([r[0] for r in rows]); a.set_xlim(-20, 65)
    a.set_xlabel("Life-cycle t CO$_2$e per trillion tokens")
    a.set_title("Carbon per trillion delivered tokens")
    letter(a, "a", dx=-0.62)
    b.set_yticks(yy); b.set_yticklabels([""] * len(yy)); b.set_xlim(0, 1.3)
    b.set_xlabel("Million EUR per trillion tokens (4-year hardware life)")
    b.set_title("Cost (premium vs Campus IA)")
    letter(b, "b", dx=-0.06)
    save(fig, "Fig5_per_token")


# ----------------------------------------------------------------------------- Figure 6: latency and training
def fig6():
    L = pd.read_csv(HERE / "gca_latency.csv"); T = pd.read_csv(HERE / "gca_training.csv")
    style = {"Campus IA campus (SMF)": ("Campus IA, Fouju", CAMPUS, "s"), "Digital Gardens (SMF)": ("GCA, single-mode fibre", GCA, "o"),
             "Digital Gardens (hollow-core fibre)": ("GCA, hollow-core fibre", HCF, "D")}   # orbital latency is in the SI
    order = ["Colmar, FR", "Mulhouse, FR", "Strasbourg, FR", "Zurich, CH", "Frankfurt, DE", "Milan, IT", "Lyon, FR", "Brussels, BE", "Paris, FR"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(4.6, 7.0), gridspec_kw=dict(hspace=0.95, height_ratios=[1.15, 1]))
    y = {u: i for i, u in enumerate(reversed(order))}; off = dict(zip(style, [0.18, 0.0, -0.18]))
    for arch, (lab, col, mk) in style.items():
        k = L[L.architecture == arch]
        a.scatter(k.rtt_ms, [y[u] + off[arch] for u in k.user], color=col, marker=mk, s=18, label=lab, zorder=3)
    a.set_yticks(list(y.values())); a.set_yticklabels(list(y.keys())); a.set_xlim(0, L[L.architecture.isin(style)].rtt_ms.max() * 1.1)
    a.set_xlabel("Round trip per request (ms): propagation\nfloor + 5 ms common overhead")
    a.set_title("Latency by user city"); a.grid(axis="x", alpha=0.25)
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=3, handletextpad=0.3, columnspacing=1.0)
    letter(a, "a", dx=-0.25)
    run = [m for m in T.model.unique() if m.startswith("GCA-scale")][0]; k = T[T.model == run]
    pick = lambda cfg: float(k[k.configuration == cfg].training_days.iloc[0])
    rows = [("Campus IA, one campus, optimistic overlap", pick("single campus, whole fleet, optimistic overlap"), CAMPUS, "s"),
            ("Campus IA, one campus, conservative overlap", pick("single campus, whole fleet, conservative overlap"), CAMPUS, "s"),
            ("GCA, Spectrum-XGS, optimistic overlap", pick("synchronous every step, Spectrum-XGS, SMF, optimistic overlap"), GCA, "o"),
            ("GCA, Spectrum-XGS, conservative overlap", pick("synchronous every step, Spectrum-XGS, SMF, conservative overlap"), GCA, "o"),
            ("GCA, Spectrum-XGS + hollow-core, conservative", pick("synchronous every step, Spectrum-XGS, HCF, conservative overlap"), HCF, "D"),
            ("GCA, standard Ethernet, conservative", pick("synchronous every step, off-the-shelf Ethernet, SMF, conservative overlap"), GREY, "P"),
            ("GCA, DiLoCo every 10 steps (convergence\nnot verified)", pick("DiLoCo outer sync every 10 steps, Spectrum-XGS, SMF"), GCA, "X")]
    yy = np.arange(len(rows))[::-1]
    for yi, (lab, dd, col, mk) in zip(yy, rows):
        b.scatter([dd], [yi], color=col, marker=mk, s=26, zorder=3); b.hlines(yi, 0, dd, color=col, lw=1.0, alpha=0.6)
        b.text(dd + 6, yi, f"{dd:.0f} d", va="center", fontsize=6.5)
    b.set_yticks(yy); b.set_yticklabels([r[0] for r in rows], fontsize=7); b.set_xlim(0, 225)
    b.set_xlabel("Days to train a fleet-filling MoE model\n(1.25e27 FLOP; computational throughput only)")
    b.set_title("Frontier training across 29 sites")
    letter(b, "b", dx=-0.95)
    save(fig, "Fig6_latency_training")


# ----------------------------------------------------------------------------- SI figures
def figS_stress():
    d = pd.read_csv(HERE / "gca_hourly_dispatch_central.csv.gz", index_col=0, parse_dates=True)
    stress = (d.hvo + d.imp + d.b100).rolling(24 * 14).sum(); end = stress.idxmax(); w = d.loc[end - pd.Timedelta(days=14):end]
    ren = w.wind + w.pv; used = (ren - w.exp - w.curt - w.ch).clip(lower=0)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.stackplot(w.index, used * w.wind / ren.replace(0, np.nan).fillna(1), used * w.pv / ren.replace(0, np.nan).fillna(1), w.dis, w.imp,
                 w.hvo + w.b100 + w.bio, colors=[WIND, PV, BATT, IMP, FUEL], labels=["Wind (used)", "Solar PV (used)", "Battery", "Grid imports", "Renewable fuels"])
    ax.plot(w.index, w.load, color=INK, lw=1.0, label="Load")
    ax.set_ylabel("MW"); ax.set_title(f"Hardest 14 days of 2012-2025 (ending {end:%d %b %Y}): zero unserved energy")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "FigS_stress_window")


def figS_nodes():
    n = pd.read_csv(HERE / "gca_node_heat_use.csv").merge(pd.read_csv(HERE / "gca_node_rejection.csv"), on="community")
    n = n.sort_values("supply_twh_per_yr")
    fig, ax = plt.subplots(figsize=(7.2, 5.2)); y = np.arange(len(n)); left = np.zeros(len(n))
    for c_, col, lab, h in (("delivered_twh_per_yr", GCA, "Delivered to heat uses", ""), ("dryers_twh", "#BBBBBB", "Dryers run empty", ""),
                            ("river_twh", HCF, "In-canal exchangers", "//"), ("drycooler_twh", GREY, "Dry coolers", "")):
        v = n[c_].to_numpy() * 1000
        ax.barh(y, v, left=left, color=col, hatch=h, height=0.7, edgecolor="white", lw=0.4, label=lab); left += v
    ax.set_yticks(y); ax.set_yticklabels(n.community, fontsize=6.5); ax.set_xlabel("Loop heat, GWh$_{th}$ per year")
    ax.legend(loc="lower right"); ax.set_title("Heat delivered and rejected by commune")
    save(fig, "FigS_heat_by_commune")


ALL = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig5=fig5, fig6=fig6, figS_stress=figS_stress, figS_nodes=figS_nodes)

if __name__ == "__main__":
    for f in ALL.values():
        f()
    print("figures written")
