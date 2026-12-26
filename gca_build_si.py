#!/usr/bin/env python3
"""gca_build_si.py -- writes the Supplementary Information (Markdown) with every table read from the model outputs.
Run after the full pipeline and gca_figures.py.  Output: GCA_SI_v1.6.md (converted to DOCX/PDF by gca_build_docs.py)."""
import json, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "GCA_SI_v1.6.md"
R = json.loads((HERE / "gca_results.json").read_text())
PRM = json.loads((HERE / "gca_parameters.json").read_text())
EUR = PRM["thermal"]["usd_per_eur"]["v"]


def table(df, floatfmt=None):
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c, v in zip(df.columns, r):
            if isinstance(v, float):
                f = (floatfmt or {}).get(c, "{:,.2f}")
                cells.append(f.format(v))
            else:
                cells.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


S = []
add = S.append
add("---\ntitle: \"Supplementary Information for: Distributed AI computing as a community energy system: an hourly carbon, heat, water and cost "
    "assessment of the 29 communes on the Grand Canal d'Alsace\"\n---\n")
add("**Jonathan Karl Bily** — Cloud Wash Laundry Corporation\n")
add("Contents: S1 Network and input data; S2 Supply model; S3 Heat cascade, canal rule and water; S4 Comparator and carbon accounting; "
    "S5 Community services and economics; S6 Per-token, latency and training models; S7 Validation; S8 Sensitivities; "
    "S9 Deviations from the original plan and data gaps; S10 Parameter register. Supplementary Figures S1 (stress window), S2 (validation) and S3 (heat by commune). Architecture labels 'Digital Gardens' in output files denote the GCA network.\n")

# ---------------- S1
add("## S1 Network and input data\n")
c = pd.read_csv(HERE / "gca_communities.csv")
t = c[["community", "insee", "population", "it_mw", "facility_mw", "zone", "km_to_receiving_water", "return_pipe_km"]].rename(columns={
    "community": "Commune", "insee": "INSEE", "population": "Population", "it_mw": "IT (MW)", "facility_mw": "Facility (MW)",
    "zone": "Zone", "km_to_receiving_water": "Distance to canal (km)", "return_pipe_km": "Return pipe (km)"})
add("**Table S1.** The 29 communes of the Communauté de communes Alsace Rhin Brisach (EPCI 200066025), INSEE populations via geo.api.gouv.fr, "
    "and node sizes at 4.6 kW of IT per resident (facility = IT/0.87).\n")
add(table(t, {"IT (MW)": "{:.3f}", "Facility (MW)": "{:.3f}", "Distance to canal (km)": "{:.2f}", "Return pipe (km)": "{:.2f}"}))
add(f"\nTotal: {int(c.population.sum()):,} residents; {c.it_mw.sum():.2f} MW IT; {c.facility_mw.sum():.2f} MW facility.\n")
ws = pd.read_csv(HERE / "gca_wind_sites.csv")
wc = R["wind_calibration"]
ws["raw ERA5 CF"] = ws.wind_site.map(wc["site_raw_cf"]); ws["mean 100 m speed (m/s)"] = ws.wind_site.map(wc["site_mean_v100_ms"])
add("**Table S2.** Candidate wind areas (ERA5 points), capacity caps and raw ERA5 statistics before the common speed scaling "
    f"(factor {wc['speed_scale']:.3f} to a 25% fleet capacity factor; {wc['low_speed_scale']:.3f} for 22%).\n")
add(table(ws[["wind_site", "lat", "lon", "max_gw", "raw ERA5 CF", "mean 100 m speed (m/s)"]].rename(columns={"wind_site": "Area", "max_gw": "Cap (GW)"}),
          {"lat": "{:.3f}", "lon": "{:.3f}", "Cap (GW)": "{:.1f}", "raw ERA5 CF": "{:.3f}", "mean 100 m speed (m/s)": "{:.2f}"}))
rep = json.loads((HERE / "gca_prepare_report.json").read_text())
add("\n**Data sources and processing.** ERA5 hourly fields 2010–2025 were retrieved from the Open-Meteo archive API for the two 0.25° cells "
    "covering the communes (cell 47.75 N, 7.50 E and cell 48.00 N, 7.50 E) and the six wind areas. RTE éCO2mix national and Grand Est "
    "consolidated (definitive) and real-time files were retrieved from ODRE; the hourly life-cycle intensity is the production-weighted "
    "mean of IPCC AR5 Annex III median factors; the direct intensity is RTE's published taux_co2. Half-hourly values are averaged to hours "
    "(UTC). Hub'Eau supplied daily discharge for the Rhine at Breisach (A040000101). PVGIS hourly series could not be retrieved "
    "(the service returned non-JSON responses), so PV output is computed from ERA5 irradiance (S2). "
    f"Grid intensity 2012-2025: life-cycle mean {R['grid']['lca_mean_kg_mwh']:.1f} g CO2e/kWh, direct mean {R['grid']['direct_mean_kg_mwh']:.1f} g/kWh.\n")
cal = pd.read_csv(HERE / "gca_river_temp_calibration.csv")
add("**Table S3.** Canal temperature reconstruction T_w = a + b·EMA_τ(T_air) (τ = 11 d, a = 2.845 °C, b = 0.895) against EDF monthly "
    "after-mixing statistics for the Grand Canal d'Alsace at Fessenheim.\n")
add(table(cal[["month", "t_mean_c", "model_mean", "t_min_c", "model_min", "t_max_c", "model_max"]].rename(columns={
    "month": "Month", "t_mean_c": "EDF mean", "model_mean": "Model mean", "t_min_c": "EDF min", "model_min": "Model min",
    "t_max_c": "EDF max", "model_max": "Model max"}), {k: "{:.2f}" for k in ["EDF mean", "Model mean", "EDF min", "Model min", "EDF max", "Model max"]}))
add("\nThe EDF reports for October–November 2024 and March–June 2025 could not be retrieved; the October 2025 report was internally "
    "inconsistent and was excluded. The August 2026 report (mean 24.7 °C, maximum 26.4 °C) lies outside the weather period.\n")

# ---------------- S2
add("## S2 Supply model\n")
d = R["gca_dispatch"]
add("Wind: generic 8 MW IEC class II curve (cut-in 3.0, rated 11.5, cut-out 25 m/s), 12% losses; one speed-scaling factor applied to all "
    "areas (bounded so that no hour exceeds nameplate); ERA5 100 m speed extrapolated to a 120 m hub with an hourly shear exponent from the 10-100 m profile. "
    "PV: ERA5 shortwave radiation with a 1.10 plane-of-array gain for fixed tilted modules, 2 m temperature, 0.84 derate, −0.35%/°C. "
    "Dispatch order: renewables → battery (4 h, 88% round trip) → imports (≤ 90 MW, hourly life-cycle intensity) → biogas → B100 → HVO "
    "(110 MW engines, 42% efficiency) → pause up to 50% of computing → unserved. Surplus: battery → export (≤ 150 MW) → curtail. "
    "The portfolio search enumerates wind 0.2–0.8 GW, PV 0.1–0.8 GW and storage 0.2–1.6 GWh and keeps the least annualised cost among "
    "portfolios with zero unserved energy, imports ≤ 15% and paused computing ≤ 1% in every year.\n")
add("**Table S4.** Central portfolio, annual means 2012–2025.\n")
rows = [("Wind / PV / battery", f"{d['wind_gw']} GW / {d['pv_gw']} GW / {d['battery_gwh']} GWh"), ("Served load", f"{d['load_twh']:.3f} TWh/yr"),
        ("Wind / PV generation", f"{d['wind_twh']:.3f} / {d['pv_twh']:.3f} TWh/yr"), ("Imports (share)", f"{d['import_twh']:.3f} TWh/yr ({100*d['import_share']:.1f}%)"),
        ("Exports / curtailment", f"{d['export_twh']:.3f} / {d['curtail_twh']:.3f} TWh/yr"),
        ("HVO / B100 / biogas (electric)", f"{d['hvo_twh_e']*1000:.1f} / {d['b100_twh_e']*1000:.1f} / {d['biogas_twh_e']*1000:.1f} GWh/yr"),
        ("HVO volume (mean / worst year / worst 30 days)", f"{R['fuel_evidence']['mean_ml']:.1f} / {R['fuel_evidence']['worst_year_ml']:.1f} / {R['fuel_evidence']['worst_30d_ml']:.1f} ML"),
        ("Unserved energy / paused computing", f"{d['unserved_twh_total']} / {d['flex_twh']} TWh"),
        ("Remote wind share; transfer mean / p99 / max", f"{100*R['deliverability_screen']['remote_wind_share']:.1f}%; {R['deliverability_screen']['transfer_mean_mw']:.0f} / {R['deliverability_screen']['transfer_p99_mw']:.0f} / {R['deliverability_screen']['transfer_max_mw']:.0f} MW")]
add(table(pd.DataFrame(rows, columns=["Quantity", "Value"])))
add("\n**Table S5.** Carbon inventory of the central portfolio (kt CO₂e/yr).\n")
XA = R["export_allocation"]
add(table(pd.DataFrame([(k, v * 1000) for k, v in d["carbon_mt"].items()] + [("Total, before export allocation", d["carbon_total_mt"] * 1000),
                        ("Allocated to exported electricity", -XA["allocated_mt"] * 1000), ("Network inventory (central)", R["headline"]["gca_carbon_mt"] * 1000)],
                       columns=["Source", "kt CO₂e/yr"]), {"kt CO₂e/yr": "{:.2f}"}))
add(f"\nExport allocation: the network exports {XA['export_twh']:.3f} of {XA['generation_twh']:.3f} TWh/yr of wind and solar generation "
    f"({100*XA['export_share_of_generation']:.1f}%); that share of the wind and PV life-cycle emissions ({XA['renewable_lifecycle_mt']*1000:.1f} kt) is allocated to the buyers. "
    "Curtailed output stays with the network, and exports receive no displacement credit. Results without the allocation are reported alongside.\n")
add("\n![Figure S1. Hardest 14-day window of 2012–2025 (largest combined use of imports and renewable fuels).](FigS_stress_window.png)\n")

# ---------------- S3
add("## S3 Heat cascade, canal rule and water\n")
HN = R["heat_network"]
hd = pd.DataFrame([(k, HN["caps_twh"].get(k, float("nan")) * 1000, HN["delivered_twh"][k] * 1000, HN["binding"].get(k, "")) for k in HN["delivered_twh"]],
                  columns=["Sink", "Cap (GWh_th)", "Delivered (GWh_th)", "Binding"])
add("**Table S6.** Heat sinks supplied directly from the 60 °C loop (no heat pumps): caps, delivered heat and the binding constraint.\n")
add(table(hd, {"Cap (GWh_th)": "{:.1f}", "Delivered (GWh_th)": "{:.1f}"}))
add(f"\nRecoverable {HN['recoverable_twh']*1000:.0f} GWh/yr; delivered {HN['delivered_total_twh']*1000:.0f} GWh/yr ({100*HN['utilisation_of_recoverable']:.1f}%); "
    f"seasonal pit storage {HN['ptes_m3']:,.0f} m³ shifting {HN['ptes_twh']*1000:.1f} GWh/yr (capital €{HN['ptes_capex_usd']/EUR/1e6:.1f} M).\n")
RV = R["heat_rejection_ordered"]
add("**Canal rule.** After ASN decision 2018-DC-0638 (prescription EDF-FSH-170 for Fessenheim): daily mean heating ≤ 3 °C and daily mean "
    "temperature after mixing ≤ 28 °C. The network uses 10% of the heating limit: permitted heat = 4.18 MJ m⁻³ K⁻¹ × Q × min(0.3 K, 28 °C − T_w), "
    f"zero at or above 28 °C. Q is the canal flow (Table S7c). The lowest permitted value over 2010–2025 is {R['canal_stress']['central']['min_permitted_mw']:,.0f} MW "
    f"(lowest canal flow {R['canal_stress']['central']['min_canal_flow_m3s']:,.0f} m³/s).\n")
rj = pd.DataFrame(R["heat_rejection_scenarios"]).T.reset_index().rename(columns={"index": "Rejection order"})
keep = ["Rejection order", "dryers_twh", "river_twh", "drycooler_twh", "fan_twh", "river_fresh_evap_m3", "river_hx_peak_mw"]
rj = rj[[k for k in keep if k in rj.columns]]
for k in ("dryers_twh", "river_twh", "drycooler_twh", "fan_twh"):
    if k in rj:
        rj[k] = rj[k].astype(float) * 1000
add("**Table S7.** Residual-heat rejection by order (GWh/yr; evaporation m³/yr; peak in-canal MW).\n")
add(table(rj.rename(columns={"dryers_twh": "Dryers (GWh)", "river_twh": "In-canal (GWh)", "drycooler_twh": "Dry coolers (GWh)", "fan_twh": "Fans/pumps (GWh)",
                             "river_fresh_evap_m3": "Evaporation (m³)", "river_hx_peak_mw": "Peak in-canal (MW)"}),
          {"Dryers (GWh)": "{:.1f}", "In-canal (GWh)": "{:.1f}", "Dry coolers (GWh)": "{:.1f}", "Fans/pumps (GWh)": "{:.2f}", "Evaporation (m³)": "{:,.0f}", "Peak in-canal (MW)": "{:.1f}"}))
add("\n![Figure S3. Loop heat delivered and rejected by commune.](FigS_heat_by_commune.png)\n")
W = R["it_water"]
add("**Table S7b.** Water accounts (m³/yr). Campus IA: closed-loop dry cooling with top-ups of 0 to about 20-30 m³/yr per data centre "
    "(public inquiry), scaled to equal IT with one building per 96 MW of IT (upper bound).\n")
add(table(pd.DataFrame([("Network: sealed-loop make-up and PV cleaning", W["gca_supply_freshwater_m3"]), ("Network: distillation feed", W["gca_distillation_feed_m3"]),
                        ("Network: greenhouse irrigation", W["gca_irrigation_m3"]), ("Network: aquaculture make-up", W["gca_ras_makeup_m3"]),
                        ("Network: total drawn from supply", W["gca_total_incl_services_m3"]), ("Network: in-canal evaporation (no withdrawal)", W["gca_river_evap_m3"]),
                        ("Campus IA, equal IT", W["campus_same_service_m3"]), ("Campus IA, whole campus", W["campus_14gw_m3"])], columns=["Account", "m³/yr"]), {"m³/yr": "{:,.0f}"}))
add(f"\nIn-canal evaporation is {W['gca_river_evap_share_of_rhine_flow']:.1e} of the mean Rhine flow at Basel.\n")
CS = R["canal_stress"]
add("**Table S7c.** Canal stress cases: permitted heat under the 0.3 °C allowance against the network's peak in-canal rejection "
    f"({CS['network_peak_in_canal_mw']:.0f} MW). Canal flow = Rhine at Breisach minus the Old Rhine reserved flow (52 m³/s Oct-Mar, 150 m³/s Apr-Sep) "
    "and ~30 m³/s of agricultural intakes. Dry-year flow: Basel 10-year low NM7Q (387 m³/s) minus the same deductions.\n")
add(table(pd.DataFrame([(k, v["max_daily_t_c"], v["date_of_max_t"], v["days_t_ge_28"], v["min_canal_flow_m3s"], v["min_permitted_mw"], v["days_permitted_below_peak"])
                        for k, v in CS.items() if isinstance(v, dict)],
                       columns=["Case", "Max daily T (°C)", "Date", "Days ≥ 28 °C", "Min canal flow (m³/s)", "Min permitted (MW)", "Days permitted < peak"]),
          {"Max daily T (°C)": "{:.2f}", "Min canal flow (m³/s)": "{:.0f}", "Min permitted (MW)": "{:.0f}"}))
cv = pd.read_csv(HERE / "gca_canal_crossval.csv"); q3 = pd.read_csv(HERE / "gca_canal_q3_maxima.csv")
add("\n**Table S7d.** Leave-one-month-out check of the canal reconstruction, and reconstructed third-quarter maxima 2018-2020.\n")
add(table(cv, {"edf_mean": "{:.1f}", "predicted_mean": "{:.2f}", "error_c": "{:+.2f}"}))
add("\n" + table(q3, {"q3_max_daily_mean_c": "{:.2f}"}))
add("\nThe winter end of the fit rests on one month: leaving out January 2025 misses that month by 4.7 °C. Summer months, which decide "
    "the limit, are predicted within 0.8 °C. In August 2018 EDF modulated or stopped Fessenheim reactors because of high Grand Canal "
    "temperatures (IRSN, 2020), consistent with the reconstructed peak on 7 August 2018.\n")
U = json.loads((HERE / "gca_uncertainty.json").read_text())
EN = pd.read_csv(HERE / "gca_canal_ensemble.csv")
add(f"\n**Table S7e.** Canal ensemble: {U['canal_ensemble']['cases']} cases (16 years x 5 summer biases x 3 summer flow cases). Worst value of each case group over all years. "
    f"Peak in-canal rejection {U['canal_ensemble']['peak_rejection_mw']:.1f} MW. Basel flows minus the Old Rhine reserved flow and agricultural intakes.\n")
g = EN.groupby(["summer_bias_c", "flow_case"]).agg(max_daily_t_c=("max_daily_t_c", "max"), days_t_ge_28=("days_t_ge_28", "sum"),
                                                   min_permitted_mw=("min_permitted_mw", "min"), days_permitted_below_peak=("days_permitted_below_peak", "sum")).reset_index()
g.columns = ["Summer bias (°C)", "Flow case", "Max daily T (°C)", "Days ≥ 28 °C", "Min permitted (MW)", "Days permitted < peak"]
add(table(g, {"Summer bias (°C)": "{:.1f}", "Max daily T (°C)": "{:.2f}", "Min permitted (MW)": "{:.0f}"}) + "\n")

# ---------------- S4
add("## S4 Comparator and carbon accounting\n")
cs = pd.DataFrame([(k, v["electric_twh"], v["kg_co2e_per_mwh"], v["total_mt_co2e"] * 1000) for k, v in R["campus"]["cases"].items()],
                  columns=["Case", "TWh/yr", "kg CO₂e/MWh", "kt CO₂e/yr"])
add("**Table S8.** Campus IA absolute footprint on the French grid (85% mean output).\n")
add(table(cs, {"TWh/yr": "{:.2f}", "kg CO₂e/MWh": "{:.1f}", "kt CO₂e/yr": "{:.0f}"}))
ms_ = pd.DataFrame([(k, v["electric_twh"], v["kg_co2e_per_mwh"], v["total_mt_co2e"] * 1000) for k, v in R["matched_campus"].items()],
                   columns=["Grid basis (equal IT)", "TWh/yr", "kg CO₂e/MWh", "kt CO₂e/yr"])
add(f"\n**Table S9.** Campus IA delivering the network's IT energy ({R['headline']['gca_it_twh']:.3f} TWh/yr) at PUE 1.25 (1.18-1.30). Network inventory: "
    f"{R['headline']['gca_carbon_mt']*1000:.1f} kt (whole network), {R['headline']['gca_computing_share_mt']*1000:.1f} kt (computing share); "
    f"without export allocation {R['headline']['gca_carbon_unallocated_mt']*1000:.1f} and {R['headline']['gca_computing_share_unallocated_mt']*1000:.1f} kt; "
    f"{R['gca_inventory_grid_2012_2025_mt']*1000:.1f} kt with imports at the unscaled 2012-2025 intensity (before export allocation). Campus heat-reuse study at equal IT: "
    f"{R['campus_heat_reuse']['equal_it_mt']*1000:.1f} kt/yr avoided (8,292 t/yr for the whole campus, conditional).\n")
add(table(ms_, {"TWh/yr": "{:.3f}", "kg CO₂e/MWh": "{:.1f}", "kt CO₂e/yr": "{:.1f}"}))
gy = pd.DataFrame([(y, v) for y, v in R["grid"]["lca_by_year"].items()], columns=["Year", "Life-cycle g CO₂e/kWh"])
add("\n**Table S10.** Annual mean of the hourly French life-cycle grid intensity.\n")
add(table(gy, {"Life-cycle g CO₂e/kWh": "{:.1f}"}))
D = R["architecture_decomposition"]
add("\n**Table S11.** Decomposition: same computing plus the same heat services "
    f"({D['heat_twh_th']*1000:.0f} GWh_th); central heat-pump COP {D['central_hp_cop']}.\n")
add(table(pd.DataFrame([(k, v * 1000) for k, v in D["cells_mt"].items()], columns=["Cell", "kt CO₂e/yr"]), {"kt CO₂e/yr": "{:.1f}"}))
CC = R["community_carbon"]
add("\n**Table S12.** Avoided emissions (kt CO₂e/yr), infrastructure burdens and sensitivities of the net reduction. Credits are gross of the "
    "network's own electricity, which is in the inventory; enteric and manure methane use the biogenic GWP100 of 27.0.\n")
add(table(pd.DataFrame([(k, v * 1000) for k, v in CC["items_mt"].items()] + [("Avoided, total", CC["avoided_mt"] * 1000)]
                       + [("Burden: " + k, -v * 1000) for k, v in CC["burden_items_mt"].items()]
                       + [("Net reduction", CC["total_mt"] * 1000), ("Net reduction, excluding Asparagopsis", CC["excluding_seaweed_mt"] * 1000)]
                       + [(f"Total, {k}", v * 1000) for k, v in CC["sensitivity_total_mt"].items()], columns=["Service", "kt CO₂e/yr"]), {"kt CO₂e/yr": "{:.2f}"}))
add("\nCounterfactual parameters are listed in S10 (sections community_carbon and thermal).\n")
MCs = U["monte_carlo"]
add(f"\n**Table S12b.** Monte Carlo analysis of the consequential balance ({MCs['n']:,} draws; kt CO₂e/yr). Distributions: {MCs['distributions']}. "
    f"Server hardware adds {MCs['hardware_kt']:.1f} kt/yr. Draws are in gca_mc_balance.csv.\n")
lab = {"avoided_kt": "Avoided emissions", "balance_kt": "Balance (parameter uncertainty)", "balance_hw_kt": "Balance with hardware (parameter uncertainty)",
       "balance_market_kt": "Balance (with market displacement and diesel additionality)", "balance_market_hw_kt": "Balance with hardware (with market displacement and diesel additionality)"}
add(table(pd.DataFrame([(lab[k], MCs[k]["p5"], MCs[k]["median"], MCs[k]["p95"], 100 * MCs[k]["prob_negative"]) for k in lab],
                       columns=["Quantity", "5th percentile", "Median", "95th percentile", "Share of draws < 0 (%)"]),
          {"5th percentile": "{:.1f}", "Median": "{:.1f}", "95th percentile": "{:.1f}", "Share of draws < 0 (%)": "{:.0f}"}) + "\n")
HB = U["heat_balance"]
add(f"**Heat balance.** Recovered {HB['recovered_gwh']:,.0f} GWh/yr = delivered to the community network {HB['delivered_gwh']:,.0f} GWh/yr "
    f"(end use {HB['end_use_gwh']:,.0f}, distribution losses {HB['distribution_loss_gwh']:,.0f}) + rejected {HB['rejected_gwh']:,.0f} GWh/yr "
    "(empty dryers and in-canal exchangers; no dry coolers). Heat-service credits use end-use heat.\n")

# ---------------- S5
add("## S5 Community services and economics\n")
E = R["economics"]
add("**Table S13.** Screening ledger (million EUR per year). Server hardware is tenant-owned and excluded.\n")
add(table(pd.DataFrame([("Revenue: " + k, v / EUR / 1e6) for k, v in E["revenue_usd"].items()] + [("Cost: " + k, v / EUR / 1e6) for k, v in E["cost_usd"].items()]
                       + [("Revenue total", E["revenue_total"] / EUR / 1e6), ("Cost total", E["cost_total"] / EUR / 1e6), ("Margin after free services", E["margin_after_free_services"] / EUR / 1e6)],
                       columns=["Item", "M EUR/yr"]), {"M EUR/yr": "{:,.2f}"}))
add(f"\nIn-kind value to residents: €{E['inkind_total']/EUR/1e6:.1f} M/yr. Break-even lease: €{E['breakeven_colo_usd_per_kw_month']/EUR:.0f} per IT kW per month "
    f"(assumed €{PRM['economics']['colo_usd_per_kw_month']['v']/EUR:.0f}). Energy cost: network €{E['gca_energy_usd_per_mwh']/EUR:.0f}/MWh; "
    f"comparator €{E['campus_energy_usd_per_mwh']/EUR:.0f}/MWh. Capital: " + "; ".join(f"{k} €{v/EUR/1e9:.2f} bn" for k, v in E["capex_usd"].items()) + ".\n")
ESn = pd.read_csv(HERE / "gca_economics_sensitivity.csv")
add("\n**Table S13b.** Sensitivity of the screening economics (one change at a time). The cost per tonne excludes servers and the compute lease, so lease "
    "and occupancy do not change it. It is a screening cost of the whole multi-service programme charged to carbon, not a conventional abatement cost.\n")
ESn.columns = ["Case", "Deficit (M EUR/yr)", "Deficit per resident (EUR/yr)", "Cost per t CO₂e (EUR)"]
add(table(ESn, {"Deficit (M EUR/yr)": "{:,.1f}", "Deficit per resident (EUR/yr)": "{:,.0f}", "Cost per t CO₂e (EUR)": "{:,.0f}"}) + "\n")
Wf = R["workforce"]; Rc = R["recovery"]; Sh = R["shelter"]
add("**Recovery employment and animal shelter.** The network offers 30% of hires to people in recovery from addiction, with peer recovery coaches, "
    "testing, funding for treatment gaps and free supervised recovery housing; beds not needed by participants are open to other residents in recovery. "
    "The places are part of the network's jobs, not additional to them. The network also funds an animal shelter and adoption centre run with volunteers. "
    "Costs are screening values (Table S13).\n")
add("**Table S14.** Employment, recovery programme and animal shelter. Greenhouses at 7 FTE per hectare (6-8 in a French public report on heated greenhouses) "
    "and aquaculture at 1.5 FTE per 100 t.\n")
rows = [(f"FTE: {k}", f"{v:.1f}") for k, v in Wf["fte"].items()] + [("FTE total", f"{Wf['total_fte']:.1f}"),
        ("Recovery participants / coaches", f"{Rc['participants']:.1f} / {Rc['coaches']}"), ("Recovery beds (participants + community) / houses", f"{Rc['beds']} / {Rc['houses']}"),
        ("Recovery programme cost", f"€{Rc['total_usd']/EUR/1e6:.2f} M/yr"), ("Shelter animals per year / volunteer hours", f"{Sh['animals_per_year']} / {Sh['volunteer_hours_per_year']:,.0f}"),
        ("Shelter cost", f"€{Sh['total_usd']/EUR/1e6:.2f} M/yr")]
add(table(pd.DataFrame(rows, columns=["Item", "Value"])))
cr = json.loads((HERE / "gca_crops.json").read_text())
add("\n**Specialty crops and pollinators (illustrative, incremental; not in the base case).** Per-site budgets for lion's mane/shiitake, "
    "specialty peppers, lemon verbena, chamomile, lavender, saffron and an apiary with diverse forage (20 hives, 15 kg honey per hive) across "
    f"{cr['sites']} sites. Scenario net contribution (million EUR/yr): " + ", ".join(f"{k} {v['annual_net_usd']/EUR/1e6:+.2f}" for k, v in cr["scenarios"].items()) + ".\n")
tb = json.loads((HERE / "gca_timber.json").read_text())
add(f"**Timber construction (illustrative).** A hybrid timber shell for the nodes stores {tb['stock_tco2']:,.0f} t CO₂ in {tb['wood_volume_m3']:,.0f} m³ of wood; "
    f"with ideal retention the annualised benefit is {tb['annual_total_benefit_t']:,.0f} t CO₂/yr, small against the network inventory; it is not included in any headline.\n")

# ---------------- S6
add("## S6 Per-token, latency and training models\n")
H = pd.read_csv(HERE / "gca_headline.csv")
H["EUR per trillion"] = H.cost_usd_per_trillion / EUR
add("**Table S15.** Life-cycle carbon and cost per trillion delivered tokens (four-year hardware life).\n")
add(table(H[["platform", "scenario", "annual_tokens", "carbon_t_per_trillion", "EUR per trillion", "premium_vs_campus_pct"]].rename(columns={
    "platform": "Platform", "scenario": "Scenario", "annual_tokens": "Tokens/yr", "carbon_t_per_trillion": "t CO₂e per trillion", "premium_vs_campus_pct": "Premium (%)"}),
    {"Tokens/yr": "{:.3e}", "t CO₂e per trillion": "{:.1f}", "EUR per trillion": "{:,.0f}", "Premium (%)": "{:+.1f}"}))
L = json.loads((HERE / "gca_community_ledger.json").read_text())
TS = pd.read_csv(HERE / "gca_token_sensitivity.csv")
TS = TS[TS.platform.isin(["Digital Gardens", "Campus IA"])]
add("\nAbsolute per-token values assume 1,000 tokens per equivalent GPU-second and scale inversely with that rate; ratios between platforms do not change. "
    "Network at 250 / 500 / 2,000 tokens per GPU-second: " + ", ".join(f"{r.t_per_trillion:.1f} t and €{r.usd_per_trillion/EUR/1e6:.2f} M per trillion" for r in TS[TS.platform == "Digital Gardens"].itertuples() if r.tokens_per_gpu_s != 1000) + ".\n")
UT = pd.DataFrame(json.loads((HERE / "gca_uncertainty.json").read_text())["comparator_utilisation"])
add("\n**Table S16b.** Campus IA at higher server utilisation: the same IT energy delivered by fewer servers at a higher mean load (network at 85%).\n")
UT = UT.assign(campus_eur_per_trillion=UT.campus_eur_per_trillion / 1e6, network_eur_per_trillion=UT.network_eur_per_trillion / 1e6, campus_mean_load=100 * UT.campus_mean_load)
UT.columns = ["Campus mean load (%)", "Campus t CO₂e per trillion", "Network t CO₂e per trillion", "Campus M EUR per trillion", "Network M EUR per trillion", "Network premium (%)"]
add(table(UT, {"Campus mean load (%)": "{:.0f}", "Campus t CO₂e per trillion": "{:.1f}", "Network t CO₂e per trillion": "{:.1f}",
               "Campus M EUR per trillion": "{:.3f}", "Network M EUR per trillion": "{:.3f}", "Network premium (%)": "{:.1f}"}) + "\n")
add("\nCosts per trillion tokens are taken from gca_cost.json (four-year capital recovery with bundled sales); the orbital cost in gca_lifecycle_results.json uses a different cost aggregation and differs by up to 2%.\n")
add("\n**Table S16.** Network per-token result with community credit (whole-network inventory incl. community loads + embodied hardware).\n")
add(table(pd.DataFrame([(x["case"], x["credit_mt_y"] * 1000, x["net_mt_y"] * 1000, x["net_t_per_trillion"]) for x in L["main"]],
                       columns=["Case", "Credit (kt/yr)", "Net (kt/yr)", "Net t per trillion"]), {"Credit (kt/yr)": "{:.1f}", "Net (kt/yr)": "{:.1f}", "Net t per trillion": "{:.1f}"}))
lat = pd.read_csv(HERE / "gca_latency.csv")
add("\n**Table S17.** Round-trip latency floors (ms): route length = 1.5 × great-circle distance; 4.9 µs/km single-mode, 3.33 µs/km hollow-core "
    "within 200 km of the nodes; 5 ms common overhead; orbital values assume geometry and do not vary by city.\n")
pv = lat.pivot(index="user", columns="architecture", values="rtt_ms").reset_index().rename(columns={"user": "User city"})
add(table(pv, {c_: "{:.2f}" for c_ in pv.columns if c_ != "User city"}))
T = pd.read_csv(HERE / "gca_training.csv")
run = [m for m in T.model.unique() if m.startswith("GCA-scale")][0]
k = T[(T.model == run) & T.get("headline", True)]
add(f"\n**Table S18.** Training time for the reference run ({run}; 1.25 × 10²⁷ FLOP; 82,509 GPUs; replica 618 GPUs).\n")
add(table(k[["architecture", "configuration", "training_days"]].rename(columns={"architecture": "Architecture", "configuration": "Configuration", "training_days": "Days"}), {"Days": "{:.1f}"}))
add("\nThe training model is hierarchical: whole replicas inside sites, data parallelism outermost across sites, gradients (BF16, 2 bytes per "
    "parameter) reduced over an eight-pair DWDM backbone (64 × 800 Gb/s per pair) with Spectrum-XGS applied as a 1.9× effective-bandwidth ratio "
    "over off-the-shelf Ethernet at 90% efficiency; optimistic overlap hides half of inter-site synchronisation behind computation, conservative "
    "overlap 1/16. Results are computational throughput and do not establish time to equal model quality.\n")

# ---------------- S7
add("## S7 Validation\n")
vw = pd.read_csv(HERE / "gca_validation_wind.csv"); vs = pd.read_csv(HERE / "gca_validation_solar.csv")
add("**Table S19.** Calibrated ERA5 wind fleet and modelled PV against RTE Grand Est output (hourly, UTC; capacity proxy = rolling 30-day 99.5th percentile).\n")
def _r(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return v
    return f"{x:,.0f}" if abs(x) >= 1000 or x == int(x) else f"{x:.3g}"
_vv = pd.concat([vw.assign(series="wind"), vs.assign(series="solar")])[["series", "metric", "value"]]
_vv = _vv[_vv.metric != "series"].assign(value=lambda d: d.value.map(_r))
add(table(_vv))
add("\n![Figure S2. Validation: (a) seasonal and (b) diurnal capacity factors of the model and RTE Grand Est; (c) wind calm-duration distribution; "
    "(d) reconstructed canal temperature against EDF monthly statistics.](FigS_validation.png)\n")
add("The RTE solar proxy overstates the regional capacity factor because the 99.5th-percentile normaliser is below installed capacity in "
    "periods of rapid build-out; correlations are unaffected. The modelled wind fleet sits at the six chosen areas, not at the Grand Est "
    "fleet's locations.\n")

# ---------------- S8
add("## S8 Sensitivities\n")
OT = R["outage_tests"]
add(f"**Table S19b.** Outage tests on the fixed portfolio (firm capacity {OT['firm_capacity_mw']:.0f} MW against a {OT['peak_load_mw']:.0f} MW peak; no paused computing).\n")
add(table(pd.DataFrame([(k, v["unserved_gwh"], v["unserved_hours"], v["max_unserved_mw"], 100 * v["unserved_share_of_window_load"]) for k, v in OT.items() if isinstance(v, dict)],
                       columns=["Test", "Unserved (GWh, 14 yr)", "Hours", "Max (MW)", "Share of window load (%)"]), {"Unserved (GWh, 14 yr)": "{:.1f}", "Max (MW)": "{:.0f}", "Share of window load (%)": "{:.1f}"}))
sc = []
for kw in ("2.3", "9.2"):
    f = HERE / f"gca_results_scaling_{kw}kW.json"
    if f.exists():
        x = json.loads(f.read_text()); hh = x["headline"]
        sc.append((kw, hh["gca_it_twh"], hh["gca_carbon_mt"] * 1000, hh["campus_equal_it_mt"] * 1000, hh["community_reduction_mt"] * 1000, hh["gca_balance_mt"] * 1000,
                   x["heat_network"]["delivered_total_twh"] * 1000, x["gca_dispatch"]["wind_gw"], x["gca_dispatch"]["pv_gw"], x["gca_dispatch"]["battery_gwh"],
                   x["gca_dispatch"]["unserved_twh_total"] * 1000, 100 * x["gca_dispatch"]["flex_share_worst_year"], x["canal_stress"]["summer bias + dry-year flow"]["days_permitted_below_peak"]))
hh = R["headline"]
sc.insert(1 if sc and sc[0][0] == "2.3" else 0, ("4.6", hh["gca_it_twh"], hh["gca_carbon_mt"] * 1000, hh["campus_equal_it_mt"] * 1000, hh["community_reduction_mt"] * 1000, hh["gca_balance_mt"] * 1000,
               R["heat_network"]["delivered_total_twh"] * 1000, R["gca_dispatch"]["wind_gw"], R["gca_dispatch"]["pv_gw"], R["gca_dispatch"]["battery_gwh"],
               R["gca_dispatch"]["unserved_twh_total"] * 1000, 100 * R["gca_dispatch"]["flex_share_worst_year"], R["canal_stress"]["summer bias + dry-year flow"]["days_permitted_below_peak"]))
add("\n**Table S19c.** Scaling of the design value (kW of IT per resident), each case re-optimised over the same search bounds. Community services are sized to the "
    "population and to market caps, so they do not scale with IT. At 9.2 kW no portfolio within the bounds meets the supply rules: the least-cost result at the "
    "upper bounds leaves energy unserved and pauses more than 1% of computing, and the stressed canal limit binds on some days.\n")
_cols = ["kW/resident", "IT (TWh/yr)", "Inventory (kt)", "Campus equal IT (kt)", "Net reduction (kt)", "Balance (kt)", "Heat used (GWh)", "Wind (GW)", "PV (GW)",
         "Battery (GWh)", "Unserved (GWh, 14 yr)", "Paused, worst year (%)", "Stressed canal days < peak"]
add(table(pd.DataFrame(sc, columns=_cols), {**{c_: "{:.1f}" for c_ in _cols[1:12]}, "IT (TWh/yr)": "{:.2f}"}) + "\n")
wcases = pd.read_csv(HERE / "gca_validation_wind_cases.csv")
add("**Table S20.** Portfolio re-optimised for wind cases.\n")
add(table(wcases, {"wind_gw": "{:.1f}", "pv_gw": "{:.1f}", "battery_gwh": "{:.1f}", "annual_cost_musd": "{:.1f}", "cost_change_pct": "{:+.1f}", "carbon_mt": "{:.4f}"}))
sd = pd.DataFrame(R["gca_dispatch_sensitivity"]).T.reset_index().rename(columns={"index": "Case (fixed portfolio)"})
add("\n**Table S21.** Fixed-portfolio sensitivities.\n")
add(table(sd, {c_: "{:.4f}" for c_ in sd.columns if c_ != "Case (fixed portfolio)"}))
add(f"\nHVO carbon intensity: inventory {', '.join(f'{k} {v*1000:.1f} kt' for k, v in R['fuel_evidence']['gca_carbon_mt_by_hvo_ci'].items())}. "
    f"Doubling all heat-market caps: delivered heat {R['heat_sensitivity']['market caps x2']['delivered_twh']*1000:.0f} GWh/yr, community reduction "
    f"{R['heat_sensitivity']['market caps x2']['community_reduction_mt']*1000:.1f} kt/yr.\n")

# ---------------- S9
add("## S9 Deviations from the original plan and data gaps\n")
add("1. A power-purchase agreement with existing Rhine hydroelectric plants was considered and dropped: the output of existing plants is not "
    "additional, so contracting it would move low-carbon electricity from other consumers rather than reduce emissions.\n"
    "2. Rhine discharge is observed only from 5 January 2024; earlier days use the 2024–2025 day-of-year climatology, which does not represent dry years.\n"
    "3. No measured daily canal temperature was available; the series is reconstructed from air temperature and calibrated on seven EDF monthly reports.\n"
    "4. PVGIS hourly series could not be downloaded; PV is computed from ERA5 irradiance.\n"
    "5. The model period starts in 2012 because RTE hourly data are used for import and comparator intensities.\n"
    "6. The canal centreline is approximate (seven points) and is used only for pipe lengths and the map.\n"
    "7. Nearly all wind comes from plateaus outside Alsace (Lorraine, Meuse, Haute-Marne) and would rely on the RTE transmission network; no power-flow study was made.\n"
    "8. Wind uses ERA5 100 m speed extrapolated to a 120 m hub with an hourly shear exponent from the 10-100 m profile (0.05-0.40); PV applies a 1.10 "
    "plane-of-array gain for fixed tilted modules relative to horizontal irradiance.\n")

# ---------------- S10
add("## S10 Parameter register\n")
add("Every parameter of gca_parameters.json with its value and source ('asm' = author screening assumption). Money in US dollars as held in the model (1.10 US$/€); "
    "volumes held in US gallons in the code are shown here converted to litres, and fuel economy to L/100 km.\n")
rows = []
for sec, dd in PRM.items():
    if not isinstance(dd, dict):
        continue
    for kk, v in dd.items():
        if isinstance(v, dict) and "v" in v:
            val = v["v"]; val = json.dumps(val) if isinstance(val, (dict, list)) else val
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if kk.endswith("_mgal") or "mgal" in kk:
                    val = f"{val * 3.78541:.3g} ML"; kk = kk.replace("_mgal", "_ml")
                elif "per_gal" in kk:
                    val = f"{val / 3.78541:.3g} per L"; kk = kk.replace("per_gal", "per_l")
                elif "gal" in kk:
                    val = f"{val * 3.78541:.3g} L"; kk = kk.replace("gal", "l")
                elif kk.endswith("mpg"):
                    val = f"{235.215 / val:.2f} L/100 km"; kk = kk.replace("mpg", "l_per_100km")
            src = v.get("src") or ("assumption: " + str(v.get("asm"))) if (v.get("src") or v.get("asm")) else ""
            rows.append((f"{sec}.{kk}", str(val)[:60], str(src)[:160]))
add(table(pd.DataFrame(rows, columns=["Parameter", "Value", "Source"])))

txt = "\n".join(S) + "\n"
txt = txt.replace('Digital Gardens method default', 'design default').replace('Digital Gardens (29 sites)', 'GCA network (29 sites)').replace('| Digital Gardens |', '| GCA network |').replace('Digital Gardens (SMF)', 'GCA network (SMF)').replace('Digital Gardens (hollow-core fibre)', 'GCA network (hollow-core fibre)')
OUT.write_text(txt, encoding="utf-8")
print("wrote", OUT)
