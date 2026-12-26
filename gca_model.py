#!/usr/bin/env python3
"""
gca_model.py -- Les Jardins Numeriques du Grand Canal d'Alsace (29 communes of CC Alsace Rhin Brisach, Haut-Rhin)
                vs. Campus IA (1.4 GW AI campus, Fouju, Seine-et-Marne, on the French grid)

Run after gca_fetch_data.py and gca_prepare_data.py:      python3 gca_model.py
Without the downloaded data the script still runs every data-independent ledger and marks the hourly results PENDING_DATA.
It never invents weather.

All inputs: gca_parameters.json, gca_communities.csv, gca_wind_sites.csv, gca_river_map.json, gca_era5_*.csv.gz,
gca_grid_hourly.csv.gz, gca_river_flow_rhine.csv, gca_river_temp_gca.csv.  All outputs are written flat:
  gca_results.json, gca_results_summary.md, gca_hourly_dispatch_central.csv.gz, gca_node_heat_use.csv, gca_node_rejection.csv
"""
import json, os, math, os, sys, time
from pathlib import Path
import numpy as np
import gca_thermal as th
import pandas as pd

HERE = Path(os.environ.get("GCA_DIR", Path(__file__).resolve().parent))
VERSION = "GCA-CAMPUSIA-v1.1"
MMBTU_PER_TWH = 3.412e6           # 1 TWh = 3.412e12 Btu
MMBTU_PER_BCF = 1.037e6
HRS = 8760


# ----------------------------------------------------------------------------- inputs
def load_params(path=HERE / "gca_parameters.json"):
    raw = json.loads(Path(path).read_text())
    flat = {}
    for sec, d in raw.items():
        if not isinstance(d, dict):
            flat[sec] = d; continue
        for k, v in d.items():
            if isinstance(v, dict) and "v" in v:
                flat[f"{sec}.{k}"] = v["v"]
                for alt in ("low", "high"):
                    if alt in v:
                        flat[f"{sec}.{k}.{alt}"] = v[alt]
    return flat


def load_nodes():
    c = pd.read_csv(HERE / "gca_communities.csv")
    assert len(c) == 29, "network must have the 29 communes of CC Alsace Rhin Brisach"
    kw = float(os.environ.get("GCA_KW_PER_RESIDENT", "4.6"))       # scaling test of the 4.6 kW-per-resident design value
    if kw != 4.6:
        c = c.copy(); c["it_mw"] = c.population * kw / 1000; c["facility_mw"] = c.it_mw / 0.87
    return c


def crf(r, n):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


# ----------------------------------------------------------------------------- A. Campus IA gas ledger
def gas_ledger(P, twh, eff, leak):
    """Combustion CO2 + upstream CH4 (CO2e) for gas electricity of `twh` at HHV efficiency `eff`."""
    fuel = twh / eff * MMBTU_PER_TWH
    co2 = fuel * P["campus.co2_kg_per_mmbtu"] / 1e9
    ch4_kg = fuel * P["campus.ch4_kg_per_mmbtu_gas"] * leak / (1 - leak)
    ch4e = ch4_kg * P["campus.ch4_gwp100"] / 1e9
    return dict(electric_twh=twh, gas_fuel_twh_hhv=twh / eff, gas_bcf_per_day=fuel / MMBTU_PER_BCF / 365,
                co2_mt=co2, ch4_mt_co2e=ch4e, total_mt_co2e=co2 + ch4e,
                kg_co2e_per_mwh=(co2 + ch4e) * 1e9 / (twh * 1e6),
                nonelectric_heat_twh=twh / eff - twh)


def load_grid(times=None):
    """Hourly French grid intensity (kg CO2e/MWh): 'lca' (eCO2mix mix x IPCC AR5 life-cycle factors) and 'direct' (RTE
    taux_co2). Returned aligned to `times` (UTC) when given."""
    f = HERE / "gca_grid_hourly.csv.gz"
    if not f.exists():
        return None
    g = pd.read_csv(f, parse_dates=["time_utc"]).set_index("time_utc")
    g = g[~g.index.duplicated()].sort_index()
    if times is None:
        return g
    idx = pd.DatetimeIndex(times)
    a = g.reindex(idx).interpolate(limit=24, limit_direction="both")
    a = a.fillna(g.groupby([g.index.month, g.index.hour]).transform("mean").mean())
    return dict(lca=a.lca_g_per_kwh.to_numpy(float), direct=a.direct_g_per_kwh.to_numpy(float))


def grid_kg_per_mwh(P, G=None, case=None, years=None):
    """Mean flat-load French grid intensity (kg/MWh) for the comparator."""
    case = case or P.get("campus.grid_case", "lca")
    if G is None:
        return P["gca.grid_import_kg_per_kwh"] * 1000
    x = G[case] if isinstance(G, dict) else G[f"{case}_g_per_kwh"].to_numpy()
    if years is not None and not isinstance(G, dict):
        x = G.loc[G.index.year.isin(years), f"{case}_g_per_kwh"].to_numpy()
    return float(np.nanmean(x))


def grid_ledger(P, twh, kg_mwh, label):
    t = twh * kg_mwh / 1e3
    return dict(electric_twh=twh, total_mt_co2e=t, kg_co2e_per_mwh=kg_mwh, basis=label)


def campus_cases(P, G=None):
    """Campus IA absolute footprint on the French grid (no on-site generation)."""
    af = P["campus.average_output_fraction"]; out = {}
    g_all = load_grid()
    rec = list(range(2023, 2026))
    for lab, gw in (("1.4 GW Fouju campus", P["campus.nameplate_gw"]), ("3 GW national programme", P["campus.national_programme_gw"])):
        twh = gw * af * HRS / 1000
        if g_all is not None:
            out[f"{lab} | grid life-cycle 2012-2025"] = grid_ledger(P, twh, grid_kg_per_mwh(P, g_all, "lca"), "lca 2012-2025")
            out[f"{lab} | grid life-cycle 2023-2025"] = grid_ledger(P, twh, grid_kg_per_mwh(P, g_all, "lca", rec), "lca 2023-2025")
            out[f"{lab} | grid direct (RTE) 2012-2025"] = grid_ledger(P, twh, grid_kg_per_mwh(P, g_all, "direct"), "direct 2012-2025")
        else:
            out[f"{lab} | grid assumption"] = grid_ledger(P, twh, grid_kg_per_mwh(P), "parameter")
    return dict(cases=out, pue=P["campus.pue"], nameplate_gw=P["campus.nameplate_gw"],
                water_m3_per_year=P["campus.it_mw"] / 96.0 * P["campus.water_m3_per_dc_yr"])


CAMPUS_KEY = "1.4 GW Fouju campus | grid life-cycle 2012-2025"


# ----------------------------------------------------------------------------- B. GCA annual service ledger
def gca_annual(P, nodes):
    pop = float(nodes.population.sum()); mw = float(nodes.facility_mw.sum())
    lf = P["gca.facility_load_factor"]
    fac_twh = mw * lf * HRS / 1e6
    hh = pop / P["community.persons_per_household"]
    # food
    produce_t = pop * P["community.produce_kg_per_person"] / 1000
    seafood_t = pop * P["community.seafood_kg_per_person"] / 1000
    gh_m2 = produce_t * 1000 / P["community.greenhouse_yield_kg_m2"]
    # heat services fed directly from the ~60 C loop (no heat pumps); annual caps here, sizes from gca_thermal LP
    heat = th.caps_twh(P, dict(population=pop, households=hh, food_greenhouse_m2=gh_m2, seafood_t=seafood_t, facility_twh=fac_twh))
    recoverable = fac_twh * P["gca.liquid_heat_capture_fraction"]
    src_use = sum(heat.values()); residual = recoverable - src_use
    sw = th.seaweed_market(P)
    ev_n = pop * (P["community.shared_ev_per_person"] + P["community.resident_ev_per_person"])
    ev_shared = pop * P["community.shared_ev_per_person"]
    elec = {
        "data-centre facilities": fac_twh,
        "RAS seafood (free)": seafood_t * 1000 * P["community.ras_elec_kwh_per_kg"] / 1e9,
        "RAS seafood (market)": P["thermal.market_seafood_cap_t"] * P["thermal.cap_multiplier"] * 1000 * P["community.ras_elec_kwh_per_kg"] / 1e9,
        "greenhouse lighting (free produce)": gh_m2 * P["community.greenhouse_light_kwh_m2"] / 1e9,
        "greenhouse lighting (market produce)": P["thermal.market_greenhouse_cap_t"] * P["thermal.cap_multiplier"] * 1000 / P["community.greenhouse_yield_kg_m2"] * P["community.greenhouse_light_kwh_m2"] / 1e9,
        "Asparagopsis pumping/aeration": sw["t_dw_cap"] * 1000 * P["thermal.seaweed_elec_kwh_per_kg_dw"] / 1e9,
        "free EV charging": ev_n * P["community.ev_mwh_per_vehicle"] / 1e6,
        "dry-cooler fans (planning: all residual to air)": max(residual, 0) * P["thermal.fan_kwh_per_kwh_th"],
    }
    biogas_twh_th = pop * P["community.digester_feed_t_per_person"] * P["community.biogas_kwh_per_t_feed"] / 1e9
    ev_miles = ev_n * P["community.ev_mwh_per_vehicle"] * P["community.ev_miles_per_mwh"]
    shared_ev_miles = ev_shared * P["community.ev_mwh_per_vehicle"] * P["community.ev_miles_per_mwh"]
    ev_co2_avoided_mt = ev_miles / P["community.ice_mpg"] * P["community.gasoline_kgco2_per_gal"] / 1e9
    return dict(population=pop, households=hh, facility_mw=mw, facility_twh=fac_twh,
                it_twh=fac_twh * P["gca.it_share_of_facility"],
                produce_t=produce_t, seafood_t=seafood_t, food_greenhouse_m2=gh_m2,
                heat_demand_twh_th=heat, heat_total_twh_th=sum(heat.values()),
                heat_pump_elec_twh={}, recoverable_liquid_heat_twh=recoverable,
                heat_from_loop_twh=src_use, residual_heat_for_river_or_air_twh=residual,
                residual_share_of_recoverable=residual / recoverable,
                air_side_heat_twh=fac_twh * (1 - P["gca.liquid_heat_capture_fraction"]),
                electricity_twh=elec, electricity_total_twh=sum(elec.values()),
                distilled_m3_per_year=pop * P["community.distilled_l_per_person_day"] * 365 / 1000,
                shared_evs=pop * P["community.shared_ev_per_person"], resident_evs_on_free_charging=pop * P["community.resident_ev_per_person"],
                ev_miles=ev_miles, shared_ev_miles=shared_ev_miles, ev_tailpipe_co2_avoided_mt=ev_co2_avoided_mt,
                biogas_twh_th=biogas_twh_th,
                subsidised_fuel_mgal=P["community.subsidised_renewable_fuel_mgal"])


# ----------------------------------------------------------------------------- C. River return-loop limits
def river_allowance_mw(P, q_m3s, t_c):
    """Heat (MW_th) GCA may reject to the Grand Canal d'Alsace with flow q (m3/s) and background daily-mean temperature t (C).
    Below the criterion: fully mixed heating <= min(share x 3 C, 28 C - T), after ASN decision 2018-DC-0638 for the
    former Fessenheim plant (daily mean after mixing <= 28 C; heating <= 3 C); GCA uses `chronic_mixing_flow_share` (10%)
    of the 3 C heating limit.  At/above the criterion: zero."""
    q = np.asarray(q_m3s, float); t = np.asarray(t_c, float)
    rc = P["river.rho_cp_mj_per_m3_k"]; crit = P["river.criterion_c"]
    below = np.minimum(P["river.chronic_mixing_flow_share"] * P["river.max_heating_c"], np.maximum(crit - t, 0.0))
    mw_below = rc * q * below
    warm = P["river.cumulative_allowance_c"] * P["river.gca_share_of_cumulative"] * P.get("river.warm_allowance_enabled", 0)
    mw_warm = rc * q * warm
    return np.where(t < crit, mw_below, mw_warm)


def river_table(P):
    rows = []
    for t in (4, 8, 12, 16, 20, 24, 26, 27, 27.8, 28, 29):
        rows.append(dict(background_c=t, mw_th_per_1000_m3s=float(river_allowance_mw(P, 1000.0, t))))
    return rows


# ----------------------------------------------------------------------------- D. Workforce, recovery, shelter, economics
def workforce(P, A, renew_gw):
    fte = {
        "data-centre operations": A["facility_mw"] / 1000 * P["workforce.facility_fte_per_gw"],
        "food: greenhouses (free + market)": A.get("greenhouse_ha_total", 0.0) * P["workforce.greenhouse_fte_per_ha"],
        "food: aquaculture (free + market)": A.get("seafood_t_total", 0.0) / 100 * P["workforce.ras_fte_per_100t"],
        "free EV fleet and charging": A["shared_evs"] / 150 * P["workforce.ev_fleet_fte_per_150_vehicles"],
        "hot water, distillation, drying, canal loop": P["workforce.heat_water_fte"],
        "wind, solar, storage, renewable-fuel engines": renew_gw * P["workforce.energy_fte_per_gw_renewable"],
    }
    total = sum(fte.values())
    return dict(fte=fte, total_fte=total, fte_per_gw_facility=total / (A["facility_mw"] / 1000))


def recovery(P, W, A, bed_cost=None):
    bed_cost = P["recovery.bed_cost_usd_month"] if bed_cost is None else bed_cost
    initial = W["total_fte"] * P["workforce.recovery_priority_share"]
    yearly_new = W["total_fte"] * P["workforce.annual_turnover"] * P["workforce.recovery_priority_share"]
    parts = initial                                            # steady-state participants on payroll
    coaches = math.ceil(parts / P["recovery.coach_ratio"])
    beds_emp = parts * P["recovery.beds_per_participant"]
    beds_comm = A["population"] / 1000 * P["recovery.community_beds_per_1000_residents"]
    beds = math.ceil(beds_emp + beds_comm)
    houses = math.ceil(beds / P["recovery.beds_per_house"])
    cost = {
        "peer recovery coaches": coaches * P["recovery.coach_cost_usd"],
        "random testing (opioid-agonist-treatment aware)": parts * P["recovery.tests_per_year"] * P["recovery.test_cost_usd"],
        "treatment gap funding": parts * P["recovery.treatment_gap_usd_per_participant"],
        "paid return-to-treatment leave": parts * P["recovery.recurrence_rate_per_year"] *
                                          P["recovery.return_to_work_leave_weeks"] / 52 * P["workforce.mean_loaded_wage_usd"],
        "supervised recovery housing (free to residents)": beds * bed_cost * 12,
    }
    return dict(participants=parts, new_participants_per_year=yearly_new, coaches=coaches,
                beds_for_participants=beds_emp, beds_for_community=beds_comm, beds=beds, houses=houses,
                cost_usd=cost, total_usd=sum(cost.values()),
                housing_usd_low=beds * P["recovery.bed_cost_usd_month.low"] * 12,
                housing_usd_high=beds * P["recovery.bed_cost_usd_month.high"] * 12)


def shelter(P, R):
    """Animal shelter and adoption center staffed by a veterinarian and an assistant, with optional volunteering by
    recovery-programme participants (purpose and routine; never a condition of employment or housing)."""
    n = P["shelter.centers"]
    cost = {
        "veterinarian": n * P["shelter.veterinarian_loaded_usd"],
        "veterinary assistant": n * P["shelter.vet_assistant_loaded_usd"],
        "animal care (food, vaccines, spay/neuter, microchips)": n * P["shelter.animals_per_year"] * P["shelter.care_usd_per_animal"],
        "operating overhead": n * P["shelter.operating_overhead_usd"],
        "building (annuity)": n * P["shelter.building_capex_usd"] * crf(P["economics.discount_rate"], P["shelter.life_years"]),
    }
    vols = R["participants"] * P["shelter.volunteer_share_of_participants"]
    hours = vols * P["shelter.volunteer_hours_per_week"] * 52
    return dict(cost_usd=cost, total_usd=sum(cost.values()), capex_usd=n * P["shelter.building_capex_usd"],
                animals_per_year=n * P["shelter.animals_per_year"], volunteers=vols, volunteer_hours_per_year=hours,
                volunteer_fte_equivalent=hours / 2080)


def economics(P, A, R, W, port, SH=None, served_twh=None, nodes=None, TH=None):
    r, n = P["economics.discount_rate"], P["economics.life_years"]
    a = crf(r, n)
    it_kw = A["facility_mw"] * 1000 * P["gca.it_share_of_facility"]
    dl = (TH or {}).get("delivered_twh") or A["heat_demand_twh_th"]
    sw_t = (TH or {}).get("seaweed_t_dw", 0.0); mg_t = (TH or {}).get("market_greenhouse_t", 0.0); ms_t = (TH or {}).get("market_seafood_t", 0.0)
    ind_twh = dl.get("food-processing preheat", 0) + dl.get("pulp-mill preheat", 0) + dl.get("lumber kilns", 0)
    rev = {
        "compute lease (IT kW)": it_kw * P["economics.colo_usd_per_kw_month"] * 12 * P["economics.occupancy"],
        "surplus electricity sales": port["export_twh"] * 1e6 * P["gca.grid_sale_usd_per_mwh"],
        "market greenhouse produce": mg_t * 1000 * P["economics.market_produce_usd_kg"],
        "market seafood": ms_t * 1000 * P["economics.market_seafood_usd_kg"],
        "dried Asparagopsis to farmers (subsidised price)": sw_t * 1000 * P["economics.seaweed_farmer_price_usd_kg"],
        "heat sold to food processors and mills": ind_twh * 1e6 * P["economics.industrial_heat_usd_per_mwh"],
        "discounted farm drying fees": dl.get("farm drying (discounted)", 0) * 1e6 * P["economics.displaced_fuel_usd_per_mwh_th"] * (1 - P["thermal.farm_drying_discount"]),
    }
    dc_capex = A["facility_mw"] * P["economics.dc_capex_usd_per_mw"]
    en_capex = (port["wind_gw"] * 1e6 * P["economics.wind_capex_usd_per_kw"] + port["pv_gw"] * 1e6 * P["economics.pv_capex_usd_per_kw"]
                + port["battery_gwh"] * 1e6 * P["economics.battery_capex_usd_per_kwh"] + P["gca.backup_engine_mw"] * 1e3 * P["economics.engine_capex_usd_per_kw"])
    gh_m2_all = A["food_greenhouse_m2"] + mg_t * 1000 / P["community.greenhouse_yield_kg_m2"]
    sw_m2 = sw_t * th.seaweed_market(P)["m2_per_t"]
    food_capex = gh_m2_all * P["economics.greenhouse_capex_usd_m2"] + (A["seafood_t"] + ms_t) * 1000 * P["economics.ras_capex_usd_per_kg_yr"] \
                 + sw_m2 * P["economics.seaweed_capex_usd_m2"]
    connected = A["households"] * P["thermal.space_heat_connection_rate"]
    dry_twh = dl.get("farm drying (discounted)", 0) + dl.get("lumber kilns", 0) + sw_t * th.seaweed_market(P)["kwh_dry_per_kg"] / 1e6
    cows = P["thermal.dairy_cows_in_catchment"]
    heat_capex = A["households"] * P["economics.dhw_connection_capex_usd"] + connected * P["economics.space_heat_capex_usd_per_household"] \
                 + A["distilled_m3_per_year"] / 365 * P["economics.med_capex_usd_per_m3_day"] \
                 + dry_twh * 1e9 / 2000 * P["economics.dryer_capex_usd_per_kw_th"] \
                 + (dl.get("food-processing preheat", 0) + dl.get("pulp-mill preheat", 0)) * 1e9 / HRS * P["economics.lumber_pulp_hx_capex_usd_per_kw_th"] \
                 + (TH or {}).get("ptes_capex_usd", 0.0) + cows * P["economics.digester_capex_usd_per_cow"] \
                 + (float(nodes.return_pipe_km.sum()) if nodes is not None and "return_pipe_km" in nodes else 0.0) * P["river.return_pipe_capex_usd_per_km"]
    n_hyb = A["population"] * P["community_carbon.free_hybrid_per_person"]
    biogas_mwh = cows * P["thermal.biogas_mwh_ch4_per_cow_yr"]
    cost = {
        "data-centre capital (annuity) + O&M": dc_capex * (a + P["economics.dc_opex_share_of_capex"]),
        "energy portfolio capital (annuity) + O&M": en_capex * (a + P["economics.renewable_om_share"]),
        "renewable fuel + imports": port["fuel_cost_usd"] + port["import_cost_usd"],
        "food, seafood and seaweed capital (annuity)": food_capex * a,
        "free produce + seafood operating cost": A["produce_t"] * 1000 * P["economics.produce_cost_usd_kg"] + A["seafood_t"] * 1000 * P["economics.seafood_cost_usd_kg"],
        "market produce, seafood and seaweed operating cost": mg_t * 1000 * P["economics.produce_cost_usd_kg"] + ms_t * 1000 * P["economics.seafood_cost_usd_kg"] + sw_t * 1000 * P["economics.seaweed_opex_usd_kg"],
        "free hot water + heat network, dryers, digesters, PTES (annuity)": heat_capex * a,
        "chloramine dosing + monitoring, digester leak detection": A["households"] * P["economics.dhw_chloramine_opex_usd_per_household_yr"] + P["economics.digesters"] * P["economics.leak_detection_usd_per_digester_yr"],
        "free biogas (upgrading + delivery)": biogas_mwh * P["economics.biogas_upgrading_usd_per_mwh"] * P["community_carbon.free_biogas_to_residents"],
        "free EVs and hybrids (annuity) + upkeep": A["shared_evs"] * (P["economics.ev_capex_usd"] * crf(r, P["economics.ev_life_years"]) + P["economics.ev_om_usd_yr"])
                                                     + n_hyb * (P["economics.hybrid_capex_usd"] * crf(r, P["economics.hybrid_life_years"]) + P["economics.ev_om_usd_yr"]),
        "renewable-fuel subsidy to residents": A["subsidised_fuel_mgal"] * 1e6 * P["community.fuel_subsidy_usd_per_gal"],
        "addiction-recovery employment + recovery housing": R["total_usd"],
        "Animal shelter and adoption center": SH["total_usd"] if SH else 0.0,
        # food operating costs (produce_cost_usd_kg, seafood_cost_usd_kg) already include labour, so payroll excludes food FTE
        "payroll (non-food FTE)": (W["total_fte"] - sum(v for k, v in W["fte"].items() if k.startswith("food:"))) * P["workforce.mean_loaded_wage_usd"],
    }
    inkind = {
        "free produce": A["produce_t"] * 1000 * P["economics.produce_value_usd_kg"],
        "free seafood": A["seafood_t"] * 1000 * P["economics.seafood_value_usd_kg"],
        "free household hot water + space heat": (dl.get("free household hot water", 0) + dl.get("space heat (connected buildings)", 0)) / (1 + P["thermal.network_loss"]) * 1e6 * P["economics.heat_value_usd_per_mwh"],
        "free biogas": biogas_mwh * P["economics.heat_value_usd_per_mwh"] * P["community_carbon.free_biogas_to_residents"],
        "free EV charging + shared EV use": A["ev_miles"] / P["community.ice_mpg"] * P["community.gasoline_usd_per_gal"],
    }
    # Campus IA comparator for the same electric service: French large-consumer grid electricity (energy cost only)
    L = served_twh if served_twh else A["electricity_total_twh"]
    campus_energy_cost = L * 1e6 * P["economics.campus_energy_usd_per_mwh"]
    gca_energy_cost = cost["energy portfolio capital (annuity) + O&M"] + cost["renewable fuel + imports"] - rev["surplus electricity sales"]
    other_rev = sum(rev.values()) - rev["compute lease (IT kW)"]
    breakeven = (sum(cost.values()) - other_rev) / (it_kw * 12 * P["economics.occupancy"])
    services = sum(cost[k] for k in cost if k.startswith(("food", "free", "chloramine", "renewable-fuel subsidy", "addiction", "Animal")))
    return dict(revenue_usd=rev, revenue_total=sum(rev.values()), cost_usd=cost, cost_total=sum(cost.values()),
                free_services_cost_usd=services,
                gca_energy_cost_usd=gca_energy_cost, campus_energy_cost_usd=campus_energy_cost,
                gca_energy_usd_per_mwh=gca_energy_cost / (L * 1e6), campus_energy_usd_per_mwh=campus_energy_cost / (L * 1e6),
                breakeven_colo_usd_per_kw_month=breakeven,
                deficit_usd=sum(cost.values()) - sum(rev.values()),
                note_inkind="In-kind value is a social benefit to residents, not revenue; it cannot pay the deficit.",
                revenue_at_high_colo=sum(rev.values()) + it_kw * 12 * P["economics.occupancy"] * (P["economics.colo_usd_per_kw_month_high"] - P["economics.colo_usd_per_kw_month"]),
                margin_after_free_services=sum(rev.values()) - sum(cost.values()),
                inkind_value_usd=inkind, inkind_total=sum(inkind.values()),
                capex_usd=dict(data_centre=dc_capex, energy=en_capex, food=food_capex, heat_water_river=heat_capex),
                note="Screening ledger with author assumptions; not an investment case. Server hardware is tenant-owned and excluded.")


# ----------------------------------------------------------------------------- E. Weather -> capacity factors
def power_curve(v, cut_in=3.0, rated=11.5, cut_out=25.0):
    v = np.asarray(v, float)
    p = np.clip((v ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3), 0, 1)
    p[(v < cut_in) | (v >= cut_out)] = 0.0
    return p


def wind_cf_from_era5(df, hub=120.0, losses=0.12, beta=1.0):
    v100 = df["wind_speed_100m"].to_numpy(float) * beta; v10 = np.maximum(df["wind_speed_10m"].to_numpy(float), 0.5)
    alpha = np.clip(np.log(np.maximum(v100 / beta, 0.5) / v10) / np.log(10.0), 0.05, 0.40)
    vh = v100 * (hub / 100.0) ** alpha
    return power_curve(vh) * (1 - losses)


def pv_cf_from_era5(df, derate=0.84, gamma=-0.0035):
    ghi = np.clip(df["shortwave_radiation"].to_numpy(float), 0, None)
    tc = df["temperature_2m"].to_numpy(float) + 0.03 * ghi
    return np.clip(ghi / 1000.0 * 1.10 * derate * (1 + gamma * (tc - 25.0)), 0, 1)


def _drop_feb29(df):
    t = pd.to_datetime(df["time_utc"])
    return df.loc[~((t.dt.month == 2) & (t.dt.day == 29))].reset_index(drop=True)


def load_weather(nodes, sites, y0, y1):
    cell = dict(zip(nodes.community, nodes.era5_point)) if "era5_point" in nodes else {}
    if "era5_point" in sites:
        cell.update(zip(sites.wind_site, sites.era5_point))
    def rd(name):
        import re
        key = cell.get(name, re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_'))
        f = HERE / f"gca_era5_{key}.csv.gz"
        if not f.exists():
            return None
        df = pd.read_csv(f); t = pd.to_datetime(df["time_utc"])
        df = df[(t.dt.year >= y0) & (t.dt.year <= y1)]
        df = _drop_feb29(df); num = df.columns.drop("time_utc")
        df[num] = df[num].apply(pd.to_numeric, errors="coerce").interpolate(limit=6).ffill().bfill()
        return df
    W = {s: rd(s) for s in sites.wind_site}; N = {c: rd(c) for c in nodes.community}
    missing = [k for k, v in {**W, **N}.items() if v is None]
    if missing:
        return None, missing
    lens = {len(v) for v in {**W, **N}.values()}
    if len(lens) != 1:
        return None, [f"unequal series lengths {sorted(lens)}"]
    return dict(wind=W, nodes=N, time=pd.to_datetime(next(iter(N.values()))["time_utc"]).to_numpy()), []


# ----------------------------------------------------------------------------- F. Hourly heat cascade + river per node
def _river_daily(kind, site, days):
    """Daily river series from gca_prepare_data.py: flow (m3/s) or temperature (daily mean, C)."""
    f = HERE / ("gca_river_flow_rhine.csv" if kind == "flow" else f"gca_river_temp_{site}.csv")
    if not f.exists():
        return None
    d = pd.read_csv(f); d["date"] = pd.to_datetime(d["date"])
    col = "q_m3s" if kind == "flow" else "t_mean_c"
    v = pd.to_numeric(d[col], errors="coerce"); v.index = d["date"]
    if kind == "flow" and os.environ.get("GCA_TOTAL_RHINE") != "1":
        P_ = load_params(); summer = v.index.month.isin([4, 5, 6, 7, 8, 9])
        res_ = np.where(summer, P_["river.old_rhine_reserved_summer_m3s"], P_["river.old_rhine_reserved_winter_m3s"])
        v = (v - res_ - P_["river.agricultural_withdrawal_m3s"]).clip(lower=0)          # canal flow, not total Rhine
    if kind == "flow" and "observed" in d:
        v = v.where(d["observed"].to_numpy() == 1) if os.environ.get("GCA_FLOW_OBSERVED_ONLY") == "1" else v
    return v[~v.index.duplicated()].sort_index().reindex(days)


def _doy_clim(series_list, days):
    """Day-of-year climatology (31-day smoothed) built from whichever records exist."""
    s = pd.concat([x.dropna() for x in series_list if x is not None and x.notna().any()])
    if s.empty:
        return None
    clim = s.groupby(s.index.dayofyear).mean().reindex(range(1, 367)).interpolate(limit_direction="both")
    clim = pd.concat([clim.iloc[-15:], clim, clim.iloc[:15]]).rolling(31, center=True).mean().iloc[15:-15]
    clim.index = range(1, 367)
    return pd.Series(clim.reindex(days.dayofyear).to_numpy(), index=days)


def _first_series(sites, days, kind, system, P):
    """First candidate series with data. kind 'flow' -> daily mean discharge (m3/s); 'temp' -> daily mean temperature
    (the ASN criterion is a daily mean after mixing). Returns (series, source, metric)."""
    for site in sites:
        v = _river_daily(kind, site, days)
        if v is not None and v.notna().sum() > 365:
            if kind == "flow":
                return v, "Hub'Eau A040000101 Rhine at Breisach (2024-2025) + day-of-year climatology", "daily mean flow"
            return v, "ERA5 air-temperature reconstruction calibrated to EDF Fessenheim monthly data", "daily mean (reconstructed)"
    return None, None, "none"


def _increment(rule, t, P=None):
    """ASN-style fixed heating limit (3 C, daily mean after mixing)."""
    return np.full_like(np.asarray(t, float), P["river.max_heating_c"] if P else 3.0)


def load_river(P, nodes, wx, A=None):
    """Segments in discharge order (gca_river_map.json). For each day and segment:
    upstream GCA warming dT_up = (heat discharged upstream)/(rho cp Q)  [carried fully mixed, no atmospheric loss];
    allowance = rho cp Q * min(share x 3 C, crit - T - dT_up), shared by facility MW; zero when T + dT_up >= 28 C.
    Each node is assumed to discharge min(allowance, its mean residual heat) when propagating heat downstream."""
    mp = HERE / "gca_river_map.json"
    if not mp.exists():
        return None, "gca_river_map.json missing", {}
    cfg = json.loads(mp.read_text()); segs = cfg["segments"]
    t = pd.DatetimeIndex(wx["time"]); days = pd.DatetimeIndex(t.normalize().unique()); hour_day = t.normalize()
    mw = nodes.set_index("community").facility_mw; pop = nodes.set_index("community").population
    rc = P["river.rho_cp_mj_per_m3_k"]; mix = P["river.chronic_mixing_flow_share"]
    if A is not None:
        loop_use = A["heat_from_loop_twh"] * 1e6 / HRS
        resid = {c: mw[c] * P["gca.facility_load_factor"] * P["gca.liquid_heat_capture_fraction"] - loop_use * pop[c] / pop.sum() for c in mw.index}
    else:
        resid = {c: mw[c] * P["gca.facility_load_factor"] * P["gca.liquid_heat_capture_fraction"] for c in mw.index}
    carried = {}           # system -> upstream GCA heat (MW, daily array)
    inflow = {}            # segment name -> heat entering from another system
    out, diag = {}, {}
    for sg in segs:
        q, qsite, _ = _first_series(sg["flow"], days, "flow", sg["system"], P)
        tw, tsite, metric = _first_series(sg["temp"], days, "temp", sg["system"], P)
        if q is None or tw is None:
            continue
        q_obs = int(q.notna().sum()); n_obs = int(tw.notna().sum())
        q = q.interpolate(limit=10, limit_direction="both").fillna(q.median()).to_numpy()
        tw = tw.interpolate(limit=5, limit_area="inside")
        tw = tw.fillna(_doy_clim([tw], days)).fillna(sg["criterion_c"] + 1).to_numpy()
        crit = sg["criterion_c"]
        up = carried.get(sg["system"], np.zeros(len(days))) + inflow.get(sg["name"], np.zeros(len(days)))
        dt_up = up / (rc * q)
        teff = tw + dt_up
        head = np.maximum(crit - teff, 0.0)
        allow = rc * q * np.minimum(mix * _increment(sg["increment"], teff, P), head)
        if P.get("river.warm_allowance_enabled", 0):
            allow = np.where(teff >= crit, rc * q * P["river.cumulative_allowance_c"] * P["river.gca_share_of_cumulative"], allow)
        allow = np.where(teff >= crit, allow if P.get("river.warm_allowance_enabled", 0) else 0.0, allow)
        mws = mw[sg["nodes"]].sum(); disch = np.zeros(len(days))
        for c in sg["nodes"]:
            a_c = allow * mw[c] / mws
            out[c] = pd.Series(a_c, index=days).reindex(hour_day).to_numpy()
            disch += np.minimum(a_c, resid[c])
        carried[sg["system"]] = up + disch
        if sg.get("outflow_to"):
            inflow[sg["outflow_to"]] = inflow.get(sg["outflow_to"], np.zeros(len(days))) + carried[sg["system"]]
        diag[sg["name"]] = dict(system=sg["system"], nodes=sg["nodes"], flow_site=qsite, temp_site=tsite, temp_metric=metric,
                                criterion_c=crit, increment=sg["increment"], rule=sg["rule"],
                                temp_days_observed=n_obs, flow_days_observed=q_obs, days=len(days), temp_observed_share=n_obs / len(days),
                                mean_flow_m3s=float(q.mean()), p10_flow_m3s=float(np.percentile(q, 10)),
                                days_at_or_above_criterion_per_year=float((tw >= crit).sum() / (len(days) / 365)),
                                days_closed_by_upstream_gca_per_year=float(((tw < crit) & (teff >= crit)).sum() / (len(days) / 365)),
                                mean_upstream_gca_warming_c=float(dt_up.mean()), max_upstream_gca_warming_c=float(dt_up.max()),
                                mean_allowance_mw=float(allow.mean()),
                                summer_allowance_mw=float(allow[days.month.isin([7, 8, 9])].mean()),
                                facility_mw=float(mws))
    return (out or None), f"{len(out)} of {len(nodes)} nodes have canal limits (discharge-order march)", diag


# ----------------------------------------------------------------------------- G. Hourly electric dispatch
def dispatch(P, load_mw, wind_cf, pv_cf, wind_gw, pv_gw, batt_gwh, years, biogas_mwh_e_yr, flex_mw=None):
    T = len(load_mw); wind = wind_cf * wind_gw * 1000; pv = pv_cf * pv_gw * 1000
    cap = batt_gwh * 1000; pmax = cap / P["gca.battery_hours"]; eta = math.sqrt(P["gca.battery_rte"])
    eng = P["gca.backup_engine_mw"]; eff = P["gca.engine_efficiency"]
    hvo_cap = P["gca.hvo_ml_per_year_cap"] * 1e6 * P["gca.hvo_mj_per_l"] / 3600 * eff        # MWh_e per yr
    b100_cap = P["gca.b100_ml_per_year_cap"] * 1e6 * P["gca.b100_mj_per_l"] / 3600 * eff
    imp_cap, exp_cap = P["gca.grid_import_cap_mw"], P["gca.grid_export_cap_mw"]
    soc = 0.5 * cap
    imp_h = P.get("_imp_cap_h"); eng_h = P.get("_eng_cap_h")          # optional hourly caps (outage tests)
    if flex_mw is None:
        flex_mw = P.get("gca.flex_compute_share", 0.0) * P.get("_facility_mw_avg", 0.0)
    out = {k: np.zeros(T) for k in ("ch", "dis", "bio", "b100", "hvo", "imp", "exp", "curt", "flex", "uns")}
    y_prev = None
    for h in range(T):
        y = years[h]
        if y != y_prev:
            rem_bio, rem_b100, rem_hvo, y_prev = biogas_mwh_e_yr, b100_cap, hvo_cap, y
        net = wind[h] + pv[h] - load_mw[h]
        if net >= 0:
            c = min(net, pmax, (cap - soc) / eta); soc += c * eta; out["ch"][h] = c; net -= c
            e = min(net, exp_cap); out["exp"][h] = e; out["curt"][h] = net - e
        else:
            need = -net
            d = min(need, pmax, soc * eta); soc -= d / eta; out["dis"][h] = d; need -= d
            room = eng if eng_h is None else eng_h[h]
            g = min(need, room, rem_bio); out["bio"][h] = g; need -= g; room -= g; rem_bio -= g      # local biogas first
            i = min(need, imp_cap if imp_h is None else imp_h[h]); out["imp"][h] = i; need -= i                                     # then firm imports
            g = min(need, room, rem_b100); out["b100"][h] = g; need -= g; room -= g; rem_b100 -= g   # then stored liquid fuels
            g = min(need, room, rem_hvo); out["hvo"][h] = g; need -= g; room -= g; rem_hvo -= g
            fx = min(need, flex_mw); out["flex"][h] = fx; out["uns"][h] = need - fx
    out["wind"], out["pv"], out["load"] = wind, pv, load_mw
    return out


def summarise_dispatch(P, d, years, wind_gw, pv_gw, batt_gwh):
    ny = len(np.unique(years)); tw = lambda x: x.sum() / 1e6 / ny
    eff = P["gca.engine_efficiency"]
    fuel_mj = {k: d[k].sum() / ny * 3600 / eff for k in ("bio", "b100", "hvo")}      # MJ fuel per yr (MWh_e*3600/eff)
    co2 = {
        "wind (lifecycle)": tw(d["wind"] - 0) * 1e9 * P["gca.wind_lifecycle_g_per_kwh"] / 1e12,
        "solar PV (lifecycle)": tw(d["pv"]) * 1e9 * P["gca.pv_lifecycle_g_per_kwh"] / 1e12,
        "batteries (embodied, annualised)": batt_gwh * 1e6 * P["gca.battery_kgco2e_per_kwh_cap"] / P["gca.battery_life_years"] / 1e9,
        "grid imports": ((d["imp"] * P["_grid_kg_h"]).sum() / ny / 1e9 if P.get("_grid_kg_h") is not None
                         else tw(d["imp"]) * 1e9 * P["gca.grid_import_kg_per_kwh"] / 1e9),
        "biogas engines": fuel_mj["bio"] * P["gca.biogas_gco2e_per_mj"] / 1e12,
        "B100 engines": fuel_mj["b100"] * P["gca.b100_gco2e_per_mj"] / 1e12,
        "HVO engines": fuel_mj["hvo"] * P["gca.hvo_gco2e_per_mj"] / 1e12,
    }
    per_year_uns = pd.Series(d["uns"]).groupby(years).sum() / 1000
    per_year_imp_share = pd.Series(d["imp"]).groupby(years).sum() / pd.Series(d["load"]).groupby(years).sum()
    per_year_flex = pd.Series(d["flex"]).groupby(years).sum()
    fac_mwh_yr = P.get("_facility_mw_avg", 1.0) * 8760
    fuel_cost = fuel_mj["hvo"] / P["gca.hvo_mj_per_l"] * P["economics.hvo_usd_per_l"] + fuel_mj["b100"] / P["gca.b100_mj_per_l"] * P["economics.b100_usd_per_l"]
    return dict(wind_gw=wind_gw, pv_gw=pv_gw, battery_gwh=batt_gwh, years=ny,
                load_twh=tw(d["load"]), wind_twh=tw(d["wind"]), pv_twh=tw(d["pv"]),
                wind_cf=float(d["wind"].mean() / (wind_gw * 1000)) if wind_gw else 0.0,
                pv_cf=float(d["pv"].mean() / (pv_gw * 1000)) if pv_gw else 0.0,
                import_twh=tw(d["imp"]), export_twh=tw(d["exp"]), curtail_twh=tw(d["curt"]),
                biogas_twh_e=tw(d["bio"]), b100_twh_e=tw(d["b100"]), hvo_twh_e=tw(d["hvo"]),
                hvo_ml=fuel_mj["hvo"] / P["gca.hvo_mj_per_l"] / 1e6, b100_ml=fuel_mj["b100"] / P["gca.b100_mj_per_l"] / 1e6,
                unserved_twh_total=d["uns"].sum() / 1e6, unserved_gwh_worst_year=float(per_year_uns.max()),
                flex_twh=tw(d["flex"]), flex_hours_per_year=float((d["flex"] > 0).sum() / ny),
                flex_share_mean=float(per_year_flex.mean() / fac_mwh_yr), flex_share_worst_year=float(per_year_flex.max() / fac_mwh_yr),
                flex_worst_year=int(per_year_flex.idxmax()), max_flex_mw=float(d["flex"].max()),
                max_unserved_mw=float(d["uns"].max()), import_share=tw(d["imp"]) / tw(d["load"]),
                import_share_worst_year=float(per_year_imp_share.max()), import_share_by_year={int(k): float(v) for k, v in per_year_imp_share.items()},
                carbon_mt=co2, carbon_total_mt=sum(co2.values()),
                kg_co2e_per_mwh=sum(co2.values()) * 1e9 / (tw(d["load"]) * 1e6),
                fuel_cost_usd=fuel_cost, import_cost_usd=tw(d["imp"]) * 1e6 * P["economics.import_usd_per_mwh"])


def size_portfolio(P, load, wcf, pcf, years, bio_mwh, grid=None):
    grid = grid or dict(wind=[0.2, 0.3, 0.4, 0.5, 0.6, 0.8], pv=[0.1, 0.2, 0.3, 0.4, 0.6, 0.8], batt=[0.2, 0.4, 0.8, 1.2, 1.6])
    a = crf(P["economics.discount_rate"], P["economics.life_years"]); best = None; tried = []
    for w in grid["wind"]:
        for s in grid["pv"]:
            for b in grid["batt"]:
                d = dispatch(P, load, wcf, pcf, w, s, b, years, bio_mwh)
                r = summarise_dispatch(P, d, years, w, s, b)
                cost = (w * 1e6 * P["economics.wind_capex_usd_per_kw"] + s * 1e6 * P["economics.pv_capex_usd_per_kw"]
                        + b * 1e6 * P["economics.battery_capex_usd_per_kwh"]) * (a + P["economics.renewable_om_share"]) \
                    + r["fuel_cost_usd"] + r["import_cost_usd"] - r["export_twh"] * 1e6 * P["gca.grid_sale_usd_per_mwh"] \
                    + r["flex_twh"] * 1e6 * P["gca.flex_cost_usd_per_mwh"]
                ok = r["unserved_twh_total"] < 1e-6 and r["import_share_worst_year"] <= P["gca.import_share_max_per_year"] and r["flex_share_worst_year"] <= P["gca.flex_max_annual_share"]
                tried.append(dict(wind_gw=w, pv_gw=s, battery_gwh=b, annual_cost_usd=cost, ok=ok, flex_share_worst_year=r["flex_share_worst_year"],
                                  unserved_twh=r["unserved_twh_total"], import_share=r["import_share"],
                                  import_share_worst_year=r["import_share_worst_year"], carbon_mt=r["carbon_total_mt"]))
                key = (0 if ok else 1, cost if ok else r["unserved_twh_total"])
                if best is None or key < best[0]:
                    best = (key, (w, s, b), r, d)
    return best, pd.DataFrame(tried)


# ----------------------------------------------------------------------------- H. Pre-dispatch screening (used only until data arrive)
def screening_portfolio(P, A):
    """Annual energy balance used ONLY while hourly data are pending; replaced by size_portfolio()."""
    L = A["electricity_total_twh"]; out = {}
    for lab, imp, fuel in (("low", 0.05, 0.01), ("central", 0.10, 0.03), ("high", 0.15, 0.05)):
        ren = L * (1 - imp - fuel) * 1.10                                   # 10% curtail/storage loss
        wind_twh, pv_twh = 0.65 * ren, 0.35 * ren
        wind_gw = wind_twh * 1000 / (P["gca.screening_wind_cf"] * HRS); pv_gw = pv_twh * 1000 / (P["gca.screening_pv_cf"] * HRS)
        batt = 2.0 * L * 1000 / HRS                                         # GWh = 2 h of mean load (GW)
        fuel_mj = L * fuel * 1e9 * 3.6 / P["gca.engine_efficiency"]
        co2 = (wind_twh * P["gca.wind_lifecycle_g_per_kwh"] + pv_twh * P["gca.pv_lifecycle_g_per_kwh"]) / 1000 \
            + batt * 1e6 * P["gca.battery_kgco2e_per_kwh_cap"] / P["gca.battery_life_years"] / 1e9 \
            + L * imp * P["gca.grid_import_kg_per_kwh"] + fuel_mj * P["gca.hvo_gco2e_per_mj"] / 1e12
        out[lab] = dict(import_share=imp, fuel_share=fuel, wind_gw=wind_gw, pv_gw=pv_gw, battery_gwh=batt,
                        wind_twh=wind_twh, pv_twh=pv_twh, export_twh=0.0, carbon_total_mt=co2,
                        kg_co2e_per_mwh=co2 * 1e9 / (L * 1e6),
                        fuel_cost_usd=fuel_mj / P["gca.hvo_mj_per_l"] * P["economics.hvo_usd_per_l"], import_cost_usd=L * imp * 1e6 * P["economics.import_usd_per_mwh"])
    return out


# ----------------------------------------------------------------------------- main
def campus_equal_it(P, it_twh, G=None, scale=1.0):
    """Campus IA delivering the same IT energy as the network, at its own PUE, on four grid-intensity bases.
    The IT load is flat, so the annual mean of the hourly intensity is the exact hourly-weighted value."""
    pue = P["campus.pue_central"]; e = it_twh * pue; out = {}
    if isinstance(G, dict):
        out["life-cycle, 2012-2025 hourly shape scaled to 2023-2025 mean (central)"] = grid_ledger(P, e, float(np.mean(G["lca"])) * scale, "lca 2023-2025 scaled")
        out["RTE life-cycle factor 2025 (29 g/kWh)"] = grid_ledger(P, e, P["campus.rte_lca_2025_g_per_kwh"], "RTE ACV 2025")
        out["life-cycle, 2012-2025 mean"] = grid_ledger(P, e, float(np.mean(G["lca"])), "lca 2012-2025")
        out["direct (RTE), 2012-2025 mean"] = grid_ledger(P, e, float(np.mean(G["direct"])), "direct 2012-2025")
        for lab, pu in (("PUE 1.18", P["campus.pue_central.low"]), ("PUE 1.30", P["campus.pue_central.high"])):
            out[f"central grid, {lab}"] = grid_ledger(P, it_twh * pu, float(np.mean(G["lca"])) * scale, lab)
    else:
        out["parameter"] = grid_ledger(P, e, grid_kg_per_mwh(P), "parameter")
    for v in out.values():
        v["it_twh"] = it_twh
    return out


def _campus_kg(P):
    return P.get("_campus_kg_mwh", P["gca.grid_import_kg_per_kwh"] * 1000)


def export_allocation(port):
    """Attributional allocation of wind and PV life-cycle emissions between the network and the electricity it sells,
    in proportion to energy generated.  Curtailed output stays with the network; exports earn no displacement credit."""
    cm = port["carbon_mt"]; gen = port["wind_twh"] + port["pv_twh"]
    ren = cm["wind (lifecycle)"] + cm["solar PV (lifecycle)"]
    share = port["export_twh"] / gen if gen > 0 else 0.0
    return dict(export_twh=port["export_twh"], generation_twh=gen, export_share_of_generation=share, renewable_lifecycle_mt=ren,
                allocated_mt=ren * share, method="energy-based allocation of wind and PV life-cycle emissions to exported electricity")


def architecture_decomposition(P, CC, TH, camp_mt, gca_comp_mt, fac_twh, grid_kg):
    """Same computing plus the same heat services that exist without the network (household hot water, space heat,
    maize drying).  Heat for activities the network itself creates (market greenhouses and aquaculture, seaweed,
    distillation, digesters) is excluded.  Central campus: community heat from the counterfactual mix used in the credits
    (half gas, half electric) or from heat pumps (seasonal COP 3) on grid power.  Distributed: heat from the 60 C loop."""
    dl = TH["delivered_twh"]; loss = 1 + P["thermal.network_loss"]
    heat = (dl["free household hot water"] + dl["space heat (connected buildings)"]) / loss + dl["farm drying (discounted)"]
    mix_mt = (CC["items_mt"]["free hot water (displaces gas/electric water heaters)"] + CC["items_mt"]["space heat on the loop (displaces furnaces/electric heat)"]
              + CC["items_mt"]["discounted farm drying (displaces propane/gas kilns)"])
    cop = P["decomposition.central_hp_cop"]; hp_mt = heat / cop * grid_kg / 1000
    cells = {"central campus, grid power, existing heat mix": camp_mt + mix_mt,
             "central campus, grid power, heat pumps": camp_mt + hp_mt,
             "distributed nodes, grid power, loop heat": fac_twh * grid_kg / 1000,
             "distributed nodes, network power, loop heat": gca_comp_mt}
    return dict(cells_mt=cells, heat_twh_th=heat, central_hp_cop=cop, existing_mix_heat_mt=mix_mt, heat_pump_mt=hp_mt,
                effect_vs_existing_mix_mt=cells["central campus, grid power, existing heat mix"] - cells["distributed nodes, network power, loop heat"],
                effect_vs_heat_pumps_mt=cells["central campus, grid power, heat pumps"] - cells["distributed nodes, network power, loop heat"],
                note="computing at equal IT (campus at its PUE); heat limited to services that exist without the network")


def reconcile_headline(P, port, served):
    """The headline gap is purely a power-source effect at equal electricity: served x (grid - GCA intensity).
    Waste-heat reuse lies outside that boundary (no heat services are credited in the headline)."""
    gas_kg = _campus_kg(P)
    return dict(served_twh=served, grid_kg_per_mwh=gas_kg, gca_kg_per_mwh=port["kg_co2e_per_mwh"],
                gap_mt=served * (gas_kg - port["kg_co2e_per_mwh"]) / 1000)


def fuel_evidence(P, d, port, ny):
    """HVO volumes against EU/French capacity, storage for the worst 30 days, and CI sensitivity."""
    hvo = d["hvo"]; eff = P["gca.engine_efficiency"]; mj_l = P["gca.hvo_mj_per_l"]
    l_per_mwh = 3600 / eff / mj_l
    s = pd.Series(hvo * l_per_mwh)
    win = int(P["fuels.storage_days"] * 24)
    worst_30d_ml = float(s.rolling(win).sum().max() / 1e6)
    per_year = s.groupby(np.arange(len(s)) // 8760).sum() / 1e6
    mean_mgal = port["hvo_ml"] / 3.785
    base_ci = P["gca.hvo_gco2e_per_mj"]; fuel_mj = port["hvo_ml"] * 1e6 * mj_l
    ci = {k: port["carbon_total_mt"] + fuel_mj * (P[f"fuels.{k}"] - base_ci) / 1e12 for k in ("hvo_ci_tallow", "hvo_ci_ca_average", "hvo_ci_soy")}
    return dict(mean_ml=port["hvo_ml"], worst_year_ml=float(per_year.max()), worst_30d_ml=worst_30d_ml,
                mean_mgal=mean_mgal, share_eu_capacity=mean_mgal / P["fuels.eu_hvo_capacity_mgal"],
                share_fr_capacity=mean_mgal / P["fuels.fr_hvo_capacity_mgal"],
                gca_carbon_mt_by_hvo_ci={k.replace("hvo_ci_", ""): v for k, v in ci.items()},
                fuel_cost_usd=port["fuel_cost_usd"])


def deliverability_screen(P, nodes, sites, wx, d, wcf_by_site, weights, w_gw, pv_gw, pcf_by_node, pv_w):
    """Screen (not a power flow): wind outside the Rhine plain (Plateau lorrain, Meuse, Haute-Marne, Vosges, Sundgau)
    reaches the communes over the RTE grid as a power purchase agreement; PV, batteries, engines and imports are local.
    Reports the hourly remote-wind transfer the RTE network must carry to the CC Alsace Rhin Brisach substations."""
    local = {"Hardt plain"}
    w_remote = sum(wcf_by_site[s] * weights[s] for s in sites.wind_site if s not in local) * w_gw * 1000
    w_local = sum(wcf_by_site[s] * weights[s] for s in sites.wind_site if s in local) * w_gw * 1000
    used = np.minimum(w_remote, np.maximum(d["load"] - w_local, 0.0) + d["ch"])
    return dict(remote_wind_share=float(w_remote.sum() / max(w_remote.sum() + w_local.sum(), 1e-9)),
                transfer_mean_mw=float(used.mean()), transfer_p99_mw=float(np.percentile(used, 99)), transfer_max_mw=float(used.max()),
                hours_over_100_mw=int((used > 100).sum()),
                note="Screening only: no power flow, losses, N-1 or existing line ratings; PPA wind delivered over the RTE grid.")


def _rte_cf(col, times=None):
    """Grand Est hourly output from RTE eCO2mix as a capacity factor (capacity proxy: rolling 30-day 99.5th percentile).
    Returned in UTC; reindexed to `times` when given."""
    fs = [HERE / "gca_eco2mix_grand_est_def.csv.gz", HERE / "gca_eco2mix_grand_est_tr.csv.gz"]
    fs = [f for f in fs if f.exists()]
    if not fs:
        return None
    g = pd.concat([pd.read_csv(f, usecols=["date_heure", col], low_memory=False) for f in fs]); g["t"] = pd.to_datetime(g["date_heure"], utc=True)
    g[col] = pd.to_numeric(g[col], errors="coerce")
    s_ = g.set_index("t")[col].dropna().clip(lower=0).sort_index(); s_ = s_[~s_.index.duplicated()].resample("1h").mean()
    s_.index = s_.index.tz_convert(None)
    cap = s_.rolling("30D", min_periods=240).quantile(0.995).replace(0, np.nan)
    cf = (s_ / cap).clip(0, 1)
    if times is None:
        return cf
    return cf.reindex(pd.DatetimeIndex(times))


def rte_validation(wcf, pcf, times):
    """Calibrated ERA5 wind fleet and modelled PV vs RTE Grand Est wind and solar output (hourly, UTC)."""
    out = {}
    for lab, mod, col in (("wind", wcf, "eolien"), ("solar", pcf, "solaire")):
        obs = _rte_cf(col, times)
        if obs is None:
            out[lab] = dict(status="RTE Grand Est file not present"); continue
        j = pd.DataFrame(dict(model=np.asarray(mod, float), rte=obs.to_numpy()), index=pd.DatetimeIndex(times)).dropna()
        if len(j) < 24 * 60:
            out[lab] = dict(status=f"too little overlap ({len(j)} h)"); continue
        r = dict(status="ok", hours=int(len(j)), r_hourly=float(j.corr().iloc[0, 1]), r_daily=float(j.resample("D").mean().corr().iloc[0, 1]),
                 r_monthly=float(j.resample("ME").mean().corr().iloc[0, 1]), r_diurnal=float(j.groupby(j.index.hour).mean().corr().iloc[0, 1]),
                 r_month_of_year=float(j.groupby(j.index.month).mean().corr().iloc[0, 1]),
                 mean_model=float(j.model.mean()), mean_rte_proxy=float(j.rte.mean()))
        if lab == "wind":
            def runs(x):
                lo = (x < 0.05).astype(int); gr = (lo.diff() != 0).cumsum(); rr = lo.groupby(gr).agg(["first", "size"]); return rr.loc[rr["first"] == 1, "size"]
            rm, ro = runs(j.model), runs(j.rte)
            r.update(calm_share_model=float((j.model < 0.05).mean()), calm_share_rte=float((j.rte < 0.05).mean()),
                     calm24_share_model=float(rm[rm >= 24].sum() / len(j)), calm24_share_rte=float(ro[ro >= 24].sum() / len(j)),
                     longest_calm_model_h=int(rm.max()) if len(rm) else 0, longest_calm_rte_h=int(ro.max()) if len(ro) else 0)
        out[lab] = r
    out["note"] = "RTE capacity approximated by a rolling 30-day 99.5th percentile of regional output; the Grand Est fleet differs in location from the six GCA wind areas."
    return out


def _rte_wind_profile(times, target_cf):
    cf = _rte_cf("eolien", times)
    if cf is None or cf.notna().mean() < 0.5:
        return None, 0.0
    cov = float(cf.notna().mean())
    s_ = cf.interpolate(limit=6)
    s_ = s_.fillna(s_.groupby([s_.index.month, s_.index.hour]).transform("mean")).fillna(s_.mean()).to_numpy()
    return bounded_rescale(s_, target_cf), cov


def bounded_rescale(s, target_cf, cap=1.0, tol=1e-10):
    """Scale a capacity-factor profile to a target mean without exceeding nameplate (cap). Plain multiplication
    (plain multiplication can push hours above 100%); here min(m*s, cap) is solved for the multiplier m by bisection."""
    s = np.clip(np.asarray(s, float), 0.0, cap)
    if s.mean() >= target_cf:
        return s * target_cf / s.mean()
    if (s > 0).mean() * cap < target_cf:
        raise ValueError("target mean not reachable under the cap")
    lo, hi = target_cf / s.mean(), cap / s[s > 0].min()
    while hi - lo > tol * hi:
        m = (lo + hi) / 2
        lo, hi = (m, hi) if np.minimum(m * s, cap).mean() < target_cf else (lo, m)
    return np.minimum(hi * s, cap)


def alternative_wind_profiles(P, wx, sites, weights, beta, load, pcf, yrs, bio, central):
    """Wind uncertainty: re-optimise under several plausible profiles (only those whose data exist)."""
    out = {}
    w, s, b = central
    fleet = lambda bb: sum(wind_cf_from_era5(wx["wind"][x], losses=P["gca.wind_losses"], beta=bb) * weights[x] for x in sites.wind_site)
    def solve(lab, wcf_alt, mask=None):
        L, PC, Y = (load, pcf, yrs) if mask is None else (load[mask], pcf[mask], yrs[mask])
        best, tried = size_portfolio(P, L, wcf_alt, PC, Y, bio)
        (ok, _), (ww, ss, bb), r, _ = best
        fixed = summarise_dispatch(P, dispatch(P, L, wcf_alt, PC, w, s, b, Y, bio), Y, w, s, b)
        out[lab] = dict(mean_cf=float(np.mean(wcf_alt)), feasible=(ok == 0), wind_gw=ww, pv_gw=ss, battery_gwh=bb,
                        import_share=r["import_share"], carbon_mt=r["carbon_total_mt"], unserved_twh=r["unserved_twh_total"],
                        annual_cost_usd=float(tried.query("ok").annual_cost_usd.min()) if tried.ok.any() else None,
                        central_portfolio_unserved_gwh=fixed["unserved_twh_total"] * 1000)
    # uniform ERA5 scaling to an adverse 18% capacity factor (beyond the 22% case already reported)
    lo, hi = 0.5, 4.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fleet(mid).mean() < 0.18 else (lo, mid)
    solve("ERA5 scaled to 18% CF", fleet((lo + hi) / 2))
    bp, cov = _rte_wind_profile(wx["time"], P["gca.wind_target_cf"])
    if bp is not None:
        solve(f"RTE Grand Est observed wind shape, capped, scaled to {100*P['gca.wind_target_cf']:.0f}% CF", bp)
        out[next(reversed(out))]["observed_hour_share"] = cov
    return out


# ----------------------------------------------------------------------------- community carbon, water, net claim
def community_carbon(P, A, TH, port, kg_mwh=None, nodes=None):
    """Avoided emissions in the host communities and their regional markets (Mt CO2e/yr), reported separately from the
    network's inventory: counterfactual emissions of each free or discounted service.  The electricity these services
    use (greenhouse lighting, aquaculture, charging, seaweed pumping) is already in the network's dispatched inventory,
    so it is not deducted again here.  Embodied emissions of the community infrastructure (greenhouses, aquaculture,
    heat network, free vehicles) are entered as a separate burden item.  Campus IA: see campus_heat_reuse."""
    leak = P["campus.ch4_leak_fraction"]; cc = lambda k: P[f"community_carbon.{k}"]
    gwp_bio = P["campus.ch4_gwp100_biogenic"]
    gas_th = lambda eff: gas_ledger(P, 1.0, eff, leak)["kg_co2e_per_mwh"]       # kg per MWh_th of gas heat at efficiency
    grid = cc("counterfactual_grid_kg_per_kwh") * 1000
    dl = TH["delivered_twh"]; loss = 1 + P["thermal.network_loss"]
    dhw = dl["free household hot water"] / loss; sp = dl["space heat (connected buildings)"] / loss
    it = {}
    it["free hot water (displaces gas/electric water heaters)"] = dhw * (cc("dhw_gas_share") * gas_th(cc("dhw_gas_efficiency")) + (1 - cc("dhw_gas_share")) * grid) / 1000
    it["space heat on the loop (displaces furnaces/electric heat)"] = sp * (cc("space_gas_share") * gas_th(cc("space_gas_efficiency")) + (1 - cc("space_gas_share")) * grid / cc("space_electric_cop")) / 1000
    prod_t = A["produce_t"] + TH["market_greenhouse_t"]
    it["free + market produce (vs imported / gas greenhouse)"] = prod_t * (cc("produce_counterfactual_kg_per_kg") - cc("produce_gca_embodied_kg_per_kg")) / 1e6
    sea_t = A["seafood_t"] + TH["market_seafood_t"]
    it["free + market seafood (vs French supply mix)"] = sea_t * (cc("seafood_counterfactual_kg_per_kg") - cc("seafood_gca_feed_kg_per_kg")) / 1e6
    sw = TH["seaweed"]; head = TH["seaweed_t_dw"] * 1000 / sw["kg_dw_per_head_yr"]
    ench4 = lambda red: head * P["thermal.enteric_ch4_kg_head_yr"] * red * gwp_bio / 1e9
    it["Asparagopsis cattle supplement (enteric CH4)"] = ench4(P["thermal.enteric_reduction"])
    cows = P["thermal.dairy_cows_in_catchment"]; ch4_prod_t = cows * P["thermal.biogas_mwh_ch4_per_cow_yr"] / 13.9   # 13.9 MWh/t CH4
    it["manure digesters with leak detection (storage CH4)"] = (cows * P["thermal.manure_ch4_kg_cow_yr"] * P["thermal.digester_capture"] / 1000
                                                               - ch4_prod_t * P["thermal.digester_leak_fraction"]) * gwp_bio / 1e6
    manure_gas_mwh = cows * P["thermal.biogas_mwh_ch4_per_cow_yr"]
    it["free manure biomethane to residents (displaces fossil gas)"] = manure_gas_mwh * gas_th(1.0) / 1e9 * P["community_carbon.free_biogas_to_residents"]
    it["discounted farm drying (displaces propane/gas kilns)"] = dl["farm drying (discounted)"] * gas_th(cc("drying_gas_efficiency")) / 1000
    for k_, share in (("lumber kilns", cc("lumber_fossil_share")), ("food-processing preheat", 1.0), ("pulp-mill preheat", cc("pulp_fossil_share"))):
        if dl.get(k_, 0) > 0:
            it[k_] = dl[k_] * share * gas_th(cc("drying_gas_efficiency")) / 1000
    # shared EVs only: residents' own EVs already displace no petrol, so free charging for them earns no credit
    it["free shared EVs (petrol displaced)"] = A["shared_ev_miles"] / P["community.ice_mpg"] * P["community.gasoline_kgco2_per_gal"] * cc("gasoline_wtw_factor") / 1e9
    n_hyb = A["population"] * cc("free_hybrid_per_person"); hyb_gal = n_hyb * cc("hybrid_gal_per_year")
    saved_gal = hyb_gal / (1 - cc("hybrid_fuel_saving_share")) - hyb_gal
    it["free petrol hybrids (fuel saved vs petrol car)"] = saved_gal * P["community.gasoline_kgco2_per_gal"] * cc("gasoline_wtw_factor") / 1e9
    mj_gal = 3.785 * P["gca.hvo_mj_per_l"]
    it["subsidised HVO100 for residents' diesel vehicles"] = A["subsidised_fuel_mgal"] * 1e6 * mj_gal * (cc("fossil_diesel_gco2e_per_mj") - P["gca.hvo_gco2e_per_mj"]) / 1e12
    avoided = sum(it.values())
    # embodied burdens of the community infrastructure (positive emissions, reported as a separate line)
    gh_m2 = A["food_greenhouse_m2"] + TH["market_greenhouse_t"] * 1000 / P["community.greenhouse_yield_kg_m2"]
    conn = A["households"] * P["thermal.space_heat_connection_rate"]
    pipe_km = conn * cc("distribution_m_per_connection") / 1000 + (float(nodes.return_pipe_km.sum()) if nodes is not None else 0.0)
    burden = {"greenhouse structures": gh_m2 * cc("greenhouse_embodied_kg_m2_yr") / 1e9,
              "aquaculture facilities": sea_t * 1000 * cc("ras_infrastructure_kg_per_kg") / 1e9,
              "heat network pipes": pipe_km * cc("heat_network_t_per_km") / cc("heat_network_life_yr") / 1e6,
              "free vehicles (production)": (A["shared_evs"] * cc("ev_embodied_t") + n_hyb * cc("hybrid_embodied_t")) / cc("vehicle_life_yr") / 1e6}
    burden_tot = sum(burden.values())
    tot = avoided - burden_tot
    asp = it["Asparagopsis cattle supplement (enteric CH4)"]; hvo = it["subsidised HVO100 for residents' diesel vehicles"]
    fin = it["free shared EVs (petrol displaced)"] + it["free petrol hybrids (fuel saved vs petrol car)"] + hvo + it["free manure biomethane to residents (displaces fossil gas)"]
    sens = {f"enteric reduction {int(100*r)}%": tot - asp + ench4(r) for r in (P["thermal.enteric_reduction_low"], P["thermal.enteric_reduction_high"])}
    sens["without HVO100 credit"] = tot - hvo
    sens["without HVO100 and Asparagopsis credits"] = tot - hvo - asp
    sens["without financed credits (vehicles, fuel, biogas)"] = tot - fin
    return dict(items_mt=it, avoided_mt=avoided, burden_items_mt=burden, burden_mt=burden_tot, total_mt=tot, campus_total_mt=0.0,
                cattle_head_treated=head, sensitivity_total_mt=sens, excluding_seaweed_mt=tot - asp, financed_credits_mt=fin,
                greenhouse_m2=gh_m2, pipe_km=pipe_km, manure_biomethane_mwh=manure_gas_mwh,
                note=("Avoided emissions are reported separately from the network's inventory and are not an inventory. "
                      "Credits are gross of the network's own electricity, which is already in the dispatched inventory; "
                      "embodied emissions of community infrastructure are a separate burden line."))


def campus_heat_reuse(P, it_share):
    """Applicant's estimated avoided emissions from Campus IA heat reuse (conditional on feasibility), scaled to equal IT."""
    full = P["campus.heat_reuse_avoided_t_yr"] / 1e6
    return dict(full_campus_mt=full, equal_it_mt=full * it_share, note="studies and protocols, not firm contracts")


def it_water(P, A, port, rej, S, served_twh, rej16=None, TH=None):
    """Water accounting: (a) freshwater drawn from supply for computing (sealed-loop make-up, PV cleaning); (b) water for
    the community services (distillation feed, greenhouse irrigation, aquaculture make-up); (c) canal water evaporated
    in-stream by heat rejected through closed in-canal exchangers (no withdrawal).  Campus IA: closed-loop dry cooling,
    top-ups of 0-30 m3/yr per data centre (public inquiry), scaled to equal IT."""
    w = lambda k: P[f"water.{k}"]; gpm = w("gal_per_m3")
    loop = A["facility_twh"] * 1e6 * w("gca_loop_makeup_m3_per_mwh")
    pv = port["pv_twh"] * 1e6 * w("pv_gal_per_mwh") / gpm
    supply = loop + pv
    distill_feed = A["distilled_m3_per_year"] / w("distillation_recovery")
    prod_t = A["produce_t"] + (TH["market_greenhouse_t"] if TH else 0.0); sea_t = A["seafood_t"] + (TH["market_seafood_t"] if TH else 0.0)
    irrig = prod_t * 1000 * w("greenhouse_irrigation_l_per_kg") / 1000
    ras = sea_t * 1000 * w("ras_makeup_m3_per_kg")
    services = distill_feed + irrig + ras
    river_evap = rej16["river_fresh_evap_m3"] if rej16 else 0.0
    it_share = A["it_twh"] / (P["campus.it_mw"] * P["campus.average_output_fraction"] * HRS / 1e6)
    n_dc_equiv = P["campus.it_mw"] / 96.0                           # smallest phase-1 building: 96 MW IT (upper bound on count)
    camp_full = n_dc_equiv * P["campus.water_m3_per_dc_yr"]; camp_same = camp_full * it_share
    flow_m3_yr = w("rhine_mean_flow_m3s") * 3.1536e7
    return dict(gca_supply_freshwater_m3=supply, gca_services_water_m3=services, gca_distillation_feed_m3=distill_feed,
                gca_irrigation_m3=irrig, gca_ras_makeup_m3=ras, gca_river_evap_m3=river_evap,
                gca_river_evap_share_of_rhine_flow=river_evap / flow_m3_yr, gca_l_per_mwh_it=supply / A["facility_twh"] / 1e6 * 1000,
                gca_total_incl_services_m3=supply + services, gca_total_incl_river_m3=supply + services + river_evap,
                campus_same_service_m3=camp_same, campus_14gw_m3=camp_full,
                note="Campus IA: closed-loop dry cooling with occasional top-ups (0 to about 20-30 m3/yr per data centre).")


def outage_tests(P, load, wcf, pcf, w, s_, b, yrs, bio, d):
    """Fixed portfolio under loss of firm capacity: (1) no grid imports for the 14 days of heaviest import and fuel use;
    (2) half of the engine capacity unavailable all year; (3) both together in that window."""
    T = len(load); x = pd.Series(d["imp"] + d["hvo"] + d["b100"]).rolling(24 * 14).sum()
    end = int(x.idxmax()); mask = np.zeros(T, bool); mask[max(0, end - 24 * 14 + 1):end + 1] = True
    eng = P["gca.backup_engine_mw"]; imp = P["gca.grid_import_cap_mw"]; out = {}
    for lab, ih, eh in (("no imports for the worst 14 days", np.where(mask, 0.0, imp), None),
                        ("half engine capacity all year", None, np.full(T, eng / 2)),
                        ("no imports and half engines for the worst 14 days", np.where(mask, 0.0, imp), np.where(mask, eng / 2, eng))):
        P2 = dict(P); P2["_imp_cap_h"] = ih; P2["_eng_cap_h"] = eh
        dd = dispatch(P2, load, wcf, pcf, w, s_, b, yrs, bio, flex_mw=0.0)
        out[lab] = dict(unserved_gwh=float(dd["uns"].sum() / 1000), unserved_hours=int((dd["uns"] > 1e-6).sum()), max_unserved_mw=float(dd["uns"].max()),
                        unserved_share_of_window_load=float(dd["uns"][mask].sum() / load[mask].sum()))
    out["window_end_utc_index"] = end; out["firm_capacity_mw"] = imp + eng; out["peak_load_mw"] = float(load.max())
    return out


def canal_stress(P, REJ):
    """Permitted in-canal heat under (a) central reconstruction and canal flow; (b) + summer maximum bias (Jun-Sep);
    (c) (b) with the Basel 10-year low flow minus the Old Rhine reserved flow and agricultural withdrawals."""
    t = pd.read_csv(HERE / "gca_river_temp_gca.csv", parse_dates=["date"]).set_index("date").t_mean_c
    q = _river_daily("flow", "gca", t.index).ffill().bfill()
    summer = t.index.month.isin([6, 7, 8, 9]); peak = REJ["river_hx_peak_mw"]
    tb = t + np.where(summer, P["river.summer_max_bias_c"], 0.0)
    qdry = np.minimum(q, P["river.dry_year_rhine_q_m3s"] - P["river.old_rhine_reserved_summer_m3s"] - P["river.agricultural_withdrawal_m3s"])
    out = {}
    for lab, tt, qq in (("central", t, q), ("summer bias +1.6 C", tb, q), ("summer bias + dry-year flow", tb, pd.Series(np.where(summer, qdry, q), index=t.index))):
        a = pd.Series(river_allowance_mw(P, qq, tt), index=t.index)
        out[lab] = dict(min_permitted_mw=float(a.min()), date_of_min=str(a.idxmin().date()), days_t_ge_28=int((tt >= 28).sum()),
                        max_daily_t_c=float(tt.max()), date_of_max_t=str(tt.idxmax().date()), days_permitted_below_peak=int((a < peak).sum()),
                        min_canal_flow_m3s=float(qq.min()))
    out["network_peak_in_canal_mw"] = peak
    return out


def run(write=True):
    t0 = time.time(); P = load_params(); nodes = load_nodes()
    sites = pd.read_csv(HERE / "gca_wind_sites.csv"); y0, y1 = P["years"]
    A = gca_annual(P, nodes); S = campus_cases(P)
    P["_facility_mw_avg"] = A["facility_mw"] * P["gca.facility_load_factor"]
    matched = campus_equal_it(P, A["it_twh"])
    res = dict(version=VERSION, status={}, parameters_file="gca_parameters.json", gca_annual=A, campus=S,
               matched_campus=matched, river_mw_per_1000_m3s=river_table(P))
    wx, missing = load_weather(nodes, sites, y0, y1)
    if wx is None:
        res["status"]["hourly"] = "PENDING_DATA"; res["status"]["missing"] = missing[:30]
        port = screening_portfolio(P, A)["central"]; res["gca_portfolio_screening"] = screening_portfolio(P, A)
        res["status"]["portfolio_basis"] = "pre-dispatch annual screening (replace with hourly run)"
        renew_gw = port["wind_gw"] + port["pv_gw"]
    else:
        yrs = pd.DatetimeIndex(wx["time"]).year.to_numpy()
        G = load_grid(wx["time"])
        gscale = 1.0
        if G is not None:
            m2325 = grid_kg_per_mwh(P, load_grid(), "lca", [2023, 2024, 2025]); gscale = m2325 / float(np.mean(G["lca"]))
            P["_grid_kg_h"] = G["lca"] * gscale; P["_campus_kg_mwh"] = float(np.mean(G["lca"])) * gscale
            res["grid"] = dict(lca_mean_kg_mwh=float(np.mean(G["lca"])), direct_mean_kg_mwh=float(np.mean(G["direct"])),
                               central_basis="2012-2025 hourly life-cycle shape rescaled to the 2023-2025 mean",
                               central_mean_kg_mwh=float(np.mean(G["lca"])) * gscale, scale=gscale, lca_2023_2025_kg_mwh=m2325,
                               lca_by_year={int(y): float(np.mean(G["lca"][yrs == y])) for y in np.unique(yrs)})
        weights = sites.set_index("wind_site").max_gw / sites.max_gw.sum()
        fleet = lambda b: sum(wind_cf_from_era5(wx["wind"][s], losses=P["gca.wind_losses"], beta=b) * weights[s] for s in sites.wind_site)
        def calibrate(target):
            lo, hi = 0.5, 5.0
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if fleet(mid).mean() < target else (lo, mid)
            return (lo + hi) / 2
        raw_cf = float(fleet(1.0).mean()); beta = calibrate(P["gca.wind_target_cf"]); beta_lo = calibrate(P["gca.wind_target_cf_low"])
        wcf = fleet(beta); wcf_lo = fleet(beta_lo)
        res["wind_calibration"] = dict(raw_era5_fleet_cf=raw_cf, target_cf=P["gca.wind_target_cf"], speed_scale=beta,
                                       low_target_cf=P["gca.wind_target_cf_low"], low_speed_scale=beta_lo,
                                       site_raw_cf={s: float(wind_cf_from_era5(wx["wind"][s], losses=P["gca.wind_losses"]).mean()) for s in sites.wind_site},
                                       site_mean_v100_ms={s: float(wx["wind"][s]["wind_speed_100m"].mean()) for s in sites.wind_site})
        pw = (nodes.facility_mw / nodes.facility_mw.sum()).to_numpy()     # PV sited at each node in proportion to its MW
        pcf = sum(pv_cf_from_era5(wx["nodes"][c], P["gca.pv_dc_ac_derate"], P["gca.pv_temp_coeff_per_c"]) * w for c, w in zip(nodes.community, pw))
        river, rnote, rdiag = load_river(P, nodes, wx, A); res["status"]["river"] = rnote; res["river_reaches"] = rdiag
        TH = th.size_heat_network(P, A, nodes, wx); REJ = th.rejection(P, TH, river, nodes)
        A["greenhouse_ha_total"] = (A["food_greenhouse_m2"] + TH["market_greenhouse_t"] * 1000 / P["community.greenhouse_yield_kg_m2"]) / 1e4
        A["seafood_t_total"] = A["seafood_t"] + TH["market_seafood_t"]
        order = tuple(P["rejection.central_order"])
        REJ16 = th.rejection_ordered(P, TH, river, nodes, order)
        REJ_SC = {}
        for lab, od, over in (("dry coolers only", ("drycooler",), 1.0), ("empty dryers -> dry coolers", ("dryers", "drycooler"), 1.0),
                              ("empty dryers -> in-river HX -> dry coolers (central)", ("dryers", "river", "drycooler"), 1.0),
                              ("in-river HX -> empty dryers -> dry coolers", ("river", "dryers", "drycooler"), 1.0),
                              ("dryers oversized x5 -> in-river HX -> dry coolers", ("dryers", "river", "drycooler"), 5.0)):
            P5 = dict(P); P5["rejection.dryer_oversize"] = over
            x = th.rejection_ordered(P5, TH, river, nodes, od); x.pop("by_node"); REJ_SC[lab] = x
        T = len(yrs); flat = lambda twh: np.full(T, twh * 1e6 / HRS)
        mg = TH["market_greenhouse_t"] / max(P["thermal.market_greenhouse_cap_t"] * P["thermal.cap_multiplier"], 1e-9)
        ms = TH["market_seafood_t"] / max(P["thermal.market_seafood_cap_t"] * P["thermal.cap_multiplier"], 1e-9)
        swf = TH["seaweed_t_dw"] / max(TH["seaweed"]["t_dw_cap"], 1e-9)
        E_ = A["electricity_twh"]
        el = (E_["data-centre facilities"] + E_["RAS seafood (free)"] + E_["RAS seafood (market)"] * ms + E_["greenhouse lighting (free produce)"]
              + E_["greenhouse lighting (market produce)"] * mg + E_["Asparagopsis pumping/aeration"] * swf)
        dump_h = np.repeat(TH["dump_daily_mwh"] / 24.0, 24)[:T]
        if len(dump_h) < T: dump_h = np.pad(dump_h, (0, T - len(dump_h)), mode="edge")
        fans = dump_h * (REJ16["fan_twh"] / max(REJ16["dryers_twh"] + REJ16["river_twh"] + REJ16["drycooler_twh"], 1e-9))
        hour_local = (pd.DatetimeIndex(wx["time"]).hour.to_numpy() + 1) % 24       # CET
        ev = np.where((hour_local >= 10) & (hour_local < 16), 1.0, 0.25); ev = ev / ev.mean() * E_["free EV charging"] * 1e6 / HRS
        load = flat(el) + fans + ev
        H = dict(hp_elec_mw=np.zeros(T), fan_twh_per_yr=float(fans.sum() / 1e6 / (T / HRS)))
        bio_mwh_e = A["biogas_twh_th"] * 1e6 * P["gca.engine_efficiency"]
        best, tried = size_portfolio(P, load, wcf, pcf, yrs, bio_mwh_e)
        _, (w, s, b), port, d = best
        res["gca_dispatch"] = port; res["status"]["hourly"] = f"RUN {y0}-{y1}, {T} h"
        res["status"]["portfolio_basis"] = ("least-cost grid search: zero unserved energy, imports <=15% of energy in every year, and paused compute <= "
                                            f"{100*P['gca.flex_max_annual_share']:.0f}% of facility energy in every year")
        res["gca_no_flex"] = {k: v for k, v in summarise_dispatch(P, dispatch(P, load, wcf, pcf, w, s, b, yrs, bio_mwh_e, flex_mw=0.0), yrs, w, s, b).items() if k != "carbon_mt"}
        res["heat_network"] = {k: v for k, v in TH.items() if k not in ("days", "dump_daily_mwh", "dump_by_node", "nodes")}
        res["heat_rejection"] = REJ
        res["heat_rejection_ordered"] = {k: v for k, v in REJ16.items() if k != "by_node"}; res["heat_rejection_scenarios"] = REJ_SC
        res["heat_cascade_hourly"] = dict(service_fraction={k: 1.0 for k in TH["delivered_twh"]}, river_twh_per_yr=REJ["river_capable_twh"],
                                          air_twh_per_yr=TH["dumped_twh"], river_share_of_residual=0.0, pump_twh_per_yr=0.0,
                                          fan_twh_per_yr=H["fan_twh_per_yr"], loop_flow_mean_m3s=0.0, loop_flow_p99_m3s=0.0, loop_flow_max_m3s=0.0)
        # equal service: the Campus IA comparator is charged exactly the electricity GCA dispatches, at the same hours
        served = port["load_twh"]; matched = campus_equal_it(P, A["it_twh"], G, gscale); res["matched_campus"] = matched
        Praw = dict(P); Praw["_grid_kg_h"] = G["lca"] if G is not None else None
        res["gca_inventory_grid_2012_2025_mt"] = summarise_dispatch(Praw, d, yrs, w, s, b)["carbon_total_mt"]
        res["service_basis"] = dict(dispatched_twh=served, planning_upper_bound_twh=A["electricity_total_twh"],
                                    note="Planning value assumed all residual heat to dry coolers; the hourly dispatch is used for every comparison.")
        # lower-wind case re-optimised rather than only re-run
        best_lo, tried_lo = size_portfolio(P, load, wcf_lo, pcf, yrs, bio_mwh_e)
        (okflag, _), (wl, sl, bl), port_lo, _ = best_lo
        res["gca_low_wind_reoptimised"] = dict(feasible=(okflag == 0), wind_gw=wl, pv_gw=sl, battery_gwh=bl,
                                               **{k: port_lo[k] for k in ("unserved_twh_total", "import_share", "carbon_total_mt", "kg_co2e_per_mwh",
                                                                           "hvo_ml", "flex_share_worst_year", "export_twh", "curtail_twh")},
                                               feasible_portfolios=int(tried_lo.ok.sum()), annual_cost_usd=float(tried_lo.query("ok").annual_cost_usd.min()) if tried_lo.ok.any() else None,
                                               central_annual_cost_usd=float(tried.query("ok").annual_cost_usd.min()) if tried.ok.any() else None)
        res["headline_reconciliation"] = reconcile_headline(P, port, served)
        res["fuel_evidence"] = fuel_evidence(P, d, port, len(np.unique(yrs)))
        wcf_by_site = {s_: wind_cf_from_era5(wx["wind"][s_], losses=P["gca.wind_losses"], beta=beta) for s_ in sites.wind_site}
        pcf_by_node = {c: pv_cf_from_era5(wx["nodes"][c], P["gca.pv_dc_ac_derate"], P["gca.pv_temp_coeff_per_c"]) for c in nodes.community}
        res["deliverability_screen"] = deliverability_screen(P, nodes, sites, wx, d, wcf_by_site, weights, w, s, pcf_by_node, pw)
        res["rte_validation"] = rte_validation(wcf, pcf, wx["time"])
        res["wind_profiles"] = alternative_wind_profiles(P, wx, sites, weights, beta, load, pcf, yrs, bio_mwh_e, (w, s, b))
        sens = {}
        for lab, mod in (("wind calibrated to 22% CF", dict(wl=True)), ("imports halved", dict(imp=0.5)), ("fuel caps halved", dict(fuel=0.5))):
            P2 = dict(P)
            if "imp" in mod: P2["gca.grid_import_cap_mw"] *= mod["imp"]
            if "fuel" in mod: P2["gca.hvo_ml_per_year_cap"] *= mod["fuel"]; P2["gca.b100_ml_per_year_cap"] *= mod["fuel"]
            dd = dispatch(P2, load, wcf_lo if mod.get("wl") else wcf, pcf, w, s, b, yrs, bio_mwh_e)
            sens[lab] = summarise_dispatch(P2, dd, yrs, w, s, b)
        P3 = dict(P); P3["thermal.cap_multiplier"] = 2.0
        A3 = gca_annual(P3, nodes); TH3 = th.size_heat_network(P3, A3, nodes, wx)
        res["heat_sensitivity"] = {"market caps x2": dict(delivered_twh=TH3["delivered_total_twh"], utilisation_of_recoverable=TH3["utilisation_of_recoverable"],
                                                           ptes_twh=TH3["ptes_twh"], binding=TH3["binding"], seaweed_t_dw=TH3["seaweed_t_dw"],
                                                           community_reduction_mt=community_carbon(P3, A3, TH3, port)["total_mt"])}
        res["gca_dispatch_sensitivity"] = {k: {kk: v[kk] for kk in ("unserved_twh_total", "unserved_gwh_worst_year", "max_unserved_mw", "import_share", "import_share_worst_year", "carbon_total_mt", "flex_share_worst_year", "flex_hours_per_year")} for k, v in sens.items()}
        res["outage_tests"] = outage_tests(P, load, wcf, pcf, w, s, b, yrs, bio_mwh_e, d)
        res["canal_stress"] = canal_stress(P, REJ16)
        renew_gw = w + s
        if write and not os.environ.get("GCA_RESULTS_FILE"):
            tried.to_csv(HERE / "gca_portfolio_search.csv", index=False)
            TH["nodes"].to_csv(HERE / "gca_node_heat_use.csv", index=False)
            REJ16["by_node"].to_csv(HERE / "gca_node_rejection.csv", index=False)
            pd.DataFrame({k: v for k, v in d.items()}, index=pd.DatetimeIndex(wx["time"])).astype("float32").to_csv(
                HERE / "gca_hourly_dispatch_central.csv.gz", compression="gzip")
    W = workforce(P, A, renew_gw); R = recovery(P, W, A)
    SH = shelter(P, R)
    served = res.get("service_basis", {}).get("dispatched_twh", A["electricity_total_twh"])
    THr = locals().get("TH")
    E = economics(P, A, R, W, port, SH, served_twh=served, nodes=nodes, TH=THr)
    res.update(workforce=W, recovery=R, shelter=SH, economics=E)
    if THr is not None:
        CC = community_carbon(P, A, THr, port); res["community_carbon"] = CC
        res["it_water"] = it_water(P, A, port, REJ, S, served, REJ16, THr)
        comp_share = A["facility_twh"] / served
        camp = res["matched_campus"]; ck = next(iter(camp))
        res["architecture_decomposition"] = architecture_decomposition(P, CC, THr, camp[ck]["total_mt_co2e"], port["carbon_total_mt"] * comp_share,
                                                                       A["facility_twh"], P["_campus_kg_mwh"])
        res["equal_it"] = dict(gca_it_mt=port["carbon_total_mt"] * comp_share, gca_it_kg_per_mwh=port["kg_co2e_per_mwh"],
                               campus_same_service_it_mt=camp[ck]["total_mt_co2e"], note="network computing share vs Campus IA at equal IT and its PUE")
        res["campus_heat_reuse"] = campus_heat_reuse(P, A["it_twh"] / (P["campus.it_mw"] * P["campus.average_output_fraction"] * HRS / 1e6))
    # headline comparison at equal electric service
    matched = res["matched_campus"]; g = matched[next(iter(matched))]
    CCx = res.get("community_carbon", {}); cc_tot = CCx.get("total_mt", 0.0)
    XA = export_allocation(port); res["export_allocation"] = XA
    inv = port["carbon_total_mt"] - XA["allocated_mt"]                 # central: generation emissions shared with exported power by energy
    comp = inv * A["facility_twh"] / served
    comp_u = port["carbon_total_mt"] * A["facility_twh"] / served
    if "equal_it" in res:
        res["equal_it"].update(gca_it_mt=comp, gca_it_unallocated_mt=comp_u, gca_it_kg_per_mwh=inv * 1e9 / (served * 1e6))
    if "architecture_decomposition" in res:
        AD = res["architecture_decomposition"]; cells = AD["cells_mt"]
        cells["distributed nodes, network power, loop heat (exports not allocated)"] = comp_u
        cells["distributed nodes, network power, loop heat"] = comp
        AD["network_vs_heat_pumps_mt"] = comp - cells["central campus, grid power, heat pumps"]
        AD["network_vs_heat_pumps_unallocated_mt"] = comp_u - cells["central campus, grid power, heat pumps"]
    hr = res.get("campus_heat_reuse", {}).get("equal_it_mt", 0.0)
    res["headline"] = dict(gca_service_twh=served, gca_it_twh=A["it_twh"], gca_carbon_mt=inv,
                           gca_kg_per_mwh=inv * 1e9 / (served * 1e6), gca_computing_share_mt=comp,
                           gca_carbon_unallocated_mt=port["carbon_total_mt"], gca_computing_share_unallocated_mt=comp_u,
                           export_allocated_mt=XA["allocated_mt"], gca_balance_unallocated_mt=port["carbon_total_mt"] - cc_tot,
                           campus_equal_it_mt=g["total_mt_co2e"], campus_kg_per_mwh=g["kg_co2e_per_mwh"],
                           ratio_gca_computing_to_campus=comp / g["total_mt_co2e"],
                           community_avoided_mt=CCx.get("avoided_mt", 0.0), community_burden_mt=CCx.get("burden_mt", 0.0),
                           community_reduction_mt=cc_tot, gca_balance_mt=inv - cc_tot,
                           campus_heat_reuse_equal_it_mt=hr, campus_balance_with_heat_study_mt=g["total_mt_co2e"] - hr,
                           basis=res["status"]["portfolio_basis"])
    res["runtime_s"] = round(time.time() - t0, 1)
    if write:
        (HERE / os.environ.get("GCA_RESULTS_FILE", "gca_results.json")).write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        if not os.environ.get("GCA_RESULTS_FILE"):
            (HERE / "gca_results_summary.md").write_text(summary_md(res))
    return res


def summary_md(r):
    A, h, S = r["gca_annual"], r["headline"], r["campus"]["cases"]
    L = [f"# {r['version']} results summary", "", f"Hourly status: **{r['status']['hourly']}**  |  portfolio basis: {h['basis']}", "",
         f"- Network: {A['population']:,.0f} residents, {A['facility_mw']:,.2f} MW facility, {h['gca_it_twh']:.3f} TWh/yr IT, {h['gca_service_twh']:.3f} TWh/yr served",
         f"- Network inventory: {h['gca_carbon_mt']*1000:.1f} kt CO2e/yr ({h['gca_kg_per_mwh']:.1f} kg/MWh); computing share {h['gca_computing_share_mt']*1000:.1f} kt",
         f"- Campus IA at equal IT (PUE {1.25}, central grid): {h['campus_equal_it_mt']*1000:.1f} kt CO2e/yr; with its heat-reuse study {h['campus_balance_with_heat_study_mt']*1000:.1f} kt",
         f"- Community: avoided {h['community_avoided_mt']*1000:.1f} kt, infrastructure burden {h['community_burden_mt']*1000:.1f} kt, net reduction {h['community_reduction_mt']*1000:.1f} kt",
         f"- Consequential balance (inventory - net reduction): {h['gca_balance_mt']*1000:.1f} kt CO2e/yr",
         f"- Food: {A['produce_t']:,.0f} t produce + {A['seafood_t']:,.0f} t seafood free per year",
         f"- Jobs: {r['workforce']['total_fte']:,.0f} FTE; recovery participants {r['recovery']['participants']:,.0f}",
         f"- Economics (screening): revenue ${r['economics']['revenue_total']/1e6:.1f}M, cost ${r['economics']['cost_total']/1e6:.1f}M, margin ${r['economics']['margin_after_free_services']/1e6:.1f}M/yr"]
    return "\n".join(L) + "\n"



if __name__ == "__main__":
    r = run()
    print(summary_md(r))
