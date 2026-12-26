#!/usr/bin/env python3
"""Tests for the Grand Canal d'Alsace (GCA) model.  Unit tests use synthetic numbers only to exercise code paths;
integration tests read the committed outputs (gca_results.json and the ledger files) when they exist.
Run:  python3 -m pytest -q test_gca.py"""
import importlib, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))


@pytest.fixture()
def m(monkeypatch):
    monkeypatch.setenv("GCA_DIR", str(SRC))          # scoped to each test: never leaks into other tests
    import gca_model
    return importlib.reload(gca_model)


def _json(name):
    p = SRC / name
    if not p.exists():
        pytest.skip(f"{name} not built yet")
    return json.loads(p.read_text())


# ----------------------------------------------------------------------------- inputs
def test_network_is_cc_alsace_rhin_brisach():
    c = pd.read_csv(SRC / "gca_communities.csv")
    assert len(c) == 29 and c.insee.astype(str).str.startswith("68").all()
    assert c.population.sum() == 34079
    assert np.allclose(c.it_mw, c.population * 4.6 / 1000, atol=6e-4)                       # 4.6 kW of IT per resident
    assert np.allclose(c.facility_mw, c.it_mw / 0.87, atol=1e-3)
    assert abs(c.population.sum() * 4.6 / 1000 - 156.7634) < 1e-3 and abs(c.it_mw.sum() - 156.7634) < 0.01


def test_parameters_have_no_banned_content():
    txt = " ".join((SRC / f).read_text().lower() for f in SRC.glob("gca_*parameters.json"))
    for w in ("cannabis", "hemp"):
        assert w not in txt, w


def test_every_parameter_has_a_source(m):
    raw = json.loads((SRC / "gca_parameters.json").read_text())
    for sec, d in raw.items():
        if not isinstance(d, dict):
            continue
        for k, v in d.items():
            if isinstance(v, dict) and "v" in v:
                assert ("src" in v) or ("asm" in v), f"{sec}.{k}"


# ----------------------------------------------------------------------------- physics and rules
def test_canal_thermal_rule(m):
    P = m.load_params(); rc = P["river.rho_cp_mj_per_m3_k"]
    assert abs(float(m.river_allowance_mw(P, 1000, 15.0)) - rc * 1000 * 0.3) < 1e-9        # 10% of the 3 C limit
    assert abs(float(m.river_allowance_mw(P, 1000, 27.9)) - rc * 1000 * 0.1) < 1e-6        # headroom to 28 C binds
    for t in np.linspace(0, 27.999, 300):
        rise = float(m.river_allowance_mw(P, 800, t)) / (rc * 800)
        assert t + rise <= 28.0 + 1e-9 and rise <= 3.0
    assert float(m.river_allowance_mw(P, 1000, 28.0)) == 0.0 and float(m.river_allowance_mw(P, 1000, 29.0)) == 0.0


def test_power_curve(m):
    p = m.power_curve(np.array([0, 2.9, 3, 11.5, 20, 25, 30]))
    assert list(p[[0, 1, 2]]) == [0, 0, 0] and p[3] == 1 and p[4] == 1 and p[5] == 0 and p[6] == 0


def test_bounded_rescale_never_exceeds_nameplate(m):
    rng = np.random.default_rng(3); s = np.clip(rng.weibull(1.5, 20000) * 0.2, 0, 1)
    out = m.bounded_rescale(s, 0.30)
    assert out.max() <= 1.0 + 1e-12 and abs(out.mean() - 0.30) < 1e-6


def test_dispatch_energy_balance(m):
    P = m.load_params(); T = 8760 * 2; rng = np.random.default_rng(1)
    load = np.full(T, 160.0); w = np.clip(rng.weibull(2, T) * 0.3, 0, 1)
    s = np.clip(np.sin(np.arange(T) / 24 * 2 * np.pi), 0, None) * 0.6
    yrs = np.repeat([2020, 2021], 8760)
    d = m.dispatch(P, load, w, s, 0.5, 0.6, 0.4, yrs, 1e3, flex_mw=50.0)
    supply = d["wind"] + d["pv"] + d["dis"] + d["bio"] + d["b100"] + d["hvo"] + d["imp"] + d["flex"] + d["uns"]
    use = d["load"] + d["ch"] + d["exp"] + d["curt"]
    assert np.allclose(supply, use, atol=1e-6)
    assert (d["imp"] <= P["gca.grid_import_cap_mw"] + 1e-9).all() and (d["exp"] <= P["gca.grid_export_cap_mw"] + 1e-9).all()


def test_grid_intensity_series(m):
    t = pd.date_range("2012-01-01", "2025-12-31 23:00", freq="h"); G = m.load_grid(t)
    assert G is not None and len(G["lca"]) == len(t) and np.isfinite(G["lca"]).all()
    assert 30 < np.mean(G["lca"]) < 90 and np.mean(G["direct"]) < np.mean(G["lca"])


def test_campus_comparator_cases(m):
    P = m.load_params(); S = m.campus_cases(P)["cases"]
    one = [v for k, v in S.items() if k.startswith("1.4 GW")]
    assert len(one) == 3 and all(abs(v["electric_twh"] - 1.4 * 0.85 * 8.76) < 1e-9 for v in one)
    E = m.campus_equal_it(P, 1.0)
    assert all(abs(v["electric_twh"] - 1.0 * P["campus.pue_central"]) < 1e-12 for k, v in E.items())   # equal IT at the campus PUE


def test_credit_formulas(m):
    """Credit formulas: credits gross of network electricity, biogenic GWP, shared EVs only, drying not double-divided."""
    import pandas as pd
    P = m.load_params(); nodes = m.load_nodes(); A = m.gca_annual(P, nodes)
    dl = {k: 0.0 for k in ("free household hot water", "space heat (connected buildings)", "farm drying (discounted)")}
    dl["farm drying (discounted)"] = 0.037
    TH = dict(delivered_twh=dl, market_greenhouse_t=0.0, market_seafood_t=0.0, seaweed_t_dw=0.0, seaweed=dict(kg_dw_per_head_yr=1.0))
    c1 = m.community_carbon(P, A, TH, dict(kg_co2e_per_mwh=0.0), nodes=nodes)
    c2 = m.community_carbon(P, A, TH, dict(kg_co2e_per_mwh=500.0), nodes=nodes)
    assert c1["avoided_mt"] == pytest.approx(c2["avoided_mt"], rel=1e-12)                 # no electricity deducted twice
    ev = A["shared_ev_miles"] / P["community.ice_mpg"] * P["community.gasoline_kgco2_per_gal"] * P["community_carbon.gasoline_wtw_factor"] / 1e9
    assert c1["items_mt"]["free shared EVs (petrol displaced)"] == pytest.approx(ev, rel=1e-12)
    assert A["shared_ev_miles"] < A["ev_miles"]                                              # residents' own EVs not credited
    gas = m.gas_ledger(P, 1.0, P["community_carbon.drying_gas_efficiency"], P["campus.ch4_leak_fraction"])["kg_co2e_per_mwh"]
    assert c1["items_mt"]["discounted farm drying (displaces propane/gas kilns)"] == pytest.approx(0.037 * gas / 1000, rel=1e-12)
    assert P["thermal.farm_drying_twh"] == pytest.approx(0.053 * 0.7, abs=1e-4)              # cap = kiln heat, not propane energy
    assert P["campus.ch4_gwp100_biogenic"] == 27.0 and c1["burden_mt"] > 0


def test_canal_flow_excludes_old_rhine(m, monkeypatch):
    import pandas as pd
    days = pd.date_range("2024-07-01", "2024-07-03")
    monkeypatch.setenv("GCA_TOTAL_RHINE", "1"); tot = m._river_daily("flow", "gca", days)
    monkeypatch.setenv("GCA_TOTAL_RHINE", "0"); can = m._river_daily("flow", "gca", days)
    P = m.load_params()
    assert np.allclose(tot - can, P["river.old_rhine_reserved_summer_m3s"] + P["river.agricultural_withdrawal_m3s"])


# ----------------------------------------------------------------------------- integration: committed outputs
def test_headline_arithmetic():
    r = _json("gca_results.json"); h = r["headline"]; cc = r["community_carbon"]
    assert math.isclose(h["gca_balance_mt"], h["gca_carbon_mt"] - h["community_reduction_mt"], rel_tol=1e-12)
    assert math.isclose(h["community_reduction_mt"], h["community_avoided_mt"] - h["community_burden_mt"], rel_tol=1e-12)
    assert math.isclose(h["gca_kg_per_mwh"], h["gca_carbon_mt"] * 1e9 / (h["gca_service_twh"] * 1e6), rel_tol=1e-9)
    assert sum(cc["items_mt"].values()) == pytest.approx(cc["avoided_mt"], rel=1e-12)
    assert sum(cc["burden_items_mt"].values()) == pytest.approx(cc["burden_mt"], rel=1e-12)
    assert sum(r["gca_dispatch"]["carbon_mt"].values()) == pytest.approx(r["gca_dispatch"]["carbon_total_mt"], rel=1e-12)


def test_dispatch_constraints_met():
    d = _json("gca_results.json")["gca_dispatch"]
    assert d["unserved_twh_total"] == 0 and d["flex_share_worst_year"] <= 0.01 + 1e-9 and d["years"] == 14
    assert max(d["import_share_by_year"].values()) <= 0.15 + 1e-9                            # 15% rule in every year


def test_equal_it_comparator():
    r = _json("gca_results.json")
    for v in r["matched_campus"].values():
        assert v["it_twh"] == pytest.approx(r["headline"]["gca_it_twh"], rel=1e-12)


def test_canal_never_warmed_past_limits():
    t = pd.read_csv(SRC / "gca_river_temp_gca.csv")
    assert t.t_mean_c.max() < 28.0                                     # the 28 C criterion is never reached in 2010-2025


def test_validation_correlations():
    v = _json("gca_results.json")["rte_validation"]
    assert v["wind"]["r_hourly"] > 0.8 and v["solar"]["r_hourly"] > 0.8


def test_latency_hollow_core_is_faster():
    p = SRC / "gca_latency.csv"
    if not p.exists():
        pytest.skip("gca_latency.csv not built yet")
    L = pd.read_csv(p)
    assert {"Paris, FR", "Strasbourg, FR", "Frankfurt, DE", "Zurich, CH", "Lyon, FR", "Brussels, BE"} <= set(L.user)
    piv = L.pivot(index="user", columns="architecture", values="rtt_ms")
    assert (piv["Digital Gardens (hollow-core fibre)"] <= piv["Digital Gardens (SMF)"] + 1e-12).all()
    assert piv.loc["Strasbourg, FR", "Digital Gardens (SMF)"] < piv.loc["Strasbourg, FR", "Campus IA campus (SMF)"]


def test_ledgers_rows():
    h = SRC / "gca_headline.csv"
    if not h.exists():
        pytest.skip("gca_headline.csv not built yet")
    H = pd.read_csv(h)
    assert len(H) == 5 and {"Digital Gardens", "Campus IA"} <= set(H.platform)


def test_outputs_have_no_banned_content():
    for f in list(SRC.glob("gca_*.json")) + list(SRC.glob("gca_*.csv")):
        t = f.read_text(errors="ignore").lower()
        for w in ("cannabis", "hemp"):
            assert w not in t, (f.name, w)


def test_export_allocation_and_payroll():
    r = _json("gca_results.json"); d = r["gca_dispatch"]; h = r["headline"]; xa = r["export_allocation"]
    share = d["export_twh"] / (d["wind_twh"] + d["pv_twh"])
    ren = d["carbon_mt"]["wind (lifecycle)"] + d["carbon_mt"]["solar PV (lifecycle)"]
    assert math.isclose(xa["allocated_mt"], ren * share, rel_tol=1e-12)
    assert math.isclose(h["gca_carbon_mt"], d["carbon_total_mt"] - xa["allocated_mt"], rel_tol=1e-12)
    assert math.isclose(h["gca_carbon_unallocated_mt"], d["carbon_total_mt"], rel_tol=1e-12)
    c = r["economics"]["cost_usd"]
    assert "payroll (all FTE)" not in c                                             # food labour is in the food operating costs
    food = sum(v for k, v in r["workforce"]["fte"].items() if k.startswith("food:"))
    P = json.loads((SRC / "gca_parameters.json").read_text())
    assert math.isclose(c["payroll (non-food FTE)"], (r["workforce"]["total_fte"] - food) * P["workforce"]["mean_loaded_wage_usd"]["v"], rel_tol=1e-9)


def test_heat_balance_and_uncertainty_outputs():
    r = _json("gca_results.json"); th = r["heat_network"]
    assert math.isclose(th["delivered_total_twh"] + th["dumped_twh"], th["recoverable_twh"], rel_tol=1e-3)   # recovered = delivered + rejected
    u = _json("gca_uncertainty.json")
    assert u["monte_carlo"]["n"] >= 1000
    assert u["canal_ensemble"]["cases_with_day_ge_28"] == 0
    hb = u["heat_balance"]; assert math.isclose(hb["end_use_gwh"] + hb["distribution_loss_gwh"], hb["delivered_gwh"], rel_tol=1e-9)
