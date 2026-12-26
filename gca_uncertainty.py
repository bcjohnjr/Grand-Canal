"""gca_uncertainty.py -- uncertainty analyses on the central results (reads gca_results.json; no re-dispatch).

1. Monte Carlo of the consequential balance (5,000 draws): enteric-methane reduction, upstream gas leakage, end-use heat
   delivery, infrastructure burden, export allocation, and (second set) displacement of market food and additionality of
   renewable diesel.
2. Canal ensemble: every year 2010-2025 x summer bias 0-1.6 C x three summer flow cases (reconstructed, Basel 10-year
   NM7Q, Basel minimum NM7Q of the 1910-2020 record), against the network's peak in-canal rejection.
3. Economics: discount rate, compute-lease price, occupancy and capital cost, re-running the screening ledger.
Writes gca_uncertainty.json, gca_mc_balance.csv, gca_canal_ensemble.csv and gca_economics_sensitivity.csv.
"""
import copy, json
from pathlib import Path
import numpy as np, pandas as pd
import gca_model as M

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "gca_results.json").read_text())
P = M.load_params()
A, TH, port = R["gca_annual"], R["heat_network"], R["gca_dispatch"]
h = R["headline"]; XA = R["export_allocation"]
HW_MT = json.loads((HERE / "gca_community_ledger.json").read_text())["gross_mt_y"] - h["gca_carbon_mt"]   # embodied server hardware
EUR = 1.10

# ------------------------------------------------------------------ 1. Monte Carlo of the balance
base = M.community_carbon(P, A, TH, port)
assert abs(base["total_mt"] - h["community_reduction_mt"]) < 1e-9
HEAT_KEYS = ["free household hot water", "space heat (connected buildings)", "farm drying (discounted)"]
mkt_prod = TH["market_greenhouse_t"] / (A["produce_t"] + TH["market_greenhouse_t"])
mkt_sea = TH["market_seafood_t"] / (A["seafood_t"] + TH["market_seafood_t"])
K_PROD, K_SEA = "free + market produce (vs imported / gas greenhouse)", "free + market seafood (vs French supply mix)"
K_HVO = "subsidised HVO100 for residents' diesel vehicles"

rng = np.random.default_rng(20261225); N = 5000
draw = dict(enteric=rng.triangular(0.10, 0.20, 0.35, N), leak=rng.uniform(0.01, 0.023, N), heat=rng.uniform(0.8, 1.0, N),
            burden=rng.triangular(0.5, 1.0, 1.5, N), export=rng.uniform(0.0, 1.0, N),
            grid=rng.uniform(29.0 / R["grid"]["central_mean_kg_mwh"], R["grid"]["lca_mean_kg_mwh"] / R["grid"]["central_mean_kg_mwh"], N),
            displacement=rng.uniform(0.5, 1.0, N), hvo_add=rng.uniform(0.5, 1.0, N))
rows = []
for i in range(N):
    Pi = dict(P); Pi["thermal.enteric_reduction"] = draw["enteric"][i]; Pi["campus.ch4_leak_fraction"] = draw["leak"][i]
    THi = copy.deepcopy(TH)
    for k in HEAT_KEYS:
        THi["delivered_twh"][k] = TH["delivered_twh"][k] * draw["heat"][i]
    c = M.community_carbon(Pi, A, THi, port); it = c["items_mt"]
    avoided = c["avoided_mt"]; burden = c["burden_mt"] * draw["burden"][i]
    inv = h["gca_carbon_unallocated_mt"] + (draw["grid"][i] - 1) * port["carbon_mt"]["grid imports"] - draw["export"][i] * XA["allocated_mt"]
    bal1 = inv - (avoided - burden)
    market_loss = (1 - draw["displacement"][i]) * (it[K_PROD] * mkt_prod + it[K_SEA] * mkt_sea) + (1 - draw["hvo_add"][i]) * it[K_HVO]
    bal2 = bal1 + market_loss
    rows.append(dict(**{k: v[i] for k, v in draw.items()}, avoided_kt=avoided * 1e3, burden_kt=burden * 1e3, inventory_kt=inv * 1e3,
                     balance_kt=bal1 * 1e3, balance_hw_kt=(bal1 + HW_MT) * 1e3,
                     balance_market_kt=bal2 * 1e3, balance_market_hw_kt=(bal2 + HW_MT) * 1e3))
MC = pd.DataFrame(rows); MC.to_csv(HERE / "gca_mc_balance.csv", index=False)
summ = lambda s: dict(p5=float(s.quantile(0.05)), median=float(s.median()), p95=float(s.quantile(0.95)), prob_negative=float((s < 0).mean()))
mc = {k: summ(MC[k]) for k in ["balance_kt", "balance_hw_kt", "balance_market_kt", "balance_market_hw_kt", "avoided_kt"]}
mc["n"] = N; mc["hardware_kt"] = HW_MT * 1e3
mc["distributions"] = "enteric reduction triangular(10%, 20%, 35%); gas leakage uniform(1%, 2.3%); end-use heat delivery uniform(80%, 100%) of modelled; " \
                      "infrastructure burden triangular(0.5, 1, 1.5) x central; export allocation uniform(0, 1) x full allocation; " \
                      "grid intensity of imports uniform(29 g/kWh, RTE 2025 factor, to 54.7 g/kWh, 2012-2025 mean); " \
                      "second set adds market-food displacement uniform(50%, 100%) and renewable-diesel additionality uniform(50%, 100%)"

# ------------------------------------------------------------------ 2. Canal ensemble
t = pd.read_csv(HERE / "gca_river_temp_gca.csv", parse_dates=["date"]).set_index("date").t_mean_c
q = M._river_daily("flow", "gca", t.index).ffill().bfill()
summer = t.index.month.isin([6, 7, 8, 9]); peak = R["canal_stress"]["network_peak_in_canal_mw"]
ded = P["river.old_rhine_reserved_summer_m3s"] + P["river.agricultural_withdrawal_m3s"]
flows = {"reconstructed flow": None, "Basel 10-year NM7Q (387 m3/s)": 387.0, "Basel minimum NM7Q, 1921 (318 m3/s)": 318.0}
ens = []
for bias in (0.0, 0.4, 0.8, 1.2, 1.6):
    tt = t + np.where(summer, bias, 0.0)
    for fl, qb in flows.items():
        qq = q if qb is None else pd.Series(np.where(summer, np.minimum(q, qb - ded), q), index=t.index)
        a = pd.Series(M.river_allowance_mw(P, qq, tt), index=t.index)
        for y in sorted(set(t.index.year)):
            m = t.index.year == y
            ens.append(dict(year=y, summer_bias_c=bias, flow_case=fl, max_daily_t_c=float(tt[m].max()), days_t_ge_28=int((tt[m] >= 28).sum()),
                            min_permitted_mw=float(a[m].min()), days_permitted_below_peak=int((a[m] < peak).sum())))
EN = pd.DataFrame(ens); EN.to_csv(HERE / "gca_canal_ensemble.csv", index=False)
canal = dict(cases=len(EN), years=int(EN.year.nunique()), peak_rejection_mw=peak,
             cases_with_day_ge_28=int((EN.days_t_ge_28 > 0).sum()), cases_with_permitted_below_peak=int((EN.days_permitted_below_peak > 0).sum()),
             worst_min_permitted_mw=float(EN.min_permitted_mw.min()),
             worst_case=EN.loc[EN.min_permitted_mw.idxmin(), ["year", "summer_bias_c", "flow_case"]].to_dict(),
             max_t_c=float(EN.max_daily_t_c.max()),
             by_bias={str(b): dict(max_t_c=float(g.max_daily_t_c.max()), years_with_day_ge_28=int((g[g.flow_case == "reconstructed flow"].days_t_ge_28 > 0).sum()),
                                   min_permitted_mw=float(g.min_permitted_mw.min())) for b, g in EN.groupby("summer_bias_c")})

# ------------------------------------------------------------------ 3. Economics sensitivity
W, Rc, SH = R["workforce"], R["recovery"], R["shelter"]
served = R["service_basis"]["dispatched_twh"] if "service_basis" in R else A["electricity_total_twh"]
cc = json.loads((HERE / "gca_cost.json").read_text())["carbon_cost"]
capex_net = sum(v for k, v in R["economics"]["capex_usd"].items() if k != "data_centre")   # capital present only in the network
crf = lambda r, n: r / (1 - (1 + r) ** -n)
NODES = M.load_nodes()
def econ(**ch):
    Pi = dict(P); Pi.update({k: v for k, v in ch.items() if not k.startswith("_")})
    e = M.economics(Pi, A, Rc, W, port, SH, served_twh=served, nodes=NODES, TH=TH)
    if "_capex" in ch:                                    # scale annualised capital of all items
        cap = sum(R["economics"]["capex_usd"].values()) * crf(Pi["economics.discount_rate"], Pi["economics.life_years"])
        e["cost_total"] += (ch["_capex"] - 1) * cap; e["deficit_usd"] += (ch["_capex"] - 1) * cap
    extra = cc["extra_usd_y"] + (capex_net * (crf(Pi["economics.discount_rate"], Pi["economics.life_years"]) - crf(P["economics.discount_rate"], P["economics.life_years"])))
    if "_capex" in ch:
        extra += (ch["_capex"] - 1) * capex_net * crf(Pi["economics.discount_rate"], Pi["economics.life_years"])
    return dict(deficit_eur_m=e["deficit_usd"] / EUR / 1e6, deficit_eur_per_resident=e["deficit_usd"] / EUR / A["population"],
                eur_per_t=extra / cc["gap_t_y"] / EUR)
b0 = econ(); assert abs(b0["deficit_eur_m"] - R["economics"]["deficit_usd"] / EUR / 1e6) < 0.5
lease = P["economics.colo_usd_per_kw_month"]
cases = [("central", {})] + [(f"discount rate {r:.0%}", {"economics.discount_rate": r}) for r in (0.04, 0.10)] \
      + [(f"lease €{v / EUR:.0f}/kW-month", {"economics.colo_usd_per_kw_month": v}) for v in (lease * 0.75, lease * 1.5, P["economics.colo_usd_per_kw_month_high"])] \
      + [(f"occupancy {o:.0%}", {"economics.occupancy": o}) for o in (0.7, 1.0)] \
      + [(f"capital cost {f:+.0%}", {"_capex": 1 + f}) for f in (-0.3, 0.3)]
ES = pd.DataFrame([dict(case=n, **econ(**c)) for n, c in cases]); ES.to_csv(HERE / "gca_economics_sensitivity.csv", index=False)

# ------------------------------------------------------------------ 4. Comparator utilisation
LT = pd.read_csv(HERE / "gca_lifecycle_tokens.csv").set_index(["platform", "scenario"])
cr = {r["platform"]: r for r in json.loads((HERE / "gca_cost.json").read_text())["rows"]}
net_t = LT.loc[("Digital Gardens", "central"), "t_per_trillion"]; net_usd = cr["GCA"]["net_usd_per_trillion"]
util = []
for load in (0.85, 0.90, 0.95):
    f = P["gca.facility_load_factor"] / load                     # fewer servers deliver the same IT energy at a higher mean load
    c = LT.loc[("Campus IA", "central")]
    t_y = c.energy_t_y + f * (c.hardware_t_y + c.infrastructure_t_y + c.ground_network_t_y + c.disposal_t_y)
    k = cr["Campus IA"]; usd = (k["other_cost_usd_y"] + f * (k["gpu_refresh_usd_y"] + k["maintenance_usd_y"] + k["network_usd_y"])) / (c.annual_tokens / 1e12)
    util.append(dict(campus_mean_load=load, campus_t_per_trillion=t_y / (c.annual_tokens / 1e12), network_t_per_trillion=net_t,
                     campus_eur_per_trillion=usd / EUR, network_eur_per_trillion=net_usd / EUR, network_premium_pct=100 * (net_usd / usd - 1)))

out = dict(monte_carlo=mc, comparator_utilisation=util, canal_ensemble=canal, economics_sensitivity=ES.to_dict("records"),
           heat_balance=dict(recovered_gwh=TH["recoverable_twh"] * 1e3, delivered_gwh=TH["delivered_total_twh"] * 1e3,
                             end_use_gwh=TH["delivered_total_twh"] * 1e3 / (1 + P["thermal.network_loss"]),
                             distribution_loss_gwh=TH["delivered_total_twh"] * 1e3 * (1 - 1 / (1 + P["thermal.network_loss"])),
                             rejected_gwh=TH["dumped_twh"] * 1e3))
(HERE / "gca_uncertainty.json").write_text(json.dumps(out, indent=1, default=float))
if __name__ == "__main__":
    print(json.dumps({k: v for k, v in mc.items() if k != "distributions"}, indent=1))
    print(json.dumps({k: v for k, v in canal.items() if k != "by_bias"}, indent=1, default=str)); print(json.dumps(canal["by_bias"], indent=1))
    print(ES.round(1).to_string()); print(out["heat_balance"]); print(pd.DataFrame(util).round(3).to_string())
