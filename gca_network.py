#!/usr/bin/env python3
"""gca_network.py -- GCA dedicated-fibre backbone across the 29 communes of CC Alsace Rhin Brisach and a first-order
simulation of frontier-model training over NVIDIA Spectrum-XGS ("scale-across") Ethernet.

What it does
  1. Builds the fibre graph: a ring of dedicated cables along existing road rights-of-way linking the communes in
     north-south order on each side of the plain, closed by a diverse route; route length = great-circle distance x
     slack.  Latency = 4.9 us/km (solid-core glass) or ~3.33 us/km (hollow-core fibre) + switching.
  2. Places GPUs at each node in proportion to IT power (4.6 kW of IT per resident).
  3. Simulates training throughput (hierarchical model) for reference runs and a "GCA-scale" run sized to fill the
     GCA fleet for `gca_scale_run_days`, under synchronous data parallelism and DiLoCo (outer sync every 10 or 100
     steps), two networks (Spectrum-XGS vs off-the-shelf Ethernet) and two fibre media (glass vs hollow-core fibre).

Model notes
  * Parallelism is hierarchical, data-parallel outermost: tensor/expert/pipeline parallelism stay inside a node
    (scale-up NVLink + scale-out Spectrum-X); only gradient synchronisation crosses the backbone (scale-across).
  * The global batch scales with the fleet (`tokens_per_gpu_step` per GPU); the trained model is sized to the fleet.
  * A whole model replica must fit inside one site (sites too small are excluded and their GPUs stay on inference);
    the ring runs over participating sites only; efficiency is reported against an ideal campus holding the whole fleet.
  * Results are computational throughput (time to execute a FLOP budget), not time to equal model quality.

This is an analytic step-time model (compute + exposed hierarchical all-reduce), not a packet simulation.
Vendor figures (Spectrum-XGS nearly doubling multi-site NCCL performance) are treated as claims and parameterised.
"""
import json, math, os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(os.environ.get("GCA_DIR", Path(__file__).resolve().parent))

def _communes():
    return pd.read_csv(HERE / "gca_communities.csv")


def _ring_order(c):
    """Communes in a closed loop: north-bound along the Rhine-bank communes (east of 7.52 E), south-bound through the
    Hardt and Ried communes to the west."""
    east = c[c.lon >= 7.52].sort_values("lat"); west = c[c.lon < 7.52].sort_values("lat", ascending=False)
    return list(east.community) + list(west.community)


def _build_routes():
    c = _communes(); ring = _ring_order(c); xy = dict(zip(c.community, zip(c.lon, c.lat)))
    corridors, edges = {}, {}
    for a, b in zip(ring, ring[1:]):
        corridors[f"{a}-{b}"] = [xy[a], xy[b]]; edges[f"{a}-{b}"] = (a, b)
    a, b = ring[-1], ring[0]
    corridors[f"{a}-{b} (ring closure, diverse)"] = [xy[a], xy[b]]; edges[f"{a}-{b} (ring closure, diverse)"] = (a, b)
    return corridors, edges, ring


CORRIDORS, EDGE_NODES, RING = _build_routes()


def hav(a, b):
    (lo1, la1), (lo2, la2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2); dp = p2 - p1; dl = math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def load_params():
    raw = json.loads((HERE / "gca_parameters.json").read_text())
    return {k: (v["v"] if isinstance(v, dict) and "v" in v else v) for k, v in raw.get("network", {}).items()}


def fibre_graph(N, medium="SMF"):
    """medium: 'SMF' (solid-core single-mode glass) or 'HCF' (hollow-core fibre)."""
    us_km = N["us_per_km"] if medium == "SMF" else N["hcf_us_per_km"]
    rows = []
    for name, pts in CORRIDORS.items():
        km = sum(hav(pts[i], pts[i + 1]) for i in range(len(pts) - 1)) * N["route_slack"]
        a, b = EDGE_NODES[name]
        rows.append(dict(corridor=name, a=a, b=b, route_km=km, one_way_ms=km * us_km / 1000 + N["switch_us_per_hop"] / 1000,
                         amplifier_huts=max(int(km // N["amplifier_spacing_km"]), 0),
                         capacity_tbps=N["fibre_pairs_per_route"] * N["wavelengths_per_pair"] * N["gbps_per_wavelength"] / 1000,
                         diverse=("diverse" in name or "ring closure" in name)))
    return pd.DataFrame(rows)


def shortest_ms(E, nodes):
    idx = {n: i for i, n in enumerate(nodes)}; d = np.full((len(nodes), len(nodes)), np.inf); np.fill_diagonal(d, 0)
    for _, e in E.iterrows():
        i, j = idx[e.a], idx[e.b]; d[i, j] = d[j, i] = min(d[i, j], e.one_way_ms)
    for k in range(len(nodes)):
        d = np.minimum(d, d[:, [k]] + d[[k], :])
    return pd.DataFrame(d, index=nodes, columns=nodes)


def ring_hops(E):
    """Physical one-way latency and bottleneck capacity of each logical ring hop (primary routes)."""
    prim = E[~E.diverse]
    out = []
    for a, b in zip(RING, RING[1:] + RING[:1]):
        m = prim[((prim.a == a) & (prim.b == b)) | ((prim.a == b) & (prim.b == a))]
        if len(m):
            out.append(dict(a=a, b=b, ms=float(m.one_way_ms.iloc[0]), tbps=float(m.capacity_tbps.iloc[0]))); continue
        # ring closure runs back over the chain (each span then carries the ring in its other direction)
        out.append(dict(a=a, b=b, ms=float(shortest_ms(E, RING).loc[a, b]), tbps=float(prim.capacity_tbps.min())))
    return pd.DataFrame(out)


def gpus(nodes, N, it_share):
    return (nodes.set_index("community").facility_mw * it_share * 1000 / N["it_kw_per_gpu"]).round().astype(int)


def size_runs(N, G):
    """Training runs: the reference models plus a run sized to fill G GPUs for `gca_scale_run_days`."""
    F = N["gpu_peak_pflops"] * 1e15 * N["mfu"]
    runs = {k: dict(v) for k, v in N["models"].items()}
    budget = G * F * N["gca_scale_run_days"] * 86400
    active = math.sqrt(budget / (6 * N["tokens_per_active_param"]))
    runs["GCA-scale MoE (fills the fleet for %d days)" % N["gca_scale_run_days"]] = dict(
        total_params=active * N["total_to_active_params"], active_params=active, train_flop=budget,
        critical_batch_tokens=None)
    return runs


def replica_gpus(N, m):
    """Minimum GPUs holding one model replica (weights, gradients, sharded optimizer, activations)."""
    return math.ceil(m["total_params"] * N["replica_bytes_per_param"] * N["activation_headroom"] / (N["gpu_hbm_gb"] * 1e9))


def placement(g, P):
    """Whole replicas per site. Sites smaller than one replica are excluded (their GPUs stay on inference);
    GPUs left over after whole replicas are stranded for this campaign."""
    reps = (g // P).astype(int)
    used = reps * P
    return dict(replica_gpus=int(P), replicas=int(reps.sum()), participating_gpus=int(used.sum()),
                participating_sites=[s for s in g.index if reps[s] > 0], excluded_sites=[s for s in g.index if reps[s] == 0],
                excluded_gpus=int(g[reps == 0].sum()), stranded_gpus=int((g - used)[reps > 0].sum()))


def site_ring(E, sites):
    """Ring hops over the participating sites, in geographic ring order, via shortest backbone paths.
    Bottleneck capacity is that of the primary spans."""
    order = [s for s in RING if s in sites]
    lat = shortest_ms(E, RING)
    cap = float(E[~E.diverse].capacity_tbps.min())
    return pd.DataFrame([dict(a=a, b=b, ms=float(lat.loc[a, b]), tbps=cap) for a, b in zip(order, order[1:] + order[:1])])


def intra_sync_s(N, m, P, H=1):
    """In-site (or in-campus) data-parallel sync of one replica's gradient shards over per-GPU scale-out NICs:
    reduce-scatter + all-gather across replicas, 2 x (gradient bytes / replica GPUs) per GPU."""
    payload = m["total_params"] * N["grad_bytes_per_param"]
    return 2 * payload / P / (N["nic_gbps_per_gpu"] * 1e9 / 8 * N["scaleout_efficiency"])


def campus_step(N, m, G, P, tokens_step, overlap):
    """Single campus holding the whole fleet: compute plus exposed in-campus sync (s per step)."""
    F = N["gpu_peak_pflops"] * 1e15 * N["mfu"]
    t_c = 6 * m["active_params"] * tokens_step / (G * F)
    t_in = intra_sync_s(N, m, P)
    return t_c, t_in, max(0.0, t_in - overlap * t_c)


def hierarchical_step(N, hops, S, G, m, tokens_step, H, eta, overlap=None, backbone_tbps=None, P=None):
    """Step time for data-parallel-outermost training over the backbone ring of S participating sites.
    Each step: in-site sync over scale-out NICs (as in a campus), then -- every step (H = 1) or every H inner steps
    (DiLoCo, one worker per site, compressed pseudo-gradients, streamed) -- an inter-site ring all-reduce.
    Returns compute, inter-site bandwidth, inter-site latency, total sync time and exposed sync per inner step (s)."""
    F = N["gpu_peak_pflops"] * 1e15 * N["mfu"]
    t_c = 6 * m["active_params"] * tokens_step / (G * F)
    payload = m["total_params"] * N["grad_bytes_per_param"] * (N["diloco_compression"] if H > 1 else 1.0)
    line = (backbone_tbps if backbone_tbps is not None else hops.tbps.min()) * 1e12 / 8
    t_bw = 2 * (S - 1) / S * payload / (line * eta)                         # slowest ring hop
    t_lat = 2 * (S - 1) * (hops.ms.mean() / 1000 + N["nccl_step_overhead_s"])
    t_in = intra_sync_s(N, m, P) if P else 0.0
    if overlap is None:
        overlap = N["overlap_fraction_sync"] if H == 1 else N["overlap_fraction_diloco"]
    if H == 1:
        t_comm = t_in + t_bw + t_lat
        exposed = max(0.0, t_comm - overlap * t_c)
    else:
        t_comm = t_bw + t_lat
        exposed = max(0.0, t_in - N["overlap_fraction_sync"] * t_c) + max(0.0, t_comm - overlap * t_c * H) / H
    return t_c, t_bw, t_lat, t_comm + (t_in if H > 1 else 0.0), exposed


SYNC_CASES = lambda N: (("synchronous every step", 1, "optimistic overlap", N["overlap_fraction_sync"]),
                        ("synchronous every step", 1, "conservative overlap", N["overlap_fraction_sync_conservative"]),
                        ("DiLoCo outer sync every 10 steps", 10, "streamed outer sync", N["overlap_fraction_diloco"]),
                        ("DiLoCo outer sync every 100 steps", 100, "streamed outer sync", N["overlap_fraction_diloco"]))
NETS = lambda N: (("Spectrum-XGS", N["xgs_efficiency"]), ("off-the-shelf Ethernet", N["xgs_efficiency"] / N["xgs_ncc_speedup_claim"]))


def simulate(N, E, g, flex_unavailability=0.0):
    """Training days on the GCA fleet relative to an ideal single campus holding the whole fleet (g.sum() GPUs).
    Only sites that hold at least one whole replica take part; the rest of the fleet's compute is lost to the run."""
    G_fleet = int(g.sum()); F = N["gpu_peak_pflops"] * 1e15 * N["mfu"]
    out = []
    for mname, m in size_runs(N, G_fleet).items():
        pl = placement(g, replica_gpus(N, m)); G = pl["participating_gpus"]; S = len(pl["participating_sites"])
        tokens_step = N["tokens_per_gpu_step"] * G
        train_tokens = m["train_flop"] / (6 * m["active_params"])
        compute_days = m["train_flop"] / (G_fleet * F) / 86400                      # whole fleet, no communication
        ideal_days = m["train_flop"] / (G * F * (1 - flex_unavailability)) / 86400   # GCA participating GPUs, no comm
        crit = m.get("critical_batch_tokens")
        for medium in ("SMF", "HCF"):
            hops = site_ring(E if medium == "SMF" else fibre_graph(N, "HCF"), pl["participating_sites"])
            for sync, H, ov_case, ov in SYNC_CASES(N):
              for net, eta in NETS(N):
                    t_c, t_bw, t_lat, t_comm, exposed = hierarchical_step(N, hops, S, G, m, tokens_step, H, eta, ov, P=pl["replica_gpus"])
                    eff = t_c / (t_c + exposed)
                    c_ov = ov if H == 1 else N["overlap_fraction_sync"]
                    tc_c, tin_c, exp_c = campus_step(N, m, G_fleet, pl["replica_gpus"], N["tokens_per_gpu_step"] * G_fleet, c_ov)
                    campus_days = compute_days * (tc_c + exp_c) / tc_c
                    notes = ["computational throughput only: time to execute the FLOP budget, not time to equal model quality; campus comparator pays its own in-campus sync"]
                    if crit and tokens_step > crit:
                        notes.append("global batch %.3gB tokens is %.0fx the assumed critical batch (%.0fM); statistical-efficiency loss not modelled and would apply equally to a single campus"
                                     % (tokens_step / 1e9, tokens_step / crit, crit / 1e6))
                    if pl["excluded_sites"]:  # noqa
                        notes.append("sites too small for one %d-GPU replica excluded: %s" % (pl["replica_gpus"], ", ".join(pl["excluded_sites"])))
                    if H > 1:
                        notes.append("hardware efficiency only; DiLoCo convergence with %d site-level workers at this model scale is unverified" % S)
                    out.append(dict(model=mname, total_params=m["total_params"], active_params=m["active_params"], train_flop=m["train_flop"],
                                    fibre=medium, sync=sync, overlap_case=ov_case, overlap_fraction=ov, network=net,
                                    fleet_gpus=G_fleet, gpus=G, replica_gpus=pl["replica_gpus"], replicas=pl["replicas"],
                                    participating_sites=S, excluded_gpus=pl["excluded_gpus"], stranded_gpus=pl["stranded_gpus"],
                                    tokens_per_step=tokens_step, tokens_per_gpu_step=tokens_step / G, optimizer_steps=train_tokens / tokens_step,
                                    step_compute_s=t_c, allreduce_bandwidth_s=t_bw, allreduce_latency_s=t_lat, allreduce_s=t_comm,
                                    exposed_comm_per_step_s=exposed, efficiency_vs_single_campus=campus_days / (ideal_days / eff),
                                    comm_efficiency=eff, training_days=ideal_days / eff, single_campus_days=campus_days,
                                    diloco_workers=(0 if H == 1 else S), caveat="; ".join(notes)))
    return pd.DataFrame(out)


def sensitivity(N, E, g, flex_unavailability=0.0):
    """GCA-scale run: global batch x backbone line rate x overlap x network (single-mode fibre)."""
    G_fleet = int(g.sum()); F = N["gpu_peak_pflops"] * 1e15 * N["mfu"]
    mname, m = [(k, v) for k, v in size_runs(N, G_fleet).items() if k.startswith("GCA-scale")][0]
    pl = placement(g, replica_gpus(N, m)); G = pl["participating_gpus"]; S = len(pl["participating_sites"])
    hops = site_ring(E, pl["participating_sites"])
    compute_days = m["train_flop"] / (G_fleet * F) / 86400
    ideal_days = m["train_flop"] / (G * F * (1 - flex_unavailability)) / 86400
    batches = list(N["batch_sensitivity_tokens"]) + [N["tokens_per_gpu_step"] * G]
    out = []
    for B in batches:
        for cap in N["backbone_sensitivity_tbps"]:
            for sync, H, ov_case, ov in SYNC_CASES(N)[:2]:
                for net, eta in NETS(N):
                    t_c, t_bw, t_lat, t_comm, exposed = hierarchical_step(N, hops, S, G, m, B, H, eta, ov, backbone_tbps=cap, P=pl["replica_gpus"])
                    eff = t_c / (t_c + exposed)
                    tc_c, tin_c, exp_c = campus_step(N, m, G_fleet, pl["replica_gpus"], B, ov)
                    campus_days = compute_days * (tc_c + exp_c) / tc_c
                    out.append(dict(model=mname, global_batch_tokens=B, tokens_per_gpu_step=B / G, tokens_per_replica_step=B / pl["replicas"],
                                    backbone_tbps=cap, overlap_case=ov_case, network=net, step_compute_s=t_c, allreduce_s=t_comm,
                                    exposed_comm_per_step_s=exposed, comm_efficiency=eff, training_days=ideal_days / eff,
                                    single_campus_days=campus_days, campus_comm_efficiency=tc_c / (tc_c + exp_c), days_vs_campus=ideal_days / eff / campus_days,
                                    optimizer_steps=m["train_flop"] / (6 * m["active_params"]) / B,
                                    note="computational throughput only; statistical efficiency of each batch size not modelled"))
    return pd.DataFrame(out)


def run(write=True):
    N = load_params()
    nodes = pd.read_csv(HERE / "gca_communities.csv")
    R = json.loads((HERE / "gca_results.json").read_text()) if (HERE / "gca_results.json").exists() else {}
    it_share = json.loads((HERE / "gca_parameters.json").read_text())["gca"]["it_share_of_facility"]["v"]
    E = fibre_graph(N); g = gpus(nodes, N, it_share)
    flex = R.get("gca_dispatch", {}).get("flex_hours_per_year", 0.0) / 8760.0
    sim = simulate(N, E, g, flex)
    sens = sensitivity(N, E, g, flex)
    lat = shortest_ms(E, RING)
    res = dict(edges=E.to_dict("records"), total_route_km=float(E.route_km.sum()), primary_route_km=float(E[~E.diverse].route_km.sum()),
               max_one_way_ms=float(lat.values.max()), ring_order=RING,
               gpus_total=int(g.sum()), gpus_by_node=g.to_dict(), flex_unavailability=flex,
               ring_bottleneck_tbps=float(ring_hops(E).tbps.min()), simulation=sim.to_dict("records"),
               hcf_max_one_way_ms=float(shortest_ms(fibre_graph(N, "HCF"), RING).values.max()),
               note="Hierarchical (data-parallel-outermost) step-time model; global batch scales with the fleet; Spectrum-XGS advantage "
                    "is NVIDIA's claim (nearly 2x multi-site NCCL performance) applied as an effective-bandwidth ratio.")
    if write:
        E.to_csv(HERE / "gca_fibre_routes.csv", index=False); sim.to_csv(HERE / "gca_training_sim.csv", index=False)
        sens.to_csv(HERE / "gca_training_sensitivity.csv", index=False)
        lat.round(3).to_csv(HERE / "gca_latency_matrix_ms.csv")
        shortest_ms(fibre_graph(N, "HCF"), RING).round(3).to_csv(HERE / "gca_latency_matrix_hcf_ms.csv")
        (HERE / "gca_network_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = run()
    print(f"fibre: {r['total_route_km']:.0f} km of route ({r['primary_route_km']:.0f} km primary); max one-way {r['max_one_way_ms']:.2f} ms; "
          f"{r['gpus_total']:,} GPUs; ring bottleneck {r['ring_bottleneck_tbps']:.0f} Tb/s")
    print(pd.DataFrame(r["simulation"])[["model", "fibre", "sync", "network", "step_compute_s", "allreduce_s", "efficiency_vs_single_campus", "training_days", "optimizer_steps"]].round(3).to_string())
