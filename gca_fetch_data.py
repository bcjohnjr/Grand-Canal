#!/usr/bin/env python3
"""gca_fetch_data.py - downloads every public dataset the Grand Canal d'Alsace (CC Alsace Rhin Brisach) model needs,
then packs the results into GCA_data_upload.zip for upload.

    python gca_fetch_data.py                 # everything (resumable: run again to finish anything that failed)
    python gca_fetch_data.py --only era5     # communes | era5 | pvgis | hubeau | eco2mix

Sources (all public, no key):
  * Communes and legal populations of CC Alsace Rhin Brisach (EPCI 200066025): geo.api.gouv.fr (INSEE populations)
  * Hourly ERA5 reanalysis 2010-2025: Open-Meteo historical weather API (CC BY 4.0; cite Hersbach et al. 2020)
  * Hourly PV output 2010-2023: PVGIS v5.3 (EU JRC, SARAH-3)
  * Rhine / Grand Canal daily discharge: Hub'Eau hydrometrie (obs_elab, QmnJ)
  * River water temperature: Hub'Eau temperature (chroniques) -> daily mean and daily maximum
  * French grid: RTE eCO2mix national (hourly production mix and CO2 intensity) and Grand Est regional
    (wind and solar output), via ODRE (Open Data Reseaux Energies)
Outputs (all in this folder): gca_communes.csv, gca_era5_<point>.csv.gz, gca_pvgis_<point>.csv.gz,
gca_hubeau_q_<station>.csv, gca_hubeau_t_<station>.csv, gca_hubeau_stations.csv, gca_eco2mix_*.csv.gz,
gca_fetch_log.json and GCA_data_upload.zip.
"""
import argparse, io, json, re, sys, time, zipfile
from pathlib import Path

try:
    import pandas as pd
    import requests
except ImportError:
    sys.exit("Missing packages - run:  py -3 -m pip install requests pandas")

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "GCA-research-downloader/1.0 (Cloud Wash Laundry Corporation; jonathan@cloudwashlaundry.com)"}
LOG = {"requests": []}
Y0, Y1 = 2010, 2025
EPCI = "200066025"                        # CC Alsace Rhin Brisach
BBOX = (7.30, 47.78, 7.70, 48.12)         # lon_min, lat_min, lon_max, lat_max around the communes and the canal
GEO_API = "https://geo.api.gouv.fr"
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
ERA5_VARS = ["wind_speed_100m", "wind_speed_10m", "wind_direction_100m", "temperature_2m", "relative_humidity_2m",
             "dew_point_2m", "shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation", "surface_pressure"]
PVGIS = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
HUBEAU = "https://hubeau.eaufrance.fr/api"
ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
# Candidate wind areas for a Grand Est power purchase agreement (the Rhine plain itself is low-wind)
WIND_SITES = [("wind_hardt_plain", 47.86, 7.45), ("wind_vosges_crest", 47.93, 7.03), ("wind_sundgau", 47.56, 7.25),
              ("wind_plateau_lorrain", 48.95, 6.60), ("wind_meuse_plateau", 49.10, 5.50), ("wind_haute_marne", 48.10, 5.20)]


def log(kind, what, status, rows=None, note=""):
    LOG["requests"].append(dict(kind=kind, what=str(what)[:300], status=status, rows=rows, note=str(note)[:300]))
    print(f"[{kind}] {status} rows={rows} {str(what)[:70]} {str(note)[:100]}")


class DailyLimit(Exception):
    pass


def get(url, params=None, tries=4, timeout=180):
    r = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 429:
                msg = r.text.lower()
                if "daily" in msg:
                    raise DailyLimit(r.text[:200])
                wait = 330 if "hourly" in msg else 65
                print(f"  rate limit - waiting {wait} s"); time.sleep(wait); continue
            return r
        except requests.RequestException as e:
            if k == tries - 1:
                raise
            print(f"  network error ({e}); retrying"); time.sleep(5 * (k + 1))
    return r


def key(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ------------------------------------------------------------------ 1. communes and populations
def fetch_communes():
    out = HERE / "gca_communes.csv"
    r = get(f"{GEO_API}/epcis/{EPCI}/communes", dict(fields="nom,code,population,centre,surface,codesPostaux"))
    if r is None or r.status_code != 200:
        log("communes", EPCI, getattr(r, "status_code", "error")); return None
    rows = [dict(commune=c["nom"], insee=c["code"], population=c.get("population"), surface_ha=c.get("surface"),
                 lon=c["centre"]["coordinates"][0], lat=c["centre"]["coordinates"][1]) for c in r.json()]
    df = pd.DataFrame(rows).sort_values("commune"); df.to_csv(out, index=False)
    log("communes", EPCI, 200, len(df), f"population total {df.population.sum()}")
    return df


def era5_points(communes):
    """One point per ERA5 0.25-degree cell that contains a commune centre (ERA5 cannot tell neighbouring villages
    apart), plus the commune list mapping each commune to its cell, plus the candidate wind areas."""
    pts = {}
    if communes is not None:
        cell = lambda v: round(v * 4) / 4
        cmap = []
        for _, c in communes.iterrows():
            la, lo = cell(c.lat), cell(c.lon); name = f"cell_{la:.2f}_{lo:.2f}".replace(".", "p")
            pts[name] = (la, lo); cmap.append(dict(commune=c.commune, insee=c.insee, era5_point=name))
        pd.DataFrame(cmap).to_csv(HERE / "gca_commune_era5_cells.csv", index=False)
    else:
        for la in (47.75, 48.00):
            for lo in (7.50, 7.75):
                pts[f"cell_{la:.2f}_{lo:.2f}".replace(".", "p")] = (la, lo)
    for n, la, lo in WIND_SITES:
        pts[n] = (la, lo)
    return pts


# ------------------------------------------------------------------ 2. ERA5 hourly (Open-Meteo)
def fetch_era5(points):
    for i, (name, (lat, lon)) in enumerate(points.items(), 1):
        out = HERE / f"gca_era5_{key(name)}.csv.gz"
        if out.exists():
            log("era5", name, "skip-exists"); continue
        print(f"ERA5 {i}/{len(points)}: {name} ({lat}, {lon})")
        parts = []
        for y in range(Y0, Y1 + 1):
            part = HERE / f"gca_era5_part_{key(name)}_{y}.csv.gz"
            if not part.exists():
                p = dict(latitude=lat, longitude=lon, start_date=f"{y}-01-01", end_date=f"{y}-12-31",
                         hourly=",".join(ERA5_VARS), wind_speed_unit="ms", timezone="UTC", models="era5")
                r = get(OPEN_METEO, p)
                if r is None or r.status_code != 200:
                    log("era5", f"{name} {y}", getattr(r, "status_code", "error"), note=getattr(r, "text", "")); continue
                df = pd.DataFrame(r.json()["hourly"]).rename(columns={"time": "time_utc"})
                df.to_csv(part, index=False, compression="gzip"); log("era5", f"{name} {y}", 200, len(df))
                time.sleep(2.0)
            parts.append(part)
        if len(parts) == Y1 - Y0 + 1:
            df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
            df.insert(0, "lat", lat); df.insert(1, "lon", lon)
            df.to_csv(out, index=False, compression="gzip")
            for p in parts:
                p.unlink()
        else:
            print(f"  {name}: {len(parts)} of {Y1 - Y0 + 1} years so far - run the script again tomorrow to finish")


# ------------------------------------------------------------------ 3. PVGIS hourly PV (1 kWp, optimal tilt, south)
def fetch_pvgis(points):
    for name, (lat, lon) in points.items():
        if not name.startswith("cell_"):
            continue
        out = HERE / f"gca_pvgis_{key(name)}.csv.gz"
        if out.exists():
            log("pvgis", name, "skip-exists"); continue
        p = dict(lat=lat, lon=lon, startyear=Y0, endyear=2023, pvcalculation=1, peakpower=1, loss=14,
                 optimalangles=1, outputformat="json")
        r = get(PVGIS, p, timeout=300)
        if r is None or r.status_code != 200:
            log("pvgis", name, getattr(r, "status_code", "error"), note=getattr(r, "text", "")); continue
        js = r.json()
        df = pd.DataFrame(js["outputs"]["hourly"])
        df.to_csv(out, index=False, compression="gzip")
        (HERE / f"gca_pvgis_{key(name)}_meta.json").write_text(json.dumps({k: js[k] for k in js if k != "outputs"}, indent=1))
        log("pvgis", name, 200, len(df)); time.sleep(2)


# ------------------------------------------------------------------ 4. Hub'Eau discharge and temperature
def _pages(url, params, cap=200):
    rows, n = [], 0
    while url and n < cap:
        r = get(url, params)
        if r is None or r.status_code not in (200, 206):
            log("hubeau", url, getattr(r, "status_code", "error"), note=getattr(r, "text", "")); break
        js = r.json(); rows += js.get("data", [])
        url, params, n = js.get("next"), None, n + 1
    return rows


def fetch_hubeau():
    bbox = ",".join(map(str, BBOX))
    st = _pages(f"{HUBEAU}/v2/hydrometrie/referentiel/stations", dict(bbox=bbox, size=500, format="json"))
    ts = _pages(f"{HUBEAU}/v1/temperature/station", dict(bbox=bbox, size=500, format="json"))
    meta = [dict(kind="discharge", code=s.get("code_station"), name=s.get("libelle_station"), river=s.get("libelle_cours_eau"),
                 lon=s.get("longitude_station"), lat=s.get("latitude_station"), active=s.get("en_service")) for s in st]
    meta += [dict(kind="temperature", code=s.get("code_station"), name=s.get("libelle_station"), river=s.get("libelle_cours_eau"),
                  lon=s.get("longitude"), lat=s.get("latitude"), active=None) for s in ts]
    pd.DataFrame(meta).to_csv(HERE / "gca_hubeau_stations.csv", index=False)
    log("hubeau", "stations", 200, len(meta))
    for s in st:
        code = s.get("code_station"); out = HERE / f"gca_hubeau_q_{code}.csv"
        if not code or out.exists():
            continue
        rows = []
        for y0 in range(Y0, Y1 + 1, 4):          # chunks keep each answer under the page cap
            rows += _pages(f"{HUBEAU}/v2/hydrometrie/obs_elab", dict(code_entite=code, grandeur_hydro_elab="QmnJ",
                           date_debut_obs_elab=f"{y0}-01-01", date_fin_obs_elab=f"{min(y0 + 3, Y1)}-12-31", size=20000))
        if rows:
            df = pd.DataFrame(rows)[["date_obs_elab", "resultat_obs_elab"]].rename(columns={"date_obs_elab": "date", "resultat_obs_elab": "q_l_per_s"})
            df.to_csv(out, index=False); log("hubeau-q", code, 200, len(df), s.get("libelle_station"))
        else:
            log("hubeau-q", code, "no-data", note=s.get("libelle_station"))
    for s in ts:
        code = s.get("code_station"); out = HERE / f"gca_hubeau_t_{code}.csv"
        if not code or out.exists():
            continue
        rows = []
        for y in range(Y0, Y1 + 1):
            rows += _pages(f"{HUBEAU}/v1/temperature/chronique", dict(code_station=code, date_debut_mesure=f"{y}-01-01",
                           date_fin_mesure=f"{y}-12-31", size=20000, fields="date_mesure_temp,heure_mesure_temp,resultat"))
        if rows:
            df = pd.DataFrame(rows); df["date"] = pd.to_datetime(df["date_mesure_temp"])
            v = pd.to_numeric(df["resultat"], errors="coerce")
            d = v.groupby(df["date"]).agg(["mean", "max", "count"]).rename(columns={"mean": "t_mean_c", "max": "t_max_c", "count": "n"})
            d.to_csv(out); log("hubeau-t", code, 200, len(d), s.get("libelle_station"))
        else:
            log("hubeau-t", code, "no-data", note=s.get("libelle_station"))


# ------------------------------------------------------------------ 5. RTE eCO2mix (via ODRE exports)
ECO2MIX = {
    "national_def": ("eco2mix-national-cons-def", None,
                     "date_heure,consommation,nucleaire,gaz,charbon,fioul,eolien,solaire,hydraulique,bioenergies,ech_physiques,taux_co2"),
    "national_tr": ("eco2mix-national-tr", None,
                    "date_heure,consommation,nucleaire,gaz,charbon,fioul,eolien,solaire,hydraulique,bioenergies,ech_physiques,taux_co2"),
    "grand_est_def": ("eco2mix-regional-cons-def", 'libelle_region="Grand Est"', "date_heure,consommation,eolien,solaire,hydraulique,nucleaire,thermique"),
    "grand_est_tr": ("eco2mix-regional-tr", 'libelle_region="Grand Est"', "date_heure,consommation,eolien,solaire,hydraulique,nucleaire,thermique"),
}


def fetch_eco2mix():
    for name, (ds, where, sel) in ECO2MIX.items():
        out = HERE / f"gca_eco2mix_{name}.csv.gz"
        if out.exists():
            log("eco2mix", name, "skip-exists"); continue
        p = dict(select=sel, timezone="UTC", delimiter=";")
        if where:
            p["where"] = where
        r = get(f"{ODRE}/{ds}/exports/csv", p, timeout=900)
        if r is None or r.status_code != 200:
            log("eco2mix", name, getattr(r, "status_code", "error"), note=getattr(r, "text", "")[:200]); continue
        try:
            df = pd.read_csv(io.BytesIO(r.content), sep=";")
        except Exception as e:  # noqa: BLE001
            log("eco2mix", name, "parse-error", note=str(e)); continue
        df.to_csv(out, index=False, compression="gzip"); log("eco2mix", name, 200, len(df))


# ------------------------------------------------------------------ pack
def pack():
    (HERE / "gca_fetch_log.json").write_text(json.dumps(LOG, indent=1))
    z = HERE / "GCA_data_upload.zip"
    files = [p for p in HERE.glob("gca_*") if p.is_file() and "_part_" not in p.name]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zz:
        for p in files:
            zz.write(p, p.name)
    print(f"\nPacked {len(files)} files into {z} ({z.stat().st_size / 1e6:.1f} MB). Upload that zip to the chat.")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", choices=["communes", "era5", "pvgis", "hubeau", "eco2mix"])
    a = ap.parse_args()
    steps = [a.only] if a.only else ["communes", "era5", "pvgis", "hubeau", "eco2mix"]
    communes = None
    if (HERE / "gca_communes.csv").exists():
        communes = pd.read_csv(HERE / "gca_communes.csv")
    for s in steps:
        try:
            if s == "communes":
                communes = fetch_communes() if communes is None else communes
            elif s == "era5":
                fetch_era5(era5_points(communes))
            elif s == "pvgis":
                fetch_pvgis(era5_points(communes))
            elif s == "hubeau":
                fetch_hubeau()
            elif s == "eco2mix":
                fetch_eco2mix()
        except DailyLimit as e:
            log(s, "daily limit", "stopped", note=str(e)); print("Open-Meteo daily limit reached: run again tomorrow to resume.")
        except Exception as e:  # noqa: BLE001
            log(s, "step", "error", note=repr(e)); print(f"{s} failed: {e!r} (continuing)")
    pack()


if __name__ == "__main__":
    main()
