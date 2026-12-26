# Les Jardins Numériques du Grand Canal d'Alsace — model v1.6

Hourly model of a distributed AI-computing network across the 29 communes of the Communauté de communes Alsace Rhin Brisach (Haut-Rhin, France), sized at 4.6 kW of IT per resident (156.8 MW IT, 34,079 residents), compared with Campus IA at Fouju delivering the same IT energy (and, in the Supplementary Material, a Starmind-type orbital constellation).

Companion code and data for: J. K. Bily, "Distributed AI computing as a community energy system: an hourly carbon, heat, water and cost assessment of the 29 communes on the Grand Canal d'Alsace" (submitted to EPJ Energy Transition).

## Headline results (central case)

| Quantity | Value |
|---|---|
| Portfolio | 0.5 GW wind, 0.6 GW PV, 0.8 GWh battery, 110 MW renewable-fuel engines; grid imports 11.2% (≤15% in every year, worst 13.2%); zero unserved energy 2012–2025 |
| Network's own inventory | 57.1 kt CO₂e/yr with exported power allocated to buyers (66.5 kt without); computing share 54.2 kt (63.2 kt) |
| Campus IA, equal IT, PUE 1.25, grid 40.0 g/kWh | 58.4 kt CO₂e/yr (42.3 kt at RTE 2025 29 g/kWh; 79.7 kt at 2012–2025 mean) |
| Avoided emissions / infrastructure burden / net reduction | 107.2 / 8.3 / 98.9 kt CO₂e/yr |
| **Consequential balance** | **−41.8 kt CO₂e/yr**; −14.8 kt with server hardware (needs ≥86% of avoided emissions) |
| Decomposition vs campus with heat pumps | −7.1 kt CO₂e/yr (+1.8 kt without export allocation) |
| Heat delivered | 531 of 1,006 GWh/yr |
| Canal | bias-corrected peak 27.9 °C (7 Aug 2018); stressed minimum permitted heat 121 MW vs 72.8 MW peak rejection |
| Water | 2.15 million m³/yr incl. food services and in-stream evaporation (Campus IA dry cooling: ~49 m³/yr at equal IT) |
| Cost | €0.90 M vs €0.84 M per trillion tokens (+7.0%); ~€1,240 per t CO₂e avoided (gca_cost.json, carbon_cost); deficit €6,599 per resident per year |
| Jobs | 535 FTE, incl. 161 recovery-employment places |
| Scaling (Table S19c) | 2.3 kW/resident: balance −69.6 kt; 9.2 kW: +11.4 kt and supply rules not met within search bounds |

## Run order

```
python gca_fetch_data.py        # (or gca_fetch_data.bat on Windows) downloads all public inputs -> GCA_data_upload.zip
python gca_prepare_data.py      # communes, canal temperature reconstruction, river flow, hourly grid intensity
python gca_model.py             # hourly dispatch, portfolio search, heat cascade, canal rule, comparator, community carbon, outage and canal stress tests
python gca_canal_crossval.py    # leave-one-month-out check of the canal reconstruction
python gca_uncertainty.py       # Monte Carlo of the balance, 240-case canal ensemble, economics sensitivity
# scaling: GCA_KW_PER_RESIDENT=2.3 GCA_RESULTS_FILE=gca_results_scaling_2.3kW.json python gca_model.py
python gca_network.py           # fibre backbone and Spectrum-XGS training simulator
python gca_ledgers.py           # life-cycle, cost, timber and specialty-crop ledgers (+ SI figures)
python gca_training.py          # frontier-training time and campaign footprint
python gca_latency.py           # latency floors by user city
python gca_validation.py        # RTE Grand Est and EDF canal-temperature validation
python gca_figures.py           # manuscript figures Fig1–Fig6 and SI figures
python -m pytest -q test_gca.py # 21 tests
python gca_build_si.py          # Supplementary Information (Markdown) from the outputs
```

Python ≥ 3.10 with numpy, pandas, scipy, matplotlib, pytest. Full model run: ~8 minutes on two cores.

## Files

- `gca_parameters.json` — every model parameter with its source (`src`) or author assumption (`asm`); SI Table S10 lists them all.
- `gca_communities.csv` — the 29 nodes; `gca_wind_sites.csv` — six wind areas; `gca_river_map.json` — canal segment.
- Input data: `gca_era5_*.csv.gz` (Open-Meteo ERA5), `gca_eco2mix_*.csv.gz` (RTE via ODRE), `gca_hubeau_q_*.csv` (Hub'Eau), `gca_edf_gca_temperature_monthly.csv` (EDF Fessenheim monthly reports, with URLs).
- Main outputs: `gca_results.json`, `gca_headline.csv`, `gca_community_ledger.json`, `gca_lifecycle_results.json`, `gca_cost.json`, `gca_latency.csv`, `gca_training.csv`, `gca_validation_*.csv`, `gca_hourly_dispatch_central.csv.gz`.

## Data gaps disclosed

Rhine discharge before 2024 is a day-of-year climatology (a Basel dry-year flow is applied as a stress case; canal flow excludes the Old Rhine reserved flow and agricultural intakes); canal temperature is reconstructed from air temperature (calibrated on seven EDF monthly reports; leave-one-out summer error ≤0.8 °C, January 4.7 °C); PVGIS could not be retrieved (PV from ERA5 irradiance); a hydro PPA with existing Rhine plants was dropped as non-additional; ~96% of wind comes from plateaus outside Alsace over the RTE grid (no power-flow study).

## Licence and AI use

Code and derived data: CC BY 4.0. Input data remain under their providers' licences. Code was written with Artificial Inventor/Synthetic Scientist V63 under the author's direction.
