# Climate change impacts on transmission line ampacity in West Africa

Reproducible analysis pipeline for assessing how projected changes in temperature, wind speed, and solar radiation reshape the thermal current-carrying capacity (ampacity) of overhead transmission lines across West Africa, under SSP2-4.5 and SSP5-8.5 scenarios, for the BISON ACSR 382-AL1/49-ST1A conductor.

> This repository contains the **code and summary results**. The underlying climate data (ERA5, NEX-GDDP-CMIP6) is not redistributed — see [`DATA.md`](DATA.md) for access.

## Key findings

| Region        | Historical mean | Mid-century change (SSP5-8.5) | Notable seasonal signal                                   |
|---------------|-----------------|-------------------------------|-----------------------------------------------------------|
| **Guinea**    | 962 A           | +20.7 %                       | Uniform gains (+17–24 %) driven by monsoon wind intensification |
| **Sahelian**  | 1 147 A         | +1.2 % (annual)               | **Winter decline of −4.9 %** — Harmattan weakening        |
| **Soudanian** | 1 041 A         | +7.7 %                        | Intermediate pattern, slight winter decline               |

Wind-speed evolution — not temperature — is the leading driver of projected ampacity change across West Africa. Pearson correlation between daily ampacity and 10 m wind speed reaches **+0.7 to +0.9** over most of the domain. This contrasts with the temperature-dominated regime documented for mid-latitude regions.

## Repository layout

```
.
├── src/                    — analysis pipeline (pure Python)
│   ├── ampacity_calculator.py          core physics (Bartos / Churchill-Bernstein / IEEE 738)
│   ├── calculate_era5_ampacity.py      historical (1985–2014) from ERA5
│   ├── calculate_era5_ampacity_less_heavy.py
│   ├── calculate_long_term_ampacity.py         future (2015–2070) from NEX-GDDP
│   ├── calculate_long_term_ampacity_simple.py
│   ├── additional_analyses.py          post-processing → figures 10–15
│   ├── analysis_drivers.py             seasonal climate-driver changes
│   ├── analysis_sensitivity.py         regional means, trends, SSP comparison
│   ├── analysis_step2.py               intermediate step
│   └── analysis_step3_plots.py         plotting helpers
├── scripts/                — shell wrappers
│   ├── run_all_additional.sh           run the additional-analyses pipeline
│   ├── submit_era5_ampacity.sh         HPC batch submission
│   └── submit_long_term_ampacity.sh
├── notebooks/
│   └── Analysis_ampacity.ipynb         exploratory analysis (regional stats, hotspots, compound risk)
├── results/
│   ├── csv/
│   │   ├── regional_stats.csv          historical and projected regional means
│   │   ├── seasonal_regional_stats.csv seasonal breakdown (winter/spring/summer/fall × zone × scenario)
│   │   └── sensitivity_analysis.csv    driver attribution (temp / wind / solar → ampacity)
│   └── figures/                        28 PNG figures — see gallery below
├── environment.yml         conda environment spec
├── DATA.md                 how to obtain the input climate data
├── CITATION.cff            citation metadata (GitHub renders "Cite this repository")
├── LICENSE                 MIT
└── README.md
```

## Installation

```bash
conda env create -f environment.yml
conda activate ampacity
```

`xesmf` pulls in `ESMF` via conda-forge; on some systems it must be imported **after** `xarray.open_dataset` to avoid a segfault — `src/additional_analyses.py` already does this.

## Quickstart

```bash
# 1. Download the input data — see DATA.md for Copernicus CDS / NASA NCCS instructions
#    and arrange files under ./data/ (or edit the ampacity_folder constant at the top of each src/ script).

# 2. Compute historical ampacity
python src/calculate_era5_ampacity.py

# 3. Compute future projections (one scenario at a time)
python src/calculate_long_term_ampacity.py --scenario ssp245
python src/calculate_long_term_ampacity.py --scenario ssp585

# 4. Post-processing figures and driver attribution
python src/additional_analyses.py
#    produces 19 PNGs in results/figures/ and sensitivity_analysis.csv

# 5. Regional / seasonal / compound-risk analysis
jupyter notebook notebooks/Analysis_ampacity.ipynb
```

## Figure gallery

All 28 figures live in [`results/figures/`](results/figures/).

| Group                        | Figures          | Content                                                              |
|------------------------------|------------------|----------------------------------------------------------------------|
| Historical baseline          | 01               | Mean annual ampacity 1985–2014 (ERA5)                                |
| Mid-century change (SSP5-8.5) | 02, 03, 04      | Absolute, percentage, hotspot maps                                   |
| Threshold exceedance         | 05               | Change in frequency of sub-840 A events                              |
| Regional & seasonal profiles | 06, 07, 08, 09   | Pct change by zone; seasonal curves for Sahel / Guinea / Soudanian   |
| Climate-driver change maps   | 10 (six panels)  | Temp / wind / solar, DJF & JJA, near-future → mid-century            |
| Ampacity–driver correlation  | 11 (six panels)  | Pearson r for each driver × season                                   |
| Seasonal % change maps       | 12 (four panels) | DJF / MAM / JJA / SON, SSP5-8.5 mid-century vs. historical           |
| Temporal trend               | 13               | Regional yearly-mean time series 2015–2070 (SSP5-8.5)                |
| Driver attribution           | 14               | Bar chart of driver contributions (+ `sensitivity_analysis.csv`)     |
| Scenario comparison          | 15               | SSP2-4.5 vs. SSP5-8.5 spatial pattern, mid-century                   |

## Method summary

Conductor thermal balance (steady-state, per grid cell, daily):

$$
P_J + P_S \;=\; P_C + P_R
$$

where `P_J` is ohmic heat gain (with temperature-dependent resistance), `P_S` is solar heat gain, `P_C` is convective cooling (Churchill–Bernstein correlation forced by 10 m wind), and `P_R` is radiative cooling (Stefan–Boltzmann with emissivity 0.8). Solving for current `I` at the maximum-allowable conductor temperature of 100 °C (IEEE Std 738 emergency rating) gives the ampacity. Full formulation: Bartos et al. (2016).

- **Conductor**: BISON ACSR 382-AL1/49-ST1A (outer diameter 27.00 mm, DC resistance at 20 °C 0.0758 Ω/km)
- **Critical threshold**: 840 A (continuous rating, EN 50182)
- **Maximum operating temperature**: 100 °C
- **Domain**: West Africa bounding box, lat −4° to 25° N, lon −20° to 25° E
- **Climatic zones**: Guinea, Sahelian, Soudanian (shapefile)

## Dependencies

- Python 3.8
- Core scientific: `numpy`, `pandas`, `scipy`, `matplotlib`
- NetCDF / xarray: `xarray`, `dask`, `netcdf4`, `h5netcdf`, `cftime`
- Geospatial: `cartopy`, `geopandas`, `regionmask`, `xesmf`, `shapely`
- Command-line climate tools (optional): `cdo`, `nco`

See [`environment.yml`](environment.yml) for the full spec.

## Citation

If you use this code, please cite:

> Odou, T. (2026). *Climate change impacts on transmission line ampacity in West Africa — analysis code* (Version 1.0.0) [Computer software]. MIT License.

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff) directly.

## License

MIT — see [`LICENSE`](LICENSE).

## Acknowledgements

- ERA5 data generated by the European Centre for Medium-Range Weather Forecasts (ECMWF), accessed via the Copernicus Climate Data Store.
- NEX-GDDP-CMIP6 projections produced by the NASA Earth Exchange, based on CMIP6 model output.
- Thermal-balance formulation follows Bartos et al. (2016, *Environmental Research Letters*).
