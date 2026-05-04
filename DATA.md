# Data Access

The analysis consumes two external climate-data products plus one regional shapefile. None of these are redistributed here — download them from the sources listed below.

## 1. ERA5 hourly reanalysis (historical, 1985–2014)

- **Source**: Copernicus Climate Data Store (CDS), dataset `reanalysis-era5-single-levels`
  <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels>
- **Variables**: 2m temperature (`2t`), 10m u-component of wind (`10u`), 10m v-component of wind (`10v`), surface solar radiation downwards (`ssrd`)
- **Area** (West Africa bounding box): lat −4° to 25°, lon −20° to 25°
- **Period**: 1985-01-01 to 2014-12-31, hourly
- **Format**: NetCDF

Expected layout under `data/era5/`:

```
data/era5/
├── 2t_1985_2014_westafrica.nc
├── 10u_1985_2014_westafrica.nc
├── 10v_1985_2014_westafrica.nc
└── ssrd_1985_2014_westafrica.nc
```

`src/calculate_era5_ampacity.py` (and its `_less_heavy` variant) resamples these hourly fields to daily means and applies the Bartos-et-al. (2016) thermal balance to produce per-grid-cell ampacity.

## 2. NEX-GDDP-CMIP6 projections (future, 2015–2070)

- **Source**: NASA NCCS, NEX-GDDP-CMIP6
  <https://www.nccs.nasa.gov/services/data-collections/land-based-products/nex-gddp-cmip6>
- **Variables**: `tas` (near-surface air temperature), `sfcWind` (or components), `rsds` (surface downwelling shortwave)
- **Scenarios**: `ssp245`, `ssp585`
- **Period**: 2015-01-01 to 2070-12-31, daily
- **Ensemble**: multi-model mean (MMM) pre-computed from the full CMIP6 ensemble

Expected layout under `data/nex-gddp/`:

```
data/nex-gddp/
├── ssp245/{tas,sfcWind,rsds}_daily_westafrica_2015_2070.nc
└── ssp585/{tas,sfcWind,rsds}_daily_westafrica_2015_2070.nc
```

`src/calculate_long_term_ampacity.py` (and its `_simple` variant) consumes these to produce the future ampacity NetCDFs referenced by `additional_analyses.py`.

## 3. West Africa climatic-zone shapefile

- **Regions**: Guinea, Sahelian, Soudanian (3 polygons)
- **Source**: Derived from Köppen–Geiger classification for West Africa. Redistribution may be subject to the original source's license — generate locally or replace with an equivalent shapefile (e.g. from Natural Earth or a KG-based tiling).

Expected path: `data/shapefiles/Climatic_zones_west_africa.shp` (plus the usual `.shx` / `.dbf` / `.prj` / `.cpg` siblings).

## 4. Disk-space expectations

| Product                                   | Approx. size  |
|-------------------------------------------|---------------|
| ERA5 4 vars × hourly × 30 y × West Africa | ~40 GB        |
| NEX-GDDP MMM daily × 3 vars × 56 y × 2 scenarios | ~40 GB |
| Intermediate daily ampacity NetCDFs       | ~20 GB        |

Ensure at least ~150 GB of local storage before running the full pipeline.

## 5. Paths in the scripts

Many scripts hard-code the authors' run paths (e.g. `/shared/Climate_data/ampacity_results/`). To reuse the pipeline, either:

1. Edit the `ampacity_folder = ...` constant near the top of each `src/*.py` to point to your own `data/` directory, **or**
2. `export AMPACITY_DATA_DIR=/abs/path/to/data` and add a two-line shim at the top of each script that reads `os.environ.get("AMPACITY_DATA_DIR", ".")`.

The `environment.yml` pins only the direct dependency set — any reasonably recent `conda-forge` resolution will work.
