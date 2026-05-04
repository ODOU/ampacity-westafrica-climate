"""Step 2: Sensitivity analysis using the long-term file — one region+season at a time."""
import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
os.environ['OMP_NUM_THREADS'] = '1'

import xarray as xr
import numpy as np
import pandas as pd
import regionmask, geopandas as gpd
import gc

ampacity_folder = '/shared/Climate_data/ampacity_results/'
lt_file = ampacity_folder + 'long_term/ampacity_westafrica_ssp585_2015_2070.nc'

shapefile_path = "/shared/Scripts/Climate Zone/Climatic_zones_west_africa.shp"
gdf = gpd.read_file(shapefile_path)
rm = regionmask.from_geopandas(gdf, names='NAME_ENG', abbrevs='NAME_ENG', name="WA")

rows = []
for var in ['temperature', 'wind_speed', 'solar_radiation', 'ampacity']:
    print(f'Loading {var}...')
    ds = xr.open_dataset(lt_file, chunks={'time': 730})[[var]]
    mask_grid = rm.mask(ds.lon, ds.lat)

    for idx, region_name in enumerate(rm.names):
        rmask = mask_grid == idx
        for sc, sn in [('DJF','Winter'),('MAM','Spring'),('JJA','Summer'),('SON','Fall')]:
            near_s = ds[var].sel(time=slice('2015','2040'))
            near_s = near_s.sel(time=near_s.time.dt.season == sc)
            near_mean = float(near_s.where(rmask).mean().compute())
            del near_s; gc.collect()

            mid_s = ds[var].sel(time=slice('2041','2070'))
            mid_s = mid_s.sel(time=mid_s.time.dt.season == sc)
            mid_mean = float(mid_s.where(rmask).mean().compute())
            del mid_s; gc.collect()

            rows.append({
                'region': region_name, 'season': sn, 'variable': var,
                'near_mean': round(near_mean, 3),
                'mid_mean': round(mid_mean, 3),
                'abs_change': round(mid_mean - near_mean, 3),
                'pct_change': round((mid_mean - near_mean) / near_mean * 100, 2) if near_mean != 0 else 0
            })
            print(f'  {region_name} {sn} {var}: {near_mean:.1f} -> {mid_mean:.1f}')

    ds.close(); del ds; gc.collect()

df = pd.DataFrame(rows)
df.to_csv(ampacity_folder + 'sensitivity_analysis.csv', index=False)
print(f'\nSaved sensitivity_analysis.csv ({len(rows)} rows)')
