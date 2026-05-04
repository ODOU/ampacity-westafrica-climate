"""
Climate driver analysis — seasonal changes in temperature, wind speed, solar radiation.
Run with era5_env.
"""
import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
os.environ['OMP_NUM_THREADS'] = '1'

import xarray as xr
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import gc

ampacity_folder = '/shared/Climate_data/ampacity_results/'
figures_dir = os.path.join(ampacity_folder, 'figures')

def plot_map(da, title, cmap, vmin, vmax, save_name, units=''):
    fig = plt.figure(figsize=(12, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([-30, 20, 0, 30], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
    gl.top_labels = False; gl.right_labels = False
    im = da.plot(ax=ax, transform=ccrs.PlateCarree(), cmap=cmap,
                 vmin=vmin, vmax=vmax, add_colorbar=False)
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.06, shrink=0.8, extend='both')
    if units: cbar.set_label(units, fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, save_name), dpi=150, bbox_inches='tight')
    print(f'  Saved {save_name}')
    plt.close(fig)

# Load SSP585 long-term file with climate vars — only load what we need
print('Loading SSP585 with climate variables...')
lt_file = ampacity_folder + 'long_term/ampacity_westafrica_ssp585_2015_2070.nc'

near_future = slice('2015', '2040')
mid_future = slice('2041', '2070')

for varname, nice_name, unit in [
    ('temperature', 'Temperature', '°C'),
    ('wind_speed', 'Wind Speed', 'm/s'),
    ('solar_radiation', 'Solar Radiation', 'W/m²')]:

    print(f'\nProcessing {nice_name}...')
    ds = xr.open_dataset(lt_file, chunks={'time': 365})[[varname]]

    for season_code, season_name in [('DJF','Winter'), ('JJA','Summer')]:
        print(f'  {season_name}...')
        near_s = ds[varname].sel(time=near_future)
        near_s = near_s.sel(time=near_s.time.dt.season == season_code)
        near_mean = near_s.mean('time').compute()
        del near_s; gc.collect()

        mid_s = ds[varname].sel(time=mid_future)
        mid_s = mid_s.sel(time=mid_s.time.dt.season == season_code)
        mid_mean = mid_s.mean('time').compute()
        del mid_s; gc.collect()

        change = mid_mean - near_mean

        if varname == 'temperature':
            plot_map(change, f'{nice_name} Change ({season_name})\nSSP5-8.5: 2041-2070 vs 2015-2040',
                     'RdBu_r', -2, 2, f'10_driver_{varname}_{season_code}_change.png', unit)
        elif varname == 'wind_speed':
            plot_map(change, f'{nice_name} Change ({season_name})\nSSP5-8.5: 2041-2070 vs 2015-2040',
                     'RdBu', -0.5, 0.5, f'10_driver_{varname}_{season_code}_change.png', unit)
        else:
            plot_map(change, f'{nice_name} Change ({season_name})\nSSP5-8.5: 2041-2070 vs 2015-2040',
                     'RdBu_r', -20, 20, f'10_driver_{varname}_{season_code}_change.png', unit)

        del near_mean, mid_mean, change; gc.collect()

    ds.close(); del ds; gc.collect()

print('\nDriver analysis complete.')
