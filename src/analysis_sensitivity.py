"""
Sensitivity analysis — regional seasonal means of each climate driver,
plus temporal trend and SSP comparison.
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
import regionmask
import geopandas as gpd
import xesmf as xe
import gc

ampacity_folder = '/shared/Climate_data/ampacity_results/'
figures_dir = os.path.join(ampacity_folder, 'figures')

def std_dims(ds):
    rn = {}
    if 'longitude' in ds.dims: rn['longitude'] = 'lon'
    if 'latitude' in ds.dims: rn['latitude'] = 'lat'
    return ds.rename(rn) if rn else ds

# Region masks
shapefile_path = "/shared/Scripts/Climate Zone/Climatic_zones_west_africa.shp"
gdf = gpd.read_file(shapefile_path)
region_mask_obj = regionmask.from_geopandas(gdf, names='NAME_ENG', abbrevs='NAME_ENG',
                                             name="West Africa Regions")

near_future = slice('2015', '2040')
mid_future = slice('2041', '2070')

# ── SENSITIVITY ANALYSIS ──
print('=== Sensitivity Analysis ===')
lt_file = ampacity_folder + 'long_term/ampacity_westafrica_ssp585_2015_2070.nc'
ds = xr.open_dataset(lt_file, chunks={'time': 365})[['ampacity','temperature','wind_speed','solar_radiation']]

mask_grid = region_mask_obj.mask(ds.lon, ds.lat)

sensitivity_results = {}
for idx, region_name in enumerate(region_mask_obj.names):
    print(f'  Region: {region_name}')
    rmask = mask_grid == idx
    sensitivity_results[region_name] = {}

    for season_code, season_name in [('DJF','Winter'), ('MAM','Spring'), ('JJA','Summer'), ('SON','Fall')]:
        near_s = ds.sel(time=near_future)
        near_s = near_s.sel(time=near_s.time.dt.season == season_code)
        mid_s = ds.sel(time=mid_future)
        mid_s = mid_s.sel(time=mid_s.time.dt.season == season_code)

        changes = {}
        for var in ['temperature', 'wind_speed', 'solar_radiation', 'ampacity']:
            near_mean = float(near_s[var].where(rmask).mean().compute())
            mid_mean = float(mid_s[var].where(rmask).mean().compute())
            changes[var] = {
                'near_mean': round(near_mean, 3),
                'mid_mean': round(mid_mean, 3),
                'abs_change': round(mid_mean - near_mean, 3),
                'pct_change': round((mid_mean - near_mean) / near_mean * 100, 2) if near_mean != 0 else 0
            }
        sensitivity_results[region_name][season_name] = changes
        del near_s, mid_s; gc.collect()

ds.close(); del ds; gc.collect()

# Save CSV
rows = []
for region, seasons in sensitivity_results.items():
    for season, vars_dict in seasons.items():
        for var, vals in vars_dict.items():
            rows.append({'region': region, 'season': season, 'variable': var, **vals})

df_sens = pd.DataFrame(rows)
df_sens.to_csv(ampacity_folder + 'sensitivity_analysis.csv', index=False)
print('  Saved sensitivity_analysis.csv')

# ── ATTRIBUTION BAR CHART ──
print('\n=== Attribution Bar Chart ===')
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
bar_width = 0.25
regions_list = list(sensitivity_results.keys())

for ax_idx, (season_name, ax) in enumerate(zip(
    ['Winter', 'Spring', 'Summer', 'Fall'], axes.flat)):

    x = np.arange(len(regions_list))
    temp_ch = [sensitivity_results[r][season_name]['temperature']['abs_change'] for r in regions_list]
    wind_ch = [sensitivity_results[r][season_name]['wind_speed']['abs_change'] for r in regions_list]
    # Scale solar for visibility
    solar_ch = [sensitivity_results[r][season_name]['solar_radiation']['abs_change'] / 10 for r in regions_list]

    ax.bar(x - bar_width, temp_ch, bar_width, label='Temperature (°C)', color='#d62728')
    ax.bar(x, wind_ch, bar_width, label='Wind Speed (m/s)', color='#1f77b4')
    ax.bar(x + bar_width, solar_ch, bar_width, label='Solar Rad. (W/m²÷10)', color='#ff7f0e')

    ax.set_title(f'{season_name}', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(regions_list, fontsize=10)
    ax.set_ylabel('Absolute Change')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)
    if ax_idx == 0: ax.legend(fontsize=8)

plt.suptitle('Climate Driver Changes by Season & Region\nSSP5-8.5: 2041-2070 vs 2015-2040', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '14_driver_attribution_bar.png'), dpi=150, bbox_inches='tight')
print('  Saved 14_driver_attribution_bar.png')
plt.close()

# ── TEMPORAL TREND ──
print('\n=== Temporal Trend ===')
ds = xr.open_dataset(lt_file, chunks={'time': 365})[['ampacity']]
yearly = ds['ampacity'].groupby('time.year').mean('time').compute()
mask_yr = region_mask_obj.mask(yearly.lon, yearly.lat)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = {'Guinea': '#2ca02c', 'Sahelian': '#d62728', 'Soudanian': '#1f77b4'}

for idx, region_name in enumerate(region_mask_obj.names):
    ax = axes[idx]
    rmask = mask_yr == idx
    ts = yearly.where(rmask).mean(dim=['lon','lat'])
    years = ts.year.values
    vals = ts.values

    ax.plot(years, vals, color=colors.get(region_name, 'black'), linewidth=1.5, label='SSP5-8.5')

    # Trend line
    z = np.polyfit(years, vals, 1)
    p = np.poly1d(z)
    ax.plot(years, p(years), '--', color='gray', linewidth=1, label=f'Trend ({z[0]:+.1f} A/yr)')

    ax.axhline(y=840, color='red', linestyle=':', alpha=0.7, label='840 A threshold')
    ax.set_title(f'{region_name}', fontsize=13)
    ax.set_xlabel('Year')
    ax.set_ylabel('Mean Ampacity (A)')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.suptitle('Regional Mean Ampacity Trend (SSP5-8.5, 2015-2070)', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '13_temporal_trend_ssp585.png'), dpi=150, bbox_inches='tight')
print('  Saved 13_temporal_trend_ssp585.png')
plt.close()

ds.close(); del ds, yearly; gc.collect()

# ── SEASONAL SPATIAL MAPS ──
print('\n=== Seasonal Spatial Maps ===')

def load_seasonal(filepath):
    ds = xr.open_dataset(filepath)
    ds_season = ds.groupby('year_month.season').mean()
    ds_season = ds_season.sel(season=['DJF','MAM','JJA','SON'])
    rn = {}
    if 'longitude' in ds_season.dims: rn['longitude'] = 'lon'
    if 'latitude' in ds_season.dims: rn['latitude'] = 'lat'
    if rn: ds_season = ds_season.rename(rn)
    return ds_season

hist_seasonal = load_seasonal(ampacity_folder + 'hist_ref_yearmon.nc')
ssp585_mid_seasonal = load_seasonal(ampacity_folder + 'ssp585_mid_yearmon.nc')

regridder = xe.Regridder(ssp585_mid_seasonal, hist_seasonal, method='bilinear')
ssp585_mid_seasonal_rg = regridder(ssp585_mid_seasonal)

fig, axes = plt.subplots(2, 2, figsize=(16, 12),
                          subplot_kw={'projection': ccrs.PlateCarree()})

for ax, season_code, season_name in zip(axes.flat,
    ['DJF','MAM','JJA','SON'], ['Winter','Spring','Summer','Fall']):

    hist_s = hist_seasonal['ampacity'].sel(season=season_code)
    fut_s = ssp585_mid_seasonal_rg['ampacity'].sel(season=season_code)
    pct = ((fut_s - hist_s) / hist_s.where(hist_s != 0)) * 100

    ax.set_extent([-30, 20, 0, 30], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False; gl.right_labels = False
    im = pct.plot(ax=ax, transform=ccrs.PlateCarree(), cmap='RdBu_r',
                  vmin=-20, vmax=20, add_colorbar=True)
    ax.set_title(f'{season_name} ({season_code})', fontsize=12)

plt.suptitle('Seasonal Ampacity % Change (SSP5-8.5, 2041-2070 vs 1985-2014)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '12_seasonal_maps_pct_change.png'), dpi=150, bbox_inches='tight')
print('  Saved 12_seasonal_maps_pct_change.png')
plt.close()

del hist_seasonal, ssp585_mid_seasonal, ssp585_mid_seasonal_rg; gc.collect()

# ── SSP COMPARISON ──
print('\n=== SSP Comparison ===')
ds_245 = xr.open_dataset(ampacity_folder + 'ampacity_westafrica_ssp245_2015_2070_simplified.nc', chunks={'time': 365})
ds_585 = xr.open_dataset(ampacity_folder + 'ampacity_westafrica_ssp585_2015_2070_simplified.nc', chunks={'time': 365})
ds_hist = xr.open_dataset(ampacity_folder + 'era5_ampacity_1985_2014_merged.nc', chunks={'time': 365})

datetime_values = [pd.Timestamp(f"{dt.year}-{dt.month}-{dt.day}") for dt in ds_245.time.values]
ds_245 = ds_245.assign_coords(time=np.array(datetime_values, dtype='datetime64[ns]'))
ds_585 = ds_585.assign_coords(time=np.array(datetime_values, dtype='datetime64[ns]'))
ds_245 = std_dims(ds_245); ds_585 = std_dims(ds_585); ds_hist = std_dims(ds_hist)

hist_mean = ds_hist['ampacity'].sel(time=slice('1985','2014')).mean('time').compute()
ssp245_mid_mean = ds_245['ampacity'].sel(time=mid_future).mean('time').compute()
ssp585_mid_mean = ds_585['ampacity'].sel(time=mid_future).mean('time').compute()

rg = xe.Regridder(ssp245_mid_mean, hist_mean, method='bilinear')
ssp245_rg = rg(ssp245_mid_mean)
ssp585_rg = rg(ssp585_mid_mean)

pct_245 = ((ssp245_rg - hist_mean) / hist_mean.where(hist_mean != 0)) * 100
pct_585 = ((ssp585_rg - hist_mean) / hist_mean.where(hist_mean != 0)) * 100
ssp_diff = pct_585 - pct_245

fig, axes = plt.subplots(1, 3, figsize=(20, 6), subplot_kw={'projection': ccrs.PlateCarree()})

for ax, data, title, vlim in zip(axes,
    [pct_245, pct_585, ssp_diff],
    ['SSP2-4.5 Mid-century\n% Change vs Historical',
     'SSP5-8.5 Mid-century\n% Change vs Historical',
     'SSP5-8.5 minus SSP2-4.5\nDifference'],
    [(-20,20), (-20,20), (-5,5)]):

    ax.set_extent([-30, 20, 0, 30], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False; gl.right_labels = False
    data.plot(ax=ax, transform=ccrs.PlateCarree(), cmap='RdBu_r',
              vmin=vlim[0], vmax=vlim[1], add_colorbar=True)
    ax.set_title(title, fontsize=11)

plt.suptitle('Ampacity Change: SSP2-4.5 vs SSP5-8.5 (2041-2070 vs 1985-2014)', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '15_ssp_comparison.png'), dpi=150, bbox_inches='tight')
print('  Saved 15_ssp_comparison.png')
plt.close()

print('\n=== All additional analyses complete ===')
