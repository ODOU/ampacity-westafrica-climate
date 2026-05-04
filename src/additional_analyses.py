"""
Additional analyses for the West-Africa ampacity study (thesis Chapter 6,
"Assess climate change and variability impacts on T&D system components"):
climate-driver decomposition, seasonal spatial maps, and temporal trends.
Generates Figures 10-15 and writes sensitivity_analysis.csv.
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
import gc
# xesmf imported lazily — importing before xr.open_dataset on this env causes a segfault

ampacity_folder = '/shared/Climate_data/ampacity_results/'
figures_dir = os.path.join(ampacity_folder, 'figures')
os.makedirs(figures_dir, exist_ok=True)

# ─────────────────────────────────────────────────
# HELPER: map plotting
# ─────────────────────────────────────────────────
def plot_map(da, title, cmap='RdBu_r', vmin=None, vmax=None, save_name=None,
             units='', extend='both'):
    fig = plt.figure(figsize=(12, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([-30, 20, 0, 30], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    im = da.plot(ax=ax, transform=ccrs.PlateCarree(), cmap=cmap,
                 vmin=vmin, vmax=vmax, add_colorbar=False)
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.06,
                        shrink=0.8, extend=extend)
    if units:
        cbar.set_label(units, fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    if save_name:
        path = os.path.join(figures_dir, save_name)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f'  Saved {save_name}')
    plt.close(fig)

# ─────────────────────────────────────────────────
# 1. LOAD DATA — long-term files with climate vars
# ─────────────────────────────────────────────────
print('Loading long-term datasets with climate variables...')
lt_585 = xr.open_dataset(
    ampacity_folder + 'long_term/ampacity_westafrica_ssp585_2015_2070.nc',
    chunks={'time': 365})
lt_245 = xr.open_dataset(
    ampacity_folder + 'long_term/ampacity_westafrica_ssp245_2015_2070.nc',
    chunks={'time': 365})

# Also load ERA5 merged (ampacity only) + individual year files for climate vars
hist_amp = xr.open_dataset(
    ampacity_folder + 'era5_ampacity_1985_2014_merged.nc',
    chunks={'time': 365})

def std_dims(ds):
    rn = {}
    if 'longitude' in ds.dims: rn['longitude'] = 'lon'
    if 'latitude' in ds.dims: rn['latitude'] = 'lat'
    return ds.rename(rn) if rn else ds

hist_amp = std_dims(hist_amp)
lt_585 = std_dims(lt_585)
lt_245 = std_dims(lt_245)

# Time slices
hist_period = slice('1985', '2014')
near_future = slice('2015', '2040')
mid_future  = slice('2041', '2070')

# ─────────────────────────────────────────────────
# 2. CLIMATE DRIVER SENSITIVITY — seasonal maps
#    of temperature, wind, solar changes (SSP5-8.5)
# ─────────────────────────────────────────────────
print('\n=== Climate Driver Analysis ===')

# Historical-period climate vars from long-term files aren't available
# But we can compare near vs mid-century AND compute correlation with climate vars
# in the future period where all vars coexist.

# Compute seasonal means of each climate variable for near and mid future
for varname, nice_name, unit, cmap_var in [
    ('temperature', 'Temperature', '°C', 'YlOrRd'),
    ('wind_speed', 'Wind Speed', 'm/s', 'RdBu'),
    ('solar_radiation', 'Solar Radiation', 'W/m²', 'YlOrRd')]:

    print(f'  Processing {nice_name}...')

    # Near future seasonal mean
    near_season = lt_585[varname].sel(time=near_future).groupby('time.season').mean('time').compute()
    # Mid future seasonal mean
    mid_season = lt_585[varname].sel(time=mid_future).groupby('time.season').mean('time').compute()

    # Change: mid - near
    change = mid_season - near_season

    for season_code, season_name in [('DJF','Winter'), ('JJA','Summer')]:
        ch = change.sel(season=season_code)
        if varname == 'temperature':
            plot_map(ch,
                     f'{nice_name} Change ({season_name})\nSSP5-8.5: 2041-2070 vs 2015-2040',
                     cmap='RdBu_r', vmin=-2, vmax=2, units=unit,
                     save_name=f'10_driver_{varname}_{season_code}_change.png')
        elif varname == 'wind_speed':
            plot_map(ch,
                     f'{nice_name} Change ({season_name})\nSSP5-8.5: 2041-2070 vs 2015-2040',
                     cmap='RdBu', vmin=-0.5, vmax=0.5, units=unit,
                     save_name=f'10_driver_{varname}_{season_code}_change.png')
        else:
            plot_map(ch,
                     f'{nice_name} Change ({season_name})\nSSP5-8.5: 2041-2070 vs 2015-2040',
                     cmap='RdBu_r', vmin=-20, vmax=20, units=unit,
                     save_name=f'10_driver_{varname}_{season_code}_change.png')

    del near_season, mid_season, change
    gc.collect()

# ─────────────────────────────────────────────────
# 3. CORRELATION MAPS — ampacity vs each driver
#    over historical-equivalent future period
# ─────────────────────────────────────────────────
print('\n=== Correlation Maps (SSP5-8.5 mid-century) ===')

mid_data = lt_585.sel(time=mid_future)

for varname, nice_name in [('temperature','Temperature'),
                            ('wind_speed','Wind Speed'),
                            ('solar_radiation','Solar Radiation')]:
    print(f'  Correlating ampacity with {nice_name}...')

    # Compute seasonal correlations for winter and summer
    for season_code, season_name in [('DJF','Winter'), ('JJA','Summer')]:
        season_mask = mid_data.time.dt.season == season_code
        ds_season = mid_data.sel(time=season_mask)

        # Subsample to reduce memory — take every 3rd day
        ds_sub = ds_season.isel(time=slice(None, None, 3))

        corr = xr.corr(ds_sub['ampacity'], ds_sub[varname], dim='time').compute()

        plot_map(corr,
                 f'Correlation: Ampacity vs {nice_name} ({season_name})\nSSP5-8.5, 2041-2070',
                 cmap='RdBu', vmin=-1, vmax=1,
                 save_name=f'11_corr_ampacity_{varname}_{season_code}.png')
        del corr, ds_season, ds_sub
        gc.collect()

del mid_data
gc.collect()

# ─────────────────────────────────────────────────
# 4. SEASONAL SPATIAL MAPS of ampacity change
#    Winter vs Summer side-by-side
# ─────────────────────────────────────────────────
print('\n=== Seasonal Spatial Ampacity Change Maps ===')

# Load pre-computed seasonal means
def load_seasonal(filepath):
    ds = xr.open_dataset(filepath)
    ds_season = ds.groupby('year_month.season').mean()
    seasons_ordered = ['DJF', 'MAM', 'JJA', 'SON']
    ds_season = ds_season.sel(season=seasons_ordered)
    rn = {}
    if 'longitude' in ds_season.dims: rn['longitude'] = 'lon'
    if 'latitude' in ds_season.dims: rn['latitude'] = 'lat'
    if rn: ds_season = ds_season.rename(rn)
    return ds_season

hist_seasonal = load_seasonal(ampacity_folder + 'hist_ref_yearmon.nc')
ssp585_mid_seasonal = load_seasonal(ampacity_folder + 'ssp585_mid_yearmon.nc')

# Regrid future to hist grid
import xesmf as xe
regridder = xe.Regridder(ssp585_mid_seasonal, hist_seasonal, method='bilinear')
ssp585_mid_seasonal_rg = regridder(ssp585_mid_seasonal)

for season_code, season_name in [('DJF','Winter'), ('MAM','Spring'),
                                  ('JJA','Summer'), ('SON','Fall')]:
    hist_s = hist_seasonal['ampacity'].sel(season=season_code)
    fut_s = ssp585_mid_seasonal_rg['ampacity'].sel(season=season_code)
    pct = ((fut_s - hist_s) / hist_s.where(hist_s != 0)) * 100

    plot_map(pct,
             f'Ampacity Change — {season_name} (DJF/MAM/JJA/SON)\nSSP5-8.5, 2041-2070 vs 1985-2014',
             cmap='RdBu_r', vmin=-20, vmax=20, units='%',
             save_name=f'12_seasonal_map_{season_code}_pct_change.png')

del hist_seasonal, ssp585_mid_seasonal, ssp585_mid_seasonal_rg
gc.collect()

# ─────────────────────────────────────────────────
# 5. TEMPORAL TREND — yearly regional mean ampacity
# ─────────────────────────────────────────────────
print('\n=== Temporal Trend Analysis ===')

# Load region masks
shapefile_path = "/shared/Scripts/Climate Zone/Climatic_zones_west_africa.shp"
gdf = gpd.read_file(shapefile_path)
region_mask_obj = regionmask.from_geopandas(gdf, names='NAME_ENG', abbrevs='NAME_ENG',
                                             name="West Africa Regions")

# Compute yearly means for future SSP585
print('  Computing yearly means for SSP585...')
yearly_585 = lt_585['ampacity'].groupby('time.year').mean('time').compute()

# Create regional time series
mask_fut = region_mask_obj.mask(yearly_585.lon, yearly_585.lat)

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
colors = {'Guinea': '#2ca02c', 'Sahelian': '#d62728', 'Soudanian': '#1f77b4'}

for idx, region_name in enumerate(region_mask_obj.names):
    ax = axes[idx]
    rmask = mask_fut == idx

    # Future SSP585
    ts_fut = yearly_585.where(rmask).mean(dim=['lon','lat'])
    years_fut = ts_fut.year.values
    vals_fut = ts_fut.values

    ax.plot(years_fut, vals_fut, color=colors.get(region_name, 'black'),
            linewidth=1.5, label=f'SSP5-8.5')

    # Add trend line
    z = np.polyfit(years_fut, vals_fut, 1)
    p = np.poly1d(z)
    ax.plot(years_fut, p(years_fut), '--', color='gray', linewidth=1,
            label=f'Trend ({z[0]:.1f} A/yr)')

    # Add 840A threshold
    ax.axhline(y=840, color='red', linestyle=':', alpha=0.7, label='840 A threshold')

    ax.set_title(f'{region_name}', fontsize=13)
    ax.set_xlabel('Year')
    ax.set_ylabel('Mean Ampacity (A)')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.suptitle('Regional Mean Ampacity Trend (SSP5-8.5, 2015-2070)', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '13_temporal_trend_ssp585.png'),
            dpi=150, bbox_inches='tight')
print('  Saved 13_temporal_trend_ssp585.png')
plt.close()

del yearly_585
gc.collect()

# ─────────────────────────────────────────────────
# 6. SENSITIVITY BAR CHART — contribution of each
#    driver to ampacity change by region & season
# ─────────────────────────────────────────────────
print('\n=== Sensitivity / Attribution Analysis ===')

# For SSP5-8.5: compute regional seasonal means of each climate var
# for near vs mid century, then show which variable changed most
near_data = lt_585.sel(time=near_future)
mid_data_585 = lt_585.sel(time=mid_future)

mask_near = region_mask_obj.mask(near_data.lon, near_data.lat)

sensitivity_results = {}
for idx, region_name in enumerate(region_mask_obj.names):
    rmask = mask_near == idx
    sensitivity_results[region_name] = {}

    for season_code, season_name in [('DJF','Winter'), ('JJA','Summer')]:
        near_s = near_data.sel(time=near_data.time.dt.season == season_code)
        mid_s = mid_data_585.sel(time=mid_data_585.time.dt.season == season_code)

        changes = {}
        for var in ['temperature', 'wind_speed', 'solar_radiation', 'ampacity']:
            near_mean = float(near_s[var].where(rmask).mean().compute())
            mid_mean = float(mid_s[var].where(rmask).mean().compute())
            changes[var] = {
                'near_mean': near_mean,
                'mid_mean': mid_mean,
                'abs_change': mid_mean - near_mean,
                'pct_change': (mid_mean - near_mean) / near_mean * 100 if near_mean != 0 else 0
            }
        sensitivity_results[region_name][season_name] = changes

# Save to CSV
print('  Saving sensitivity results...')
rows = []
for region, seasons in sensitivity_results.items():
    for season, vars_dict in seasons.items():
        for var, vals in vars_dict.items():
            rows.append({
                'region': region, 'season': season, 'variable': var,
                'near_mean': vals['near_mean'], 'mid_mean': vals['mid_mean'],
                'abs_change': vals['abs_change'], 'pct_change': vals['pct_change']
            })

df_sens = pd.DataFrame(rows)
df_sens.to_csv(ampacity_folder + 'sensitivity_analysis.csv', index=False)
print('  Saved sensitivity_analysis.csv')

# Plot grouped bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
bar_width = 0.25
regions_list = list(sensitivity_results.keys())

for ax_idx, season_name in enumerate(['Winter', 'Summer']):
    ax = axes[ax_idx]
    x = np.arange(len(regions_list))

    temp_changes = [sensitivity_results[r][season_name]['temperature']['abs_change'] for r in regions_list]
    wind_changes = [sensitivity_results[r][season_name]['wind_speed']['abs_change'] for r in regions_list]
    solar_changes = [sensitivity_results[r][season_name]['solar_radiation']['abs_change'] / 10 for r in regions_list]  # scale

    bars1 = ax.bar(x - bar_width, temp_changes, bar_width, label='Temperature (°C)', color='#d62728')
    bars2 = ax.bar(x, wind_changes, bar_width, label='Wind Speed (m/s)', color='#1f77b4')
    bars3 = ax.bar(x + bar_width, solar_changes, bar_width, label='Solar Rad. (W/m² ÷10)', color='#ff7f0e')

    ax.set_title(f'{season_name} — Climate Driver Changes\nSSP5-8.5: 2041-2070 vs 2015-2040', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(regions_list)
    ax.set_ylabel('Absolute Change')
    ax.legend(fontsize=9)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '14_driver_attribution_bar.png'),
            dpi=150, bbox_inches='tight')
print('  Saved 14_driver_attribution_bar.png')
plt.close()

del near_data, mid_data_585, lt_585, lt_245
gc.collect()

# ─────────────────────────────────────────────────
# 7. SSP COMPARISON — SSP2-4.5 vs SSP5-8.5 mid-century
# ─────────────────────────────────────────────────
print('\n=== SSP Comparison Maps ===')

# Reload simplified files for this
ds_245 = xr.open_dataset(ampacity_folder + 'ampacity_westafrica_ssp245_2015_2070_simplified.nc',
                          chunks={'time': 365})
ds_585 = xr.open_dataset(ampacity_folder + 'ampacity_westafrica_ssp585_2015_2070_simplified.nc',
                          chunks={'time': 365})
ds_hist = xr.open_dataset(ampacity_folder + 'era5_ampacity_1985_2014_merged.nc',
                           chunks={'time': 365})

# Fix time coords
import cftime
datetime_values = [pd.Timestamp(f"{dt.year}-{dt.month}-{dt.day}")
                   for dt in ds_245.time.values]
ds_245 = ds_245.assign_coords(time=np.array(datetime_values, dtype='datetime64[ns]'))
ds_585 = ds_585.assign_coords(time=np.array(datetime_values, dtype='datetime64[ns]'))

ds_245 = std_dims(ds_245)
ds_585 = std_dims(ds_585)
ds_hist = std_dims(ds_hist)

hist_mean = ds_hist['ampacity'].sel(time=hist_period).mean('time').compute()
ssp245_mid_mean = ds_245['ampacity'].sel(time=mid_future).mean('time').compute()
ssp585_mid_mean = ds_585['ampacity'].sel(time=mid_future).mean('time').compute()

regridder2 = xe.Regridder(ssp245_mid_mean, hist_mean, method='bilinear')
ssp245_rg = regridder2(ssp245_mid_mean)
ssp585_rg = regridder2(ssp585_mid_mean)

pct_245 = ((ssp245_rg - hist_mean) / hist_mean.where(hist_mean != 0)) * 100
pct_585 = ((ssp585_rg - hist_mean) / hist_mean.where(hist_mean != 0)) * 100
ssp_diff = pct_585 - pct_245

# Side-by-side plot
fig, axes = plt.subplots(1, 3, figsize=(20, 6),
                          subplot_kw={'projection': ccrs.PlateCarree()})

for ax, data, title in zip(axes,
    [pct_245, pct_585, ssp_diff],
    ['SSP2-4.5 Mid-century\n% Change vs Historical',
     'SSP5-8.5 Mid-century\n% Change vs Historical',
     'SSP5-8.5 minus SSP2-4.5\nDifference in % Change']):

    ax.set_extent([-30, 20, 0, 30], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False; gl.right_labels = False

    if 'Difference' in title:
        im = data.plot(ax=ax, transform=ccrs.PlateCarree(), cmap='RdBu_r',
                       vmin=-5, vmax=5, add_colorbar=True)
    else:
        im = data.plot(ax=ax, transform=ccrs.PlateCarree(), cmap='RdBu_r',
                       vmin=-20, vmax=20, add_colorbar=True)
    ax.set_title(title, fontsize=11)

plt.suptitle('Ampacity Change Comparison: SSP2-4.5 vs SSP5-8.5 (2041-2070 vs 1985-2014)',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '15_ssp_comparison.png'),
            dpi=150, bbox_inches='tight')
print('  Saved 15_ssp_comparison.png')
plt.close()

print('\n=== All additional analyses complete ===')
print(f'New figures saved to: {figures_dir}')
