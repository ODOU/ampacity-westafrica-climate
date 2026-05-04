"""Step 3: Seasonal spatial maps, temporal trends, SSP comparison.
Uses the simplified (smaller) files — should not OOM."""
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
import regionmask, geopandas as gpd
import xesmf as xe
import gc

ampacity_folder = '/shared/Climate_data/ampacity_results/'
figures_dir = os.path.join(ampacity_folder, 'figures')

def std_dims(ds):
    rn = {}
    if 'longitude' in ds.dims: rn['longitude'] = 'lon'
    if 'latitude' in ds.dims: rn['latitude'] = 'lat'
    return ds.rename(rn) if rn else ds

mid_future = slice('2041', '2070')

# ── 1. SEASONAL SPATIAL MAPS ──
print('=== Seasonal Spatial Maps ===')

def load_seasonal(filepath):
    ds = xr.open_dataset(filepath)
    ds_season = ds.groupby('year_month.season').mean()
    ds_season = ds_season.sel(season=['DJF','MAM','JJA','SON'])
    return std_dims(ds_season)

hist_seasonal = load_seasonal(ampacity_folder + 'hist_ref_yearmon.nc')
ssp585_mid_seasonal = load_seasonal(ampacity_folder + 'ssp585_mid_yearmon.nc')

regridder = xe.Regridder(ssp585_mid_seasonal, hist_seasonal, method='bilinear')
ssp585_mid_rg = regridder(ssp585_mid_seasonal)

fig, axes = plt.subplots(2, 2, figsize=(16, 12),
                          subplot_kw={'projection': ccrs.PlateCarree()})

for ax, sc, sn in zip(axes.flat,
    ['DJF','MAM','JJA','SON'], ['Winter (DJF)','Spring (MAM)','Summer (JJA)','Fall (SON)']):

    hist_s = hist_seasonal['ampacity'].sel(season=sc)
    fut_s = ssp585_mid_rg['ampacity'].sel(season=sc)
    pct = ((fut_s - hist_s) / hist_s.where(hist_s != 0)) * 100

    ax.set_extent([-30, 20, 0, 30], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False; gl.right_labels = False
    pct.plot(ax=ax, transform=ccrs.PlateCarree(), cmap='RdBu_r',
             vmin=-20, vmax=20, add_colorbar=True)
    ax.set_title(sn, fontsize=12)

plt.suptitle('Seasonal Ampacity % Change (SSP5-8.5, 2041-2070 vs 1985-2014)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '12_seasonal_maps_pct_change.png'), dpi=150, bbox_inches='tight')
print('Saved 12_seasonal_maps_pct_change.png')
plt.close()
del hist_seasonal, ssp585_mid_seasonal, ssp585_mid_rg; gc.collect()

# ── 2. TEMPORAL TREND ──
print('\n=== Temporal Trend ===')
shapefile_path = "/shared/Scripts/Climate Zone/Climatic_zones_west_africa.shp"
gdf = gpd.read_file(shapefile_path)
rm = regionmask.from_geopandas(gdf, names='NAME_ENG', abbrevs='NAME_ENG', name="WA")

# Use simplified file (smaller)
ds_585 = xr.open_dataset(ampacity_folder + 'ampacity_westafrica_ssp585_2015_2070_simplified.nc',
                          chunks={'time': 365})
ds_585 = std_dims(ds_585)
datetime_values = [pd.Timestamp(f"{dt.year}-{dt.month}-{dt.day}") for dt in ds_585.time.values]
ds_585 = ds_585.assign_coords(time=np.array(datetime_values, dtype='datetime64[ns]'))

yearly = ds_585['ampacity'].groupby('time.year').mean('time').compute()
mask_yr = rm.mask(yearly.lon, yearly.lat)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = {'Guinea': '#2ca02c', 'Sahelian': '#d62728', 'Soudanian': '#1f77b4'}

for idx, region_name in enumerate(rm.names):
    ax = axes[idx]
    rmask = mask_yr == idx
    ts = yearly.where(rmask).mean(dim=['lon','lat'])
    years = ts.year.values
    vals = ts.values

    ax.plot(years, vals, color=colors.get(region_name, 'black'), linewidth=1.5, label='SSP5-8.5')
    z = np.polyfit(years, vals, 1)
    p = np.poly1d(z)
    ax.plot(years, p(years), '--', color='gray', linewidth=1, label=f'Trend ({z[0]:+.1f} A/yr)')
    ax.axhline(y=840, color='red', linestyle=':', alpha=0.7, label='840 A threshold')
    ax.set_title(region_name, fontsize=13)
    ax.set_xlabel('Year'); ax.set_ylabel('Mean Ampacity (A)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.suptitle('Regional Mean Ampacity Trend (SSP5-8.5, 2015-2070)', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '13_temporal_trend_ssp585.png'), dpi=150, bbox_inches='tight')
print('Saved 13_temporal_trend_ssp585.png')
plt.close()
del ds_585, yearly; gc.collect()

# ── 3. SSP COMPARISON ──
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
ssp245_rg = rg(ssp245_mid_mean); ssp585_rg = rg(ssp585_mid_mean)

pct_245 = ((ssp245_rg - hist_mean) / hist_mean.where(hist_mean != 0)) * 100
pct_585 = ((ssp585_rg - hist_mean) / hist_mean.where(hist_mean != 0)) * 100
ssp_diff = pct_585 - pct_245

fig, axes = plt.subplots(1, 3, figsize=(20, 6), subplot_kw={'projection': ccrs.PlateCarree()})

for ax, data, title, vlim in zip(axes,
    [pct_245, pct_585, ssp_diff],
    ['SSP2-4.5\n% Change vs Historical',
     'SSP5-8.5\n% Change vs Historical',
     'SSP5-8.5 minus SSP2-4.5\nDifference (pp)'],
    [(-20,20), (-20,20), (-5,5)]):

    ax.set_extent([-30, 20, 0, 30], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE); ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False; gl.right_labels = False
    data.plot(ax=ax, transform=ccrs.PlateCarree(), cmap='RdBu_r', vmin=vlim[0], vmax=vlim[1], add_colorbar=True)
    ax.set_title(title, fontsize=11)

plt.suptitle('Ampacity Change: SSP2-4.5 vs SSP5-8.5 (2041-2070 vs 1985-2014)', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '15_ssp_comparison.png'), dpi=150, bbox_inches='tight')
print('Saved 15_ssp_comparison.png')
plt.close()

# ── 4. ATTRIBUTION BAR CHART (from CSV if available) ──
print('\n=== Attribution Bar Chart ===')
csv_path = ampacity_folder + 'sensitivity_analysis.csv'
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    regions_list = df['region'].unique()
    seasons_list = ['Winter','Spring','Summer','Fall']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    bar_width = 0.25

    for ax_idx, (sn, ax) in enumerate(zip(seasons_list, axes.flat)):
        x = np.arange(len(regions_list))
        temp_ch = [float(df[(df.region==r)&(df.season==sn)&(df.variable=='temperature')]['abs_change']) for r in regions_list]
        wind_ch = [float(df[(df.region==r)&(df.season==sn)&(df.variable=='wind_speed')]['abs_change']) for r in regions_list]
        solar_ch = [float(df[(df.region==r)&(df.season==sn)&(df.variable=='solar_radiation')]['abs_change'])/10 for r in regions_list]

        ax.bar(x - bar_width, temp_ch, bar_width, label='Temperature (°C)', color='#d62728')
        ax.bar(x, wind_ch, bar_width, label='Wind Speed (m/s)', color='#1f77b4')
        ax.bar(x + bar_width, solar_ch, bar_width, label='Solar Rad. (W/m²÷10)', color='#ff7f0e')
        ax.set_title(sn, fontsize=12)
        ax.set_xticks(x); ax.set_xticklabels(regions_list, fontsize=10)
        ax.set_ylabel('Absolute Change')
        ax.axhline(y=0, color='black', linewidth=0.5); ax.grid(axis='y', alpha=0.3)
        if ax_idx == 0: ax.legend(fontsize=8)

    plt.suptitle('Climate Driver Changes by Season & Region\nSSP5-8.5: 2041-2070 vs 2015-2040', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, '14_driver_attribution_bar.png'), dpi=150, bbox_inches='tight')
    print('Saved 14_driver_attribution_bar.png')
    plt.close()
else:
    print('  sensitivity_analysis.csv not yet available — run analysis_step2.py first')

print('\n=== Step 3 complete ===')
