#!/usr/bin/env python3
"""
ERA5 Historical Ampacity Calculator (Improved Version)

This script calculates historical ampacity using ERA5 reanalysis data for West Africa.
It first resamples hourly ERA5 data to daily values, then calculates ampacity 
using the Bartos method, significantly reducing computation time and memory usage.

Usage:
    python calculate_era5_ampacity.py [--start_year YEAR] [--end_year YEAR] [--region REGION]

Parameters:
    --start_year: First year to process (default: 1985)
    --end_year: Last year to process (default: 2014)
    --region: Region to process (default: 'westafrica')
    --output_dir: Output directory for results
    --daily_only: Only output daily values (default: True)
"""

import xarray as xr
import numpy as np
import logging
import os
import glob
from pathlib import Path
import pandas as pd
import dask.array as da
from dask.distributed import Client, LocalCluster
import time
import argparse
import sys
from ampacity_calculator import (
    CoolingMethod, ConductorProperties, EnvironmentalConditions, AmpacityCalculator
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('era5_ampacity.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Default paths for ERA5 data
ERA5_TEMP_PATH = Path("/shared/Climate_data/ERA_5/era5_t2max_data")
ERA5_SOLAR_PATH = Path("/shared/Climate_data/ERA_5/era5_solar_data")
ERA5_WIND_PATH = Path("/shared/Climate_data/ERA_5/era5_wind_data")
OUTPUT_DIR = Path("/shared/Climate_data/ampacity_results/")

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Calculate historical ampacity using ERA5 data')
    parser.add_argument('--start_year', type=int, default=1985, help='First year to process')
    parser.add_argument('--end_year', type=int, default=2014, help='Last year to process')
    parser.add_argument('--region', type=str, default='westafrica', help='Region to process')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory')
    parser.add_argument('--daily_only', action='store_true', default=True, 
                        help='Only process daily values (default: True)')
    
    args = parser.parse_args()
    
    # Validate years
    if args.start_year < 1985 or args.end_year > 2014:
        logger.error("ERA5 data is typically available from 1985 to 2014")
        sys.exit(1)
    
    if args.start_year > args.end_year:
        logger.error("Start year must be less than or equal to end year")
        sys.exit(1)
    
    return args

def setup_dask_client(memory_limit='7GB', n_workers=8):
    """Setup optimized Dask client for distributed computing"""
    logger.info(f"Setting up dask cluster with {n_workers} workers")
    
    # Configure environment variables to optimize memory usage
    os.environ['DASK_DISTRIBUTED__WORKER__MEMORY__TARGET'] = '0.6'  # Target 60% memory usage
    os.environ['DASK_DISTRIBUTED__WORKER__MEMORY__SPILL'] = '0.7'   # Spill at 70% usage
    os.environ['DASK_DISTRIBUTED__WORKER__MEMORY__PAUSE'] = '0.8'   # Pause at 80% usage
    os.environ['DASK_DISTRIBUTED__WORKER__MEMORY__TERMINATE'] = '0.95'  # Terminate at 95%
    
    # Create local cluster with optimized settings
    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=1,  # Use processes, not threads
        memory_limit=memory_limit,
        lifetime='4h',  # Restart workers after 4 hours to prevent memory issues
        lifetime_stagger='10m',  # Stagger worker restarts
        silence_logs=logging.WARNING
    )
    
    # Create and return client
    client = Client(cluster)
    logger.info(f"Dask dashboard available at: {client.dashboard_link}")
    return client

def find_era5_files(base_path, year, var_pattern):
    """Find ERA5 files for a specific year and variable pattern"""
    search_pattern = f"{base_path}/{var_pattern}*_{year}*.nc"
    files = sorted(glob.glob(search_pattern))
    
    if not files:
        logger.warning(f"No files found matching pattern: {search_pattern}")
    else:
        logger.info(f"Found {len(files)} files for {var_pattern} in {year}")
        
    return files

def load_era5_data(temp_path, solar_path, wind_path, year, chunks=None, daily_resample=True):
    """
    Load ERA5 data for a specific year and optionally resample to daily values
    
    Args:
        temp_path: Path to temperature data directory
        solar_path: Path to solar radiation data directory
        wind_path: Path to wind speed data directory
        year: Year to load data for
        chunks: Dictionary of chunk sizes for dask
        daily_resample: If True, resample data to daily values
        
    Returns:
        Dictionary containing DataArrays for temperature, solar radiation, and wind speed
    """
    logger.info(f"Loading ERA5 data for year {year}")
    
    if chunks is None:
        # Default chunks: 24 hours (1 day), 50x50 grid points
        chunks = {'time': 24, 'latitude': 50, 'longitude': 50}
    
    # Find files for each variable
    temp_files = find_era5_files(temp_path, year, "era5_max_temp")
    solar_files = find_era5_files(solar_path, year, "era5_solar_radiation")
    wind_files = find_era5_files(wind_path, year, "era5_wind_speed")
    
    # Check if all variables have files
    if not (temp_files and solar_files and wind_files):
        raise FileNotFoundError(f"Missing ERA5 data files for year {year}")
    
    try:
        # Open and chunk datasets
        logger.info(f"Opening temperature data files for {year}")
        ds_temp = xr.open_mfdataset(temp_files, chunks=chunks, combine='by_coords')
        
        logger.info(f"Opening solar radiation data files for {year}")
        ds_solar = xr.open_mfdataset(solar_files, chunks=chunks, combine='by_coords')
        
        logger.info(f"Opening wind data files for {year}")
        ds_wind = xr.open_mfdataset(wind_files, chunks=chunks, combine='by_coords')
        
        # Rename valid_time to time if it exists
        if 'valid_time' in ds_temp.dims:
            ds_temp = ds_temp.rename({'valid_time': 'time'})
        if 'valid_time' in ds_solar.dims:
            ds_solar = ds_solar.rename({'valid_time': 'time'})
        if 'valid_time' in ds_wind.dims:
            ds_wind = ds_wind.rename({'valid_time': 'time'})
        
        # Extract the main variables and perform necessary conversions
        # Get variable names - these may vary depending on ERA5 dataset specifics
        temp_var = [v for v in ds_temp.data_vars if 'mx2t' in v or 't2' in v or 'temp' in v][0]
        solar_var = [v for v in ds_solar.data_vars if 'ssrd' in v or 'ssr' in v or 'solar' in v][0]
        wind_var = [v for v in ds_wind.data_vars if 'wind_speed' in v or 'u10' in v or 'v10' in v][0]
        
        logger.info(f"Variable names: temp={temp_var}, solar={solar_var}, wind={wind_var}")
        
        # For wind speed, check if we have wind components (u10, v10) or direct wind speed
        if 'u10' in wind_var or 'v10' in wind_var:
            # If we have separate components, we need both u10 and v10
            u_var = 'u10' if 'u10' in ds_wind.data_vars else 'u10m'
            v_var = 'v10' if 'v10' in ds_wind.data_vars else 'v10m'
            
            # Calculate wind speed using Pythagorean theorem
            wind_speed = (ds_wind[u_var]**2 + ds_wind[v_var]**2)**0.5
        else:
            # Direct wind speed
            wind_speed = ds_wind[wind_var]
        
        # Convert solar from J/m² to W/m²
        solar_rad = ds_solar[solar_var] / 3600.0
        
        # Get coordinate names
        lat_name = 'latitude' if 'latitude' in ds_temp.dims else 'lat'
        lon_name = 'longitude' if 'longitude' in ds_temp.dims else 'lon'
        
        # Store the original coordinates for reference
        time_coords = ds_temp['time']
        lat_coords = ds_temp[lat_name]
        lon_coords = ds_temp[lon_name]
        
        # Extract data arrays
        temperature = ds_temp[temp_var]
        
        # If daily resampling is requested, perform it here
        if daily_resample:
            logger.info(f"Resampling data to daily values for {year}")
            
            # Resampling methods appropriate for each variable:
            # - Temperature: Use daily maximum (already in daily max)
            # - Solar radiation: Use daily mean
            # - Wind speed: Use daily minimum (conservative approach for ampacity)
            
            # Make sure we have a 'time' dimension for resampling
            if 'time' not in temperature.dims:
                logger.info(f" Dimensions : {temperature.dims}")
                logger.warning(f"Time dimension not found in temperature data. Skipping resampling.")
                daily_resample = False
            else:
            
                logger.info(f" Resampling started: {temperature.dims}")
                # Daily maximum for temperature (already daily max in ERA5)
                #temperature = temperature.resample(time='D').max()
                #temperature = temperature.groupby('time.dayofyear').max()
                
                temperature['date'] = temperature.time.dt.floor('D')
                temperature = temperature.groupby('date').max()
                temperature = temperature.rename({'date': 'time'})
                
                
                # Daily mean for solar radiation
                #solar_rad = solar_rad.resample(time='D').mean()
                #solar_rad = solar_rad.groupby('time.dayofyear').mean()
                
                solar_rad['date'] = solar_rad.time.dt.floor('D')
                solar_rad = solar_rad.groupby('date').mean()
                solar_rad = solar_rad.rename({'date': 'time'})
                
                # Daily minimum for wind speed (conservative approach)
                #wind_speed = wind_speed.resample(time='D').min()
                #wind_speed = wind_speed.groupby('time.dayofyear').min()
                
                wind_speed['date'] = wind_speed.time.dt.floor('D')
                wind_speed = wind_speed.groupby('date').min()
                wind_speed = wind_speed.rename({'date': 'time'})
                
                # Update time coordinates after resampling
                logger.info(f" Dimensions after resampling: {temperature.dims}")
                logger.info(f" Dimensions after resampling: {temperature.time}")
                time_coords = temperature.time
        
        # Close the raw datasets to free memory
        ds_temp.close()
        ds_solar.close()
        ds_wind.close()
        
        # Return dataset with the extracted, converted, and potentially resampled variables
        return {
            'temperature': temperature,
            'solar_radiation': solar_rad,
            'wind_speed': wind_speed,
            'time_coords': time_coords,
            'lat_coords': lat_coords,
            'lon_coords': lon_coords,
            'lat_name': lat_name,
            'lon_name': lon_name
        }
        
    except Exception as e:
        logger.error(f"Error loading ERA5 data for year {year}: {str(e)}")
        logger.error(f"Error details:", exc_info=True)
        raise

def calculate_ampacity_vectorized(temp, solar, wind, calculator, max_temp=75):
    """Vectorized ampacity calculation using the Bartos method"""
    # Convert temperature from Kelvin to Celsius
    temp_celsius = temp - 273.15
    
    # Adjust wind speed to conductor height (from 10m to 20m)
    conductor_height, reference_height = 20, 10
    alpha = 0.14  # Roughness coefficient
    wind_adjusted = wind * (conductor_height/reference_height)**alpha
    
    try:
        # Pre-calculate common terms for efficiency
        t_film = (max_temp + temp_celsius) / 2
        air_props = calculator._calculate_air_properties(t_film, 0)
        
        # Vectorized heat balance components
        q_r = calculator._calculate_radiative_cooling(max_temp, temp_celsius)
        q_s = calculator._calculate_solar_heating(solar)
        
        # Vectorized convective cooling (Bartos method)
        reynolds = (calculator.conductor.diameter * wind_adjusted * air_props['rho']) / air_props['mu_bartos']
        
        # Avoid numerical issues with very low Reynolds numbers
        reynolds = np.maximum(reynolds, 1e-10)
        
        a = 0.62 * np.sqrt(reynolds) * np.power(air_props['pr'], 1/3)
        b = np.power(1 + np.power(0.4/air_props['pr'], 2/3), 0.25)
        c = np.power(1 + np.power(reynolds/282000, 5/8), 0.8)
        h = 0.3 + (a/b) * c * (air_props['lambda_bartos']/calculator.conductor.diameter)
        q_c = np.pi * (max_temp - temp_celsius) * h * calculator.conductor.diameter
        
        # Calculate AC resistance at maximum temperature
        r_ac = calculator._calculate_ac_resistance(max_temp)
        
        # Final ampacity calculation with safety checks
        cooling = q_r + q_c - q_s
        cooling = np.maximum(cooling, 0)  # Ensure positive cooling
        
        return np.sqrt(cooling / r_ac)
        
    except Exception as e:
        logger.error(f"Error in ampacity calculation: {str(e)}")
        return np.full_like(temp, np.nan)

def process_year(year, calculator, temp_path, solar_path, wind_path, output_dir, max_temp=75, daily_only=True):
    """Process ERA5 data for a specific year"""
    year_start_time = time.time()
    logger.info(f"Processing ERA5 data for year {year}")
    
    try:
        # Load ERA5 data for the year with daily resampling
        data = load_era5_data(temp_path, solar_path, wind_path, year, daily_resample=daily_only)
        
        # Calculate ampacity
        logger.info(f"Calculating ampacity for {year}")
        ampacity = calculate_ampacity_vectorized(
            data['temperature'].values,
            data['solar_radiation'].values,
            data['wind_speed'].values,
            calculator,
            max_temp
        )
        
        # Create DataArray with proper coordinates
        ampacity_da = xr.DataArray(
            ampacity,
            dims=['time', data['lat_name'], data['lon_name']],
            coords={
                'time': data['time_coords'],
                data['lat_name']: data['lat_coords'],
                data['lon_name']: data['lon_coords']
            },
            attrs={
                'units': 'A',
                'long_name': 'Conductor Ampacity',
                'description': 'Maximum allowable current'
            }
        )
        
        logger.info(f" Ampacity_da dims : {ampacity_da.dims}")
        logger.info(f" Ampacity_da dims : {ampacity_da.time}")
        
        # Calculate monthly statistics
        #monthly_ampacity = ampacity_da.resample(time='M').mean()
        
        #ampacity_da['date'] = ampacity_da.time.dt.floor('M')
        #monthly_ampacity = ampacity_da.groupby('date').max()
        #monthly_ampacity = monthly_ampacity.rename({'date': 'time'})
        
        # Change 'M' to 'MS' for month start frequency
        #ampacity_da['date'] = ampacity_da.time.dt.floor('MS')
        #monthly_ampacity = ampacity_da.groupby('date').max()
        #monthly_ampacity = monthly_ampacity.rename({'date': 'time'})
        
        # Group by month number
        monthly_ampacity = ampacity_da.groupby('time.month').max()
        
        
        
        # Get min, max, and mean values
        ampacity_min = float(ampacity_da.min().item())
        ampacity_max = float(ampacity_da.max().item())
        ampacity_mean = float(ampacity_da.mean().item())
        
        # Create output dataset
        ds_out = xr.Dataset(
            data_vars={
                'ampacity': ampacity_da,
                'temperature': data['temperature'],
                'solar_radiation': data['solar_radiation'],
                'wind_speed': data['wind_speed'],
                'monthly_ampacity': monthly_ampacity
            },
            attrs={
                'title': f'ERA5 Historical Ampacity for {year}',
                'year': year,
                'conductor': 'BISON',
                'max_conductor_temperature': f'{max_temp}°C',
                'cooling_method': 'Bartos',
                'source': 'ERA5 reanalysis data',
                'creation_date': str(pd.Timestamp.now()),
                'min_ampacity': ampacity_min,
                'max_ampacity': ampacity_max,
                'mean_ampacity': ampacity_mean,
                'time_resolution': 'daily' if daily_only else 'hourly'
            }
        )
        
        # Add variable attributes
        ds_out['temperature'].attrs.update({
            'units': 'K',
            'long_name': 'Air Temperature at 2m'
        })
        
        ds_out['solar_radiation'].attrs.update({
            'units': 'W m-2',
            'long_name': 'Surface Solar Radiation',
            'description': 'Converted from J m-2 accumulated over hour' + 
                          (', daily mean' if daily_only else '')
        })
        
        ds_out['wind_speed'].attrs.update({
            'units': 'm s-1',
            'long_name': 'Wind Speed at 10m',
            'description': 'Daily minimum' if daily_only else 'Hourly'
        })
        
        # Save output file
        time_resolution = "daily" if daily_only else "hourly"
        output_file = output_dir / f"era5_ampacity_{year}_{time_resolution}.nc"
        logger.info(f"Saving results to {output_file}")
        
        # Save with compression to reduce file size
        encoding = {var: {'zlib': True, 'complevel': 5} for var in ds_out.data_vars}
        ds_out.to_netcdf(output_file, encoding=encoding)
        
        # Log statistics
        logger.info(f"Ampacity statistics for {year}:")
        logger.info(f"  Min: {ampacity_min:.2f} A")
        logger.info(f"  Max: {ampacity_max:.2f} A")
        logger.info(f"  Mean: {ampacity_mean:.2f} A")
        
        year_end_time = time.time()
        logger.info(f"Completed processing for year {year} in {(year_end_time - year_start_time)/60:.2f} minutes")
        
        return output_file
        
    except Exception as e:
        logger.error(f"Error processing year {year}: {str(e)}")
        logger.error(f"Error details:", exc_info=True)
        raise

def create_multi_year_summary(output_files, output_dir, start_year, end_year, daily_only=True):
    """Create multi-year summary dataset"""
    logger.info(f"Creating multi-year summary for {start_year}-{end_year}")
    
    # Open all output files
    datasets = [xr.open_dataset(file) for file in output_files]
    
    # Create summary dataset
    summary_ds = xr.Dataset()
    
    # Add annual mean ampacity
    annual_means = [ds.ampacity.mean() for ds in datasets]
    annual_min = [ds.ampacity.min() for ds in datasets]
    annual_max = [ds.ampacity.max() for ds in datasets]
    
    years = range(start_year, end_year + 1)
    
    summary_ds['annual_mean_ampacity'] = xr.DataArray(
        annual_means,
        dims=['year'],
        coords={'year': years},
        attrs={'units': 'A', 'long_name': 'Annual Mean Ampacity'}
    )
    
    summary_ds['annual_min_ampacity'] = xr.DataArray(
        annual_min,
        dims=['year'],
        coords={'year': years},
        attrs={'units': 'A', 'long_name': 'Annual Minimum Ampacity'}
    )
    
    summary_ds['annual_max_ampacity'] = xr.DataArray(
        annual_max,
        dims=['year'],
        coords={'year': years},
        attrs={'units': 'A', 'long_name': 'Annual Maximum Ampacity'}
    )
    
    # Add climatology (monthly means over all years)
    # First, concatenate monthly_ampacity from all datasets
    all_monthly = xr.concat([ds.monthly_ampacity for ds in datasets], dim='time')
    
    # Group by month and calculate statistics
    monthly_climatology = all_monthly.groupby('time.month').mean()
    monthly_std = all_monthly.groupby('time.month').std()
    
    summary_ds['monthly_climatology'] = monthly_climatology
    summary_ds['monthly_std'] = monthly_std
    
    # Add metadata
    time_resolution = "daily" if daily_only else "hourly"
    summary_ds.attrs.update({
        'title': f'ERA5 Historical Ampacity Summary {start_year}-{end_year}',
        'period': f'{start_year}-{end_year}',
        'conductor': 'BISON',
        'cooling_method': 'Bartos',
        'source': 'ERA5 reanalysis data',
        'creation_date': str(pd.Timestamp.now()),
        'overall_min_ampacity': float(min(annual_min)),
        'overall_max_ampacity': float(max(annual_max)),
        'overall_mean_ampacity': float(np.mean(annual_means)),
        'time_resolution': time_resolution
    })
    
    # Save summary file
    summary_file = output_dir / f"era5_ampacity_summary_{start_year}_{end_year}_{time_resolution}.nc"
    logger.info(f"Saving summary to {summary_file}")
    
    encoding = {var: {'zlib': True, 'complevel': 5} for var in summary_ds.data_vars}
    summary_ds.to_netcdf(summary_file, encoding=encoding)
    
    # Close all datasets
    for ds in datasets:
        ds.close()
    
    return summary_file

def main():
    """Main execution function"""
    args = parse_arguments()
    
    start_time = time.time()
    logger.info(f"Starting ERA5 ampacity calculation for years {args.start_year}-{args.end_year}")
    logger.info(f"Using {'daily' if args.daily_only else 'hourly'} time resolution")
    
    # Set up paths
    temp_path = ERA5_TEMP_PATH
    solar_path = ERA5_SOLAR_PATH
    wind_path = ERA5_WIND_PATH
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Define conductor properties (BISON - same as in reference code)
    conductor = ConductorProperties(
        name="BISON",
        diameter=27.00e-3,
        r20=0.0758e-3,
        alpha20=0.00403,
        steel_core_diameter=9e-3,
        emissivity=0.8,
        absorptivity=0.8,
        ac_dc_ratio=1.0123
    )
    
    # Initialize calculator
    calculator = AmpacityCalculator(conductor)
    
    # Setup dask client
    client = None
    try:
        client = setup_dask_client()
        
        # Process each year
        output_files = []
        for year in range(args.start_year, args.end_year + 1):
            output_file = process_year(
                year, 
                calculator, 
                temp_path, 
                solar_path, 
                wind_path, 
                output_dir,
                daily_only=args.daily_only
            )
            output_files.append(output_file)
        
        # Create multi-year summary
        summary_file = create_multi_year_summary(
            output_files, 
            output_dir, 
            args.start_year, 
            args.end_year,
            daily_only=args.daily_only
        )
        
        logger.info(f"Multi-year summary saved to {summary_file}")
        
    except Exception as e:
        logger.error(f"Error in processing: {str(e)}", exc_info=True)
        raise
    finally:
        if client:
            client.close()
        
    end_time = time.time()
    total_runtime = (end_time - start_time) / 60
    logger.info(f"All processing completed in {total_runtime:.2f} minutes")

if __name__ == "__main__":
    main()
