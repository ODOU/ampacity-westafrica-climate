#!/usr/bin/env python3
"""
Long-term Ampacity Projections Calculator (2015-2070)

This script calculates ampacity projections for West Africa from 2015 to 2070
using multi-model mean climate data from NEX-GDDP-CMIP6 project.
It processes both ssp245 and ssp585 scenarios and stores the results as NetCDF files.

Usage:
    python calculate_long_term_ampacity.py

Output:
    NetCDF files with ampacity projections for each scenario (ssp245, ssp585)
"""

import xarray as xr
import numpy as np
import logging
import os
from pathlib import Path
import pandas as pd
import dask.array as da
from dask.distributed import Client, LocalCluster
import time
import sys
from ampacity_calculator import (
    CoolingMethod, ConductorProperties, EnvironmentalConditions, AmpacityCalculator
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/shared/Climate_data/ampacity_results/logs/long_term_ampacity.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
DATA_PATH = Path("/shared/Climate_data/processed_westafrica/multimodel_mean")
OUTPUT_DIR = Path("/shared/Climate_data/ampacity_results/long_term")
SCENARIOS = ["ssp245", "ssp585"]
START_YEAR = 2015
END_YEAR = 2070
MULTI_MODEL_PATTERN = "{var}_{scenario}_multimodel-mean_{start_year}-{end_year}_noleap.nc"

def setup_dask_client(memory_limit='7GB', n_workers=8):
    """Setup optimized Dask client for distributed computing
    
    Args:
        memory_limit: Memory limit per worker
        n_workers: Number of worker processes to spawn
        
    Returns:
        Dask distributed Client object
    """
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

def load_multimodel_data(scenario, start_year, end_year):
    """Load multi-model mean data for all required variables
    
    Args:
        scenario: Climate scenario (ssp245 or ssp585)
        start_year: Start year of the data
        end_year: End year of the data
        
    Returns:
        Dictionary containing DataArrays for temperature, solar radiation, and wind speed
    """
    logger.info(f"Loading multi-model mean data for {scenario} scenario")
    
    # Construct file paths for each variable
    temp_file = DATA_PATH / MULTI_MODEL_PATTERN.format(
        var="tasmax", scenario=scenario, start_year=start_year, end_year=end_year)
    solar_file = DATA_PATH / MULTI_MODEL_PATTERN.format(
        var="rsds", scenario=scenario, start_year=start_year, end_year=end_year)
    wind_file = DATA_PATH / MULTI_MODEL_PATTERN.format(
        var="sfcWind", scenario=scenario, start_year=start_year, end_year=end_year)
    
    # Verify files exist
    for file_path in [temp_file, solar_file, wind_file]:
        if not file_path.exists():
            raise FileNotFoundError(f"Required data file not found: {file_path}")
        logger.info(f"Found file: {file_path}")
    
    # Load and chunk data appropriately
    # Use 1 year / 40 lat / 40 lon chunks for efficient processing
    chunks = {'time': 365, 'lat': 40, 'lon': 40}
    
    try:
        # Open datasets with proper chunking and decode_cf=True to handle cftime properly
        logger.info("Opening temperature dataset...")
        ds_temp = xr.open_dataset(temp_file, chunks=chunks, decode_cf=True, use_cftime=True)
        
        logger.info("Opening solar radiation dataset...")
        ds_solar = xr.open_dataset(solar_file, chunks=chunks, decode_cf=True, use_cftime=True)
        
        logger.info("Opening wind dataset...")
        ds_wind = xr.open_dataset(wind_file, chunks=chunks, decode_cf=True, use_cftime=True)
        
        # Debug time values
        logger.info(f"Time type: {type(ds_temp.time.values[0])}")
        logger.info(f"First time value: {ds_temp.time.values[0]}")
        logger.info(f"Last time value: {ds_temp.time.values[-1]}")
        
        # Extract primary variable from each dataset
        return {
            'tasmax': ds_temp['tasmax'],
            'rsds': ds_solar['rsds'],
            'sfcWind': ds_wind['sfcWind']
        }
    except Exception as e:
        logger.error(f"Error loading multi-model mean data: {str(e)}")
        logger.error(f"Error details:", exc_info=True)
        raise

def handle_cftime_array(time_array):
    """Convert cftime array to compatible format for indexing
    
    Args:
        time_array: Array of cftime objects
        
    Returns:
        Array of integers representing years
    """
    return np.array([time.year for time in time_array])

def calculate_ampacity_vectorized(temp, solar, wind, calculator, max_temp=75):
    """Vectorized ampacity calculation using the Bartos method
    
    Args:
        temp: Temperature data (Kelvin)
        solar: Solar radiation data (W/m²)
        wind: Wind speed data (m/s)
        calculator: AmpacityCalculator instance
        max_temp: Maximum conductor temperature (°C)
        
    Returns:
        Array of ampacity values (A)
    """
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

def process_data_by_year_ranges(climate_data, calculator, scenario, batch_size=5):
    """Process data in multi-year batches to manage memory usage
    
    Args:
        climate_data: Dictionary of climate data variables
        calculator: AmpacityCalculator instance
        scenario: Climate scenario being processed
        batch_size: Number of years to process in each batch
        
    Returns:
        DataArray of ampacity values for the full time period
    """
    # Get time coordinates and determine year ranges
    time_values = climate_data['tasmax'].time.values
    
    # Handle cftime DatetimeNoLeap objects properly
    years = np.array([t.year for t in time_values])
    unique_years = np.unique(years)
    
    # Create batches of years
    year_batches = []
    for i in range(0, len(unique_years), batch_size):
        year_batches.append(unique_years[i:i+batch_size])
    
    logger.info(f"Processing {len(year_batches)} batches of {batch_size} years each")
    
    # Process each batch
    all_results = []
    for batch_idx, years_batch in enumerate(year_batches):
        batch_start_time = time.time()
        logger.info(f"Processing batch {batch_idx+1}/{len(year_batches)}: years {years_batch[0]}-{years_batch[-1]}")
        
        # Select data for the current batch of years
        year_indices = np.isin(years, years_batch)
        batch_temp = climate_data['tasmax'].isel(time=year_indices)
        batch_solar = climate_data['rsds'].isel(time=year_indices)
        batch_wind = climate_data['sfcWind'].isel(time=year_indices)
        
        # Calculate ampacity for this batch
        ampacity = calculate_ampacity_vectorized(
            batch_temp.values, 
            batch_solar.values, 
            batch_wind.values,
            calculator=calculator
        )
        
        # Create DataArray with proper coordinates
        ampacity_da = xr.DataArray(
            ampacity,
            dims=['time', 'lat', 'lon'],
            coords={
                'time': batch_temp.time,
                'lat': batch_temp.lat,
                'lon': batch_temp.lon
            }
        )
        
        all_results.append(ampacity_da)
        
        batch_end_time = time.time()
        logger.info(f"Batch {batch_idx+1} completed in {batch_end_time - batch_start_time:.2f} seconds")
        
    # Combine all batches
    return xr.concat(all_results, dim='time')

def calculate_ampacity_statistics(ampacity_da, scenario):
    """Calculate useful statistics from ampacity data
    
    Args:
        ampacity_da: DataArray with ampacity values
        scenario: Climate scenario
        
    Returns:
        DataArray with derived statistics
    """
    logger.info(f"Calculating ampacity statistics for {scenario}")
    
    # Create time groupers for different statistics
    # Use .dt accessor for cftime objects
    ampacity_by_month = ampacity_da.groupby('time.month')
    ampacity_by_year = ampacity_da.groupby('time.year')
    
    # Calculate statistics
    stats = {
        'mean': ampacity_da.mean(dim='time'),
        'min': ampacity_da.min(dim='time'),
        'max': ampacity_da.max(dim='time'),
        'monthly_mean': ampacity_by_month.mean(),
        'yearly_mean': ampacity_by_year.mean(),
        'p05': ampacity_da.quantile(0.05, dim='time'),  # 5th percentile
        'p95': ampacity_da.quantile(0.95, dim='time')   # 95th percentile
    }
    
    return stats

def create_output_dataset(ampacity_da, climate_data, scenario, stats):
    """Create a comprehensive output dataset with ampacity and statistics
    
    Args:
        ampacity_da: DataArray with ampacity values
        climate_data: Dict of climate data variables
        scenario: Climate scenario
        stats: Dict of statistical DataArrays
        
    Returns:
        Dataset with ampacity, climate inputs, and statistics
    """
    logger.info(f"Creating output dataset for {scenario}")
    
    # Create main dataset with time-series data
    ds = xr.Dataset(
        data_vars={
            'ampacity': ampacity_da
    
        }
    )
    
    # Add statistical data variables (with 'stat_' prefix)
    ds['stat_mean'] = stats['mean']
    ds['stat_min'] = stats['min']
    ds['stat_max'] = stats['max']
    ds['stat_p05'] = stats['p05']
    ds['stat_p95'] = stats['p95']
    
    # Add monthly and yearly statistics with their own dimensions
    ds['monthly_mean'] = stats['monthly_mean']
    ds['yearly_mean'] = stats['yearly_mean']
    
    # Add metadata
    ds.attrs.update({
        'title': f'Ampacity Projections for West Africa (2015-2070), {scenario} scenario',
        'scenario': scenario,
        'conductor': 'BISON',
        'max_conductor_temperature': '75°C',
        'cooling_method': 'Bartos',
        'source': 'NEX-GDDP-CMIP6 multi-model mean data',
        'creation_date': str(pd.Timestamp.now()),  # Convert to string for xarray compatibility
        'author': 'Ampacity Projection Tool',
        'description': 'Ampacity projections based on multi-model mean climate data from NEX-GDDP-CMIP6'
    })
    
    # Add variable attributes
    ds['ampacity'].attrs.update({
        'units': 'A',
        'long_name': 'Conductor Ampacity',
        'description': 'Maximum allowable current'
    })
    
    return ds

def main():
    """Main execution function"""
    start_time = time.time()
    logger.info(f"Starting long-term ampacity calculation for years {START_YEAR}-{END_YEAR}")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Define conductor properties (BISON)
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
        
        # Process each scenario
        for scenario in SCENARIOS:
            scenario_start_time = time.time()
            logger.info(f"Processing {scenario} scenario")
            
            # Load multi-model mean data
            climate_data = load_multimodel_data(scenario, START_YEAR, END_YEAR)
            
            # Process data in year batches
            ampacity_da = process_data_by_year_ranges(climate_data, calculator, scenario)
            
            # Calculate statistics
            stats = calculate_ampacity_statistics(ampacity_da, scenario)
            
            # Create output dataset
            ds_out = create_output_dataset(ampacity_da, climate_data, scenario, stats)
            
            # Save results
            output_file = OUTPUT_DIR / f"ampacity_westafrica_{scenario}_{START_YEAR}_{END_YEAR}.nc"
            logger.info(f"Saving results to {output_file}")
            
            # Save with compression to reduce file size and proper time encoding
            encoding = {var: {'zlib': True, 'complevel': 5} for var in ds_out.data_vars}
            
            # Special handling for time dimension to preserve cftime objects
            encoding['time'] = {'dtype': 'float64', 'units': 'days since 2015-01-01', 'calendar': 'noleap'}
            
            logger.info("Writing NetCDF file...")
            ds_out.to_netcdf(output_file, encoding=encoding, engine='netcdf4')
            
            # Ensure file has appropriate permissions
            os.chmod(output_file, 0o664)
            
            # Log completion
            scenario_end_time = time.time()
            logger.info(f"Completed {scenario} scenario in {(scenario_end_time - scenario_start_time)/60:.2f} minutes")
            
            # Print summary statistics
            logger.info(f"Summary Statistics for {scenario}:")
            logger.info(f"  Mean ampacity: {float(ds_out.ampacity.mean()):.2f} A")
            logger.info(f"  Min ampacity: {float(ds_out.ampacity.min()):.2f} A")
            logger.info(f"  Max ampacity: {float(ds_out.ampacity.max()):.2f} A")
            logger.info(f"  5th percentile: {float(ds_out.stat_p05.mean()):.2f} A")
            logger.info(f"  95th percentile: {float(ds_out.stat_p95.mean()):.2f} A")
            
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
