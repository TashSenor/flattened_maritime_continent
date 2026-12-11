import os
import glob
import datetime
import numpy as np
import pandas as pd
import iris
import iris.coord_categorisation
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units
import warnings
import pdb
import matplotlib as mpl

# --- Configuration ---
BASEDIR = os.path.join(os.path.sep, 'home', 'users', 'penguin')
DATADIRgws = os.path.join(os.path.sep, 'gws', 'ssde', 'j25a', 'forsea', 'users', 'nsenior', 'umforecast', 'Makassar2019')
DATADIRlocal = os.path.join(os.path.sep, BASEDIR, 'data')

#####################################################################
def regridder(srCube,target_cube,resolution=0.25):
     # Check units
    #if target_cube.coord('latitude').coord_system is None:
    target_cube.coord('latitude').coord_system = srCube.coord('latitude').coord_system
    target_cube.coord('longitude').coord_system = srCube.coord('longitude').coord_system
    
    ## Subset target cube
    tgtCube = target_cube
    #tgtCube = target_cube.extract(latc&lonc)
        
    # Check resolution of tgtCube
    coord_tgt = tgtCube.coord('latitude').points
    res_tgt = coord_tgt[1]-coord_tgt[0]
    
    if res_tgt == resolution:
        srRegrid = srCube.regrid(tgtCube, iris.analysis.Linear())
    else:
        # Set new target
        dx = int(resolution/res_tgt)
        tgtCube_res = tgtCube.copy()
        tgtCube_res = tgtCube_res[::dx,::dx]
        srRegrid = srCube.regrid(tgtCube_res, iris.analysis.Linear())
    return srRegrid
################################################################
def average_to_interval(cube, interval_hours=3):
    """
    Averages a cube's time dimension into fixed intervals (e.g., 3h, 6h).
    
    Args:
        cube: Input Iris cube (must have a 'time' coordinate).
        interval_hours: The target interval (e.g., 3 for 3-hourly).
        method: 'mean' for averaging, 'sum' for accumulation.
    """
    time_coord = cube.coord('time')

    # Check units
    if str(time_coord.units)[0:5] != 'hours':
        raise Exception('Code up for units, only handles hours: ' + str(time_coord.units))
    
    # Get the raw points (numpy array)
    points = time_coord.points
    units = time_coord.units
    
    # 2. Calculate the "Bin Index" for each time point
    # We find the start of the time series to anchor our bins
    start_point = points.min()
    
    # Calculate which bin (0, 1, 2...) each point belongs to
    # Formula: floor((current_time - start_time) / step_size)
    bin_indices = ((points - start_point) / interval_hours).astype(int)
    
    # 3. Create a temporary Auxiliary Coordinate for the bins
    # This allows us to group points by their bin ID
    bin_coord = iris.coords.AuxCoord(bin_indices, long_name='time_bin_index')

    # Create copy of cube
    cube0 = cube.copy()
    cube0.add_aux_coord(bin_coord, 0) # 0 is the dimension index for time
    
    # 5. Collapse the cube by the new 'time_bin_index' coordinate
    # This averages all points with bin_id=0, then bin_id=1, etc.
    collapsed_cube = cube0.aggregated_by('time_bin_index',iris.analysis.MEAN)
    
    # 6. Construct the NEW Time Coordinate
    # The new points correspond to the center (or start) of each bin
    # Here we calculate the start time of each bin
    new_points = start_point + (np.arange(len(np.unique(bin_indices))) * interval_hours)
    
    # Create the new DimCoord
    new_time_coord = iris.coords.DimCoord(new_points, standard_name='time', units=units)
    
    # 7. Replace the old time coordinate with the new one
    collapsed_cube.remove_coord('time')
    collapsed_cube.add_dim_coord(new_time_coord, 0)
    
    # Clean up the temporary bin coordinate
    collapsed_cube.remove_coord('time_bin_index')
    
    return collapsed_cube

# --- Usage Example ---
# Assuming 'my_cube' is your hourly data
# result_3h = average_to_intervals(my_cube, interval_hours=3, method='mean')
# result_6h = average_to_intervals(my_cube, interval_hours=6, method='sum') # For rain


def average_to_grid_lon(cube, res=0.25):
    """
    Only works for longitude coordinate
    """
    if cube.coords()[1].standard_name != 'longitude':
        raise Exception('Must be a time/longitude cube')
    
    lon_coord = cube.coord('longitude')
    units = lon_coord.units
    
    # Get the raw points (numpy array)
    points = lon_coord.points
    
    # 2. Calculate the "Bin Index" for each time point
    # We find the start of the time series to anchor our bins
    start_point = points.min()
    
    # Calculate which bin (0, 1, 2...) each point belongs to
    # Formula: floor((current_time - start_time) / step_size)
    bin_indices = ((points - start_point) / res).astype(int)
    
    # 3. Create a temporary Auxiliary Coordinate for the bins
    # This allows us to group points by their bin ID
    bin_coord = iris.coords.AuxCoord(bin_indices, long_name='lon_bin_index')

    # Create copy of cube
    cube0 = cube.copy()
    cube0.add_aux_coord(bin_coord, 1) # 1 is the dimension index for lon
    
    # 5. Collapse the cube by the new 'lon_bin_index' coordinate
    # This averages all points with bin_id=0, then bin_id=1, etc.
    collapsed_cube = cube0.aggregated_by('lon_bin_index',iris.analysis.MEAN)
    
    # 6. Construct the NEW lon Coordinate
    # The new points correspond to the center (or start) of each bin
    # Here we calculate the start time of each bin
    new_points = start_point + (np.arange(len(np.unique(bin_indices))) * res)
    
    # Create the new DimCoord
    new_lon_coord = iris.coords.DimCoord(new_points, standard_name='longitude', units=units)
    
    # 7. Replace the old time coordinate with the new one
    collapsed_cube.remove_coord('longitude')
    collapsed_cube.add_dim_coord(new_lon_coord, 1)
    
    # Clean up the temporary bin coordinate
    collapsed_cube.remove_coord('lon_bin_index')
    
    return collapsed_cube

    
# --- Load raw ERA5 data and remove annoying metadata in a cubelist of ERA5 data --- #
def clean_concatenate_era5(CUBELIST):
    # Remove all attributes
    for cc in CUBELIST:
        cc.attributes = {}
        # Remove problematic expver aux coordinate
        cc.remove_coord('expver')
    cubecat = CUBELIST.concatenate_cube().collapsed('air_pressure',iris.analysis.MEAN)
    return cubecat

### --- Drawing trajectory lines ----###
# Functions for drawing trajectory lines
def testoverlap(x1,x2,y1,y2):
    """Return true if interval [x1,x2] overlaps [y1,y2], otherwise return False."""
    if x1<=y1 and x2>=y1 or x1>=y1 and x2<=y2 or x1<=y2 and x2>=y2:
        return True
    else:
        return False
    
def draw_traj(trajectories,lonA,lonB,time1,time2,color='m'):
    lines = []
    traj_in_domain=[]
    for keyc in trajectories.keys():
        trajc=trajectories[keyc]
        lonT1=trajc['lons'][0]
        lonT2=trajc['lons'][-1]
        timeT1=trajc['times'][0]
        timeT2=trajc['times'][-1]
        
        if testoverlap(lonT1,lonT2,lonA,lonB) and testoverlap(timeT1,timeT2,time1,time2):
            traj_in_domain.append(trajc)
            xx=[ trajc['lons'][ii] for ii in range(trajc['npts']) if lonA<=trajc['lons'][ii]<=lonB and time1<=trajc['times'][ii]<=time2 ]
            #yy=[ ttunits.date2num(trajc['times'][ii]) for ii in range(trajc['npts']) if lon1<=trajc['lons'][ii]<=lon2 and time1<=trajc['times'][ii]<=time2 ]
            dateStrTraj = [ii.strftime("%H:%M:%S %m-%d-%y") for pp,ii in enumerate(trajc['times']) if lonA<=trajc['lons'][pp]<=lonB and time1<=trajc['times'][pp]<=time2]
            dateFormatTraj = [datetime.datetime.strptime(ii,"%H:%M:%S %m-%d-%y") for ii in dateStrTraj]
            if trajc['npts']>12: # Only significant trajs
                linec=mpl.lines.Line2D(xx,dateFormatTraj,linewidth=3,color=color)
                lines.append(linec)      
    return lines

### ---- Degree east formatter ----####
def degree_east_formatter(x, pos):
    if x.is_integer():
        return f'{int(x)}°E'
    else:
        return f'{x}°E'