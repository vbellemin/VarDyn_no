#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created by Florian Le Guillou on June 2026.

Defines the model state container and grid-dependent fields.
"""

import numpy as np
import xarray as xr
import sys,os
import pandas as pd 
from copy import deepcopy
import matplotlib.pyplot as plt
import glob
import shutil
import fcntl
import pyinterp 

from . import tools as grid
from .config import USE_FLOAT64


_ZARR_TIME_UNITS = 'nanoseconds since 1970-01-01'


def _set_zarr_time_encoding(dataset):
    """Use one lossless encoding for sub-daily timestamps across appends."""
    if 'time' in dataset.coords:
        dataset.time.encoding.update({
            'units': _ZARR_TIME_UNITS,
            'calendar': 'proleptic_gregorian',
            'dtype': 'int64',
        })


def _zarr_encoding(
        dataset, zarr_time_chunk=4, zarr_spatial_chunk=256,
        zarr_compression_level=3):
    """Return one explicit, space-efficient encoding for new Zarr v2 stores."""
    zarr_time_chunk = int(zarr_time_chunk)
    zarr_spatial_chunk = int(zarr_spatial_chunk)
    zarr_compression_level = int(zarr_compression_level)
    if zarr_time_chunk < 1 or zarr_spatial_chunk < 1:
        raise ValueError('Zarr chunk sizes must be positive integers')
    if not 0 <= zarr_compression_level <= 9:
        raise ValueError('Zarr compression level must be between 0 and 9')
    try:
        from numcodecs import Blosc
    except ImportError as exc:
        raise RuntimeError(
            'Zarr output compression requires the numcodecs package') from exc

    compressor = Blosc(
        cname='zstd',
        clevel=zarr_compression_level,
        shuffle=Blosc.BITSHUFFLE,
    )
    encoding = {}
    for name, variable in dataset.variables.items():
        if variable.ndim == 0:
            continue
        chunks = []
        for dim, size in zip(variable.dims, variable.shape):
            if dim == 'time':
                # A new archive initially contains one record. Keeping the
                # configured chunk larger than that lets later appends share
                # chunks and exploit temporal coherence.
                chunks.append(zarr_time_chunk)
            else:
                chunks.append(max(
                    1, min(int(size), zarr_spatial_chunk)))
        item = {'chunks': tuple(chunks)}
        if variable.dtype.kind not in {'O', 'U'}:
            item['compressor'] = compressor
        encoding[name] = item
    return encoding


def _write_new_zarr(
        dataset, filename, zarr_time_chunk=4, zarr_spatial_chunk=256,
        zarr_compression_level=3):
    """Create a compressed Zarr v2 store with deterministic chunk sizes."""
    dataset.to_zarr(
        filename,
        mode='w',
        encoding=_zarr_encoding(
            dataset,
            zarr_time_chunk=zarr_time_chunk,
            zarr_spatial_chunk=zarr_spatial_chunk,
            zarr_compression_level=zarr_compression_level),
        zarr_format=2,
        safe_chunks=False,
    )


def _is_jax_array(value):
    """Return True without importing JAX in the state/I/O module."""
    module = type(value).__module__
    return module.startswith('jax') or module.startswith('jaxlib')

class State:
    """
    NAME
       State
    DESCRIPTION
        Main class handling the grid initialization, the storage of model variables and the saving of outputs 
    """

    
    def __init__(self,config,first=True, verbose=True):

        if first and verbose:
            print(config.GRID)
        
        self.config = config
        self.preserve_device_arrays = bool(
            config.INV is not None
            and getattr(config.INV, 'jit_cost_and_grad', False)
        )
        # Model_multi temporarily shares this mapping with component-state
        # copies.  Component save methods can then contribute physical and
        # diagnosed fields without each opening the output archive.
        self._output_var_collector = None
        # Optional shared batching context used by the final 4DVar trajectory.
        # State.copy() deliberately keeps the same object because Model_multi
        # persists output through short-lived State copies.
        self._zarr_output_batch = None
        
        # Parameters
        self.name_time = config.EXP.name_time
        self.name_lon = config.EXP.name_lon
        self.name_lat = config.EXP.name_lat
        self.name_exp_save = config.EXP.name_exp_save
        self.path_save = config.EXP.path_save
        self.tmp_DA_path = config.EXP.tmp_DA_path
        if first and not os.path.exists(self.path_save):
            os.makedirs(self.path_save)
        self.flag_plot = config.EXP.flag_plot

        #  Initialize state variables dictonary
        self.var = {}

        # Initialize controle parameters dictonary
        self.params = {}

        # Initialize grid
        if first:
            self.geo_grid = False
            self.mask = None
            self.sponge_mask = None  # sponge footprint for obs exclusion (set by Model_qgsw)
            # Angle (rad, counter-clockwise) between the grid x axis and east,
            # and exact projection metrics; only GRID_PROJ provides them.
            self.angle = None
            self._proj_metrics = None
            if config.GRID.super == 'GRID_GEO':
                self.ini_geo_grid(config.GRID)
            elif config.GRID.super == 'GRID_CAR':
                self.ini_car_grid(config.GRID)
            elif config.GRID.super == 'GRID_FROM_FILE':
                self.ini_grid_from_file(config.GRID)
            elif config.GRID.super == 'GRID_PROJ':
                self.ini_proj_grid(config.GRID, verbose=verbose)
            elif config.GRID.super == 'GRID_RESTART':
                self.ini_grid_restart()
            else:
                sys.exit("Initialization '" + config.GRID.name_grid + "' not implemented yet")
            
            #if self.lon.min()<-180:
            #    self.lon = self.lon%360

            self.ny,self.nx = self.lon.shape
            if self.angle is None:
                self.angle = np.zeros((self.ny, self.nx))

            self.lon_min = np.nanmin(self.lon)
            self.lon_max = np.nanmax(self.lon)
            self.lat_min = np.nanmin(self.lat)
            self.lat_max = np.nanmax(self.lat)

            if np.sign(self.lon_min)==-1:
                self.lon_unit = '-180_180'
            else:
                self.lon_unit = '0_360'

            # Mask
            if config.GRID.super == 'GRID_PROJ':
                # Land mask from the reference file (if any), combined with
                # the usual mask file (name_init_mask) when one is given.
                mask_ref = self.mask
                if mask_ref is None or config.GRID.name_init_mask is not None:
                    self.ini_mask(config.GRID)
                    if mask_ref is not None:
                        self.mask = np.asarray(self.mask, dtype=bool) | mask_ref
            elif config.GRID.super != 'GRID_FROM_FILE' or config.GRID.var_name_mask is None:
                self.ini_mask(config.GRID)

            # Compute cartesian grid 
            if self._proj_metrics is not None:
                # Exact geodesic spacing from the projection (GRID_PROJ)
                DX, DY = (np.array(a, dtype=np.float64, copy=True)
                          for a in self._proj_metrics)
            else:
                DX,DY = grid.lonlat2dxdy(self.lon,self.lat)
            dx = np.nanmean(DX)
            dy = np.nanmean(DY)

            DX[np.isnan(DX)] = dx # For cartesian grid
            DY[np.isnan(DY)] = dy # For cartesian grid
            X,Y = grid.dxdy2xy(DX,DY)
            self.DX = DX
            self.DY = DY
            self.X = X
            self.Y = Y
            self.dx = dx
            self.dy = dy

            # C-grid coordinates for u and v
            lon_h = self.lon
            lat_h = self.lat
            self.lon_u = np.zeros((self.ny, self.nx+1))
            self.lat_u = np.zeros((self.ny, self.nx+1))
            self.lon_u[:, 1:self.nx] = 0.5 * (lon_h[:, :-1] + lon_h[:, 1:])
            self.lat_u[:, 1:self.nx] = 0.5 * (lat_h[:, :-1] + lat_h[:, 1:])
            self.lon_u[:, 0] = lon_h[:, 0] - 0.5 * (lon_h[:, 1] - lon_h[:, 0])
            self.lat_u[:, 0] = lat_h[:, 0] - 0.5 * (lat_h[:, 1] - lat_h[:, 0])
            self.lon_u[:, self.nx] = lon_h[:, -1] + 0.5 * (lon_h[:, -1] - lon_h[:, -2])
            self.lat_u[:, self.nx] = lat_h[:, -1] + 0.5 * (lat_h[:, -1] - lat_h[:, -2])

            self.lon_v = np.zeros((self.ny+1, self.nx))
            self.lat_v = np.zeros((self.ny+1, self.nx))
            self.lon_v[1:self.ny, :] = 0.5 * (lon_h[:-1, :] + lon_h[1:, :])
            self.lat_v[1:self.ny, :] = 0.5 * (lat_h[:-1, :] + lat_h[1:, :])
            self.lon_v[0, :] = lon_h[0, :] - 0.5 * (lon_h[1, :] - lon_h[0, :])
            self.lat_v[0, :] = lat_h[0, :] - 0.5 * (lat_h[1, :] - lat_h[0, :])
            self.lon_v[self.ny, :] = lon_h[-1, :] + 0.5 * (lon_h[-1, :] - lon_h[-2, :])
            self.lat_v[self.ny, :] = lat_h[-1, :] + 0.5 * (lat_h[-1, :] - lat_h[-2, :])

            # Coriolis
            self.f = 4*np.pi/86164*np.sin(self.lat*np.pi/180)
            
            # Gravity
            self.g = 9.81


    def ini_geo_grid(self,config):
        """
        NAME
            ini_geo_grid
    
        DESCRIPTION
            Create state grid, regular in (lon,lat) 
            Args:
                config (module): configuration module
        """
        self.geo_grid = True
        # Use linspace instead of arange: float-step arange accumulates rounding
        # error that can produce an extra point beyond lat_max/lon_max, which
        # shifts the taper reference used in compute_weights_map and breaks the
        # smootherstep identity S(t)+S(1-t)=1, causing weight sums != 1.
        n_lon = round((config.lon_max - config.lon_min) / config.dlon) + 1
        n_lat = round((config.lat_max - config.lat_min) / config.dlat) + 1
        lon = np.linspace(config.lon_min, config.lon_max, n_lon)
        lat = np.linspace(config.lat_min, config.lat_max, n_lat)
        lon,lat = np.meshgrid(lon,lat)
        self.lon = lon
        self.lat = lat
        self.present_date = config.init_date
    
    def ini_car_grid(self,config):
        """
        NAME
            ini_car_grid
    
        DESCRIPTION
            Create state grid, regular in (x,y) 
            Args:
                config (module): configuration module
        """

        km2deg = 1./111.32

        if not None in [config.ny,config.nx]:
            
            ENSLAT = np.linspace(
                config.lat_min,
                config.lat_max,
                config.ny)

            ENSLON = np.linspace(
                config.lon_min,
                config.lon_max,
                config.nx)
            dx = np.cos(np.min(np.abs(ENSLAT))*np.pi/180.)/km2deg*(ENSLON[1]-ENSLON[0]) # in km
        else:
            ENSLAT = np.arange(
                config.lat_min,
                config.lat_max + config.dx*km2deg,
                config.dx*km2deg)
        
            ENSLON = np.arange(
                        config.lon_min,
                        config.lon_max+config.dx/np.cos(np.min(np.abs(ENSLAT))*np.pi/180.)*km2deg,
                        config.dx/np.cos(np.min(np.abs(ENSLAT))*np.pi/180.)*km2deg)
            dx = config.dx

        lat2d = np.zeros((ENSLAT.size,ENSLON.size))*np.nan
        lon2d = np.zeros((ENSLAT.size,ENSLON.size))*np.nan

        for I in range(len(ENSLAT)):
            for J in range(len(ENSLON)):
                lat2d[I,J] = ENSLAT[I]
                lon2d[I,J] = ENSLON[len(ENSLON)//2] + (J-len(ENSLON)//2)*dx/np.cos(ENSLAT[I]*np.pi/180.) * km2deg
        
        self.lon = lon2d
        self.lat = lat2d

    def ini_grid_from_file(self,config):
        """
        NAME
            ini_from_file
    
        DESCRIPTION
            Copy state grid from existing file 
            Args:
                config (module): configuration module
        """
        
        dsin = grid.open_grid_restart(self.config, config)
        lon = dsin[config.name_init_lon].values
        lat = dsin[config.name_init_lat].values

        if len(lon.shape)==1:
            self.geo_grid = True
            lon,lat = np.meshgrid(lon,lat)

        if config.init_var:
            for name in dsin:
                self.var[name] = +dsin[name].values
            
        self.lon = lon 
        self.lat = lat 

        # TEST
        f = 4*np.pi/86164*np.sin(self.lat*np.pi/180)
        
        self.present_date = config.init_date

        if config.var_name_mask is not None:
            if len(dsin[config.var_name_mask].shape)==3:
                self.mask = np.isnan(dsin[config.var_name_mask][0])
            elif len(dsin[config.var_name_mask].shape)==2:
                self.mask = np.isnan(dsin[config.var_name_mask])

        dsin.close()
        del dsin
        
    def ini_proj_grid(self, config, verbose=True):
        """
        NAME
            ini_proj_grid

        DESCRIPTION
            Create a state grid regular in the (x, y) coordinates of a map
            projection, e.g. NorKyst800's polar stereographic grid, read from
            a reference file and optionally cropped and strided (see
            GRID_PROJ in config_default.py and tools.build_proj_grid).
        """
        g = grid.build_proj_grid(config, verbose=verbose)
        self.lon = g['lon']
        self.lat = g['lat']
        self.angle = g['angle']
        self._proj_metrics = (g['DX'], g['DY'])
        self.x_proj = g['x']
        self.y_proj = g['y']
        self.crs_wkt = g['crs_wkt']
        self.ref_i_idx = g['i_idx']
        self.ref_j_idx = g['j_idx']
        if g['mask'] is not None:
            self.mask = g['mask']
        self.present_date = config.init_date
        # Bounding box for code that reads it from config.GRID (e.g. DIAG)
        for key, value in (('lon_min', np.nanmin(self.lon)),
                           ('lon_max', np.nanmax(self.lon)),
                           ('lat_min', np.nanmin(self.lat)),
                           ('lat_max', np.nanmax(self.lat))):
            if config.get(key) is None:
                config[key] = float(value)

    def ini_grid_restart(self):
        # Look for last output
        files = sorted(glob.glob(os.path.join(self.path_save,self.name_exp_save+'*.nc')))
        if len(files)==0:
            sys.exit('Error: you set *name_init="restart"*, but no output files are available')
        else:
            # last output
            file = files[-1]
            # Open dataset
            dsin = xr.open_dataset(file).squeeze()
            # Read grid
            lon = dsin[self.name_lon].values
            lat = dsin[self.name_lat].values
            if len(lon.shape)==1:
                self.geo_grid = True
                lon,lat = np.meshgrid(lon,lat)
            self.lon = lon 
            self.lat = lat

            dsin.close()
            del dsin
            
    def ini_mask(self,config):
        
        """
        NAME
            ini_mask
    
        DESCRIPTION
            Read mask file, interpolate it to state grid, 
            and apply to state variable
        """

        # Read mask
        if config.name_init_mask is not None and os.path.exists(config.name_init_mask):
            ds = xr.open_dataset(config.name_init_mask).squeeze()
            name_lon = config.name_var_mask['lon']
            name_lat = config.name_var_mask['lat']
            name_var = config.name_var_mask['var']
        else:
            print('No mask provided')
            self.mask = (np.isnan(self.lon) + np.isnan(self.lat)).astype(bool)
            return

        # Convert longitudes
        if np.sign(ds[name_lon].data.min())==-1 and self.lon_unit=='0_360':
            ds = ds.assign_coords({name_lon:((name_lon, ds[name_lon].data % 360))})
        elif (np.sign(ds[name_lon].data.min())>=0 or ds[name_lon].data.max()>180) and self.lon_unit=='-180_180':
            ds = ds.assign_coords({name_lon:((name_lon, (ds[name_lon].data + 180) % 360 - 180))})
        ds = ds.sortby(ds[name_lon])    

        dlon =  np.nanmax(self.lon[:,1:] - self.lon[:,:-1])
        dlat =  np.nanmax(self.lat[1:,:] - self.lat[:-1,:])
        dlon +=  np.nanmax(ds[name_lon].data[1:] - ds[name_lon].data[:-1])
        dlat +=  np.nanmax(ds[name_lat].data[1:] - ds[name_lat].data[:-1])

        # If the tile extends beyond the mask file's native longitude axis
        # (e.g. GRID_CAR pole-most row overflowing past ±180 because of the
        # 1/cos(lat) scaling), slicing in longitude would drop the wrap region
        # and pyinterp would return NaN there -- flagging real ocean as land.
        # In that case, keep the full periodic axis and rely on period=360.
        ds_lon_min = float(ds[name_lon].data.min())
        ds_lon_max = float(ds[name_lon].data.max())
        tile_overflows_axis = (self.lon.min() < ds_lon_min - 1e-6
                               or self.lon.max() > ds_lon_max + 1e-6)

        if tile_overflows_axis:
            ds = ds.sel({name_lat: slice(self.lat_min-dlat, self.lat_max+dlat)})
        else:
            ds = ds.sel(
                {name_lon:slice(self.lon_min-dlon,self.lon_max+dlon),
                 name_lat:slice(self.lat_min-dlat,self.lat_max+dlat)})

        lon = ds[name_lon].values
        lat = ds[name_lat].values
        var = ds[name_var]

                
        if len(var.shape)==2:
            mask = var
        elif len(var.shape)==3:
            mask = var[0,:,:]
        
        # Interpolate to state grid. Force a periodic longitude axis whenever
        # the tile overflows the native axis range, so pyinterp wraps queries
        # by ±360 (otherwise out-of-range points return NaN and get masked).
        if self.lon_unit=='-180_180' or tile_overflows_axis:
            period = 360.0
        else:
            period = None
        x_source_axis = pyinterp.Axis(lon, period=period)
        y_source_axis = pyinterp.Axis(lat)
        x_target = self.lon.T
        y_target = self.lat.T
        grid_source = pyinterp.Grid2D(x_source_axis, y_source_axis,
                                      np.asarray(mask.T))
        mask_interp = pyinterp.bivariate(grid_source,
                                        x_target.flatten(),
                                        y_target.flatten(),
                                        bounds_error=False).reshape(x_target.shape).T

                                        
        # Convert to bool if float type     
        if mask_interp.dtype!=bool : 
            self.mask = np.empty((self.ny,self.nx),dtype='bool')
            ind_mask = (np.isnan(mask_interp)) 
            self.mask[ind_mask] = True
            self.mask[~ind_mask] = False
        else:
            self.mask = mask_interp.copy()
        
        self.mask += (np.isnan(self.lon) + np.isnan(self.lat)).astype(bool)
            
    def _vector_pairs(self, names):
        """(u_name, v_name) pairs among names: u/v, ug/vg, u_ml/v_ml, U_interp/V_interp,
        mdu/mdv... (u/v as first or last character, the rest of the name identical).

        Set ``State.vector_pairs = [(u, v), ...]`` to override the name convention.
        """
        pairs = getattr(self, 'vector_pairs', None)
        if pairs is not None:
            return [(u, v) for u, v in pairs if u in names and v in names]
        swap = {'u': 'v', 'U': 'V'}
        out = []
        for u in names:
            candidates = []
            if u[:1] in swap:                       # u, ug, u_ml, U_interp ...
                candidates.append(swap[u[0]] + u[1:])
            if len(u) > 1 and u[-1] in swap:        # mdu, Fu ...
                candidates.append(u[:-1] + swap[u[-1]])
            for v in candidates:
                if v in names and v != u and (u, v) not in out:
                    out.append((u, v))
                    break
        return out

    def _to_east_north(self, u, v):
        """Rotate grid-relative (u, v) to (east, north) on the h grid, or None.

        ``self.angle`` is the angle (rad, counter-clockwise) from east to the
        grid x axis. C-grid components are first averaged to cell centres.
        """
        u, v = np.asarray(u), np.asarray(v)
        out_dtype = np.result_type(u, v)
        u, v = u.astype(np.float64), v.astype(np.float64)
        if (u.shape[-2:] == (self.ny, self.nx + 1)
                and v.shape[-2:] == (self.ny + 1, self.nx)):
            u = 0.5 * (u[..., :, 1:] + u[..., :, :-1])
            v = 0.5 * (v[..., 1:, :] + v[..., :-1, :])
        if u.shape != v.shape or u.shape[-2:] != (self.ny, self.nx):
            return None
        c, s = np.cos(self.angle), np.sin(self.angle)
        return ((u * c - v * s).astype(out_dtype),
                (u * s + v * c).astype(out_dtype))

    def save_output(self,date,name_var=None,grid_type=None,dtype=None):
        output_var_collector = getattr(
            self, '_output_var_collector', None)
        if output_var_collector is not None:
            selected_names = self.var.keys() if name_var is None else name_var
            for name in selected_names:
                # Keep device arrays lazy here.  The single assembled write
                # below performs the host transfer exactly once per field.
                output_var_collector[name] = self.var[name]
            return

        save_zarr = bool(getattr(self.config.EXP, 'saveoutputs_zarr', False))
        if save_zarr:
            filename = os.path.join(self.path_save, f'{self.name_exp_save}.zarr')
            if dtype is None:
                dtype = np.float64 if USE_FLOAT64 else np.float32
        else:
            filename = os.path.join(self.path_save,f'{self.name_exp_save}'\
                f'_y{date.year}'\
                f'm{str(date.month).zfill(2)}'\
                f'd{str(date.day).zfill(2)}'\
                f'h{str(date.hour).zfill(2)}'\
                f'm{str(date.minute).zfill(2)}.nc')
        
        coords = {}
        coords[self.name_time] = ((self.name_time), [pd.to_datetime(date)],)

        # Build coordinate sets for h, u, and v grids
        # h-grid: (ny, nx)  u-grid: (ny, nx+1)  v-grid: (ny+1, nx)
        grid_info = {
            'h': (self.lon,   self.lat,   ''),
            'u': (self.lon_u, self.lat_u, '_u'),
            'v': (self.lon_v, self.lat_v, '_v'),
        }

        def _detect_grid(shape_2d):
            """Return grid key based on variable shape (ny-dim, nx-dim)."""
            if grid_type is not None:
                return grid_type
            if shape_2d == (self.ny, self.nx + 1):
                return 'u'
            elif shape_2d == (self.ny + 1, self.nx):
                return 'v'
            return 'h'

        grids_used = set()

        if name_var is None:
            name_var = self.var.keys()

        # On rotated grids (non-zero angle, e.g. GRID_PROJ), each velocity pair
        # (u, v) is also saved as '<u>_east' / '<v>_north' on the h grid. The
        # grid-relative u, v are kept unchanged (needed for restarts and BCs).
        name_var = list(name_var)
        east_north = {}
        if self.angle is not None and np.any(self.angle != 0):
            for u_name, v_name in self._vector_pairs(name_var):
                uv = self._to_east_north(self.var[u_name], self.var[v_name])
                if uv is not None:
                    east_north[u_name + '_east'], east_north[v_name + '_north'] = uv
            name_var += [n for n in east_north if n not in name_var]

        var = {}
        for name in name_var:

            var_to_save = +np.array(east_north[name] if name in east_north
                                    else self.var[name])
            if dtype is not None and np.issubdtype(var_to_save.dtype, np.floating):
                var_to_save = var_to_save.astype(dtype, copy=False)

            # Apply Mask
            try:
                if self.mask is not None:
                    var_to_save[self.mask] = np.nan
            except:
                var_to_save = var_to_save
        
            if len(var_to_save.shape)==2:
                var_to_save = var_to_save[np.newaxis,:,:]
            
            # Detect which grid this variable lives on
            gkey = _detect_grid(var_to_save.shape[1:])
            grids_used.add(gkey)
            _lon, _lat, suffix = grid_info[gkey]
            lon_name = self.name_lon + suffix
            lat_name = self.name_lat + suffix

            if self.geo_grid:
                _dims = ['time', lat_name, lon_name]
            else:
                _dims = ['time', 'y' + suffix, 'x' + suffix]
            var[name] = (_dims, var_to_save)

        # Add coordinates for every grid that was used
        for gkey in grids_used:
            _lon, _lat, suffix = grid_info[gkey]
            lon_name = self.name_lon + suffix
            lat_name = self.name_lat + suffix
            if self.geo_grid:
                coords[lon_name] = ((lon_name,), _lon[0,:])
                coords[lat_name] = ((lat_name,), _lat[:,0])
            else:
                coords[lon_name] = (('y' + suffix, 'x' + suffix), _lon)
                coords[lat_name] = (('y' + suffix, 'x' + suffix), _lat)

        if save_zarr:
            for key, value in coords.items():
                if key != self.name_time and isinstance(value, tuple):
                    coord_values = value[-1]
                    if np.issubdtype(np.asarray(coord_values).dtype, np.floating):
                        coords[key] = (*value[:-1], np.asarray(coord_values).astype(dtype))
            ds = xr.Dataset(var, coords=coords)
            if self._zarr_output_batch is not None:
                batch = self._zarr_output_batch
                if batch['filename'] not in (None, filename):
                    raise RuntimeError(
                        'A Zarr output batch cannot span multiple archives')
                batch['filename'] = filename
                batch['records'].append(ds)
                if len(batch['records']) >= batch['size']:
                    self.flush_output_batch()
                return
            self._save_zarr_record(
                ds,
                filename,
                date,
                window_start=self.config.EXP.init_date,
                window_end=self.config.EXP.final_date,
                zarr_time_chunk=self.config.EXP.get('zarr_time_chunk', 4),
                zarr_spatial_chunk=self.config.EXP.get(
                    'zarr_spatial_chunk', 256),
                zarr_compression_level=(
                    self.config.EXP.get('zarr_compression_level', 3)),
            )
            return

        def _write_fresh():
            ds = xr.Dataset(var, coords=coords)
            ds.to_netcdf(filename,
                        unlimited_dims={'time':True})
            ds.close()
            del ds

        if os.path.exists(filename):
            try:
                ds = xr.open_dataset(filename)
                dsout = ds.copy().load()
                ds.close()
                del ds 
                # Add new coordinates
                for k, v in coords.items():
                    if k not in dsout.coords:
                        dsout = dsout.assign_coords({k: v})
                for name in var.keys():
                    dsout[name] = (var[name][0], var[name][1])
                dsout.to_netcdf(filename,
                             unlimited_dims={'time':True})
                dsout.close()
                del dsout
            except Exception as exc:
                print(f"WARNING: failed to update existing output {filename}: {exc}")
                print("WARNING: overwriting output file from scratch")
                try:
                    ds.close()
                except Exception:
                    pass
                try:
                    dsout.close()
                except Exception:
                    pass
                if os.path.exists(filename):
                    os.remove(filename)
                _write_fresh()
            
        else:
            _write_fresh()
        
        return 

    def enable_output_batching(self, batch_size=None):
        """Buffer final-trajectory Zarr records before writing them.

        The buffer is host-resident: ``save_output`` has already converted
        device arrays to NumPy before records are added.  This bounds device
        memory while avoiding one metadata transaction and one partial-chunk
        append per timestamp.
        """
        if not bool(getattr(self.config.EXP, 'saveoutputs_zarr', False)):
            return
        if self._zarr_output_batch is not None:
            raise RuntimeError('Zarr output batching is already enabled')
        if batch_size is None:
            batch_size = self.config.EXP.get('zarr_write_batch_size', None)
        if batch_size is None:
            batch_size = self.config.EXP.get('zarr_time_chunk', 4)
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError('Zarr output batch size must be positive')
        self._zarr_output_batch = {
            'size': batch_size,
            'filename': None,
            'records': [],
        }

    def flush_output_batch(self):
        """Persist all pending Zarr records in one transaction."""
        batch = self._zarr_output_batch
        if batch is None or not batch['records']:
            return
        records = batch['records']
        combined = xr.concat(
            records,
            dim='time',
            data_vars='all',
            coords='minimal',
            compat='override',
            join='outer',
        ).sortby('time')
        try:
            self._save_zarr_records(
                combined,
                batch['filename'],
                window_start=self.config.EXP.init_date,
                window_end=self.config.EXP.final_date,
                zarr_time_chunk=self.config.EXP.get('zarr_time_chunk', 4),
                zarr_spatial_chunk=self.config.EXP.get(
                    'zarr_spatial_chunk', 256),
                zarr_compression_level=self.config.EXP.get(
                    'zarr_compression_level', 3),
            )
        except Exception:
            # Keep the original records available for an explicit retry.
            combined.close()
            raise
        else:
            for record in records:
                record.close()
            records.clear()

    @staticmethod
    def _save_zarr_record(
            record, filename, date, window_start=None, window_end=None,
            zarr_time_chunk=4, zarr_spatial_chunk=256,
            zarr_compression_level=3):
        # Serialize the complete read/modify/write transaction. Slurm array
        # ranks shard dates but intentionally share one experiment archive.
        lock_filename = f'{filename}.lock'
        with open(lock_filename, 'w') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                State._save_zarr_record_unlocked(
                    record, filename, date,
                    window_start=window_start, window_end=window_end,
                    zarr_time_chunk=zarr_time_chunk,
                    zarr_spatial_chunk=zarr_spatial_chunk,
                    zarr_compression_level=zarr_compression_level)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _save_zarr_records(
            records, filename, window_start=None, window_end=None,
            zarr_time_chunk=4, zarr_spatial_chunk=256,
            zarr_compression_level=3):
        """Write an ordered batch, optimizing append and restart updates."""
        lock_filename = f'{filename}.lock'
        with open(lock_filename, 'w') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                State._save_zarr_records_unlocked(
                    records, filename,
                    window_start=window_start, window_end=window_end,
                    zarr_time_chunk=zarr_time_chunk,
                    zarr_spatial_chunk=zarr_spatial_chunk,
                    zarr_compression_level=zarr_compression_level)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _save_zarr_records_unlocked(
            records, filename, window_start=None, window_end=None,
            zarr_time_chunk=4, zarr_spatial_chunk=256,
            zarr_compression_level=3):
        """Write several records with one metadata inspection.

        Normal 4DVar execution either appends a complete batch or overwrites a
        contiguous batch during a restart.  Irregular/legacy archives retain
        the conservative atomic-rewrite fallback.
        """
        if 'time' not in records.dims or records.sizes['time'] < 1:
            records.close()
            raise ValueError('A Zarr output batch must contain time records')

        record_times = pd.DatetimeIndex(pd.to_datetime(records.time.values))
        if record_times.has_duplicates:
            records.close()
            raise ValueError('A Zarr output batch contains duplicate timestamps')
        if not record_times.is_monotonic_increasing:
            records = records.sortby('time')
            record_times = pd.DatetimeIndex(pd.to_datetime(records.time.values))

        start = pd.Timestamp(window_start) if window_start is not None else None
        end = pd.Timestamp(window_end) if window_end is not None else None
        if ((start is not None and record_times[0] < start)
                or (end is not None and record_times[-1] > end)):
            records.close()
            raise ValueError(
                f'Refusing to save Zarr batch outside window [{start}, {end}]')

        _set_zarr_time_encoding(records)
        if not os.path.exists(filename):
            _write_new_zarr(
                records, filename,
                zarr_time_chunk=zarr_time_chunk,
                zarr_spatial_chunk=zarr_spatial_chunk,
                zarr_compression_level=zarr_compression_level)
            records.close()
            return

        existing = None
        fast_region_size = 0
        fast_region_start = None
        append_start = None
        record_names = set(records.data_vars)
        with xr.open_zarr(filename, consolidated=False) as existing_open:
            existing_times = pd.DatetimeIndex(
                pd.to_datetime(existing_open.time.values))
            existing_names = set(existing_open.data_vars)
            existing_time_units = existing_open.time.encoding.get('units')
            existing_time_dtype = existing_open.time.encoding.get('dtype')
            keep = np.ones(existing_open.sizes.get('time', 0), dtype=bool)
            if start is not None:
                keep &= existing_times >= start
            if end is not None:
                keep &= existing_times <= end
            regular_archive = (
                np.all(keep)
                and not existing_times.has_duplicates
                and record_names == existing_names
                and existing_time_units == _ZARR_TIME_UNITS
                and np.dtype(existing_time_dtype) == np.dtype('int64')
            )

            if regular_archive:
                positions = existing_times.get_indexer(record_times)
                present = positions >= 0
                present_count = int(np.count_nonzero(present))
                # A resumed sequential trajectory can only contain an existing
                # prefix followed by timestamps newer than the archive.
                prefix = np.array_equal(
                    present,
                    np.arange(len(record_times)) < present_count)
                contiguous = (
                    present_count == 0
                    or np.array_equal(
                        positions[:present_count],
                        np.arange(
                            positions[0], positions[0] + present_count)))
                newer_suffix = (
                    present_count == len(record_times)
                    or len(existing_times) == 0
                    or record_times[present_count] > existing_times[-1])
                if prefix and contiguous and newer_suffix:
                    if present_count:
                        fast_region_start = int(positions[0])
                        fast_region_size = present_count
                    if present_count < len(record_times):
                        append_start = present_count
                else:
                    existing = existing_open.load()
            else:
                existing = existing_open.load()

        # Static spatial coordinates were written when the archive was
        # created. Avoid overwriting their chunks during every append.
        def time_only(dataset):
            return dataset.drop_vars(
                [name for name in dataset.coords if name != 'time'],
                errors='ignore')

        if existing is None:
            if fast_region_size:
                region_records = time_only(
                    records.isel(time=slice(0, fast_region_size)))
                _set_zarr_time_encoding(region_records)
                region_records.to_zarr(
                    filename, mode='r+',
                    region={'time': slice(
                        fast_region_start,
                        fast_region_start + fast_region_size)})
                region_records.close()
            if append_start is not None:
                append_records = time_only(
                    records.isel(time=slice(append_start, None)))
                _set_zarr_time_encoding(append_records)
                append_records.to_zarr(
                    filename, mode='a', append_dim='time')
                append_records.close()
            records.close()
            return

        combined = xr.concat(
            [existing, records],
            dim='time',
            join='outer',
            fill_value=np.nan,
            data_vars='all',
            coords='minimal',
            compat='override',
        )
        combined_times = pd.DatetimeIndex(pd.to_datetime(combined.time.values))
        combined = combined.isel(
            time=np.flatnonzero(~combined_times.duplicated(keep='last'))
        ).sortby('time')
        temporary = f'{filename}.tmp-{os.getpid()}'
        _set_zarr_time_encoding(combined)
        if os.path.exists(temporary):
            shutil.rmtree(temporary)
        _write_new_zarr(
            combined, temporary,
            zarr_time_chunk=zarr_time_chunk,
            zarr_spatial_chunk=zarr_spatial_chunk,
            zarr_compression_level=zarr_compression_level)
        combined.close()
        existing.close()
        records.close()
        shutil.rmtree(filename)
        os.replace(temporary, filename)

    @staticmethod
    def _save_zarr_record_unlocked(record, filename, date,
                                   window_start=None, window_end=None,
                                   zarr_time_chunk=4,
                                   zarr_spatial_chunk=256,
                                   zarr_compression_level=3):
        # Write partial model records into one consistent Zarr archive.
        record_time = pd.Timestamp(date)
        start = pd.Timestamp(window_start) if window_start is not None else None
        end = pd.Timestamp(window_end) if window_end is not None else None
        if ((start is not None and record_time < start)
                or (end is not None and record_time > end)):
            record.close()
            raise ValueError(
                f'Refusing to save {record_time} outside Zarr window '
                f'[{start}, {end}]')
        _set_zarr_time_encoding(record)
        if not os.path.exists(filename):
            _write_new_zarr(
                record, filename,
                zarr_time_chunk=zarr_time_chunk,
                zarr_spatial_chunk=zarr_spatial_chunk,
                zarr_compression_level=zarr_compression_level)
            record.close()
            return

        record_names = set(record.data_vars)
        output_dtype = np.float64 if USE_FLOAT64 else np.float32
        fast_region_index = None
        append_missing = None

        # Always read the live array metadata while an archive is being
        # extended. With Zarr v2, consolidated metadata may still describe
        # the archive shape from before the latest append.
        with xr.open_zarr(filename, consolidated=False) as existing_open:
            times = pd.to_datetime(existing_open.time.values)
            existing_names = set(existing_open.data_vars)
            existing_time_units = existing_open.time.encoding.get('units')
            existing_time_dtype = existing_open.time.encoding.get('dtype')
            keep = np.ones(existing_open.sizes.get('time', 0), dtype=bool)
            if start is not None:
                keep &= times >= start
            if end is not None:
                keep &= times <= end
            duplicate_times = pd.Index(times).duplicated(keep='last')
            needs_rewrite = (
                not np.all(keep)
                or np.any(duplicate_times)
                or not record_names <= existing_names
                or existing_time_units != _ZARR_TIME_UNITS
                or np.dtype(existing_time_dtype) != np.dtype('int64')
            )

            if needs_rewrite:
                # Schema changes and repair operations are rare and require a
                # complete, atomic archive rewrite.
                existing = existing_open.load()
            else:
                matching_indexes = np.flatnonzero(times == record_time)
                if matching_indexes.size:
                    fast_region_index = int(matching_indexes[0])
                else:
                    append_missing = {}
                    for name in existing_names - record_names:
                        template = existing_open[name].isel(
                            time=slice(0, 1)).load()
                        fill = (
                            xr.zeros_like(template, dtype=output_dtype)
                            * np.nan)
                        append_missing[name] = fill.assign_coords(
                            time=record.time)

        if fast_region_index is not None:
            region_record = record[list(record.data_vars)]
            region_record = region_record.drop_vars(
                [name for name in region_record.coords if name != 'time'],
                errors='ignore',
            )
            _set_zarr_time_encoding(region_record)
            region_record.to_zarr(
                filename,
                mode='r+',
                region={
                    'time': slice(
                        fast_region_index, fast_region_index + 1)},
            )
            region_record.close()
            record.close()
            return

        if append_missing is not None:
            full_record = xr.merge(
                [record, xr.Dataset(append_missing)],
                compat='override',
                join='outer',
            )
            _set_zarr_time_encoding(full_record)
            full_record.to_zarr(filename, mode='a', append_dim='time')
            full_record.close()
            record.close()
            return

        # A tile/archive belongs to exactly one temporal window. Prune stale
        # records and repair all duplicate timestamps in the same rewrite.
        valid = keep & ~duplicate_times
        pruned = not np.all(valid)
        if np.any(duplicate_times):
            duplicate_count = int(np.count_nonzero(duplicate_times))
            print(
                f'Warning: repairing {duplicate_count} duplicate time records '
                f'in {filename}')
        if pruned:
            existing = existing.isel(time=np.flatnonzero(valid))
        times = pd.to_datetime(existing.time.values)
        matching_record_indexes = np.flatnonzero(times == record_time)

        if record_time in times:
            # Keep the most recently written matching record as the template,
            # then remove every duplicate positionally. ``drop_sel`` cannot be
            # used here because pandas rejects selection on a non-unique index.
            time_index = int(matching_record_indexes[-1])
            current = existing.isel(time=slice(time_index, time_index + 1)).copy()
            for name in record.data_vars:
                current[name] = record[name]
            existing_without = existing.isel(
                time=np.flatnonzero(times != record_time))
            combined = xr.concat(
                [existing_without, current],
                dim='time',
                join='outer',
                fill_value=np.nan,
                data_vars='all',
                coords='minimal',
                compat='override',
            ).sortby('time')
        else:
            combined = xr.concat(
                [existing, record],
                dim='time',
                join='outer',
                fill_value=np.nan,
                data_vars='all',
                coords='minimal',
                compat='override',
            ).sortby('time')

        temporary = f'{filename}.tmp-{os.getpid()}'
        _set_zarr_time_encoding(combined)
        if os.path.exists(temporary):
            shutil.rmtree(temporary)
        _write_new_zarr(
            combined, temporary,
            zarr_time_chunk=zarr_time_chunk,
            zarr_spatial_chunk=zarr_spatial_chunk,
            zarr_compression_level=zarr_compression_level)
        combined.close()
        existing.close()
        record.close()
        if os.path.exists(filename):
            shutil.rmtree(filename)
        os.replace(temporary, filename)

    def load_output(self, date, name_var=None):
        zarr_filename = os.path.join(self.path_save, f'{self.name_exp_save}.zarr')
        if bool(getattr(self.config.EXP, 'saveoutputs_zarr', False)) and os.path.exists(zarr_filename):
            with xr.open_zarr(zarr_filename, consolidated=False) as ds:
                selected = ds.sel(time=pd.Timestamp(date))
                if 'time' in selected.dims:
                    duplicate_count = selected.sizes['time']
                    if duplicate_count > 1:
                        print(
                            f'Warning: {zarr_filename} contains {duplicate_count} '
                            f'records for {pd.Timestamp(date)}; using the latest one')
                    selected = selected.isel(time=-1)
                ds1 = selected.load().squeeze(drop=True)
            if name_var is None:
                return ds1
            return np.array([ds1[name].values for name in name_var])

        

        filename = os.path.join(
            self.path_save,
            f'{self.name_exp_save}_y{date.year}m{str(date.month).zfill(2)}d{str(date.day).zfill(2)}'
            f'h{str(date.hour).zfill(2)}m{str(date.minute).zfill(2)}.nc'
        )

        with xr.open_dataset(filename) as ds:  # Ensure thread safety
            ds1 = ds.load().copy().squeeze()  # Fully load data before closing
        
        if name_var is None:
            return ds1
        else:
            return np.array([ds1[name].values for name in name_var])
    
    def load(self,filename):

        with xr.open_dataset(filename,group='var') as ds:
            for name in self.var.keys():
                self.var[name] = ds[name].values
        
        with xr.open_dataset(filename,group='params') as ds:
            for name in self.params.keys():
                self.params[name] = ds[name].values
            
    def random(self,ampl=1):
        np.random.seed(0)
        other = self.copy(free=True) 
        for name in self.var.keys():
            other.var[name] = ampl * np.random.random(self.var[name].shape)
            if self.mask is not None:
                try:
                    other.var[name][self.mask] = 0.
                except:
                    pass
        for name in self.params.keys():
            other.params[name] = ampl * np.random.random(self.params[name].shape)
            if self.mask is not None:
                try:
                    other.params[name][self.mask] = 0.
                except:
                    pass
        return other
    
    def copy(self, free=False):

        # Create new instance
        other = State(self.config,first=False)

        # Copy all attributes
        other.ny = self.ny
        other.nx = self.nx
        other.DX = self.DX
        other.DY = self.DY
        other.X = self.X
        other.Y = self.Y
        other.dx = self.dx
        other.dy = self.dy
        other.f = self.f
        other.mask = self.mask
        other.sponge_mask = self.sponge_mask
        other.lon = self.lon
        other.lat = self.lat
        other.lon_u = self.lon_u
        other.lat_u = self.lat_u
        other.lon_v = self.lon_v
        other.lat_v = self.lat_v
        other.geo_grid = self.geo_grid
        other.angle = getattr(self, 'angle', None)
        other._proj_metrics = getattr(self, '_proj_metrics', None)
        for name in ('x_proj', 'y_proj', 'crs_wkt', 'ref_i_idx', 'ref_j_idx'):
            if hasattr(self, name):
                setattr(other, name, getattr(self, name))
        other.preserve_device_arrays = self.preserve_device_arrays
        other._output_var_collector = getattr(
            self, '_output_var_collector', None)
        other._zarr_output_batch = self._zarr_output_batch

        def _copy_array(v):
            # JAX arrays are immutable: each step() replaces the reference rather than
            # mutating the buffer, so the existing reference is already a valid snapshot.
            if _is_jax_array(v):
                return v
            return np.array(v, copy=True)

        # (deep)Copy model variables
        for name in self.var.keys():
            if free:
                other.var[name] = self.var[name]*0
            else:
                other.var[name] = _copy_array(self.var[name])
        
        # (deep)Copy model parameters
        for name in self.params.keys():
            if free:
                other.params[name] = self.params[name]*0
            else:
                other.params[name] = _copy_array(self.params[name])

        return other
    
    def getvar(self,name_var=None,vect=False):
        # Preserve device residency for the single-field model hot path.
        if isinstance(name_var, str):
            var_to_return = self.var[name_var]
            if vect:
                var_to_return = var_to_return.ravel()
            if self.preserve_device_arrays and _is_jax_array(var_to_return):
                return var_to_return
            return np.array(var_to_return, copy=True)

        if name_var is not None:
            if type(name_var) in (list,np.ndarray):
                var_to_return = []
                for name in name_var:
                    if vect:
                        var_to_return = np.concatenate((var_to_return,self.var[name].ravel()))
                    else:
                        var_to_return.append(self.var[name])
                    
            else:
                var_to_return = self.var[name_var]
                if vect:
                    var_to_return = var_to_return.ravel()
        else:
            var_to_return = []
            for name in self.var.keys():
                if vect:
                    var_to_return = np.concatenate((var_to_return,self.var[name].ravel()))
                else:
                    var_to_return.append(self.var[name])

        return deepcopy(np.asarray(var_to_return))

    def getparams(self,name_params=None,vect=False):
        if isinstance(name_params, str):
            params_to_return = self.params[name_params]
            if vect:
                params_to_return = params_to_return.ravel()
            if self.preserve_device_arrays and _is_jax_array(params_to_return):
                return params_to_return
            return np.array(params_to_return, copy=True)

        if name_params is not None:
            if type(name_params) in (list,np.ndarray):
                params_to_return = []
                for name in name_params:
                    if vect:
                        params_to_return = np.concatenate((params_to_return,self.params[name].ravel()))
                    else:
                        params_to_return.append(self.params[name])
                    
            else:
                params_to_return = self.params[name_params]
                if vect:
                    params_to_return = params_to_return.ravel()
        else:
            params_to_return = []
            for name in self.params:
                if vect:
                    params_to_return = np.concatenate((params_to_return,self.params[name].ravel()))
                else:
                    params_to_return.append(self.params[name])

        return deepcopy(np.asarray(params_to_return))

    def setvar(self,var,name_var=None,add=False):

        def _store_value(v):
            # JAX arrays are immutable; keep reference to avoid costly deepcopy/device copies.
            if _is_jax_array(v):
                return v
            return np.array(v, copy=True)

        if name_var is None:
            for i,name in enumerate(self.var):
                if add:
                    self.var[name] += var[i]
                else:
                    self.var[name] = _store_value(var[i])
        else:
            if type(name_var) in (list,np.ndarray):
                for i,name in enumerate(name_var):
                    if add:
                        self.var[name] += var[i]
                    else:
                        self.var[name] = _store_value(var[i])
            else:
                if add:
                    self.var[name_var] += var
                else:
                    self.var[name_var] = _store_value(var)

    def to_device(self, device=None):
        """Place model variables and controls on a JAX device once."""
        import jax

        self.preserve_device_arrays = True
        self.var = jax.tree_util.tree_map(
            lambda value: jax.device_put(value, device=device),
            self.var,
        )
        self.params = jax.tree_util.tree_map(
            lambda value: jax.device_put(value, device=device),
            self.params,
        )
        return self
    
    def scalar(self,coeff,copy=False):
        if copy:
            State1 = self.copy()
            for name in self.var.keys():
                State1.var[name] *= coeff
            for name in self.params.keys():
                State1.params[name] *= coeff
            return State1
        else:
            for name in self.var.keys():
                self.var[name] *= coeff
            for name in self.params.keys():
                self.params[name] *= coeff
        
    def Sum(self,State1,copy=False):
        if copy:
            State2 = self.copy()
            for name in self.var.keys():
                State2.var[name] += State1.var[name]
            for name in self.params.keys():
                State2.params[name] += State1.params[name]
            return State2
        else:
            for name in self.var.keys():
                self.var[name] += State1.var[name]
            for name in self.params.keys():
                self.params[name] += State1.params[name]
            
    def plot(self, title=None, cmap='RdBu_r', ind=None, name_save=None, params=False):
        
        if self.flag_plot<1:
            return
        
        if ind is not None:
            indvar = ind
        else:
            if not params:
                # Only plot 2D variables (skip per-layer 3D arrays)
                plot_keys = [k for k in self.var if np.ndim(self.var[k]) == 2]
                indvar = np.arange(0, len(plot_keys))
            else:
                plot_keys = list(self.params.keys())
                indvar = np.arange(0,len(self.params.keys()))
        nvar = len(indvar)
 
        fig,axs = plt.subplots(1,nvar,figsize=(nvar*7,5))
        
        if title is not None:
            fig.suptitle(title)
            
        if nvar==1:
            axs = [axs]
        
        if not params:
            for ax,name_var in zip(axs,plot_keys):
                ax.set_title(name_var)
                _min = np.nanmin(self.var[name_var])
                _max = np.nanmax(self.var[name_var])
                _max_abs = np.nanmax(np.absolute(self.var[name_var]))
                if np.sign(_min)!=np.sign(_max) and ((_max-np.abs(_min))<.5*_max_abs):
                    im = ax.pcolormesh(self.var[name_var],cmap=cmap,\
                                    shading='auto', vmin = -_max_abs, vmax = _max_abs)
                else:
                    im = ax.pcolormesh(self.var[name_var], shading='auto')
                plt.colorbar(im,ax=ax)
        else:
            for ax,name_var in zip(axs,plot_keys):
                ax.set_title(name_var)

                try:
                    if np.sign(np.nanmin(self.params[name_var]))!=np.sign(np.nanmax(self.params[name_var])):
                        cmap_range = np.nanmax(np.absolute(self.params[name_var]))
                        im = ax.pcolormesh(self.params[name_var],cmap=cmap,\
                                        shading='auto', vmin = -cmap_range, vmax = cmap_range)
                    else:
                        im = ax.pcolormesh(self.params[name_var],shading='auto')
                    plt.colorbar(im,ax=ax)

                except:
                    try:
                        plt.plot(self.params[name_var])
                    except:
                        print("Can't plot parameters")
        if name_save is not None:
            plt.savefig(f'{self.tmp_DA_path}/{name_save}.png', bbox_inches='tight')
        plt.show()
        




    
    
    

    
