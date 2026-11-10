#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created by Florian Le Guillou on June 2026.

Provides shared numerical, interpolation, and filtering utilities.
"""
import numpy as np 
import os
import xarray as xr
import pandas as pd
import scipy.linalg as spl
from scipy import interpolate, spatial
import scipy



def open_grid_restart(config, grid_config=None, group=None):
    """Open a GRID_FROM_FILE restart from NetCDF or an experiment Zarr archive.

    Zarr state archives contain all output times in one store, so the
    experiment initialization time is selected before the caller reads
    variables.  A stale pickled NetCDF path is also mapped to the sibling
    experiment archive when Zarr state output is enabled.
    """
    grid_config = config.GRID if grid_config is None else grid_config
    path = grid_config.path_init_grid
    if (not os.path.exists(path)
            and getattr(config.EXP, 'saveoutputs_zarr', False)):
        path = os.path.join(
            os.path.dirname(path),
            f'{config.EXP.name_exp_save}.zarr',
        )

    is_zarr = str(path).endswith('.zarr') or os.path.isdir(path)
    if is_zarr:
        # Tile trajectories are extended record by record.  Their live Zarr
        # metadata is authoritative; consolidated metadata can still expose
        # an older time-axis shape and hide the checkpoint needed by the next
        # Analysis Window.
        ds = xr.open_zarr(path, consolidated=False)
    elif group is not None:
        try:
            ds = xr.open_dataset(path, group=group)
        except (OSError, ValueError):
            ds = xr.open_dataset(path)
    else:
        ds = xr.open_dataset(path)

    time_name = getattr(config.EXP, 'name_time', 'time')
    init_date = getattr(config.EXP, 'init_date', None)
    if time_name in ds.dims and init_date is not None:
        ds = ds.sel({time_name: pd.Timestamp(init_date)})
    return ds


def gaspari_cohn(r,c=1):
    """
    NAME 
        bfn_gaspari_cohn

    DESCRIPTION 
        Gaspari-Cohn function. Inspired from E.Cosmes.
        
        Args: 
            r : array of value whose the Gaspari-Cohn function will be applied
            c : Distance above which the return values are zeros


        Returns:  smoothed values 
            
    """ 
    if type(r) in [float,int,np.float32,np.float64]:
        ra = np.array([r])
    else:
        ra = r
    if c<=0:
        return np.zeros_like(ra)
    else:
        ra = 2*np.abs(ra)/c
        gp = np.zeros_like(ra)
        i= np.where(ra<=1.)[0]
        gp[i]=-0.25*ra[i]**5+0.5*ra[i]**4+0.625*ra[i]**3-5./3.*ra[i]**2+1.
        i =np.where((ra>1.)*(ra<=2.))[0]
        gp[i] = 1./12.*ra[i]**5-0.5*ra[i]**4+0.625*ra[i]**3+5./3.*ra[i]**2-5.*ra[i]+4.-2./3./ra[i]
        if type(r) is float:
            gp = gp[0]
    return gp


###############################################################################
# Regular grids in a map projection (GRID_PROJ)
###############################################################################

# Grid-mapping attributes that carry a complete CRS definition as text.  They
# are preferred over rebuilding the CRS from individual CF parameters.
_CRS_TEXT_ATTRS = ('crs_wkt', 'spatial_ref', 'proj4', 'proj4string',
                   'proj4_string', 'proj_string', 'proj4text')

_LENGTH_UNITS_TO_M = {
    'm': 1., 'meter': 1., 'meters': 1., 'metre': 1., 'metres': 1.,
    'km': 1e3, 'kilometer': 1e3, 'kilometers': 1e3, 'kilometre': 1e3,
    'kilometres': 1e3,
}


def _find_grid_mapping(ds, name_grid_mapping=None):
    """Return the name of the CF grid-mapping variable of ``ds``."""
    if name_grid_mapping is not None:
        if name_grid_mapping not in ds.variables:
            raise ValueError(
                f"GRID_PROJ: grid-mapping variable '{name_grid_mapping}' "
                "not found in the reference grid file; set GRID.proj to the "
                "CRS of its projected coordinates instead")
        return name_grid_mapping
    candidates = sorted(name for name, var in ds.variables.items()
                        if 'grid_mapping_name' in var.attrs)
    if not candidates:
        referenced = {var.attrs.get('grid_mapping')
                      for var in ds.variables.values()}
        candidates = sorted(name for name in referenced
                            if name is not None and name in ds.variables)
    if not candidates:
        raise ValueError(
            'GRID_PROJ: no CF grid-mapping variable found in the reference '
            'grid file; set GRID.proj to the CRS of its projected '
            'coordinates (or GRID.name_grid_mapping)')
    if len(candidates) > 1:
        raise ValueError(
            f'GRID_PROJ: several grid-mapping variables found {candidates}; '
            'set GRID.name_grid_mapping')
    return candidates[0]


def crs_from_grid_mapping(attrs):
    """Build a pyproj CRS from the attributes of a CF grid-mapping variable."""
    from pyproj import CRS
    for key in _CRS_TEXT_ATTRS:
        text = attrs.get(key)
        if isinstance(text, str) and text.strip():
            return CRS.from_user_input(text)
    return CRS.from_cf(dict(attrs))


def _coord_in_metres(da):
    """Return a 1D projected coordinate in metres, using its ``units``."""
    units = str(da.attrs.get('units', 'm')).strip().lower()
    if units not in _LENGTH_UNITS_TO_M:
        raise ValueError(
            f"GRID_PROJ: unsupported unit '{units}' for projected "
            f"coordinate '{da.name}'")
    values = np.asarray(da.values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(
            f"GRID_PROJ: projected coordinate '{da.name}' must be 1D")
    return values * _LENGTH_UNITS_TO_M[units]


def _as_pair(value, name):
    """Return ``(value_x, value_y)`` from a scalar or a 2-sequence."""
    if value is None:
        return None
    if np.ndim(value) == 0:
        return int(value), int(value)
    if len(value) != 2:
        raise ValueError(f'GRID_PROJ: {name} must be an int or a pair')
    return int(value[0]), int(value[1])


def _normalise_range(index_range, n):
    """Python-slice semantics for an optional ``(start, stop)`` pair."""
    if index_range is None:
        return 0, n
    start, stop, _ = slice(*index_range).indices(n)
    return start, stop


def _box_index_range(inside):
    """Smallest (j0, j1, i0, i1) index box containing all True points."""
    if not np.any(inside):
        raise ValueError('GRID_PROJ: the crop box contains no grid point')
    rows = np.flatnonzero(inside.any(axis=1))
    cols = np.flatnonzero(inside.any(axis=0))
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def _circular_mean(a1, a2):
    """Mean direction of two angles (radians)."""
    return np.arctan2(np.sin(a1) + np.sin(a2), np.cos(a1) + np.cos(a2))


def _wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


def proj_grid_metrics(to_lonlat, geod, x2d, y2d, dx, dy):
    """True grid spacing and orientation of a regular projected grid.

    Each spacing is the geodesic length between the two cell faces
    (x -/+ dx/2, resp. y -/+ dy/2), so it includes the projection scale
    factor exactly.  ``angle`` follows the ROMS convention: angle in radians
    between the grid x axis and east, counter-clockwise.

    Returns DX, DY (m), angle (rad) and the largest departure from
    orthogonality of the grid axes on the ellipsoid (degrees).
    """
    shape = x2d.shape

    def _segment(xa, ya, xb, yb):
        lon_a, lat_a = to_lonlat(xa, ya)
        lon_b, lat_b = to_lonlat(xb, yb)
        az_ab, az_ba, dist = geod.inv(lon_a.ravel(), lat_a.ravel(),
                                      lon_b.ravel(), lat_b.ravel())
        # Direction of travel at the cell centre: mean of the forward
        # azimuth at a and of the reversed back azimuth at b.
        az = _circular_mean(np.deg2rad(az_ab), np.deg2rad(az_ba) + np.pi)
        return np.reshape(dist, shape), np.reshape(az, shape)

    DX, az_x = _segment(x2d - dx / 2, y2d, x2d + dx / 2, y2d)
    DY, az_y = _segment(x2d, y2d - dy / 2, x2d, y2d + dy / 2)
    angle = _wrap_angle(np.pi / 2 - az_x)
    skew = np.rad2deg(np.abs(_wrap_angle(az_y - az_x + np.pi / 2)))
    return DX, DY, angle, float(np.nanmax(skew))


def _reference_land_mask(ds, name_mask, dim_y, dim_x, j_idx, i_idx,
                         stride_x, stride_y, coarsening):
    """Land mask (True = land) sampled from the reference file.

    NaN-coded variables (e.g. SSH) are land where NaN; otherwise land is
    where the variable equals 0 (e.g. ROMS ``mask_rho``).  With a stride,
    ``coarsening`` decides how each coarse point summarises the fine cells of
    the centred stride_y x stride_x block around it: 'node' keeps the value
    at the point, 'any' marks land if any fine cell is land, 'all' only if
    all fine cells are land.
    """
    if coarsening not in ('node', 'any', 'all'):
        raise ValueError("GRID_PROJ: mask_coarsening must be 'node', 'any' "
                         "or 'all'")
    da = ds[name_mask]
    if dim_y not in da.dims or dim_x not in da.dims:
        raise ValueError(
            f"GRID_PROJ: mask variable '{name_mask}' must have dimensions "
            f"('{dim_y}', '{dim_x}')")
    extra = {d: 0 for d in da.dims if d not in (dim_y, dim_x)}
    da = da.isel(extra).transpose(dim_y, dim_x)

    ny_ref, nx_ref = da.shape
    hy, hx = stride_y // 2, stride_x // 2
    j0 = max(int(j_idx.min()) - hy, 0)
    j1 = min(int(j_idx.max()) + hy + 1, ny_ref)
    i0 = max(int(i_idx.min()) - hx, 0)
    i1 = min(int(i_idx.max()) + hx + 1, nx_ref)
    values = np.asarray(da.isel({dim_y: slice(j0, j1),
                                 dim_x: slice(i0, i1)}).values)

    if np.issubdtype(values.dtype, np.floating) and np.isnan(values).any():
        land = np.isnan(values)
    else:
        land = values == 0

    if coarsening != 'node' and (stride_x > 1 or stride_y > 1):
        from scipy import ndimage
        filt = (ndimage.maximum_filter if coarsening == 'any'
                else ndimage.minimum_filter)
        land = filt(land.astype(np.uint8), size=(stride_y, stride_x),
                    mode='nearest').astype(bool)

    return land[np.ix_(j_idx - j0, i_idx - i0)]


def build_proj_grid(config, verbose=True):
    """Build a regular grid in a map projection, optionally cropped/strided.

    The reference grid is either read from ``config.path_ref_grid`` (1D
    projected coordinates + CF grid mapping, e.g. a NorKyst800 file) or
    defined by ``proj``/``x0``/``y0``/``dx``/``dy``/``nx``/``ny``.  Cropping
    is done on the reference grid by index range, projected box and/or
    lon/lat box (their intersection), then every ``stride``-th reference
    point is kept, on the lattice anchored at ``stride_offset`` so that
    different crops of the same reference share their points.

    Returns a dict with lon, lat, DX, DY, angle (2D, shape (ny, nx)), the
    1D projected coordinates x, y (m), dx, dy (m), crs_wkt, mask (or None)
    and the selected reference indices i_idx, j_idx.
    """
    from pyproj import CRS, Transformer

    ds = None
    if config.path_ref_grid is not None:
        ds = xr.open_dataset(config.path_ref_grid, decode_times=False)
    try:
        # --- CRS and reference coordinates (in metres) -------------------
        if config.proj is not None:
            crs = CRS.from_user_input(config.proj)
        elif ds is not None:
            name_gm = _find_grid_mapping(ds, config.name_grid_mapping)
            crs = crs_from_grid_mapping(ds[name_gm].attrs)
        else:
            raise ValueError('GRID_PROJ: set either path_ref_grid or proj')
        if not crs.is_projected:
            raise ValueError(f'GRID_PROJ: CRS is not projected: {crs.name}')

        if ds is not None:
            x_ref = _coord_in_metres(ds[config.name_x])
            y_ref = _coord_in_metres(ds[config.name_y])
            dim_x = ds[config.name_x].dims[0]
            dim_y = ds[config.name_y].dims[0]
        else:
            missing = [k for k in ('x0', 'y0', 'dx', 'dy', 'nx', 'ny')
                       if config[k] is None]
            if missing:
                raise ValueError(f'GRID_PROJ: without path_ref_grid, set '
                                 f'{missing}')
            x_ref = config.x0 + config.dx * np.arange(int(config.nx))
            y_ref = config.y0 + config.dy * np.arange(int(config.ny))
            dim_x = dim_y = None

        for name, c in (('x', x_ref), ('y', y_ref)):
            steps = np.diff(c)
            if steps.size == 0 or not np.allclose(steps, steps[0],
                                                  rtol=1e-6, atol=1e-3):
                raise ValueError(f'GRID_PROJ: reference {name} coordinate is '
                                 'not regularly spaced')

        # The CRS may not use metres (e.g. +units=km): convert at the
        # projection call only.
        unit_factor = crs.axis_info[0].unit_conversion_factor
        transformer = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)

        def to_lonlat(x_m, y_m):
            lon, lat = transformer.transform(np.asarray(x_m) / unit_factor,
                                             np.asarray(y_m) / unit_factor)
            return np.asarray(lon), np.asarray(lat)

        # --- Crop on the reference grid ----------------------------------
        nx_ref, ny_ref = x_ref.size, y_ref.size
        i_lo, i_hi = _normalise_range(config.i_range, nx_ref)
        j_lo, j_hi = _normalise_range(config.j_range, ny_ref)

        if config.xy_box is not None:
            x_min, x_max, y_min, y_max = config.xy_box
            inside = ((y_ref[:, None] >= y_min) & (y_ref[:, None] <= y_max)
                      & (x_ref[None, :] >= x_min) & (x_ref[None, :] <= x_max))
            b = _box_index_range(inside)
            j_lo, j_hi = max(j_lo, b[0]), min(j_hi, b[1])
            i_lo, i_hi = max(i_lo, b[2]), min(i_hi, b[3])

        if config.lonlat_box is not None:
            lon_min, lon_max, lat_min, lat_max = config.lonlat_box
            lon_r, lat_r = to_lonlat(*np.meshgrid(x_ref, y_ref))
            width = (lon_max - lon_min) % 360 or 360.
            inside = (((lon_r - lon_min) % 360 <= width)
                      & (lat_r >= lat_min) & (lat_r <= lat_max))
            b = _box_index_range(inside)
            j_lo, j_hi = max(j_lo, b[0]), min(j_hi, b[1])
            i_lo, i_hi = max(i_lo, b[2]), min(i_hi, b[3])

        # --- Stride on a fixed lattice -----------------------------------
        stride_x, stride_y = _as_pair(config.stride, 'stride') or (1, 1)
        off_x, off_y = _as_pair(config.stride_offset, 'stride_offset') \
            or (0, 0)
        if stride_x < 1 or stride_y < 1:
            raise ValueError('GRID_PROJ: stride must be >= 1')
        i_idx = np.arange(i_lo + (off_x - i_lo) % stride_x, i_hi, stride_x)
        j_idx = np.arange(j_lo + (off_y - j_lo) % stride_y, j_hi, stride_y)
        if i_idx.size < 3 or j_idx.size < 3:
            raise ValueError(
                f'GRID_PROJ: cropped grid too small ({j_idx.size} x '
                f'{i_idx.size}); check i_range/j_range/xy_box/lonlat_box')

        x = x_ref[i_idx]
        y = y_ref[j_idx]
        dx = float(x[1] - x[0])
        dy = float(y[1] - y[0])
        x2d, y2d = np.meshgrid(x, y)
        lon, lat = to_lonlat(x2d, y2d)

        # --- Optional land mask and lon/lat check from the file ----------
        mask = None
        if config.name_mask_ref is not None:
            if ds is None:
                raise ValueError('GRID_PROJ: name_mask_ref needs '
                                 'path_ref_grid')
            mask = _reference_land_mask(ds, config.name_mask_ref, dim_y,
                                        dim_x, j_idx, i_idx, stride_x,
                                        stride_y, config.mask_coarsening)

        geod = crs.get_geod()
        lonlat_error = None
        if (ds is not None and config.name_lon_ref in ds.variables
                and config.name_lat_ref in ds.variables):
            lon_f, lat_f = ds[config.name_lon_ref], ds[config.name_lat_ref]
            if (lon_f.dims == (dim_y, dim_x)
                    and lat_f.dims == (dim_y, dim_x)):
                sel = {dim_y: xr.DataArray(j_idx, dims='j'),
                       dim_x: xr.DataArray(i_idx, dims='i')}
                lon_f = np.asarray(lon_f.isel(sel).values, dtype=np.float64)
                lat_f = np.asarray(lat_f.isel(sel).values, dtype=np.float64)
                _, _, err = geod.inv(lon.ravel(), lat.ravel(),
                                     lon_f.ravel(), lat_f.ravel())
                lonlat_error = float(np.nanmax(err))
    finally:
        if ds is not None:
            ds.close()

    # --- Metrics --------------------------------------------------------
    DX, DY, angle, skew = proj_grid_metrics(to_lonlat, geod, x2d, y2d,
                                            dx, dy)

    # Keep a right-handed grid with increasing indices along +x and +y.
    if dx < 0:
        x, i_idx, dx = x[::-1], i_idx[::-1], -dx
        lon, lat, DX, DY, angle = (a[:, ::-1] for a in
                                   (lon, lat, DX, DY, angle))
        mask = None if mask is None else mask[:, ::-1]
    if dy < 0:
        y, j_idx, dy = y[::-1], j_idx[::-1], -dy
        lon, lat, DX, DY, angle = (a[::-1, :] for a in
                                   (lon, lat, DX, DY, angle))
        mask = None if mask is None else mask[::-1, :]

    if verbose:
        crs_label = crs.name if crs.name != 'unknown' else crs.srs
        print(f'GRID_PROJ: {crs_label}')
        print(f'  - reference grid: {ny_ref} x {nx_ref}, kept rows '
              f'{j_idx.min()}..{j_idx.max()}, cols {i_idx.min()}..'
              f'{i_idx.max()}, stride ({stride_x}, {stride_y})')
        print(f'  - grid: ny={y.size}, nx={x.size}, projected dx={dx:.1f} m,'
              f' dy={dy:.1f} m')
        print(f'  - true DX: {np.nanmin(DX):.1f}..{np.nanmax(DX):.1f} m, '
              f'DY: {np.nanmin(DY):.1f}..{np.nanmax(DY):.1f} m')
        print(f'  - x-axis angle from east: {np.rad2deg(np.nanmin(angle)):.1f}'
              f'..{np.rad2deg(np.nanmax(angle)):.1f} deg, max skew '
              f'{skew:.3f} deg')
        print(f'  - lon {np.nanmin(lon):.2f}..{np.nanmax(lon):.2f}, lat '
              f'{np.nanmin(lat):.2f}..{np.nanmax(lat):.2f}')
        if lonlat_error is not None:
            print(f'  - max distance to reference lon/lat: '
                  f'{lonlat_error:.2f} m')
        if mask is not None:
            print(f'  - land fraction from {config.name_mask_ref}: '
                  f'{mask.mean():.3f}')
    if lonlat_error is not None and lonlat_error > 0.05 * min(dx, dy):
        import warnings
        warnings.warn(
            f'GRID_PROJ: grid points are up to {lonlat_error:.0f} m from the '
            'reference lon/lat; the CRS (e.g. its ellipsoid) may not match '
            'the file.  Set GRID.proj explicitly.')

    return dict(lon=lon, lat=lat, DX=DX, DY=DY, angle=angle, x=x, y=y,
                dx=dx, dy=dy, crs_wkt=crs.to_wkt(), mask=mask,
                i_idx=i_idx, j_idx=j_idx, lonlat_error=lonlat_error)


def lonlat2dxdy(lon,lat):
    dlon = np.gradient(lon)
    dlat = np.gradient(lat)
    dx = np.sqrt((dlon[1]*111000*np.cos(np.deg2rad(lat)))**2
                 + (dlat[1]*111000)**2)
    dy = np.sqrt((dlon[0]*111000*np.cos(np.deg2rad(lat)))**2
                 + (dlat[0]*111000)**2)
    dx[0,:] = dx[1,:]
    dx[-1,: ]= dx[-2,:]
    dx[:,0] = dx[:,1]
    dx[:,-1] = dx[:,-2]
    dy[0,:] = dy[1,:]
    dy[-1,:] = dy[-2,:]
    dy[:,0] = dy[:,1]
    dy[:,-1] = dy[:,-2]

    return dx,dy


def dxdy2xy(dx,dy,x0=0,y0=0):
    # X[i, j] = x0 + sum(dx[i, :j]) and Y[i, j] = y0 + sum(dy[:i, j]),
    # vectorised (the double Python loop was quadratic in the grid size).
    ny,nx = dx.shape
    X = np.full((ny,nx), float(x0))
    Y = np.full((ny,nx), float(y0))
    X[:,1:] += np.cumsum(dx[:,:-1], axis=1)
    Y[1:,:] += np.cumsum(dy[:-1,:], axis=0)
    return X,Y


def geo2cart(coords):
    """
    NAME
        geo2cart

    DESCRIPTION
        Transform coordinates from geodetic to cartesian

        Args:
            coords : a set of lan/lon coordinates (e.g. a tuple or
             an array of tuples)


        Returns: a set of cartesian coordinates (x,y,z)

    """

    A = 6378.137
    E2 = 6.69437999014e-3

    coords = np.asarray(coords).astype(float)

    if coords.ndim == 1:
        coords = np.array([coords])

    lat_rad = np.radians(coords[:, 1])
    lon_rad = np.radians(coords[:, 0])

    r_n = A / (np.sqrt(1 - E2 * (np.sin(lat_rad) ** 2)))
    x = r_n * np.cos(lat_rad) * np.cos(lon_rad)
    y = r_n * np.cos(lat_rad) * np.sin(lon_rad)
    z = r_n * (1 - E2) * np.sin(lat_rad)

    return np.column_stack((x, y, z))


def interp2d(ds,name_vars,lon_out,lat_out):

    ds = ds.squeeze()

    ds = ds.assign_coords(
                 {name_vars['lon']:(ds[name_vars['lon']]),
                  name_vars['lat']:ds[name_vars['lat']]})

    if ds[name_vars['var']].shape[0]!=ds[name_vars['lat']].shape[0]:
        ds[name_vars['var']] = ds[name_vars['var']].transpose()

    lon_full = np.asarray(ds[name_vars['lon']].values)
    lat_full = np.asarray(ds[name_vars['lat']].values)
    var_full = np.asarray(ds[name_vars['var']].values)
    if lon_full.ndim == 1 and lat_full.ndim == 1 and var_full.ndim >= 2:
        # Rectilinear auxiliary grids store 1-D axes and a 2-D field.
        lon_full, lat_full = np.meshgrid(lon_full, lat_full)

    def _nearest_finite(lon_values, lat_values, values):
        finite = (np.isfinite(lon_values.ravel())
                  & np.isfinite(lat_values.ravel())
                  & np.isfinite(values.ravel()))
        if not np.any(finite):
            raise ValueError(f"No finite values in {name_vars['var']!r}")
        points = np.column_stack((lon_values.ravel()[finite],
                                  lat_values.ravel()[finite]))
        tree = spatial.cKDTree(points)
        query = np.column_stack((np.asarray(lon_out).ravel(),
                                 np.asarray(lat_out).ravel()))
        _, nearest = tree.query(query, k=1)
        return values.ravel()[finite][nearest].reshape(np.asarray(lat_out).shape)

    if lon_full.ndim == 2:
        dlon = np.nanmax(np.abs(np.diff(lon_full, axis=1)))
        dlat = np.nanmax(np.abs(np.diff(lat_full, axis=0)))
    else:
        dlon = np.nanmax(np.abs(np.diff(lon_full)))
        dlat = np.nanmax(np.abs(np.diff(lat_full)))

    # Select with NumPy rather than xarray.where(drop=True). The latter can
    # fail while materializing a zero-sized lazy selection before the nearest
    # finite-value fallback gets a chance to handle it.
    selected = (
        np.isfinite(lon_full)
        & np.isfinite(lat_full)
        & (lon_full <= lon_out.max() + dlon)
        & (lon_full >= lon_out.min() - dlon)
        & (lat_full <= lat_out.max() + dlat)
        & (lat_full >= lat_out.min() - dlat)
    )
    lon_sel = lon_full[selected]
    lat_sel = lat_full[selected]
    var_sel = var_full[selected]

    finite_selected = (np.isfinite(lon_sel.ravel())
                       & np.isfinite(lat_sel.ravel())
                       & np.isfinite(var_sel.ravel()))
    if np.count_nonzero(finite_selected) < 3:
        return _nearest_finite(lon_full, lat_full, var_full)

    try:
        var_out = interpolate.griddata(
            (lon_sel.ravel()[finite_selected], lat_sel.ravel()[finite_selected]),
            var_sel.ravel()[finite_selected],
            (lon_out.ravel(), lat_out.ravel()),
        ).reshape(lat_out.shape)
    except (ValueError, RuntimeError):
        return _nearest_finite(lon_full, lat_full, var_full)

    invalid = ~np.isfinite(var_out)
    if np.any(invalid):
        nearest = _nearest_finite(lon_full, lat_full, var_full)
        var_out[invalid] = nearest[invalid]

    return var_out


def compute_weight_map(lon2d,lat2d,mask,dist_scale,bc=True,slope=10):

    coords = np.column_stack((lon2d.ravel(), lat2d.ravel()))
    coords_cart = geo2cart(coords)
    ground_pixel_tree = spatial.cKDTree(coords_cart)
    n_probe = min(100, len(coords_cart))
    dd, _ = ground_pixel_tree.query(coords_cart[:n_probe], k=2)
    dist_threshold = dd[:, 1].min()
    mask = mask.copy()
    if bc:
        mask[0,:] = True
        mask[-1,:] = True
        mask[:,0] = True
        mask[:,-1] = True

    lon_bc = lon2d[mask]
    lat_bc = lat2d[mask]
    coords_bc = np.column_stack((lon_bc, lat_bc))
    bc_tree = spatial.cKDTree(geo2cart(coords_bc))

    dist_to_bc, _ = bc_tree.query(coords_cart, k=1)
    dist_to_bc = np.maximum(dist_to_bc - 0.5 * dist_threshold, 0.0)

    x = np.clip(dist_to_bc / dist_scale, 0.0, 1.0)
    bc_weight = 1.0 - x**3 * (10.0 - 15.0 * x + 6.0 * x**2)

    bc_weight = bc_weight.reshape(lon2d.shape)

    return bc_weight


def compute_sponge_components(lon2d, lat2d, mask, dist_scale):
    """Compute separate sponge weight maps for coast, N/S edges, and W/E edges."""

    w_coast = compute_weight_map(lon2d, lat2d, mask, dist_scale, bc=False)

    mask_NS = np.zeros_like(mask)
    mask_NS[0, :] = True;  mask_NS[-1, :] = True
    w_NS = compute_weight_map(lon2d, lat2d, mask_NS, dist_scale, bc=False)

    mask_WE = np.zeros_like(mask)
    mask_WE[:, 0] = True;  mask_WE[:, -1] = True
    w_WE = compute_weight_map(lon2d, lat2d, mask_WE, dist_scale, bc=False)

    return w_coast, w_NS, w_WE


def smooth_weight_map(lon2d, lat2d, mask, dist_scale):
    """Isotropic sponge weight with smooth corner blending."""

    w_coast, w_NS, w_WE = compute_sponge_components(lon2d, lat2d, mask, dist_scale)
    return 1.0 - (1.0 - w_coast) * (1.0 - w_NS) * (1.0 - w_WE)


def detrendn(da, axes=None):
    
    """
    Detrend by subtracting out the least-square plane or least-square cubic fit
    depending on the number of axis.
    Parameters
    ----------
    da : `dask.array`
        The data to be detrended
    Returns
    -------
    da : `numpy.array`
        The detrended input data
    """
    
    if axes is None:
        axes = range(len(da.shape))
        
    N = [da.shape[n] for n in axes]
    M = []
    for n in range(da.ndim):
        if n not in axes:
            M.append(da.shape[n])
            
    if len(N) == 2:
        G = np.ones((N[0]*N[1],3))
        for i in range(N[0]):
            G[N[1]*i:N[1]*i+N[1], 1] = i+1
            G[N[1]*i:N[1]*i+N[1], 2] = np.arange(1, N[1]+1)
        if type(da) == xr.DataArray:
            d_obs = np.reshape(da.copy().values, (N[0]*N[1],1))
        else:
            d_obs = np.reshape(da.copy(), (N[0]*N[1],1))
    elif len(N) == 3:
        if type(da) == xr.DataArray:
            if da.ndim > 3:
                raise NotImplementedError("Cubic detrend is not implemented "
                                         "for 4-dimensional `xarray.DataArray`."
                                         " We suggest converting it to "
                                         "`dask.array`.")
            else:
                d_obs = np.reshape(da.copy().values, (N[0]*N[1]*N[2],1))
        else:
            d_obs = np.reshape(da.copy(), (N[0]*N[1]*N[2],1))

        G = np.ones((N[0]*N[1]*N[2],4))
        G[:,3] = np.tile(np.arange(1,N[2]+1), N[0]*N[1])
        ys = np.zeros(N[1]*N[2])
        for i in range(N[1]):
            ys[N[2]*i:N[2]*i+N[2]] = i+1
        G[:,2] = np.tile(ys, N[0])
        for i in range(N[0]):
            G[len(ys)*i:len(ys)*i+len(ys),1] = i+1
    else:
        raise NotImplementedError("Detrending over more than 4 axes is "
                                 "not implemented.")

    m_est = np.dot(np.dot(spl.inv(np.dot(G.T, G)), G.T), d_obs)
    d_est = np.dot(G, m_est)

    lin_trend = np.reshape(d_est, da.shape)

    return da - lin_trend


def read_auxdata(file_aux,name_var,lon_unit):

    # Read database
    ds = xr.open_dataset(file_aux)
    
    if np.sign(ds[name_var['lon']].data.min())==-1 and lon_unit=='0_360':
        ds = ds.assign_coords({name_var['lon']:((name_var['lon'], ds[name_var['lon']].data % 360))})
    elif (np.sign(ds[name_var['lon']].data.min())==1 or ds[name_var['lon']].data.max()>180) and lon_unit=='-180_180':
        ds = ds.assign_coords({name_var['lon']:((name_var['lon'], (ds[name_var['lon']].data + 180) % 360 - 180))})
    ds = ds.sortby(ds[name_var['lon']])    
    
    lon = ds[name_var['lon']].values
    lat = ds[name_var['lat']].values
    if 'data' in name_var:
        data = ds[name_var['data']].values.squeeze()
    elif 'mdt' in name_var:
        data = ds[name_var['mdt']].values.squeeze()
    elif 'var' in name_var:
        data = ds[name_var['var']].values.squeeze()
    
    if len(np.shape(data))==3: 
        data = np.mean(data,0)
    
    if data.shape[1]==lon.size:
        data = data.transpose()
    
    if len(lon.shape)==1:
        finterp = scipy.interpolate.RegularGridInterpolator((lon,lat),data,bounds_error=False,fill_value=None)
    else:
        finterp = scipy.interpolate.LinearNDInterpolator(list(zip(lon.ravel(),lat.ravel())),data.ravel())

    return finterp


def ssh2uv(ssh, State=None, lon=None, lat=None, xac=None, g=9.81):

    if lon is not None and lat is not None:
        if len(lon.shape) == 1:
            lon, lat = np.meshgrid(lon, lat)
        f = 4 * np.pi / 86164 * np.sin(lat * np.pi / 180)
        dx, dy = lonlat2dxdy(lon, lat)
    else:
        f = State.f
        dx = State.DX
        dy = State.DY

    ssh_shapelen = len(ssh.shape)
    if ssh_shapelen == 2:
        _dx = dx
        _dy = dy
    elif ssh_shapelen == 3:
        ssh = np.moveaxis(ssh, 0, -1)
        f = f[:, :, np.newaxis]
        _dx = dx[:, :, np.newaxis]
        _dy = dy[:, :, np.newaxis]

    u = np.zeros_like(ssh) * np.nan
    v = np.zeros_like(ssh) * np.nan
    u[1:-1,1:] = -g / f[1:-1,1:] * \
            (ssh[2:,:-1] + ssh[2:,1:] - ssh[:-2,1:] - ssh[:-2,:-1]) / (4 * _dy[1:-1,1:])
    v[1:,1:-1] = +g / f[1:,1:-1] * \
        (ssh[1:,2:] + ssh[:-1,2:] - ssh[:-1,:-2] - ssh[1:,:-2]) / (4 * _dx[1:,1:-1])

    if xac is not None:
        u = _masked_edge(u, xac)
        v = _masked_edge(v, xac)

    if ssh_shapelen == 3:
        u = np.moveaxis(u, -1, 0)
        v = np.moveaxis(v, -1, 0)

    return u, v


def ssh2rv(ssh, State=None, lon=None, lat=None, xac=None, g=9.81, norm=False):

    if lon is not None and lat is not None:
        if len(lon.shape) == 1:
            lon, lat = np.meshgrid(lon, lat)
        f = 4 * np.pi / 86164 * np.sin(lat * np.pi / 180)
        dx, dy = lonlat2dxdy(lon, lat)
    else:
        f = State.f
        dx = State.DX
        dy = State.DY

    ssh_shapelen = len(ssh.shape)
    if ssh_shapelen == 2:
        _dx = dx[1:-1,1:-1]
        _dy = dy[1:-1,1:-1]
    elif ssh_shapelen == 3:
        ssh = np.moveaxis(ssh, 0, -1)
        f = f[:, :, np.newaxis]
        _dx = dx[1:-1,1:-1, np.newaxis]
        _dy = dy[1:-1,1:-1, np.newaxis]

    rv = np.zeros_like(ssh) * np.nan
    rv[1:-1,1:-1] = g / f[1:-1,1:-1] * \
        ((ssh[2:,1:-1] + ssh[:-2,1:-1] - 2 * ssh[1:-1,1:-1]) / _dy**2 \
        + (ssh[1:-1,2:] + ssh[1:-1,:-2] - 2 * ssh[1:-1,1:-1]) / _dx**2)
    if norm:
        rv /= f

    if xac is not None:
        rv = _masked_edge(rv, xac)

    if ssh_shapelen == 3:
        rv = np.moveaxis(rv, -1, 0)

    return rv


def uv2rv(UV, State=None, lon=None, lat=None, xac=None, norm=False):
    try:
        dx, dy = lonlat2dxdy(lon, lat)
    except Exception:
        dx = State.DX
        dy = State.DY

    u = UV[0]
    v = UV[1]

    uv_shapelen = len(u.shape)
    if uv_shapelen == 2:
        _dx = dx
        _dy = dy
    elif uv_shapelen == 3:
        u = np.moveaxis(u, 0, -1)
        v = np.moveaxis(v, 0, -1)
        _dx = dx[:, :, np.newaxis]
        _dy = dy[:, :, np.newaxis]

    mask = np.isnan(u)
    rv = np.gradient(v, axis=1) / _dx - np.gradient(u, axis=0) / _dy

    if norm:
        f = 4 * np.pi / 86164 * np.sin(lat * np.pi / 180)
        rv /= f

    if xac is not None:
        rv = _masked_edge(rv, xac)

    rv[mask] = np.nan

    if uv_shapelen == 3:
        rv = np.moveaxis(rv, -1, 0)

    return rv


def _masked_edge(var, xac):

    """Mask the edges of the swath gap."""

    if np.any(xac > 0):
        ind_gap = (xac == np.nanmin(xac[xac > 0]))
        if ind_gap.size == var.size:
            if ind_gap.shape != var.shape:
                ind_gap = ind_gap.transpose()
            var[ind_gap] = np.nan
        elif ind_gap.size == var.shape[1]:
            var[:, ind_gap] = np.nan
    if np.any(xac < 0):
        ind_gap = (xac == np.nanmax(xac[xac < 0]))
        if ind_gap.size == var.size:
            if ind_gap.shape != var.shape:
                ind_gap = ind_gap.transpose()
            var[ind_gap] = np.nan
        elif ind_gap.size == var.shape[1]:
            var[:, ind_gap] = np.nan

    return var
