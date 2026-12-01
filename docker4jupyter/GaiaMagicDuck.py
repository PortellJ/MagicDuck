"""
Gaia "Magic Duck" for huge data tables.

It should also be applicable to other astronomical catalogues
or scientific data tables in general.
It's based on a DuckDB persistent database file
(or Parquet files) that must have been prepared beforehand.

Author: Jordi Portell i de Mora (jportell@icc.ub.edu)
"""


import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from astropy.coordinates import SkyCoord
import astropy.units as u
import math as m
import healpy as hp
import warnings
import matplotlib.patheffects as pe
from matplotlib.patches import Ellipse
import datashader as ds
from datashader import transfer_functions as tf



class GaiaMagicDuck:
    """
    Gaia "Magic Duck" for huge data tables.
    Author: Jordi Portell (jportell@icc.ub.edu)

    This class provides functions to easily query huge tables
    using DuckDB and then generate statistics, plots or skymaps.
    It should also be applicable to other astronomical catalogues
    or scientific data tables in general.
    It's based on a DuckDB persistent database file that must have
    been prepared beforehand.

    Attributes
    ----------
    dbfile : str, optional
        String with the DuckDB filename (and full path) to be used.
        It can be "None", so that you can still use this package
        e.g. on Parquet files, or attach different databases, or CSVs, etc.
        That is, allowing you to just use plain SQL on whichever files
        or databases you may have.
        In that case, a NON-PERSISTENT in-memory database will be used.
    maintable : str, optional
        Main DB table to be used (e.g. 'gaia_source').
        It can also be "None" for no pre-configuration at all.
    threads : int, optional
        Number of threads to be used by DuckDB.
    maxram : str, optional
        Maximum RAM (e.g. "'16GB'", beware with the quotation marks) to be used by DuckDB.
    tmpdir : str, optional
        Path to the temporary folder to be used by DuckDB, useful
        for e.g. specifying a fast NVMe disk partition.
    """

    # Rotation ICRS -> Galactic (IAU/Hipparcos definition): v_gal = M @ v_icrs
    _ICRS_TO_GAL = np.array([
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])
    # Mean obliquity of the ecliptic at J2000 (IAU 1976)
    _OBLIQUITY_J2000 = np.radians(23.4392911)

    # Accepted operations and Z-axis scales
    _REDUCTIONS = ('sum', 'mean', 'max', 'min', 'median', 'mode')
    _SCALES = ('linear', 'log', 'sqrt', 'cbrt')

    def __init__(self, dbfile = None, maintable = None, threads = 2, maxram = "'4GB'", tmpdir = None):
        
        print("DuckDB version: " + duckdb.__version__)
        # Check that we've provided the necessary parameters
        if dbfile is None or maintable is None:
            self.con = duckdb.connect()
            self.maintable = None
            print("Note: using non-persistent in-memory DB.")
        else:
            # Connect to our DB, and show its columns for reference.
            self.con = duckdb.connect(dbfile, read_only=True)
            self.maintable = maintable
            self.con.sql("desc " + self.maintable).show(max_rows=500)
        
        self.con.sql("set threads = " + str(threads))
        self.con.sql("set memory_limit = " + maxram)
        if tmpdir is not None:
            self.con.sql("set temp_directory = " + tmpdir)
        self.con.sql("PRAGMA enable_progress_bar;")
        
        # By default, define 'ra' and 'dec' for the skymap queries
        self.ra = 'ra'
        self.dec = 'dec'
        # Also, indicate that they are not quantized
        self.radecq = 1.0
        # Indicate the default HEALPix level for skymaps
        self.hplev = 10
        # Indicate also some default values for the HEALPix column,
        self.hpcol = 'source_id'
        # and for the number of bits to be right-shifted (in the HEALPix column)
        # to properly use it at the level specified above
        self.hp_rsh_bits = 39
        # Finally, indicate that we'll use HEALPix (not RA/DEC) by default
        # (this internal attribute can only be 'radec' or 'healpix')
        self.skymap_option = 'healpix'


    def set_main_parquet(self, path):
        """
        When you have initialized this package with dbfile = None (and only in that case),
        you can invoke this to set the 'main table' to some given Parquet file (or
        to a Hive-partitioned set of Parquet files).
        In this way, you'll be able to use e.g. qget() or qskymap() on that.
        It displays the columns in the file(s) found.
        path : str
            Path and filename of your Parquet file, or
            path and base directory name containing your Hive-partitioned Parquet files.
        """
        self.maintable = path
        self.con.sql("describe select * from read_parquet(" + self.maintable + ")").show(max_rows=500)


    def attachdb(self, dbfile, alias, maintable):
        """
        Attach to an additional DuckDB file identifying it with 'alias'
        and describe the 'maintable' indicated (unless it's None).
        """
        self.con.sql("attach '" + dbfile + "' as " + alias + "(READ_ONLY)")
        if maintable is not None:
            self.con.sql("desc " + alias + "." + maintable).show(max_rows=300)


    def attachdb_for_writing(self, dbfile, alias, maintable):
        """
        Attach to an additional DuckDB file WITH WRITE PERMISSIONS,
        identifying it with 'alias', and describe the 'maintable'
        indicated (unless it's None).
        """
        self.con.sql("attach '" + dbfile + "' as " + alias)
        if maintable is not None:
            self.con.sql("desc " + alias + "." + maintable).show(max_rows=300)


    def quant(self, name, frac):
        """
        Get a string like "(round(name*frac)/frac)", allowing to "quantize"
        some value from a query (good for e.g. histograms to look cleaner)
        """
        return "(round((" + name + ") * " + str(frac) + ") / " + str(frac) + ")"


    def quantlog(self, name, frac):
        """
        Get a string like "(round(log(name)*frac)/frac)", so similar to
        "quant" but already applying a log10
        """
        return "(round(log(" + name + ") * " + str(frac) + ") / " + str(frac) + ")"


    def quantlogoff(self, name, frac, off):
        """
        Get a string like "(round(log(name+off)*frac)/frac)", so similar to
        "quantlog" but adding an offset, in case there can be zeroes or negative values.
        """
        return "(round(log(" + name + "+" + str(off) + ") * " + str(frac) + ") / " + str(frac) + ")"


    def qget(self, sel, cond=None, groupby=None, extra=None, prev=None):
        """
        Run a 'generic' query and get the dataframe (or just show the result, for e.g. "select count").
        Get a string like "select <sel> from <maintable> where <cond> [group by <groupby>]",
        and relay the return (so that we can get e.g. the dataframe).
        'extra' allows to add e.g. "sort by ..."
        'prev' allows to prepend some string, e.g. "COPY (", to e.g. export the result to a CSV
        """
        if (prev != None):
            query = prev + " select " + sel + " from " + self.maintable
        else:
            query = "select " + sel + " from " + self.maintable
        if (cond != None):
            query += " where " + cond
        if (groupby != None):
            query += " group by " + groupby
        if (extra != None):
            query += " " + extra
        # Show the query we've composed, for reference
        print("Running query: " + query)
        return self.con.sql(query)


    def setradec(self, ra, dec, q):
        """
        Set the RA and DEC strings and their quantization (if any).
        After invoking this function, RA/DEC becomes the default approach
        for the skymaps.
        ra : str (e.g. 'ra' or 'Alpha')
        dec : str
        q : 1.0 for no quantization; otherwise, something like 10.0 or 12.0
        """
        self.ra = ra
        self.dec = dec
        self.radecq = q
        self.skymap_option = 'radec'


    def sethpix(self, colname, level, rshbits):
        """
        Set the HEALPix configuration for the skymap queries and plots.
        After invoking this function, HEALPix becomes the default approach
        for the skymaps.
        colname : str (e.g. 'source_id', 'hp16', etc.)
        level : int (the HEALPix level)
        rshbits : int (the number of bits for the right-shift to be
                        applied to 'colname' to reach 'level')
        """
        self.hpcol = colname
        self.hplev = level
        self.hp_rsh_bits = rshbits
        self.skymap_option = 'healpix'


    def qskymap(self, sel, cond):
        """
        Run a query to get a skymap.
        'sel' must indicate what we want to get in each ra/dec bin: "count(*) as counts",
        "MEDIAN(value) as medval", etc.
        'cond' is a standard SQL condition, as in the 'qget' function.
        """
        # RA/DEC option?
        if self.skymap_option == 'radec':
            # If we have the quantized fields:
            if (self.radecq != 1.0):
                query = " select " + self.ra + "/" + str(self.radecq) + " as qra, \
                        " + self.dec + "/" + str(self.radecq) + " as qdec, "
            else:
                query = " select floor(" + self.ra + "*12.0)/12.0 as qra, floor(" + self.dec + "*12.0)/12.0 as qdec, "
            query += sel + " from " + self.maintable
            if (cond != None):
                query += " where " + cond
            query += " group by qra,qdec"
            print("Running query: " + query)
        elif self.skymap_option == 'healpix':
            if (self.hplev - (self.hp_rsh_bits/2) <= 13):
                query = " select (" + self.hpcol + " >> " + str(self.hp_rsh_bits) + ")::INT as hpix, "
            else:
                query = " select (" + self.hpcol + " >> " + str(self.hp_rsh_bits) + ") as hpix, "
            query += sel + " from " + self.maintable
            if (cond != None):
                query += " where " + cond
            query += " group by hpix"
            print("Running query: " + query)
        else:
            raise AttributeError("Invalid skymap option: %s" % self.skymap_option)
        return self.con.sql(query)


    @staticmethod
    def _frame_name(frame):
        """Check the validity of the skymap frame provided"""
        f = str(frame).lower()
        if f in ('icrs', 'equatorial', 'eq', 'radec'):
            return 'icrs'
        if f in ('galactic', 'gal'):
            return 'galactic'
        if f in ('ecliptic', 'ecl'):
            return 'ecliptic'
        raise ValueError(f"Unknown frame '{frame}' (use 'galactic', 'equatorial' or 'ecliptic')")


    @classmethod
    def _frame_matrix(cls, frame):
        """3x3 rotation M such that v_frame = M @ v_icrs (directions only).

        The ecliptic is the J2000 mean ecliptic; astropy's 'barycentrictrueecliptic' differs from
        it by well under an arcminute, far below the size of a map pixel.
        """
        f = cls._frame_name(frame)
        if f == 'icrs':
            return np.eye(3)
        if f == 'galactic':
            return cls._ICRS_TO_GAL
        c, s = np.cos(cls._OBLIQUITY_J2000), np.sin(cls._OBLIQUITY_J2000)
        return np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=float)


    def _hammer_trf(self, lon, lat):
        """Hammer-Aitoff forward projection (radians) -> x in [-2, 2], y in [-1, 1]."""
        deno = np.sqrt(1 + np.cos(lat) * np.cos(lon / 2))
        deno = np.maximum(deno, 1e-9)
        x = (2 * np.cos(lat) * np.sin(lon / 2)) / deno
        y = np.sin(lat) / deno
        return x, y


    @staticmethod
    def _hammer_inverse(x, y):
        """Inverse of _hammer_trf.  Returns (inside_mask, lon, lat) in radians."""
        z2 = 1.0 - x ** 2 / 8.0 - y ** 2 / 2.0
        inside = z2 >= 0.5
        z = np.sqrt(np.clip(z2, 0.0, None))
        xs, ys = np.sqrt(2.0) * x, np.sqrt(2.0) * y
        lon = 2.0 * np.arctan2(z * xs, 2.0 * (2.0 * z2 - 1.0))
        lat = np.arcsin(np.clip(z * ys, -1.0, 1.0))
        return inside, lon, lat


    @classmethod
    def _aggregate_hpix(cls, hpix, values, shift, how):
        """Degrade nested HEALPix indices by `shift` bits (2 bits per level) and reduce.

        Returns (sorted unique cell indices, reduced values).
        """
        hpix = np.asarray(hpix, dtype=np.int64)
        values = np.asarray(values, dtype=float)
        ok = np.isfinite(values) & (hpix >= 0)
        df = pd.DataFrame({'k': hpix[ok] >> shift, 'v': values[ok]})
        if df.empty:
            raise ValueError("No finite data to plot")
        if how == 'mode':
            cnt = df.groupby(['k', 'v'], sort=True).size().rename('n').reset_index()
            cnt = cnt.sort_values(['k', 'n', 'v'], ascending=[True, False, True])
            cnt = cnt.drop_duplicates('k')
            return cnt['k'].to_numpy(np.int64), cnt['v'].to_numpy(float)
        res = getattr(df.groupby('k', sort=True)['v'], how)()
        return res.index.to_numpy(np.int64), res.to_numpy(float)


    def _render_skymap(self, keys, vals, nside, frame, rot_rad, redfunc, W, H, ss):
        """Inverse-map the aggregated HEALPix cells onto a W x H Hammer-Aitoff raster.

        Returns (data, coverage), both (H, W): `data` has NaN where there is no value,
        `coverage` is the fraction of the pixel lying inside the map ellipse (for anti-aliased edges).
        """
        Minv = self._frame_matrix(frame).T          # frame -> ICRS (HEALPix frame)
        dx, dy = 4.0 / W, 2.0 / H
        xc = -2.0 + (np.arange(W) + 0.5) * dx
        yc = 1.0 - (np.arange(H) + 0.5) * dy
        offs = (np.arange(ss) + 0.5) / ss - 0.5
        n = H * W

        tot, nhit, nin = np.zeros(n), np.zeros(n), np.zeros(n)
        ext = np.full(n, np.nan) if redfunc in ('max', 'min') else None
        fext = np.fmax if redfunc == 'max' else np.fmin
        stack = np.full((ss * ss, n), np.nan) if redfunc == 'median' else None
        centre = np.full(n, np.nan) if redfunc == 'mode' else None
        kc, k = (ss * ss) // 2, 0

        # dense lookup table over all cells (up to ~0.5 GB) when affordable, else binary search
        npix_agg = 12 * nside * nside
        dense = None
        if npix_agg <= 64_000_000:
            dense = np.full(npix_agg, np.nan)
            dense[keys] = vals

        for oy in offs:
            for ox in offs:
                X, Y = np.meshgrid(xc + ox * dx, yc + oy * dy)
                inside, lon, lat = self._hammer_inverse(X.ravel(), Y.ravel())
                idx = np.flatnonzero(inside)
                lam = -lon[idx] - rot_rad          # sky longitude in the map frame (east to the left)
                cl = np.cos(lat[idx])
                vm = np.vstack([cl * np.cos(lam), cl * np.sin(lam), np.sin(lat[idx])])
                vi = Minv @ vm
                pix = hp.vec2pix(nside, vi[0], vi[1], vi[2], nest=True)
                if dense is not None:
                    v = dense[pix]                      # O(1) gather, much faster than a binary search
                else:
                    pos = np.minimum(np.searchsorted(keys, pix), keys.size - 1)
                    v = np.where(keys[pos] == pix, vals[pos], np.nan)
                hit = ~np.isnan(v)

                nin[idx] += 1
                nhit[idx] += hit
                tot[idx] += np.where(hit, v, 0.0)
                if ext is not None:
                    ext[idx] = fext(ext[idx], v)
                if stack is not None:
                    stack[k, idx] = v
                if centre is not None and k == kc:
                    centre[idx] = v
                k += 1

        with np.errstate(invalid='ignore', divide='ignore'):
            if redfunc == 'sum':
                # value summed over the whole output pixel: mean cell value x cells per pixel
                n_inside_full = 2.0 * np.pi / (dx * dy)
                cells_per_pixel = 12.0 * nside ** 2 / n_inside_full
                data = tot / np.maximum(nin, 1) * cells_per_pixel
                data[nhit == 0] = np.nan
            elif redfunc == 'mean':
                data = tot / nhit
            elif redfunc in ('max', 'min'):
                data = ext
            elif redfunc == 'median':
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    data = np.nanmedian(stack, axis=0)
            else:  # mode
                data = centre
        data = np.where(nin > 0, data, np.nan)
        return data.reshape(H, W), (nin / (ss * ss)).reshape(H, W)


    # Per-area units allowed
    _AREA_LABELS = {'deg2': 'deg$^2$', 'arcmin2': 'arcmin$^2$', 'arcsec2': 'arcsec$^2$', 'sr': 'sr'}
    _SR_TO_UNIT = {'deg2': (180.0 / np.pi) ** 2, 'arcmin2': (180.0 * 60.0 / np.pi) ** 2,
                   'arcsec2': (180.0 * 3600.0 / np.pi) ** 2, 'sr': 1.0}


    @classmethod
    def _area_divisor(cls, redfunc, lev_ref, n_inside_full, unit):
        """Area (in `unit`) by which the rendered raster is divided to get a surface density.

        'sum' raster values are totals per output pixel -> divide by the pixel area (the map is
        equal-area: 4*pi sr spread over n_inside_full pixels).  The other reductions are per-cell
        values at the data level -> divide by the area of one data-level HEALPix cell.
        """
        if unit not in cls._SR_TO_UNIT:
            raise ValueError(f"area_unit must be one of {tuple(cls._SR_TO_UNIT)}")
        if redfunc == 'sum':
            area_sr = 4.0 * np.pi / n_inside_full
        else:
            area_sr = 4.0 * np.pi / (12.0 * 4.0 ** lev_ref)
        return area_sr * cls._SR_TO_UNIT[unit]


    # skymap graticule
    def _draw_graticule(self, ax, map_frame, grid_frame, rot_rad, step, labels,
                        color, alpha, lw, fontsize):
        R = self._frame_matrix(map_frame) @ self._frame_matrix(grid_frame).T
        same = self._frame_name(map_frame) == self._frame_name(grid_frame)

        def project(lam_g, lat_g):
            lam_g, lat_g = np.broadcast_arrays(np.asarray(lam_g, float), np.asarray(lat_g, float))
            cl = np.cos(lat_g)
            w = R @ np.vstack([cl * np.cos(lam_g), cl * np.sin(lam_g), np.sin(lat_g)])
            lam = np.arctan2(w[1], w[0])
            b = np.arcsin(np.clip(w[2], -1, 1))
            lon = (-(lam + rot_rad) + np.pi) % (2 * np.pi) - np.pi
            x, y = self._hammer_trf(lon, b)
            return lon, x, y

        def draw(lam_g, lat_g):
            lon, x, y = project(lam_g, lat_g)
            brk = np.flatnonzero(np.abs(np.diff(lon)) > 1.5 * np.pi) + 1   # cut lines at the seam
            ax.plot(np.insert(x, brk, np.nan), np.insert(y, brk, np.nan), color=color,
                    alpha=alpha, lw=lw, solid_capstyle='butt', zorder=3)

        meridians = np.arange(0.0, 360.0, step)
        parallels = np.arange(-90.0 + step, 90.0 - 1e-9, step)
        lat_line = np.radians(np.linspace(-90, 90, 721))
        lon_line = np.radians(np.linspace(0, 360, 1441))
        for m_ in meridians:
            draw(np.radians(m_), lat_line)
        for p_ in parallels:
            draw(lon_line, np.radians(p_))

        ax.add_patch(Ellipse((0, 0), 4, 2, fill=False, ec=color, lw=lw * 1.5, alpha=min(1, alpha + 0.3),
                             zorder=4))

        if labels and same:
            halo = [pe.withStroke(linewidth=2.0, foreground='white')]
            for m_ in meridians:
                lon, x, y = project(np.radians(m_), 0.0)
                if abs(lon[0]) > np.radians(175):
                    continue
                ax.text(x[0], y[0] + 0.015, f"{m_:g}°", fontsize=fontsize, ha='center', va='bottom',
                        color='k', path_effects=halo, zorder=5)
            for p_ in np.concatenate([parallels]):
                lat = np.radians(p_)
                txt = "0°" if p_ == 0 else f"{p_:+g}°"
                ax.text(-2 * np.cos(lat) - 0.03, np.sin(lat), txt, fontsize=fontsize,
                        ha='right', va='center', color='k', zorder=5)


    def plotsky(self, radec, pmap, redfunc='sum', binscale='linear',
                clabel=None, title=None, cmin=None, cmax=None, cmap='turbo',
                tofile=None, doecliptic=False, doequat=False, rot=0, grid=False,
                raster_width=None, fig_scale=0.75,
                grid_step=30, grid_labels=True, grid_color='k', grid_alpha=0.35, grid_lw=0.6,
                dpi=150, supersample=3, cells_per_pixel=4, nodata_color='none',
                hplev=None, return_fig=False, per_area=False, area_unit='deg2'):
        """All-sky Hammer-Aitoff map from HEALPix (or ra/dec) data.

        radec        DataFrame with column 'hpix' (nested HEALPix index at level `hplev`) when
                     self.skymap_option == 'healpix', otherwise columns 'qra', 'qdec' (degrees, ICRS).
        pmap         values to plot, one per row of `radec`.
        redfunc      'sum' | 'mean' | 'max' | 'min' | 'median' | 'mode'.  'sum' is the total per
                     *output pixel* (like Datashader's ds.sum), so it depends on raster_width.
        binscale     'linear' | 'log' | 'sqrt' | 'cbrt' (image and colour bar share the same norm).
        doecliptic / doequat   map frame (default: Galactic).  rot: rotation of the central longitude (deg).
        grid         False | True (graticule in the map frame) | 'galactic' | 'equatorial' | 'ecliptic'
                     (graticule in another frame, e.g. an equatorial grid over a Galactic map).
        grid_step    graticule spacing in degrees; grid_labels only for graticules in the map frame.
        raster_width width of the raster in pixels; None = match the final figure size (recommended).
        supersample  sub-pixel samples per axis (3 -> 9 samples per pixel).
        cells_per_pixel  target number of HEALPix cells per output pixel (the data are degraded to
                     roughly this resolution, never above the data level).
        nodata_color colour for pixels inside the map without data ('none' = transparent).
        return_fig   return (fig, ax) instead of None.
        per_area     if True, show the quantity per unit solid angle (colour bar, cmin and cmax are then
                     in those units).  'sum': total per area, independent of raster_width and of the
                     level the data are degraded to (e.g. counts per deg^2).  'mean'/'median'/'max'/
                     'min'/'mode': the per-cell value divided by the area of one *data-level* cell, which
                     is only meaningful for extensive quantities (counts, flux), not for e.g. a mean
                     magnitude.  Note that cells missing from the data are skipped, not counted as 0.
        area_unit    'deg2' | 'arcmin2' | 'arcsec2' | 'sr'.
        """
        if redfunc not in self._REDUCTIONS:
            raise ValueError(f"redfunc must be one of {self._REDUCTIONS}")
        if binscale not in self._SCALES:
            raise ValueError(f"binscale must be one of {self._SCALES}")

        if doecliptic:
            frame = 'ecliptic'
        elif doequat:
            frame = 'icrs'
        else:
            frame = 'galactic'
        rot_rad = np.radians(rot)

        # ---- raster geometry (square pixels, ellipse 2:1 filling [-2,2]x[-1,1]) ----
        fig_width = 16.18 * fig_scale
        fig_height = 10.0 * fig_scale
        if raster_width is None:
            raster_width = int(fig_width * dpi * 0.9)
        W = max(200, int(round(raster_width / 2.0)) * 2)
        H = W // 2
        ss = max(1, int(supersample))

        # ---- choose the HEALPix level to aggregate at ----
        n_inside_full = 2.0 * np.pi / ((4.0 / W) * (2.0 / H))
        lev_target = int(np.ceil(0.5 * np.log2(n_inside_full * cells_per_pixel / 12.0)))
        lev_target = max(0, lev_target)

        values = np.asarray(pmap, dtype=float).ravel()
        if self.skymap_option == 'healpix':
            lev_data = self.hplev if hplev is None else hplev
            hpix = np.asarray(radec['hpix'], dtype=np.int64).ravel()
            lev = min(lev_data, lev_target)
            shift = 2 * (lev_data - lev)
            lev_ref = lev_data
        else:
            lev = min(lev_target, 13)
            lev_ref = lev
            ra = np.asarray(radec['qra'], dtype=float).ravel()
            dec = np.asarray(radec['qdec'], dtype=float).ravel()
            good = np.isfinite(ra) & np.isfinite(dec)
            hpix = np.full(ra.shape, -1, dtype=np.int64)
            hpix[good] = hp.ang2pix(2 ** lev, ra[good], dec[good], nest=True, lonlat=True)
            shift = 0
        if hpix.shape != values.shape:
            raise ValueError("radec and pmap must have the same length")
        nside = 2 ** lev
        keys, vals = self._aggregate_hpix(hpix, values, shift, redfunc)

        data, cover = self._render_skymap(keys, vals, nside, frame, rot_rad, redfunc, W, H, ss)

        if per_area:
            data = data / self._area_divisor(redfunc, lev_ref, n_inside_full, area_unit)
            if clabel is not None:
                clabel = f"{clabel} [per {self._AREA_LABELS[area_unit]}]"

        # ---- colour scale ----
        finite = data[np.isfinite(data)]
        if binscale == 'log':
            finite = finite[finite > 0]
        if cmin is None:
            cmin = finite.min() if finite.size else (1.0 if binscale == 'log' else 0.0)
        if cmax is None:
            cmax = finite.max() if finite.size else cmin + 1.0
        if cmax <= cmin:
            cmax = cmin * 1.01 if cmin > 0 else cmin + 1.0
        if binscale == 'log':
            norm = mcolors.LogNorm(vmin=cmin, vmax=cmax)
        elif binscale == 'sqrt':
            norm = mcolors.PowerNorm(0.5, vmin=cmin, vmax=cmax)
        elif binscale == 'cbrt':
            norm = mcolors.PowerNorm(1. / 3., vmin=cmin, vmax=cmax)
        else:
            norm = mcolors.Normalize(vmin=cmin, vmax=cmax)

        final_cmap = plt.get_cmap(cmap).copy()
        final_cmap.set_bad(nodata_color)
        masked = np.ma.masked_invalid(data)
        if binscale == 'log':
            masked = np.ma.masked_where(data <= 0, masked)
        rgba = final_cmap(norm(masked))
        rgba[..., 3] = rgba[..., 3] * cover          # anti-aliased ellipse edge

        # ---- figure ----
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi, facecolor='white')
        ax.imshow(rgba, extent=(-2, 2, -1, 1), origin='upper', interpolation='antialiased',
                  aspect='equal', zorder=1)
        if grid:
            gframe = frame if grid is True else self._frame_name(grid)
            self._draw_graticule(ax, frame, gframe, rot_rad, grid_step, grid_labels,
                                 grid_color, grid_alpha, grid_lw, fontsize=max(6.0, 10.0 * fig_scale))
            ax.set_xlim(-2.2, 2.05)
            ax.set_ylim(-1.05, 1.05)
        else:
            ax.set_xlim(-2.0, 2.0)
            ax.set_ylim(-1.0, 1.0)
        ax.set_axis_off()
        if title is not None:
            ax.set_title(title, color='black', fontsize=14)  # TODO adjust font size depending on fig width

        if clabel is not None:
            sm = plt.cm.ScalarMappable(cmap=final_cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.023, pad=0.03)
            cbar.set_label(clabel, color='black')
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='black')

        fig.tight_layout(pad=0)

        if tofile is not None:
            fig.savefig(tofile, bbox_inches='tight', pad_inches=0.1, dpi=dpi, facecolor='white')
            if not return_fig:
                plt.close(fig)
        elif not return_fig:
            plt.show()
        if return_fig:
            return fig, ax





    def _hammer_trf_ds(self, lon, lat):
        """
        Ancillary function,
        same as _hammer_trf() but for the datashader-based plotsky.
        DEPRECATED
        """
        deno = np.sqrt(1 + np.cos(lat) * np.cos(lon / 2))
        # Clip to avoid division by zero at the poles of the projection
        deno = np.maximum(deno, 1e-9)
        x = (2 * np.cos(lat) * np.sin(lon / 2)) / deno
        y = (np.sin(lat)) / deno
        return x, y


    def plotsky_ds(self, radec, pmap, redfunc='sum', binscale='linear',
                           clabel=None, title=None, cmin=None, cmax=None, cmap='turbo',
                           tofile=None, doecliptic=False, doequat=False, rot=0, grid=False,
                           raster_width=1200, fig_scale=0.75):
        """
        Plots a skymap in Galactic or Ecliptic coordinates using Datashader for high performance.
        DEPRECATED

        Parameters
        ----------
        radec : DataFrame
            DataFrame with quantized coordinates, e.g., 'qra', 'qdec', and the value to plot.
        pmap : array
            Pixel map, i.e. values per ra/dec bin (in principle from the same dataframe), e.g. skymap['counts']
        redfunc : str, optional
            Reduce function to be used: 'mean' or 'sum' (see https://datashader.org/api.html#reductions)
        binscale : str, optional
            'cbrt' for cube root color scale, 'log' for logarithmic, or 'linear'.
        clabel : str, optional
            Label for the colorbar (e.g. 'source counts'). If not provided, no colorbar will be generated.
        title : str, optional
            Label for the plot title.
        cmin, cmax : float, optional
            Min/max values for the color scale. It will clamp the pmap values before plotting them.
        cmap : str, optional
            Matplotlib colormap name. Some recommended ones: 'turbo', 'Greys_r', 'inferno', 'gist_ncar'...
            (you can add "_r" to reverse the map)
        tofile : str, optional
            PNG filename to save the figure instead of showing it.
        doecliptic : bool, optional
            True for Ecliptic coordinates, False for Galactic or Equatorial.
        doequat : bool, optional
            True for Equatorial coordinates, False for Galactic.
        rot : float, optional
            Longitude rotation in degrees.
        grid : bool
            Plot the grid (TODO pending to implement, no effect for now)
        raster_width : int, optional
            The width of the output raster image in pixels. Too high values for too few datapoints will lead to aliasing.
        fig_scale : float, optional
            The figure scale, to get larger (e.g. 2.0) or smaller (e.g. 0.5) plots.
        """

        # Print some info on the map received:
        print("Mean of values: ", np.mean(pmap.values))
        print("Median of values: ", np.median(pmap.values))
        rse = 0.390152 * ((np.percentile(pmap.values, 90)) - (np.percentile(pmap.values, 10)))
        print("RSE of values: ", rse)
        print("Sum of values: ", np.sum(pmap.values))
        print("Getting coordinates...")
        
        # HEALPix-based?
        if self.skymap_option == 'healpix':
            # Get NSIDE from the healpix level
            nside = pow(2,self.hplev)
            ra, dec = hp.pixelfunc.pix2ang(nside, radec['hpix'], nest=True, lonlat=True)
            coords = SkyCoord(ra=ra * u.deg,
                            dec=dec * u.deg,
                            frame='icrs',
                            unit=u.deg)
        else:
            # RA/DEC based
            coords = SkyCoord(ra=radec['qra'].values * u.deg,
                            dec=radec['qdec'].values * u.deg,
                            frame='icrs')
        
        if doecliptic:
            newcoords = coords.barycentrictrueecliptic
            lon_shifted = newcoords.lon + rot * u.deg
            # The negation is important for the conventional sky-map orientation
            lon = -(lon_shifted.wrap_at(180 * u.deg).radian)
            lat = newcoords.lat.radian
        elif doequat:
            newcoords = coords.icrs
            ra_shifted = newcoords.ra + rot * u.deg
            # The negation is important for the conventional sky-map orientation
            lon = -(ra_shifted.wrap_at(180 * u.deg).radian)
            lat = newcoords.dec.radian
        else:
            newcoords = coords.galactic
            l_shifted = newcoords.l + rot * u.deg
            # The negation is important for the conventional sky-map orientation
            lon = -(l_shifted.wrap_at(180 * u.deg).radian)
            lat = newcoords.b.radian

        print("Transforming to Hammer projection...")
        hammer_x, hammer_y = self._hammer_trf_ds(lon, lat)

        # --- DATASHADER PIPELINE ---
        print("Preparing plot...")
        # Create a new DataFrame for Datashader with projected coords and values
        plot_df = pd.DataFrame({
            'hammer_x': hammer_x,
            'hammer_y': hammer_y,
            'value': pmap.values
        })
        plot_height = int(raster_width / 1.95)
        # Define the canvas bounds. Hammer projection is roughly within [-2*sqrt(2), 2*sqrt(2)]
        # but we use a slightly smaller range based on typical plots.
        x_range = (-2.05, 2.05)
        y_range = (-1.05, 1.05)
        canvas = ds.Canvas(plot_width=raster_width, plot_height=plot_height,
                        x_range=x_range, y_range=y_range)
        # canvas.points(), instead of canvas.raster(), which allows to
        # correctly handle a DataFrame with x, y, and value columns.
        if redfunc == 'sum':
            agg = canvas.points(plot_df, x='hammer_x', y='hammer_y', agg=ds.sum('value'))
        elif redfunc == 'mean':
            agg = canvas.points(plot_df, x='hammer_x', y='hammer_y', agg=ds.mean('value'))
        elif redfunc == 'max':
            agg = canvas.points(plot_df, x='hammer_x', y='hammer_y', agg=ds.max('value'))
        elif redfunc == 'min':
            agg = canvas.points(plot_df, x='hammer_x', y='hammer_y', agg=ds.min('value'))
        elif redfunc == 'mode':
            agg = canvas.points(plot_df, x='hammer_x', y='hammer_y', agg=ds.mode('value'))
        # TODO we may add other reduction functions if needed

        # Extract non-NaN values from the aggregated data for auto-ranging
        valid_agg_data = agg.where(np.isfinite(agg)).values.flatten()
        valid_agg_data = valid_agg_data[np.isfinite(valid_agg_data)]
        # Handle auto-ranging for cmin/cmax if not provided
        how = binscale
        if cmin is None:
            if how in ['log', 'cbrt']: # Scales that require positive numbers
                positive_data = valid_agg_data[valid_agg_data > 0]
                cmin = positive_data.min() if len(positive_data) > 0 else 1  # TODO maybe better e.g. 1e-6? To be tested
            else:
                cmin = valid_agg_data.min() if len(valid_agg_data) > 0 else 0
        if cmax is None:
            cmax = valid_agg_data.max() if len(valid_agg_data) > 0 else cmin
        # Generate the shaded plot
        final_cmap = plt.get_cmap(cmap)
        if how == 'cbrt':  # span not supported in cbrt (yet)
            img = tf.shade(agg, cmap=final_cmap, how=how)
        else:
            img = tf.shade(agg, cmap=final_cmap, how=how, span=[cmin,cmax])

        # Matplotlib display
        print("Creating figure...")
        fig_width = 16.18 * fig_scale
        fig_height = 10.0 * fig_scale
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor='white')
        ax.imshow(img.to_pil()) # Display the Datashader image
        ax.set_axis_off()
        if title is not None:
            ax.set_title(title, color='black', fontsize=14)  # TODO adjust font size depending on fig width

        # Manually create a colorbar
        if clabel is not None:
            if how == 'log':
                norm = mcolors.LogNorm(vmin=cmin, vmax=cmax)
            elif how == 'cbrt':
                # Use PowerNorm with a gamma of 1/3 for cube-root scaling
                norm = mcolors.PowerNorm(gamma=1./3., vmin=cmin, vmax=cmax)
            else: # 'linear'
                norm = mcolors.Normalize(vmin=cmin, vmax=cmax)
            sm = plt.cm.ScalarMappable(cmap=final_cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.023, pad=0.03)
            cbar.set_label(clabel, color='black')
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='black')

        fig.tight_layout(pad=0)

        if tofile is not None:
            print(f"Storing to {tofile}...")
            plt.savefig(tofile, bbox_inches='tight', pad_inches=0.1, dpi=150, facecolor='white')
        else:
            print("Showing plot...")
            plt.show()

        print("Done!")





    def qdenmed(self, x, xres, xname, y, yres, yname, cond, logx=False, logy=False, offx=0.0, offy=0.0):
        """
        Run a query (actually 2 queries) to get a density plot plus a running median.
        'cond' is a standard SQL condition, as in the 'query' function.
        It returns the density plot dataframe and the running-median dataframe, in this order.
        """
        # Construct first query (density plot)
        if (logx):
            query = self.quantlogoff(x, xres, offx) + " as " + xname + ", "
        else:
            query = self.quant(x, xres) + " as " + xname + ", "
        if (logy):
            query += self.quantlogoff(y, yres, offy) + " as " + yname + ", "
        else:
            query += self.quant(y, yres) + " as " + yname + ", "
        query += "count(*) as counts"
        # Run first query
        denmap = self.qget(query, cond, groupby = xname + "," + yname).df()
        # Construct second query (running median)
        if (logx):
            query = self.quantlogoff(x, xres, offx) + " as " + xname + ", "
        else:
            query = self.quant(x, xres) + " as " + xname + ", "
        if (logy):
            query += "MEDIAN(" + self.quantlogoff(y, yres, offy) + ") as " + yname + ", "
        else:
            query += "MEDIAN(" + self.quant(y, yres) + ") as " + yname + " "
        # Run second query
        medmap = self.qget(query, cond, groupby = xname, extra = "order by " + xname).df()
        return denmap, medmap


    def plotdenmed(self, denmap, medmap, xname, yname, title, xlabel, ylabel,
                   xrange=None, yrange=None, xstep=None, ystep=None, cmap='turbo'):
        """
        Plot a density map plus its running median.
        """
        plt.figure(figsize=(12, 8))
        h = plt.hexbin(denmap[xname],denmap[yname],C=denmap['counts'], gridsize=400, cmap=cmap,\
                       reduce_C_function=np.sum, bins="log", antialiased=False)
        cbar = plt.colorbar(h, orientation="vertical", fraction=0.04, pad=0.04)
        cbar.set_label("Counts")
        plt.plot(medmap[xname],medmap[yname],'indigo',linewidth=2)
        if xrange!=None:
            plt.xlim(xrange[0], xrange[1])
            if xstep!=None:
                plt.xticks(np.arange(xrange[0], xrange[1], xstep))
        if yrange!=None:
            plt.ylim(yrange[0], yrange[1])
            if ystep!=None:
                plt.yticks(np.arange(yrange[0], yrange[1], ystep))
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True)

