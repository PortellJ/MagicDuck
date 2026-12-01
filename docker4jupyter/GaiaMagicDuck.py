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
from scipy import sparse
from scipy.ndimage import gaussian_filter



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
            ax.set_title(title, color='black', fontsize=max(18.0, 14.0 * fig_scale))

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



    @classmethod
    def _detect_step(v):
        """
        Helper for plot_den2d:
        Quantisation step of a coordinate column (smallest gap between distinct values)
        """
        u = np.unique(v)
        if u.size < 2:
            raise ValueError("Cannot detect the quantisation step from a single value; pass it explicitly")
        d = np.diff(u)
        d = d[d > 1e-9 * max(np.ptp(u), 1e-300)]
        step = float(d.min())
        off = np.abs(u / step - np.rint(u / step))
        if np.max(off) > 1e-3:
            warnings.warn("Values do not sit on a lattice k*step with the detected step "
                        f"({step:g}); pass xstep/ystep explicitly", stacklevel=3)
        return step


    @classmethod
    def _overlap_matrix(edges_u, n_in):
        """
        Helper for plot_den2d:
        Sparse (n_out x n_in) matrix: fraction of input cell i (unit width) covered by output bin o.
        `edges_u` are the output bin edges expressed in input-cell units (0 = lower edge of cell 0).
        """
        u = np.clip(edges_u, 0.0, n_in)
        u0, u1 = u[:-1], u[1:]
        lo = np.floor(u0).astype(np.int64)
        hi = np.maximum(np.ceil(u1).astype(np.int64), lo + 1)
        cnt = hi - lo
        rows = np.repeat(np.arange(u0.size), cnt)
        first = np.repeat(np.cumsum(cnt) - cnt, cnt)
        cols = np.repeat(lo, cnt) + (np.arange(rows.size) - first)
        ov = np.minimum(u1[rows], cols + 1.0) - np.maximum(u0[rows], cols.astype(float))
        keep = (ov > 0) & (cols < n_in)
        return sparse.csr_matrix((ov[keep], (rows[keep], cols[keep])), shape=(u0.size, n_in))


    @classmethod
    def density2d_array(x, y, w, xstep=None, ystep=None, xlim=None, ylim=None,
                        bins=(900, 600), binsize=None, smooth=0.0, density=False):
        """
        Helper for plot_den2d:
        Area-weighted 2-D histogram of lattice data.

        x, y, w     coordinates (cell centres, on a lattice of spacing xstep/ystep) and the weight
                    (counts) of each occupied cell.  Missing cells count as zero.
        xlim, ylim  output range (default: data range, padded by half a cell).
        bins        (nx, ny) number of output bins, or binsize=(dx, dy) in data units (overrides bins).
        smooth      optional Gaussian smoothing, sigma in output bins.
        density     if True, divide by the bin area -> counts per unit x per unit y.

        Returns (H, extent) with H of shape (ny, nx) (row 0 = lowest y) and extent=(x0, x1, y0, y1).
        """
        x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(w, float)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
        x, y, w = x[ok], y[ok], w[ok]
        if x.size == 0:
            raise ValueError("No finite data to plot")
        xstep = self._detect_step(x) if xstep is None else float(xstep)
        ystep = self._detect_step(y) if ystep is None else float(ystep)

        ix = np.rint(x / xstep).astype(np.int64)
        iy = np.rint(y / ystep).astype(np.int64)

        # visible range (in data units); default = full extent of the cells
        x0 = (ix.min() - 0.5) * xstep if xlim is None else float(xlim[0])
        x1 = (ix.max() + 0.5) * xstep if xlim is None else float(xlim[1])
        y0 = (iy.min() - 0.5) * ystep if ylim is None else float(ylim[0])
        y1 = (iy.max() + 0.5) * ystep if ylim is None else float(ylim[1])
        if not (x1 > x0 and y1 > y0):
            raise ValueError("Empty plot range")

        # keep only the cells overlapping the range, then densify (range-limited -> bounded memory)
        cx0, cx1 = int(np.floor(x0 / xstep + 0.5)), int(np.ceil(x1 / xstep - 0.5))
        cy0, cy1 = int(np.floor(y0 / ystep + 0.5)), int(np.ceil(y1 / ystep - 0.5))
        sel = (ix >= cx0) & (ix <= cx1) & (iy >= cy0) & (iy <= cy1)
        ix, iy, w = ix[sel], iy[sel], w[sel]
        nx_in, ny_in = cx1 - cx0 + 1, cy1 - cy0 + 1
        if nx_in * ny_in > 4e8:
            raise MemoryError(f"Lattice of {nx_in} x {ny_in} cells is too large; restrict xlim/ylim "
                            "or coarsen the quantisation in the query")
        A = np.bincount((iy - cy0) * nx_in + (ix - cx0), weights=w,
                        minlength=nx_in * ny_in).reshape(ny_in, nx_in)

        if binsize is not None:
            nx = max(1, int(round((x1 - x0) / binsize[0])))
            ny = max(1, int(round((y1 - y0) / binsize[1])))
        else:
            nx, ny = int(bins[0]), int(bins[1])
        ex = np.linspace(x0, x1, nx + 1)
        ey = np.linspace(y0, y1, ny + 1)

        # output edges in lattice-cell units (cell k spans [k-0.5, k+0.5]*step -> u in [k-cx0, k-cx0+1])
        ux = ex / xstep + 0.5 - cx0
        uy = ey / ystep + 0.5 - cy0
        if (x1 - x0) / nx < xstep or (y1 - y0) / ny < ystep:
            warnings.warn(f"Output bins ({(x1-x0)/nx:.3g} x {(y1-y0)/ny:.3g}) are finer than the data "
                        f"quantisation ({xstep:g} x {ystep:g}): the image will look blocky.  "
                        "Use fewer bins, or quantise more finely in the query.", stacklevel=2)

        Rx = self._overlap_matrix(ux, nx_in)
        Ry = self._overlap_matrix(uy, ny_in)
        H = Ry @ (Rx @ A.T).T          # (ny, nx) counts per output bin; the product of weights is exact
        if smooth and smooth > 0:
            H = gaussian_filter(H, sigma=smooth, mode='nearest')
        if density:
            H = H / (((x1 - x0) / nx) * ((y1 - y0) / ny))
        return H, (x0, x1, y0, y1)


    def plot_den2d(self, df, x, y, weight, xstep=None, ystep=None,
                    xlim=None, ylim=None, bins=None, binsize=None, norm='log', mincnt=3,
                    cmap='turbo', smooth=0.0, density=False, vmin=None, vmax=None,
                    figsize=(12, 8), dpi=100, xlabel=None, ylabel=None, clabel=None, title=None,
                    invert_x=False, invert_y=False, colorbar=True, ax=None, tofile=None,
                    facecolor='white'):
        """
        Aliasing-free 2-D density plot from pre-binned (quantised) data,
        viz. a lattice histogram (columns x, y, weight), e.g. a DuckDB 'GROUP BY' result.

        The input can be any DataFrame-like with 3 columns.

        norm      'log' | 'linear' | 'sqrt' | 'cbrt'.
        mincnt    bins with fewer summed counts (or less density if density=True) are left blank.
        bins      (nx, ny); default: about 80 % of the figure's pixel size, i.e. ~1 bin per screen pixel.
        binsize   (dx, dy) in data units, alternative to `bins`.
        smooth    Gaussian sigma in output bins (0 = none).
        density   True -> counts per unit x per unit y, instead of counts per bin.
        Returns (fig, ax, H, extent).

        Why hexbin shows moire
        ----------------------
        The query rounds both coordinates to a regular lattice (e.g. 0.01 mag x 0.01 mas).  hexbin then
        assigns every lattice point to the nearest hexagon of *another* regular lattice.  Because the two
        lattices have different periods, the number of data cells that fall inside each hexagon varies
        periodically (the beat pattern = moire), even for a perfectly uniform field.  Nothing in the
        colour scale can fix that; it has to be removed in the binning.

        What this method does instead
        -----------------------------
        The lattice is an exact, piece-wise constant description of the data: each cell is a box of
        width `xstep` x `ystep` centred on its coordinates (that is what rounding means).  The output
        raster is computed by exact area-weighted resampling: every lattice cell hands its counts to the
        output bins in proportion to the overlapped area.  So
        * a uniform field gives exactly uniform bins (no beating, whatever the bin size),
        * total counts are conserved,
        * output bins can have any size (they do not need to be a multiple of the quantisation step),
        * `mincnt` acts on the summed counts of the bin (in hexbin, with C=..., `mincnt` counts the
          number of table rows, not the number of sources).
        """
        xs, ys, ws = (np.asarray(df[c]) for c in (x, y, weight))
        if bins is None and binsize is None:
            bins = (max(100, int(figsize[0] * dpi * 0.8)), max(100, int(figsize[1] * dpi * 0.8)))
        H, ext = self.density2d_array(xs, ys, ws, xstep, ystep, xlim, ylim, (bins or (900, 600)),
                                binsize, smooth, density)

        thr = mincnt if mincnt is not None else 0
        Hm = np.ma.masked_where(~np.isfinite(H) | (H < thr) | ((H <= 0) & (norm == 'log')), H)
        pos = Hm.compressed()
        lo = pos.min() if vmin is None and pos.size else vmin
        hi = pos.max() if vmax is None and pos.size else vmax
        if lo is None or hi is None:
            raise ValueError("Nothing left to plot (check mincnt / ranges)")
        if hi <= lo:
            hi = lo * 1.01 if lo > 0 else lo + 1.0
        if norm == 'log':
            nrm = mcolors.LogNorm(vmin=max(lo, 1e-300), vmax=hi)
        elif norm == 'sqrt':
            nrm = mcolors.PowerNorm(0.5, vmin=lo, vmax=hi)
        elif norm == 'cbrt':
            nrm = mcolors.PowerNorm(1. / 3., vmin=lo, vmax=hi)
        elif norm == 'linear':
            nrm = mcolors.Normalize(vmin=lo, vmax=hi)
        else:
            raise ValueError("norm must be 'log', 'linear', 'sqrt' or 'cbrt'")

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor=facecolor)
        else:
            fig = ax.figure
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad(alpha=0.0)
        im = ax.imshow(Hm, origin='lower', extent=ext, aspect='auto', cmap=cm, norm=nrm,
                    interpolation='antialiased')
        ax.set_xlim(ext[1], ext[0]) if invert_x else ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[3], ext[2]) if invert_y else ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel(xlabel if xlabel is not None else x)
        ax.set_ylabel(ylabel if ylabel is not None else y)
        if title:
            ax.set_title(title)
        if colorbar:
            cbar = fig.colorbar(im, ax=ax, orientation='vertical', fraction=0.04, pad=0.04)
            if clabel is None:
                clabel = (f"{weight} per unit {x} per unit {y}" if density else f"{weight} per bin")
            cbar.set_label(clabel)
        if tofile is not None:
            fig.savefig(tofile, bbox_inches='tight', dpi=dpi, facecolor=facecolor)
        return fig, ax, H, ext
