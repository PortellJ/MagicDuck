"""
Gaia "Magic Duck" for huge data tables.

It should also be applicable to other astronomical catalogues
or scientific data tables in general.
It relies on a DuckDB persistent database file
(or Parquet files) that must have been prepared beforehand,
but it also provides plotting tools to generate high-quality figures.

Author: Jordi Portell (DAPCOM / ICCUB)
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
import re
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MultipleLocator, NullLocator
from IPython.core.magic import register_cell_magic
from IPython import get_ipython
import shlex


class GaiaMagicDuck:
    """
    Gaia "Magic Duck" for huge data tables.
    Author: Jordi Portell (DAPCOM / ICCUB)

    This class provides functions to easily query huge tables
    using DuckDB and then generate statistics, plots or skymaps.
    It should also be applicable to other astronomical catalogues
    or scientific data tables in general.
    It's based on a DuckDB persistent database file that must have
    been prepared beforehand.

    Parameters
    ----------

    dbfile : str, optional
        String with the DuckDB filename (and full path) to be used.
        It can be `None`, so that you can still use this package e.g.
        on Parquet files (see [`set_main_parquet`][GaiaMagicDuck.GaiaMagicDuck.set_main_parquet]),
        or attach different databases, or CSVs, etc.
        That is, it allows you to just use plain SQL on whichever files
        or databases that you may have.
        In such `None` case, a NON-PERSISTENT in-memory database will be used.
        You can also use this `None` option to simply use the plotting methods provided here.

    maintable : str, optional
        Main DB table to be used (e.g. `gaia_source`) for some of the
        convenience methods provided here (e.g. [`qskymap`][GaiaMagicDuck.GaiaMagicDuck.qskymap]).
        It can also be `None` for no pre-configuration at all.

    threads : int, optional
        Number of threads to be used by DuckDB. With 4-8 you should probably have enough.

    maxram : str, optional
        Maximum RAM to be used by DuckDB.

    tmpdir : str, optional
        Path to the temporary folder to be used by DuckDB, useful
        for e.g. specifying a fast NVMe disk partition. It can be especially important
        in setups with limited RAM and/or when working with really huge datasets
        (and/or when running very heavy queries, e.g. with complex joins).

    Notes
    -----

    The default setting for the [`qskymap`][GaiaMagicDuck.GaiaMagicDuck.qskymap] and
    [`plotsky`][GaiaMagicDuck.GaiaMagicDuck.plotsky] functions is to use HEALPix-based
    coordinates (with a level-10 HEALPix resolution). Specifically, it assumes a Gaia-like
    `source_id` column, from which it determines the sky coordinates through the level-12
    HEALPix (determined with a 39-bits right shift of this `source_id`).
    If you wish to use a different approach, do not forget to invoke
    [`sethpix`][GaiaMagicDuck.GaiaMagicDuck.sethpix] or
    [`setradec`][GaiaMagicDuck.GaiaMagicDuck.setradec] with the adequate parameters.

    This class also allows to use special SQL-like cells like this:
    ```
    %%sql [-o output_dataframe]
    [your SQL query including DuckDB-specific syntax]
    ```
    ...where, optionally, you can indicate `-o output_dataframe` to store the output
    of the query into that dataframe.    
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


    @staticmethod
    def _quote(value):
        """Return value as a quoted SQL string, unless it is already quoted."""
        s = str(value)
        if len(s) >= 2 and s[0] == s[-1] == "'":
            return s                              # old form: "'4GB'"
        return "'" + s.replace("'", "''") + "'"   # new form: "4GB"


    def __init__(self, dbfile = None, maintable = None, threads = 2, maxram = "4GB", tmpdir = None):
        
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
            print("Main table: " + self.maintable)
            self.con.sql("desc " + self.maintable).show(max_rows=500)
        
        self.con.sql("set threads = " + str(threads))
        
        self.con.sql("set memory_limit = " + self._quote(maxram))
        if tmpdir is not None:
            self.con.sql("set temp_directory = " + self._quote(tmpdir))
        self.con.sql("PRAGMA enable_progress_bar;")
        
        self._register_sql_magic()
        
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


    def _register_sql_magic(self):
        """
        With this function, users will be able to use normal SQL in %%sql cells.
        """
        ip = get_ipython()
        if ip is None:          # not running in IPython/Jupyter
            return

        def _sql(line, cell):
            """%%sql [-o NAME] [connection_variable]"""
            args = shlex.split(line)
            out = None
            if "-o" in args:                      # -o NAME: also store the DataFrame as NAME
                i = args.index("-o")
                out = args[i + 1]
                del args[i:i + 2]
            if args:                              # explicit connection variable
                if args[0] not in ip.user_ns:
                    raise NameError(f"No variable called {args[0]!r}")
                con = ip.user_ns[args[0]]
            else:                                 # default: this object's connection
                con = self.con
            rel = con.sql(cell)
            if rel is None:                       # statements with no result (CREATE, SET...)
                return None
            df = rel.df()
            if out:
                ip.user_ns[out] = df
            return df

        ip.register_magic_function(_sql, magic_kind="cell", magic_name="sql")


    def set_main_parquet(self, path):
        """
        When you have initialized this package with dbfile = None (and only in that case),
        you can invoke this to set the 'main table' to some given Parquet file (or
        to a Hive-partitioned set of Parquet files).
        In this way, you'll be able to use e.g. `qget()` or `qskymap()` on that.
        It displays the columns in the file(s) found.
        
        To properly use Hive-partitioned Parquet files, you should indicate a path e.g. like this:
        `"/data/**/*.parquet"`
    
        Parameters
        ----------
            
        path : str
            Path and filename of your Parquet file, or
            path and base directory name containing your Hive-partitioned Parquet files
        """
        self.maintable = "read_parquet(" + self._quote(path) + ")"
        self.con.sql("describe " + self._quote(path)).show(max_rows=500)
        self._register_sql_magic()
        

    def attachdb(self, dbfile, alias, maintable = None):
        """
        Attach in read-only mode to an additional DuckDB file
        identifying it with `alias`, showing the `maintable` schema when done.
        
        Parameters
        ----------

        dbfile : str
            Path and filename of the .duckdb DB file to be attached
        
        alias : str
            Alias to be given to the newly attached DB
        
        maintable : str, optional
            Name of the main table to be used from that DB
        """
        self.con.sql("attach '" + dbfile + "' as " + alias + "(READ_ONLY)")
        if maintable is not None:
            self.con.sql("desc " + alias + "." + maintable).show(max_rows=300)


    def attachdb_for_writing(self, dbfile, alias, maintable = None):
        """
        Attach to an additional DuckDB file with write permissions,
        identifying it with 'alias', and describing the 'maintable' schema.
        
        Parameters
        ----------

        dbfile : str
            Path and filename of the .duckdb DB file to be attached
        
        alias : str
            Alias to be given to the newly attached DB
        
        maintable : str, optional
            Name of the main table to be used from that DB
        """
        self.con.sql("attach '" + dbfile + "' as " + alias)
        if maintable is not None:
            self.con.sql("desc " + alias + "." + maintable).show(max_rows=300)


    def quant(self, name, frac):
        """
        Simple helper to get a string like `(round(name * frac) / frac)`, allowing to "quantize"
        some value from a query (good for e.g. histograms to look cleaner - and to reduce a lot
        the values returned from a query by binning them).
        
        Parameters
        ----------

        name : str
            Name of the column to be quantized
        
        frac : float
            Quantization step to be applied. E.g., 10.0 to get a resolution of
            0.1 in `name`
        """
        return "(round((" + name + ") * " + str(frac) + ") / " + str(frac) + ")"


    def quantlog(self, name, frac):
        """
        Simple helper to get a string like `(round(log(name) * frac) / frac)`, similar to
        [`quant`][GaiaMagicDuck.GaiaMagicDuck.quant] but applying `log10` beforehand,
        so that we quantize in the log10 scale.
        
        Parameters
        ----------

        name : str
            Name of the column to be quantized
        
        frac : float
            Quantization step to be applied. E.g., 10.0 to get a resolution of
            0.1 in `log10(name)`
        """
        return "(round(log(" + name + ") * " + str(frac) + ") / " + str(frac) + ")"


    def quantlogoff(self, name, frac, off):
        """
        Simple helper to get a string like `(round(log(name + off) * frac) / frac)`,
        thus similar to [`quantlog`][GaiaMagicDuck.GaiaMagicDuck.quantlog] but
        adding an offset beforehand, in case there can be zeroes or negative values.
        
        Parameters
        ----------

        name : str
            Name of the column to be quantized
        
        frac : float
            Quantization step to be applied. E.g., 10.0 to get a resolution of
            0.1 in `log10(name)`
        
        off : float
            Offset to be applied to `name` before applying `log10`
        """
        return "(round(log(" + name + "+" + str(off) + ") * " + str(frac) + ") / " + str(frac) + ")"


    def qget(self, sel, cond = None, groupby = None, extra = None, prev = None):
        """
        Run a relatively generic query and get the dataframe (or just show the result,
        useful for things like the usual `select count`).        
        It creates a string like this:
        
        `<prev> select <sel> from <maintable> where <cond> [group by <groupby>] [extra]`
        
        and then it returns the dataframe obtained from DuckDB.
        
        It prints the exact query constructed and executed, so the user can check it.
        
        Parameters
        ----------

        sel : str
            First part of the query, such as the names of the columns
        
        cond : str, optional
            The condition to be passed to `where`
        
        groupby : str, optional
            Column(s) to be used in `group by`, if provided
        
        extra : str, optional
            Any extra string that you would like to add, e.g. `sort by ...`
        
        prev : str, optional
            Any previous string that you would like to add, e.g. `"COPY ("` (and
            then closing it with `extra = ") TO 'outputs.csv'"`)
        
        Examples
        --------
        
        * Get good-quality Gaia sources and store their astrometry in a CSV file:
        
        `qget("source_id,ra,dec,pmra,pmdec,parallax", "parallax_over_error >= 3", prev = "COPY (", extra = ") TO 'poe3.csv'")`
        
        * Get the distribution of Gaia matched transits:
        
        `df = qget("count(*) as counts, matched_transits", cond = None, groupby = "matched_transits", extra = "order by matched_transits")`
        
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
        Set the RA and DEC strings and their implicit quantization step (if any).
        This is intended for tables having such columns, viz. quantized versions
        of the sky coordinates (such as `qra` and `qdec`).
        After invoking this function, RA/DEC becomes the default approach
        for the skymaps.
        Generally, we recommend to use the HEALPix-based approach instead.
        
        Parameters
        ----------
        
        ra : str
            Name of the Right Ascension (or Alpha) column, such as `qra`
        
        dec : str
            Name of the Declination (or Delta) column, such as `qdec`
        
        q : float
            1.0 for no quantization (full-resolution in RA/DEC); otherwise,
            e.g. 10.0 would mean that both RA and DEC are quantized in 1/10.0 steps
        """
        self.ra = ra
        self.dec = dec
        self.radecq = q
        self.skymap_option = 'radec'


    def sethpix(self, colname, level, rshbits):
        """
        Set the HEALPix configuration for the skymap queries and plots.
        
        After invoking this function, HEALPix becomes the default approach
        for the skymaps (see [`qskymap`][GaiaMagicDuck.GaiaMagicDuck.qskymap]
        and [plotsky][GaiaMagicDuck.GaiaMagicDuck.plotsky])
        
        Parameters
        ----------
        
        colname : str
            Name of the column providing the HEALPix information, such
            as `source_id`, `healpix29`, etc.)
        
        level : int
            The HEALPix level to be used in the queries and skymaps.
            Unless you want to create really high-resolution skymaps,
            a level of 10 or even 9 should suffice.
        
        rshbits : int
            The number of bits for the right-shift to be applied
            to `colname` to obtain the HEALPix index of level `level`.
            For example, in the Gaia `source_id`, you can get level-10
            HEALPixes with `rshbits = 35`. If you would use the
            `healpix29` from Gaia DR4 instead, you would need
            `rshbits = 38` to reach level 10.
        """
        self.hpcol = colname
        self.hplev = level
        self.hp_rsh_bits = rshbits
        self.skymap_option = 'healpix'


    def qskymap(self, sel, cond = None):
        """
        Run a query to get the dataframe needed for the plotting of a skymap.
        
        Parameters
        ----------
        
        sel : str
            Quantity (or quantities) that we want to obtain for each skymap bin, such
            as `count(*) as counts`, `median(bp_rp) as medcolor`, etc.
        
        cond : str, optional
            Condition to be applied in the query, such as `parallax_over_error >= 3`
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


    # --------------------------------------------------------------- per-area units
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


    @staticmethod
    def _make_norm(data, binscale, cmin, cmax):
        """Colour normalisation shared by the image and the colour bar. Returns (norm, cmin, cmax)."""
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
        return norm, cmin, cmax


    # ----------------------------------------------- colour ("sky-realistic") mode
    _HUE_MAPS = ('hsv', 'stellar')
    # anchors (position 0..1 from blue to red, linear-RGB-ish colour) for hue_map='stellar'
    _STELLAR_T = np.array([0.0, 0.30, 0.50, 0.72, 1.0])
    _STELLAR_RGB = np.array([[0.35, 0.55, 1.00],      # blue
                             [0.80, 0.88, 1.00],      # blue-white
                             [1.00, 0.96, 0.82],      # yellow-white
                             [1.00, 0.76, 0.38],      # orange
                             [1.00, 0.38, 0.22]])     # red


    @staticmethod
    def _aggregate_hpix_multi(hpix, channels, shift):
        """Degrade nested HEALPix indices by `shift` bits and SUM every channel.

        channels: list of 1-D arrays (same length as hpix).  Returns (sorted keys, (n_keys, m) sums).
        """
        hpix = np.asarray(hpix, dtype=np.int64)
        ok = (hpix >= 0) & np.isfinite(channels[0])
        if not ok.any():
            raise ValueError("No finite data to plot")
        df = pd.DataFrame({f'c{i}': np.asarray(c, float)[ok] for i, c in enumerate(channels)})
        df['k'] = hpix[ok] >> shift
        res = df.groupby('k', sort=True).sum()
        return res.index.to_numpy(np.int64), res.to_numpy(float)


    def _render_skymap_multi(self, keys, valmat, nside, frame, rot_rad, W, H, ss):
        """Like _render_skymap(redfunc='sum') but for several channels at once (one projection pass).

        valmat is (n_keys, m); column 0 must be finite wherever a cell exists (it defines coverage).
        Returns (data (m, H, W), coverage (H, W)); data is NaN where there is no cell.
        Channel 0 is the per-output-pixel total, exactly as in 'sum'.
        """
        Minv = self._frame_matrix(frame).T
        dx, dy = 4.0 / W, 2.0 / H
        xc = -2.0 + (np.arange(W) + 0.5) * dx
        yc = 1.0 - (np.arange(H) + 0.5) * dy
        offs = (np.arange(ss) + 0.5) / ss - 0.5
        n, m = H * W, valmat.shape[1]
        tot, nhit, nin = np.zeros((n, m)), np.zeros(n), np.zeros(n)

        npix_agg = 12 * nside * nside
        table = None
        if npix_agg <= 128_000_000:                  # dense pixel -> row table (int32, <= 0.5 GB)
            table = np.full(npix_agg, -1, dtype=np.int32)
            table[keys] = np.arange(keys.size, dtype=np.int32)

        for oy in offs:
            for ox in offs:
                X, Y = np.meshgrid(xc + ox * dx, yc + oy * dy)
                inside, lon, lat = self._hammer_inverse(X.ravel(), Y.ravel())
                idx = np.flatnonzero(inside)
                lam = -lon[idx] - rot_rad
                cl = np.cos(lat[idx])
                vm = np.vstack([cl * np.cos(lam), cl * np.sin(lam), np.sin(lat[idx])])
                pix = hp.vec2pix(nside, *(Minv @ vm), nest=True)
                if table is not None:
                    rows = table[pix]
                else:
                    pos = np.minimum(np.searchsorted(keys, pix), keys.size - 1)
                    rows = np.where(keys[pos] == pix, pos, -1)
                hit = rows >= 0
                nin[idx] += 1
                ii = idx[hit]
                nhit[ii] += 1
                tot[ii] += valmat[rows[hit]]

        n_inside_full = 2.0 * np.pi / (dx * dy)
        cells_per_pixel = 12.0 * nside ** 2 / n_inside_full
        with np.errstate(invalid='ignore', divide='ignore'):
            data = tot / np.maximum(nin, 1)[:, None] * cells_per_pixel
        data[nhit == 0] = np.nan
        return data.T.reshape(m, H, W), (nin / (ss * ss)).reshape(H, W)


    @classmethod
    def _stellar_rgb(cls, u):
        return np.stack([np.interp(u, cls._STELLAR_T, cls._STELLAR_RGB[:, j]) for j in range(3)], axis=-1)


    @classmethod
    def _colour_rgb(cls, t, mag, col, mag_range, mag_floor, col_range, saturation, hue_map, hue_range):
        """Map (brightness t in [0,1], mean magnitude, mean colour) to RGB.

        Value = t * (1 - (1-mag_floor) * clip((mag-m0)/(m1-m0), 0, 1))      (bright -> x1, faint -> x mag_floor)
        Saturation = `saturation` (0 where the colour is unknown, i.e. grey)
        Hue: 'hsv'     -> linear in HSV between hue_range[0] (at col_range[0]) and hue_range[1] (at col_range[1])
             'stellar' -> colour interpolated blue -> white -> yellow -> orange -> red, with the saturation
                          applied as a mix towards white.
        """
        m0, m1 = mag_range
        c0, c1 = col_range
        with np.errstate(invalid='ignore', divide='ignore'):
            fm = 1.0 - (1.0 - mag_floor) * np.clip((mag - m0) / (m1 - m0), 0.0, 1.0)
            u = np.clip((col - c0) / (c1 - c0), 0.0, 1.0)
        fm = np.where(np.isfinite(mag), fm, 1.0)
        known = np.isfinite(col)
        u = np.where(known, u, 0.0)
        V = np.clip(t, 0.0, 1.0) * fm
        S = np.where(known, saturation, 0.0)
        if hue_map == 'hsv':
            Hh = (hue_range[0] + (hue_range[1] - hue_range[0]) * u) % 1.0
            rgb = mcolors.hsv_to_rgb(np.stack([Hh, S, V], axis=-1))
        else:
            c = cls._stellar_rgb(u)
            rgb = V[..., None] * ((1.0 - S[..., None]) + S[..., None] * c)
        return np.clip(rgb, 0.0, 1.0)


    @staticmethod
    def _is_dark(colour):
        r, g, b = mcolors.to_rgb(colour)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5


    def _draw_graticule(self, ax, map_frame, grid_frame, rot_rad, step, labels,
                        color, alpha, lw, fontsize, text_color='k', halo_color='white'):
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
            halo = [pe.withStroke(linewidth=2.0, foreground=halo_color)]
            for m_ in meridians:
                lon, x, y = project(np.radians(m_), 0.0)
                if abs(lon[0]) > np.radians(175):
                    continue
                ax.text(x[0], y[0] + 0.015, f"{m_:g}°", fontsize=fontsize, ha='center', va='bottom',
                        color=text_color, path_effects=halo, zorder=5)
            for p_ in np.concatenate([parallels]):
                lat = np.radians(p_)
                txt = "0°" if p_ == 0 else f"{p_:+g}°"
                ax.text(-2 * np.cos(lat) - 0.03, np.sin(lat), txt, fontsize=fontsize,
                        ha='right', va='center', color=text_color, zorder=5)


    def plotsky(self, radec, pmap, redfunc = 'sum', binscale = 'linear',
                clabel = None, title = None, cmin = None, cmax = None, cmap = 'turbo',
                tofile = None, doecliptic = False, doequat = False, rot = 0, grid = False,
                grid_step = 30, grid_labels = True, grid_color = 'k', grid_alpha = 0.35, grid_lw = 0.6,
                raster_width = None, fig_scale = 0.66,
                dpi = 150, supersample = 3, cells_per_pixel = 4, nodata_color = 'none',
                return_fig = False, per_area = False, area_unit = 'deg2',
                medmag = None, medcol = None, mag_range = (15.0, 21.0), mag_floor = 0.9,
                col_range = (0.4, 3.6), saturation = 0.9, hue_map = 'stellar', hue_range = (0.62, 0.0),
                colabel = 'colour', facecolor = None):
        """
        All-sky Hammer-Aitoff sky plot from HEALPix (or RA/DEC) data.
        It provides rich, high-quality skymaps without any noticeable aliasing effects.
        
        It can either show the distribution of a quantity on the sky (such as the source
        counts or a statistic), or a "sky-realistic" coloured skymap by making use of
        magnitude and colour information from the database (if properly queried with
        [`qskymap`][GaiaMagicDuck.GaiaMagicDuck.qskymap]).
        
        Parameters
        ----------

        radec : pandas.DataFrame
            DataFrame with the necessary columns; for the coordinates, `hpix` (nested HEALPix
            index if the package is initialized by default or if
            [`sethpix`][GaiaMagicDuck.GaiaMagicDuck.sethpix] was called) or `qra` and `qdec`
            (ICRS equatorial coordinates in degrees if [`setradec`][GaiaMagicDuck.GaiaMagicDuck.setradec]
            was called); besides, this dataframe must also have the quantities of `pmap` and, if applicable,
            `medmag` and `medcol`.
        
        pmap : pandas.DataFrame
            Values for each of the sky bins (e.g., counts, statistic or whatever)
        
        redfunc : str, optional
            Reduce function to be used when determining the bins aggregations from the `pmap` values;
            it can be 'sum', 'mean', 'max', 'min', 'median' or 'mode'. Note that 'sum' is the total
            per output pixel, so it depends on `raster_width`.
        
        binscale : str, optional
            Scale to be used in the Z (colour) axis: 'linear', 'log', 'sqrt' or 'cbrt'. If using
            the "colour mode" (see Notes), image (density/statistic) and colour bars share this same norm.
        
        clabel : str, optional
            Colour bar label (for the main Z-axis bar)
        
        title : str, optional
            Title of the plot
        
        cmin : float, optional
            Minimum value to be used in the main colour bar
        
        cmax : float, optional
            Maximum value to be used in the main colour bar
        
        cmap : str, optional
            Colour map to be used in the main colour bar.

        tofile : str, optional
            Filename where the skyplot will be saved in PNG format

        doecliptic : bool, optional
            If true, the map frame will be Ecliptic (default: Galactic);
            it cannot be true at the same time than `doequat`
        
        doequat : bool, optional
            If true, the map frame will be Equatorial (default: Galactic)
            it cannot be true at the same time than `doeclip`
        
        rot : float, optional
            rotation of the central longitude (in degrees), allowing to e.g. center
            the skymap in the Galactic anticenter (with `rot`=180) instead of the Galactic center
        
        grid : str, optional
            If True, it shows the graticule in the map frame; we can also force a different
            graticule to the coordinates shown by indicating 'galactic', 'equatorial' or 'ecliptic'
            (e.g. an equatorial grid over a Galactic map)
        
        grid_step : float, optional
            Graticule spacing in degrees
    
        grid_labels : bool, optional
            Show the grid labels (only for graticules in the map frame)
        
        grid_color : str, optional
            Colour of the grid
        
        grid_alpha : float, optional
            Transparency of the grid
        
        grid_lw : float, optional
            Line width for the grid
        
        raster_width : int, optional
            Width of the raster in pixels; None = match the final figure size (recommended)
        
        fig_scale : float, optional
            Scaling of the figure; with 1.0 you already get a quite large plot
        
        dpi : int, optional
            Resolution of the figure
        
        supersample : int, optional
            Sub-pixel samples per axis (e.g., 3 means 9 samples per pixel)
        
        cells_per_pixel : int, optional
            Target number of HEALPix cells per output pixel (the data are degraded to
            roughly this resolution, never above the data level)
        
        nodata_color : str, optional
            Colour for pixels inside the map without data ('none' = transparent)
        
        return_fig : bool, optional
            If True, do not close the figure when done and return (fig, ax)
        
        per_area : bool, optional
            if True, show the quantity per unit of solid angle (colour bar, cmin and cmax
            are then in those units); in that case, the `redfunc` will provide e.g. the counts
            per area (e.g. stars per deg2 instead of per pixel), or the median per area, etc.
            Note: for 'mean'/'median'/'max'/ 'min'/'mode', the per-cell value is divided by the
            area of one data-level cell, which  is only meaningful for extensive quantities (counts,
            flux), not for e.g. a mean magnitude. Note that cells missing from the data are skipped,
            not counted as 0.
        
        area_unit : str, optional
            Area unit to be used when `per_area` is True: 'deg2', 'arcmin2', 'arcsec2' or 'sr'.
        
        medmag : pandas.DataFrame, optional
            Magnitude values for each of the sky bins (e.g. mean or median per bin);
            together with `medcol`, it activates the "sky-realistic" mode.
        
        medcol : pandas.DataFrame, optional
            Colour values for each of the sky bins (e.g. mean or median per bin);
            together with `medmag`, it activates the "sky-realistic" mode.
        
        mag_range : tuple of float, optional
            A pair of values (e.g. "(5.0,21.0)") indicating the expected magnitude range throughout
            the sky bins. It will be used for the determination of the brightness of the pixels.
        
        mag_floor : flt, optional
            Scaling to be applied in the brightness of the bins with the faintest magnitude (as
            indicated in the first element of `mag_range`). For example, 0.8 will mean just
            fading it to 80% if the bin has very faint magnitudes.
        
        col_range : tuple of float, optional
            A pair of values indicating the expected colour range throughout the sky bins. It will
            be used for the hue determination of the pixels.
        
        saturation : float, optional
            Saturation to be used in all pixels of the skyplot. It will not depend on the data - it
            will be fixed to this value. A saturation close to 1 will mean vivid colours, and close
            to 0 will mean mostly grey-ish colours.
        
        hue_map : str, optional
            By default, we use a 'stellar' hue map to make it sky-realistic (e.g. avoiding green),
            but you can also use the standard 'hsv' if you wish.
        
        hue_range : tuple of float, optional
            Range of the hue map values to be used (for the colour range indicated in `col_range`).
        
        colabel : str, optional
            Label for the secondary colour bar (corresponding to these colours).
        
        facecolor : str, optional
            Background of the figure; 'black' in colour mode, 'white' otherwise. The text, colour
            bars and graticule are updated accordingly.
        
        
        Notes on Colour ("sky-realistic") mode
        --------------------------------------

        This is enabled by giving both `medmag` and `medcol`.
        In this case, `pmap` is then the number of sources per sky bin - e.g. a HEALPixel
        (summed per pixel, as if `redfunc='sum'` would be provided; any other `redfunc`
        value will be ignored), and the map is painted in HSV:
        
            Value      = norm(counts) x f(mag), where norm follows binscale/cmin/cmax and f goes
                         from 1 at mag_range[0] down to `mag_floor` at mag_range[1]
        
            Saturation = `saturation` (fixed; grey where a cell has no colour)
        
            Hue        = the colour, mapped from col_range (blue end .. red end) onto hue_range
                         (if hue_map='hsv', HSV hues in 0..1, 0.62 = blue, 0 = red; linear in HSV,
                         so it passes through green), or onto a blue-white-yellow-orange-red ramp
                         (if hue_map='stellar', no green).
        
        `medmag` and `medcol` must provide one value per sky bin of `radec` (e.g., the median G
        magnitude and the median BP-RP colour of the sources in that HEALPix cell). When several
        cells fall in one output pixel they are combined weighted by their counts.
        With NaN values, the brightness will not be dimmed and the colour will be grey.
        """
        if redfunc not in self._REDUCTIONS:
            raise ValueError(f"redfunc must be one of {self._REDUCTIONS}")
        if binscale not in self._SCALES:
            raise ValueError(f"binscale must be one of {self._SCALES}")

        colour_mode = medmag is not None or medcol is not None
        if colour_mode:
            if medmag is None or medcol is None:
                raise ValueError("colour mode needs both medmag and medcol")
            if redfunc != 'sum':
                warnings.warn("colour mode always sums the counts: redfunc is ignored")
            if hue_map not in self._HUE_MAPS:
                raise ValueError(f"hue_map must be one of {self._HUE_MAPS}")
            if not (mag_range[1] > mag_range[0]) or not (col_range[1] > col_range[0]):
                raise ValueError("mag_range and col_range must be increasing (low, high)")
            if not 0.0 <= mag_floor <= 1.0 or not 0.0 <= saturation <= 1.0:
                raise ValueError("mag_floor and saturation must lie in [0, 1]")
        fc = facecolor if facecolor is not None else ('black' if colour_mode else 'white')
        dark = self._is_dark(fc)
        fg = 'white' if dark else 'black'
        if dark and grid_color == 'k':
            grid_color = 'w'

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
            lev_data = self.hplev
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

        if colour_mode:
            mm = np.asarray(medmag, dtype=float).ravel()
            mc = np.asarray(medcol, dtype=float).ravel()
            if mm.shape != values.shape or mc.shape != values.shape:
                raise ValueError("radec, pmap, medmag and medcol must have the same length")
            fin_m, fin_c = np.isfinite(mm), np.isfinite(mc)
            # sums of counts, counts*mag, weight of the mag, counts*colour, weight of the colour
            chans = [values, np.where(fin_m, values * np.where(fin_m, mm, 0.0), 0.0), np.where(fin_m, values, 0.0),
                     np.where(fin_c, values * np.where(fin_c, mc, 0.0), 0.0), np.where(fin_c, values, 0.0)]
            keys, vmat = self._aggregate_hpix_multi(hpix, chans, shift)
            arr, cover = self._render_skymap_multi(keys, vmat, nside, frame, rot_rad, W, H, ss)
            data = arr[0]
            with np.errstate(invalid='ignore', divide='ignore'):
                mag_img = np.where(arr[2] > 0, arr[1] / arr[2], np.nan)
                col_img = np.where(arr[4] > 0, arr[3] / arr[4], np.nan)
            redfunc = 'sum'
        else:
            keys, vals = self._aggregate_hpix(hpix, values, shift, redfunc)
            data, cover = self._render_skymap(keys, vals, nside, frame, rot_rad, redfunc, W, H, ss)

        if per_area:
            data = data / self._area_divisor(redfunc, lev_ref, n_inside_full, area_unit)
            if clabel is not None:
                clabel = f"{clabel} [per {self._AREA_LABELS[area_unit]}]"
            elif colour_mode:
                clabel = f"counts [per {self._AREA_LABELS[area_unit]}]"

        # ---- colour scale ----
        norm, cmin, cmax = self._make_norm(data, binscale, cmin, cmax)

        if colour_mode:
            good = np.isfinite(data) & (data > 0)
            t = np.zeros(data.shape)
            t[good] = np.ma.filled(norm(data[good]), 0.0)
            rgb = self._colour_rgb(t, mag_img, col_img, mag_range, mag_floor, col_range, saturation,
                                   hue_map, hue_range)
            rgba = np.dstack([rgb, cover])          # no data -> black, anti-aliased ellipse edge
        else:
            final_cmap = plt.get_cmap(cmap).copy()
            final_cmap.set_bad(nodata_color)
            masked = np.ma.masked_invalid(data)
            if binscale == 'log':
                masked = np.ma.masked_where(data <= 0, masked)
            rgba = final_cmap(norm(masked))
            rgba[..., 3] = rgba[..., 3] * cover      # anti-aliased ellipse edge

        # ---- figure ----
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi, facecolor=fc)
        ax.imshow(rgba, extent=(-2, 2, -1, 1), origin='upper', interpolation='antialiased',
                  aspect='equal', zorder=1)
        if grid:
            gframe = frame if grid is True else self._frame_name(grid)
            self._draw_graticule(ax, frame, gframe, rot_rad, grid_step, grid_labels,
                                 grid_color, grid_alpha, grid_lw, fontsize=max(6.0, 10.0 * fig_scale),
                                 text_color=fg, halo_color=fc)
            ax.set_xlim(-2.2, 2.05)
            ax.set_ylim(-1.05, 1.05)
        else:
            ax.set_xlim(-2.0, 2.0)
            ax.set_ylim(-1.0, 1.0)
        ax.set_axis_off()
        if title is not None:
            ax.set_title(title, color=fg, fontsize=14)  # TODO adjust font size depending on fig width

        if colour_mode:
            # two vertical bars next to the map: brightness (counts, grey ramp) and colour (hue ramp at V=1)
            ramp = np.linspace(0.0, 1.0, 256)
            hue_rgb = self._colour_rgb(np.ones(256), np.full(256, np.nan), col_range[0] + ramp * (col_range[1] - col_range[0]),
                                       mag_range, mag_floor, col_range, saturation, hue_map, hue_range)
            hue_cmap = mcolors.ListedColormap(hue_rgb)
            for pos, sm, lab in (([1.03, 0.12, 0.018, 0.76], plt.cm.ScalarMappable(cmap='gray', norm=norm), clabel or 'counts'),
                                 ([1.15, 0.12, 0.018, 0.76],
                                  plt.cm.ScalarMappable(cmap=hue_cmap, norm=mcolors.Normalize(*col_range)), colabel)):
                cax = ax.inset_axes(pos)
                sm.set_array([])
                cb = fig.colorbar(sm, cax=cax)
                cb.set_label(lab, color=fg)
                cb.outline.set_edgecolor(fg)
                cax.tick_params(colors=fg, which='both')
        elif clabel is not None:
            sm = plt.cm.ScalarMappable(cmap=final_cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.023, pad=0.03)
            cbar.set_label(clabel, color=fg)
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=fg)

        fig.tight_layout(pad=0)

        if tofile is not None:
            fig.savefig(tofile, bbox_inches='tight', pad_inches=0.1, dpi=dpi, facecolor=fc)
            if not return_fig:
                plt.close(fig)
        elif not return_fig:
            plt.show()
        if return_fig:
            return fig, ax


    def qdens(self, x, xres, xname, y, yres, yname, z, cond = None,
              logx = False, logy = False, offx = 0.0, offy = 0.0):
        """
        Run a query to get a density plot, allowing to plot it with
        [`plotdens`][GaiaMagicDuck.GaiaMagicDuck.plotdens] afterwards.
        It returns the density plot dataframe.

        Parameters
        ----------
        
        x : str
            Column name for the X (horizontal) axis
        
        xres : float
            Resolution (quantization step) to be used for `x`
        
        xname : str
            Name (or alias) to be used for the quantized `x` data
        
        y : str
            Column name for the Y (vertical) axis
        
        yres : float
            Resolution (quantization step) to be used for `y`
        
        yname : str
            Name (or alias) to be used for the quantized `y` data
        
        z : str
            Quantity to be obtained for the x,y lattice, such as
            `"count(*) as counts"`, `"median(bp_rp) as medcol"`, etc.
        
        cond : str, optional
            Condition for the "where" in the query
        
        logx : bool, optional
            Apply log10 to `x`
        
        logy : bool, optional
            Apply log10 to `y`
        
        offx : float, optional
            Offset to be applied to `x` before applying log10
            (when `logx` = True)
        
        offy : float, optional
            Offset to be applied to `y` before applying log10
            (when `logy` = True)
        """
        # Construct query for the density plot
        if (logx):
            query = self.quantlogoff(x, 1.0/xres, offx) + " as " + xname + ", "
        else:
            query = self.quant(x, 1.0/xres) + " as " + xname + ", "
        if (logy):
            query += self.quantlogoff(y, 1.0/yres, offy) + " as " + yname + ", "
        else:
            query += self.quant(y, 1.0/yres) + " as " + yname + ", "
        query += z
        # Run query
        denmap = self.qget(query, cond, groupby = xname + "," + yname).df()
        return denmap


    _DENS_REDUCE_ALIASES = {
        'sum': 'sum', 'nansum': 'sum', 'mean': 'mean', 'average': 'mean', 'nanmean': 'mean',
        'median': 'median', 'nanmedian': 'median', 'max': 'max', 'amax': 'max', 'nanmax': 'max',
        'min': 'min', 'amin': 'min', 'nanmin': 'min', 'std': 'std', 'nanstd': 'std'}


    @staticmethod
    def _dens_detect_step(v):
        """Quantisation step of a coordinate column (smallest gap between distinct values)."""
        u = np.unique(v)
        if u.size < 2:
            raise ValueError("Cannot detect the quantisation step from a single value; "
                             "pass it explicitly")
        d = np.diff(u)
        d = d[d > 1e-9 * max(np.ptp(u), 1e-300)]
        step = float(d.min())
        off = np.abs(u / step - np.rint(u / step))
        if np.max(off) > 1e-3:
            warnings.warn("Values do not sit on a lattice k*step with the detected step "
                          f"({step:g}); pass xstep/ystep explicitly", stacklevel=3)
        return step


    @staticmethod
    def _dens_overlap_matrix(edges_u, n_in):
        """Sparse (n_out x n_in) matrix: fraction of input cell i (unit width) covered by output bin o.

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
    def _dens_parse_reduce(cls, reduce):
        """-> (name, q) with name in sum/mean/std/min/max/quantile; q in [0,1] for 'quantile'."""
        name = getattr(reduce, '__name__', reduce) if callable(reduce) else reduce
        name = str(name).lower()
        name = cls._DENS_REDUCE_ALIASES.get(name, name)
        if name in ('sum', 'mean', 'std', 'min', 'max'):
            return name, None
        if name == 'median':
            return 'quantile', 0.5
        m = re.fullmatch(r'q(\d+(?:\.\d+)?)', name)
        if m and 0.0 <= float(m.group(1)) <= 100.0:
            return 'quantile', float(m.group(1)) / 100.0
        raise ValueError("reduce must be 'sum', 'mean', 'median', 'min', 'max', 'std', a percentile "
                         "such as 'q90', or one of np.sum/np.mean/np.median/np.min/np.max/np.std "
                         f"(got {reduce!r})")


    @staticmethod
    def _dens_group_stat(key, v, wts, nbins, kind, q=None):
        """Per-bin min / max / (weighted) quantile of `v` for integer bin ids `key` (NaN where empty).

        Weighted quantile: first sorted value whose cumulative weight reaches q*total; on an exact
        tie the next value is averaged in, so that equal weights reproduce np.median.
        """
        out = np.full(nbins, np.nan)
        if key.size == 0:
            return out
        order = np.lexsort((v, key))
        k, vv = key[order], v[order]
        starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        ends = np.r_[starts[1:], k.size]
        gk = k[starts]
        if kind == 'min':
            out[gk] = vv[starts]
            return out
        if kind == 'max':
            out[gk] = vv[ends - 1]
            return out
        ww = np.ones(k.size) if wts is None else np.asarray(wts, float)[order]
        cum = np.cumsum(ww)
        base = np.r_[0.0, cum][starts]
        gid = np.repeat(np.arange(starts.size), ends - starts)
        within = cum - base[gid]
        tot = within[ends - 1]
        target = q * tot[gid]
        ge = within >= target - 1e-12 * tot[gid]
        idx = np.flatnonzero(ge)
        g_of = gid[idx]
        first = idx[np.r_[True, g_of[1:] != g_of[:-1]]]            # one index per group
        val = vv[first].copy()
        tie = (np.abs(within[first] - target[first]) <= 1e-9 * tot[gid[first]]) & (first < ends - 1)
        val[tie] = 0.5 * (vv[first[tie]] + vv[first[tie] + 1])
        out[gk] = val
        return out


    @staticmethod
    def _dens_parse_quantiles(profile):
        """Percentile specification -> sorted list of unique quantile fractions in [0, 1].

        Accepted: True or 'median' (-> 0.5); a number or a list of numbers, where a value <= 1 is
        a fraction (0.01, 0.99; 1 = the maximum) and a value > 1 is a percentage (50, 99); and
        strings with an explicit percent marker: '1%', 'p1', 'q99.9' (always percentages).
        So [50, 0.99, 0.01] means the 50th, 99th and 1st percentiles.
        """
        if profile is True:
            items = ['median']
        elif isinstance(profile, (str, int, float, np.number)):
            items = [profile]
        else:
            items = list(profile)
        if not items:
            raise ValueError("profile is empty")
        qs = []
        for it in items:
            if isinstance(it, str):
                s = it.strip().lower()
                if s in ('median', 'med'):
                    q = 0.5
                else:
                    m = re.fullmatch(r'([pq]?)\s*(\d+(?:\.\d+)?)\s*(%?)', s)
                    if not m or not (m.group(1) or m.group(3)):
                        raise ValueError(f"Cannot read percentile {it!r}; use e.g. '1%', 'p1', 'q99' "
                                         "or 'median'")
                    q = float(m.group(2)) / 100.0
            else:
                v = float(it)
                if v == 1.0:
                    warnings.warn("profile value 1 is read as the 100th percentile (the maximum); "
                                  "for the 1st percentile use 0.01 or '1%'", stacklevel=3)
                    q = 1.0
                elif 0.0 <= v < 1.0:
                    q = v
                elif 1.0 < v <= 100.0:
                    q = v / 100.0
                else:
                    raise ValueError(f"percentile {it!r} is outside [0, 100]")
            if not 0.0 <= q <= 1.0:
                raise ValueError(f"percentile {it!r} is outside [0, 100]")
            qs.append(round(q, 12))
        return sorted(set(qs))


    @staticmethod
    def _dens_qlabel(q):
        """Legend label of a quantile fraction: 'median', '1%', '99%', ..."""
        return 'median' if abs(q - 0.5) < 1e-12 else f"{100.0 * q:g}%"


    def _densarray(self, x, y, w, xstep=None, ystep=None, xlim=None, ylim=None,
                   bins=(900, 600), binsize=None, smooth=0.0, density=False,
                   reduce='sum', cell_weight=None, return_n=False):
        """Area-weighted 2-D statistic of lattice data.

        x, y         coordinates (cell centres, on a lattice of spacing xstep/ystep).
        w            value of each occupied cell (counts for reduce='sum').  Missing cells are
                     treated as empty (zero for 'sum', ignored by the other reductions).
        xlim, ylim   output range (default: data range, padded by half a cell).
        bins         (nx, ny) number of output bins, or binsize=(dx, dy) in data units (overrides bins).
        smooth       optional Gaussian smoothing, sigma in output bins (NaN-aware for non-'sum').
        density      reduce='sum' only: divide by the bin area -> counts per unit x per unit y.
        reduce       'sum' | 'mean' | 'median' | 'min' | 'max' | 'std' | 'qNN' (percentile, e.g.
                     'q90'), or np.sum / np.mean / np.median / np.min / np.max / np.std.
        cell_weight  optional per-cell weights (e.g. number of sources) for mean/std/median/qNN.
                     Without it every occupied cell counts equally (as in hexbin).
        return_n     also return N: the summed weight (sum) or the number of sources / occupied
                     cells (others) behind each bin; used for `mincnt`.

        Returns (H, extent) -- or (H, extent, N) -- with H of shape (ny, nx) (row 0 = lowest y) and
        extent=(x0, x1, y0, y1).  H is NaN where a non-'sum' statistic is undefined.
        """
        kind, q = self._dens_parse_reduce(reduce)
        x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(w, float)
        cw = None if cell_weight is None else np.asarray(cell_weight, float)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
        if cw is not None:
            if cw.shape != w.shape:
                raise ValueError("cell_weight must have the same length as the data")
            ok &= np.isfinite(cw)
            if np.any(cw[ok] < 0):
                raise ValueError("cell_weight must be non-negative")
        x, y, w = x[ok], y[ok], w[ok]
        cw = None if cw is None else cw[ok]
        if x.size == 0:
            raise ValueError("No finite data to plot")
        xstep = self._dens_detect_step(x) if xstep is None else float(xstep)
        ystep = self._dens_detect_step(y) if ystep is None else float(ystep)

        ix = np.rint(x / xstep).astype(np.int64)
        iy = np.rint(y / ystep).astype(np.int64)

        # visible range (in data units); default = full extent of the cells
        x0 = (ix.min() - 0.5) * xstep if xlim is None else float(xlim[0])
        x1 = (ix.max() + 0.5) * xstep if xlim is None else float(xlim[1])
        y0 = (iy.min() - 0.5) * ystep if ylim is None else float(ylim[0])
        y1 = (iy.max() + 0.5) * ystep if ylim is None else float(ylim[1])
        if not (x1 > x0 and y1 > y0):
            raise ValueError("Empty plot range")
        if density and kind != 'sum':
            raise ValueError("density=True only makes sense with reduce='sum'")

        # keep only the cells overlapping the range, then densify (range-limited -> bounded memory)
        cx0, cx1 = int(np.floor(x0 / xstep + 0.5)), int(np.ceil(x1 / xstep - 0.5))
        cy0, cy1 = int(np.floor(y0 / ystep + 0.5)), int(np.ceil(y1 / ystep - 0.5))
        sel = (ix >= cx0) & (ix <= cx1) & (iy >= cy0) & (iy <= cy1)
        ix, iy, w = ix[sel], iy[sel], w[sel]
        cw = None if cw is None else cw[sel]
        nx_in, ny_in = cx1 - cx0 + 1, cy1 - cy0 + 1
        if nx_in * ny_in > 1e8:
            raise MemoryError(f"Lattice of {nx_in} x {ny_in} cells is too large; restrict "
                              "xlim/ylim or coarsen the quantisation in the query")
        flat = (iy - cy0) * nx_in + (ix - cx0)
        npix_in = nx_in * ny_in

        if binsize is not None:
            nx = max(1, int(round((x1 - x0) / binsize[0])))
            ny = max(1, int(round((y1 - y0) / binsize[1])))
        else:
            nx, ny = int(bins[0]), int(bins[1])
        ex = np.linspace(x0, x1, nx + 1)
        ey = np.linspace(y0, y1, ny + 1)
        dx, dy = (x1 - x0) / nx, (y1 - y0) / ny

        # output edges in lattice-cell units (cell k spans [k-0.5, k+0.5]*step -> u in [k-cx0, k-cx0+1])
        Rx = self._dens_overlap_matrix(ex / xstep + 0.5 - cx0, nx_in)
        Ry = self._dens_overlap_matrix(ey / ystep + 0.5 - cy0, ny_in)
        if dx < xstep or dy < ystep:
            warnings.warn(f"Output bins ({dx:.3g} x {dy:.3g}) are finer than the data "
                          f"quantisation ({xstep:g} x {ystep:g}): the image will look blocky.  "
                          "Use fewer bins, or quantise more finely in the query.", stacklevel=2)

        def resample(weights):
            A = np.bincount(flat, weights=weights, minlength=npix_in).reshape(ny_in, nx_in)
            return Ry @ (Rx @ A.T).T          # (ny, nx); exact for piece-wise constant cells

        if kind == 'sum':
            H = resample(w)
            N = H.copy()
            if smooth and smooth > 0:
                H = gaussian_filter(H, sigma=smooth, mode='nearest')
            if density:
                H = H / (dx * dy)
        else:
            c = np.ones(w.size) if cw is None else cw
            N = resample(c)                                   # sources (or occupied cells) per bin
            has = N > 0
            H = np.full((ny, nx), np.nan)
            if kind in ('mean', 'std'):
                s = float(np.average(w, weights=c)) if c.sum() > 0 else 0.0   # shift: numerical stability
                m1 = np.zeros_like(N)
                m1[has] = resample(c * (w - s))[has] / N[has]
                if kind == 'mean':
                    H[has] = s + m1[has]
                else:
                    m2 = resample(c * (w - s) ** 2)[has] / N[has]
                    H[has] = np.sqrt(np.clip(m2 - m1[has] ** 2, 0.0, None))
            else:                                             # order statistics: cell centres in each bin
                bx = np.floor((ix * xstep - x0) / dx).astype(np.int64)
                by = np.floor((iy * ystep - y0) / dy).astype(np.int64)
                v = (bx >= 0) & (bx < nx) & (by >= 0) & (by < ny)
                H = self._dens_group_stat((by * nx + bx)[v], w[v], None if cw is None else cw[v],
                                          nx * ny, kind, q).reshape(ny, nx)
            H[~has] = np.nan
            if smooth and smooth > 0:
                good = np.isfinite(H)
                num = gaussian_filter(np.where(good, H, 0.0), sigma=smooth, mode='nearest')
                den = gaussian_filter(good.astype(float), sigma=smooth, mode='nearest')
                with np.errstate(invalid='ignore', divide='ignore'):
                    H = np.where(good, num / den, np.nan)
        extent = (x0, x1, y0, y1)
        return (H, extent, N) if return_n else (H, extent)


    def _densprofile(self, x, y, w, quantiles=(0.5,), xstep=None, ystep=None, lim=None,
                    bins=100, binsize=None, axis='x', min_count=10):
        """Percentile profile of lattice data.

        axis='x' (default): for each bin along X, the quantiles of the distribution of Y over *all*
        Y values (weighted by `w`, normally the counts).  axis='y' does the same with the roles of
        X and Y swapped (bins along Y, quantiles of X).

        x, y         cell-centre coordinates on a lattice of spacing xstep / ystep.
        w            non-negative weight of each cell (normally counts); empty cells may be absent.
        quantiles    see _dens_parse_quantiles: [50, 0.99, 0.01] = 50th, 99th and 1st percentile.
        lim          (lo, hi) range along the binned axis (default: data range).
        bins         number of bins along the binned axis; binsize = bin width in data units instead.
        min_count    bins with less summed weight than this are left NaN (a line gap).

        The same model as the image is used: every lattice cell is a box, shared among the bins in
        proportion to the overlapped area along the binned axis, and uniformly distributed over its
        own extent along the other axis.  Hence the quantiles vary smoothly (they are not stuck on
        the lattice values) and do not show moire for any bin size.  The quantiles use the whole
        data range of the other coordinate, not just a visible window.

        Returns (centres, n, Q, qs): bin centres, summed weight per bin, Q of shape
        (len(qs), nbins) with the quantile values (NaN where n < min_count), and the parsed
        quantile fractions qs.
        """
        if axis not in ('x', 'y'):
            raise ValueError("axis must be 'x' or 'y'")
        if axis == 'y':                                    # same computation, roles swapped
            return self._densprofile(y, x, w, quantiles, ystep, xstep, lim, bins, binsize, 'x',
                                     min_count)
        qs = self._dens_parse_quantiles(quantiles)
        x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(w, float)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
        if np.any(w[ok] < 0):
            raise ValueError("profile weights must be non-negative")
        ok &= w > 0
        x, y, w = x[ok], y[ok], w[ok]
        if x.size == 0:
            raise ValueError("No data with positive weight to build a profile from")
        xstep = self._dens_detect_step(x) if xstep is None else float(xstep)
        ystep = self._dens_detect_step(y) if ystep is None else float(ystep)
        ix = np.rint(x / xstep).astype(np.int64)
        iy = np.rint(y / ystep).astype(np.int64)

        x0 = (ix.min() - 0.5) * xstep if lim is None else float(lim[0])
        x1 = (ix.max() + 0.5) * xstep if lim is None else float(lim[1])
        if not x1 > x0:
            raise ValueError("Empty profile range")
        nb = max(1, int(round((x1 - x0) / binsize))) if binsize is not None else int(bins)
        cx0, cx1 = int(np.floor(x0 / xstep + 0.5)), int(np.ceil(x1 / xstep - 0.5))
        sel = (ix >= cx0) & (ix <= cx1)
        if not sel.any():
            raise ValueError("No data inside the profile range")
        ix, iy, w = ix[sel], iy[sel], w[sel]
        nx_in = cx1 - cx0 + 1
        iy0 = int(iy.min())
        ny_in = int(iy.max()) - iy0 + 1

        edges = np.linspace(x0, x1, nb + 1)
        Rx = self._dens_overlap_matrix(edges / xstep + 0.5 - cx0, nx_in)       # (nb, nx_in)
        A = sparse.coo_matrix((w, (ix - cx0, iy - iy0)), shape=(nx_in, ny_in)).tocsr()
        M = (Rx @ A).tocsr()                     # (nb, ny_in) sparse: mass of each Y row in each bin
        M.eliminate_zeros()
        M.sort_indices()
        n = np.asarray(M.sum(axis=1)).ravel()

        qa = np.asarray(qs)
        Q = np.full((qa.size, nb), np.nan)
        for b in range(nb):
            s, e = M.indptr[b], M.indptr[b + 1]
            if e == s or n[b] < min_count:
                continue
            d = M.data[s:e]
            rows = M.indices[s:e]
            cum = np.cumsum(d)
            t = qa * cum[-1]
            k = np.minimum(np.searchsorted(cum, t, side='left'), d.size - 1)   # first cum >= t
            f = np.clip((t - (cum[k] - d[k])) / d[k], 0.0, 1.0)               # position inside that row
            Q[:, b] = (rows[k] + iy0 - 0.5 + f) * ystep
        centres = 0.5 * (edges[:-1] + edges[1:])
        return centres, n, Q, qs


    @staticmethod
    def _dens_norm(how, lo, hi):
        """Colour normalisation: 'log' | 'linear' | 'sqrt' | 'cbrt'."""
        if how == 'log':
            return mcolors.LogNorm(vmin=max(lo, 1e-300), vmax=hi)
        if how in ('sqrt', 'cbrt'):
            if lo < 0:
                raise ValueError("norm='sqrt'/'cbrt' needs non-negative values; use norm='linear'")
            return mcolors.PowerNorm(0.5 if how == 'sqrt' else 1. / 3., vmin=lo, vmax=hi)
        if how == 'linear':
            return mcolors.Normalize(vmin=lo, vmax=hi)
        raise ValueError("norm must be 'log', 'linear', 'sqrt' or 'cbrt'")


    def _dens_clabel(self, reduce, weight, x, y, density, xlog10, ylog10):
        """Default colour-bar label."""
        kind, _ = self._dens_parse_reduce(reduce)
        if kind == 'sum':
            if density:
                ux = 'dex' if xlog10 else f'unit {x}'
                uy = 'dex' if ylog10 else f'unit {y}'
                return f"{weight} per {ux} per {uy}"
            return f"{weight} per bin"
        rname = str(getattr(reduce, '__name__', reduce)).lower()
        rname = self._DENS_REDUCE_ALIASES.get(rname, rname)
        m = re.fullmatch(r'q(\d+(?:\.\d+)?)', rname)
        return f"{m.group(1)}th percentile of {weight}" if m else f"{rname} of {weight}"


    @staticmethod
    def _dens_check_step(step, name):
        """Validate a tick step: None or a positive number."""
        if step is None:
            return None
        try:
            s = float(step)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a positive number (got {step!r})") from None
        if not np.isfinite(s) or s <= 0:
            raise ValueError(f"{name} must be a positive number (got {step!r})")
        return s


    @staticmethod
    def _dens_check_minor(minor, name):
        """Validate a minor-tick setting: None / True (automatic), False (none) or an int >= 2."""
        if minor is None or minor is True:
            return None
        if minor is False:
            return False
        if isinstance(minor, (int, np.integer)) and not isinstance(minor, bool) and minor >= 2:
            return int(minor)
        raise ValueError(f"{name} must be None, False or an integer >= 2 (number of minor "
                         f"intervals per major tick); got {minor!r}")


    @staticmethod
    def _dens_log10_label(p, mode='sci'):
        """Label of the tick at log10 coordinate p: 10^k, m x 10^k (or plain numbers)."""
        v = 10.0 ** p
        if mode == 'plain' and 1e-4 <= v < 1e6:
            return f"{float(f'{v:.3g}'):g}"
        k = int(round(p))
        if abs(p - k) < 1e-9:
            return rf"$\mathdefault{{10^{{{k}}}}}$"
        e = int(np.floor(p))
        m = 10.0 ** (p - e)
        return rf"$\mathdefault{{{m:.3g}\times10^{{{e}}}}}$"


    @staticmethod
    def _dens_linear_ticks(ax, which, lo, hi, step=None, minor=None):
        """Linear axis: one major tick every `step` (at multiples of it); minor subdivisions."""
        axis = ax.xaxis if which == 'x' else ax.yaxis
        if step is not None:
            if abs(hi - lo) / step > 1000:
                raise ValueError(f"{which}tick_step={step:g} would give more than 1000 ticks over "
                                 f"the range {lo:g} .. {hi:g}")
            axis.set_major_locator(MultipleLocator(step))
        if minor is False:
            axis.set_minor_locator(NullLocator())
        elif minor is not None:
            axis.set_minor_locator(AutoMinorLocator(minor))


    @classmethod
    def _dens_log10_ticks(cls, ax, which, lo, hi, labels='sci', step=None, minor=None):
        """Tick an axis whose coordinate is log10(v).

        step=None: 10^k major / 2..9 x 10^k minor ticks, taken from matplotlib's own log locator /
        formatter (evaluated on a throw-away log axis of the same size), so the result matches
        what a native log axis would show.
        step=X: one major tick every 10^X, i.e. every X decades, at multiples of X (X=1: every
        decade, X=2: 10^0, 10^2, 10^4 ...; X=0.5: 1, 3.16, 10, 31.6 ...).
        minor: None = automatic, False = none, int n = n equal subdivisions (in log10) of each
        major interval.  Automatic minors: the 2..9 x 10^k pattern for X=1, one per decade for
        integer X > 1, none for X < 1.  An int `minor` without `step` implies step=1.
        """
        setter = ax.set_xticks if which == 'x' else ax.set_yticks
        tol = 1e-9 * max(1.0, abs(hi - lo))
        if step is None and minor not in (None, False):
            step = 1.0
        if step is not None:
            X = float(step)
            if abs(hi - lo) / X > 1000:
                raise ValueError(f"{which}tick_step={X:g} would give more than 1000 ticks")
            k0, k1 = int(np.ceil((lo - tol) / X)), int(np.floor((hi + tol) / X))
            pos_M = X * np.arange(k0, k1 + 1)
            lab_M = [cls._dens_log10_label(p, labels) for p in pos_M]

            def subdivide(n):
                ks = np.arange(int(np.floor(lo / X)) - 1, int(np.ceil(hi / X)) + 2)
                return ((ks[:, None] + np.arange(1, n)[None, :] / n) * X).ravel()

            if minor is False:
                pos_m = np.array([])
            elif minor is None:
                if abs(X - 1.0) < 1e-9:
                    ks = np.arange(int(np.floor(lo)) - 1, int(np.ceil(hi)) + 2)
                    pos_m = (ks[:, None] + np.log10(np.arange(2, 10))[None, :]).ravel()
                elif X > 1.0:
                    pos_m = subdivide(int(round(X)) if abs(X - round(X)) < 1e-9 else 5)
                else:
                    pos_m = np.array([])
            else:
                pos_m = subdivide(minor)
            pos_m = pos_m[(pos_m >= lo - tol) & (pos_m <= hi + tol)]
            setter(pos_M, labels=lab_M)
            setter(pos_m, labels=[''] * len(pos_m), minor=True)
            return

        fig = ax.figure
        tmp = Figure(figsize=fig.get_size_inches(), dpi=fig.dpi)
        axt = tmp.add_axes(ax.get_position())
        if which == 'x':
            axt.set_xscale('log'); axt.set_xlim(10.0 ** lo, 10.0 ** hi); axis_t = axt.xaxis
        else:
            axt.set_yscale('log'); axt.set_ylim(10.0 ** lo, 10.0 ** hi); axis_t = axt.yaxis
        out = []
        for loc, fmt in ((axis_t.get_major_locator(), axis_t.get_major_formatter()),
                         (axis_t.get_minor_locator(), axis_t.get_minor_formatter())):
            vals = np.asarray(loc(), float)
            vals = vals[np.isfinite(vals) & (vals > 0)]
            keep = (np.log10(vals) >= lo - tol) & (np.log10(vals) <= hi + tol)
            vals = vals[keep]
            labs = fmt.format_ticks(vals) if vals.size else []
            if labels == 'plain':
                labs = [(f"{v:g}" if (l and 1e-4 <= v < 1e6) else l) for v, l in zip(vals, labs)]
            out.append((np.log10(vals), list(labs)))
        (pos_M, lab_M), (pos_m, lab_m) = out
        if minor is False:
            pos_m, lab_m = [], []
        setter(pos_M, labels=lab_M)
        setter(pos_m, labels=lab_m, minor=True)


    @staticmethod
    def _dens_grid(ax, grid, grid_kw, xlog10, ylog10, xminor=None, yminor=None):
        """Grid lines on top of the image: True = major, 'both' = major + minor.

        Linear axes get automatic minor ticks for the minor grid unless the minor ticks were set
        explicitly (xminor / yminor); log10 axes already carry their own minor ticks.
        """
        gk = dict(color='0.15', alpha=0.35, linewidth=0.6)
        gk.update(grid_kw or {})
        ax.set_axisbelow(False)                      # draw the grid on top of the image
        ax.grid(True, which='major', **gk)
        if grid == 'both':
            if not xlog10 and xminor is None:
                ax.xaxis.set_minor_locator(AutoMinorLocator())
            if not ylog10 and yminor is None:
                ax.yaxis.set_minor_locator(AutoMinorLocator())
            mk = dict(gk)
            mk['alpha'] = gk.get('alpha', 0.35) * 0.5
            mk['linewidth'] = gk.get('linewidth', 0.6) * 0.7
            ax.grid(True, which='minor', **mk)


    def plotdens(self, df, x, y, weight, xstep = None, ystep = None,
                 xlim = None, ylim = None, bins = None, binsize = None, norm = 'log', mincnt = 3,
                 cmap = 'turbo', smooth = 0.0, density = False, vmin = None, vmax = None,
                 figsize = (12, 8), dpi = 100, xlabel = None, ylabel = None, clabel = None, title = None,
                 invert_x = False, invert_y = False, colorbar = True, ax = None, tofile = None,
                 facecolor='white', reduce = 'sum', cell_weight = None, xlog10 = False, ylog10 = False,
                 grid = False, grid_kw = None, log_labels = 'sci',
                 xtick_step = None, ytick_step = None, xminor = None, yminor = None,
                 profile = None, profile_axis = 'x', profile_bins = 100, profile_mincnt = 10,
                 profile_weight = None, profile_color = 'magenta', profile_lw = 1.0,
                 profile_kw = None, profile_legend = None, return_profile = False):
        """
        Density plot of a DuckDB-style lattice histogram (columns x, y, weight),
        such as the output of [`qdens`][GaiaMagicDuck.GaiaMagicDuck.qdens].
        
        It also allows to overlay lines with percentiles of the data, either along the
        horizontal or vertical axis.

        Parameters
        ----------
        
        df : Pandas.dataframe
            Dataframe with the several columns (x,y,z) to be used for the plot
        
        x : str
            Name (in `df`) of the data for the X axis

        y : str
            Name (in `df`) of the data for the Y axis
        
        weight : str
            Name (in `df`) of the data for the Z or weight axis
        
        xstep : float, optional
            Data step (or resolution) to be used for the X axis

        ystep : float, optional
            Data step (or resolution) to be used for the Y axis
        
        xlim : tuple of float, optional
            Range (min,max) for the X axis
        
        ylim : tuple of float, optional
            Range (min,max) for the Y axis
        
        bins : tuple of float, optional
            With (nx, ny) you can indicate the number of bins in each axis. Default is
            about 80 % of the figure's pixel size, i.e. ~1 bin per screen pixel.
        
        binsize : tuple of float, optional
            (dx, dy) in data units (or as log10 if indicated with `xlog10` or `ylog10`),
            as alternative to `bins`.
        
        norm : str, optional
            'log', 'linear', 'sqrt', 'cbrt' for the Z (colour) axis.
        
        mincnt : int, optional
            bins with fewer summed counts (reduce='sum') or fewer sources / occupied cells
            (other reductions, see cell_weight) are left blank. Always counted before
            any `density` normalisation.
        
        cmap : str, optional
            Colour map to be used
        
        smooth : float, optional
            Gaussian sigma in output bins (0 = none)
        
        density : bool, optional
            For `reduce='sum'` only: counts per unit `x` per unit `y` (per dex on log10 axes)
        
        vmin : float, optional
            Minimum value for the Z axis
        
        vmax : float, optional
            Maximum value for the Z axis
        
        figsize : tuple of int, optional
            Figure size
        
        dpi : int, optional
            Resolution of the figure
        
        xlabel : str, optional
            Label for the horizontal axis
    
        ylabel : str, optional
            Label for the vertical axis
        
        clabel : str, optional
            Label for the colour bar
        
        title : str, optional
            Title for the plot
        
        invert_x : bool, optional
            Invert (mirror) the X axis
        
        invert_y : bool, optional
            Invert (mirror) the Y axis
        
        colorbar : bool, optional
            Show the color bar
    
        ax : Matplotlib.axes
            It allows creating this plot as part of another figure
    
        tofile : str, optional
            It allows storing the plot to a PNG file
    
        facecolor : str, optional
            Background color
    
        reduce : str, optional
            Function to be applied when binning the data for the plot rendering.
            It can be 'sum' (default), 'mean', 'median', 'min', 'max', 'std',
            'qNN' (e.g. 'q90'), or the numpy functions np.sum, np.mean, etc.
        
        cell_weight : Pandas.dataframe
            Data column with per-cell weights (e.g. the number of sources) used
            by mean / std / median / qNN. None = every occupied cell counts equally
            (like hexbin).
        
        xlog10 : bool, optional
            Set this to True to indicate that `x` actually contains log10 (not linear) values.
            With this, the axis is shown with the original values (not their logarithm, as
            returned by the query), and the ticks are shown in a logarithmic fashion
        
        ylog10 : bool, optional
            Same as `xlog10` but for `y`
        
        grid : str, optional
            It can be False (no grid), True (just major grid lines), or 'both'
            (major + minor grid lines)
        
        grid_kw : Matplotlib.dict, optional
            dict of matplotlib line properties for the grid (colour, alpha, linewidth, ...)
        
        log_labels : str, optional
            When using log scales, set to 'sci' (10^k, 2x10^k ...) or to 'plain'
            (0.1, 1, 10, 100 ...) for the tick labels.
        
        xtick_step : float, optional
            Place one major tick every this N value (at multiples of this), in plotted units.
            On log10 axes, N is in dex, i.e. "one tick every 10^N"; with this, 1 = every decade
            (10^0, 10^1, ...), 2 = every two decades (10^0, 10^2, ...), 0.5 = 1, 3.16, 10,
            31.6 ...  or None = matplotlib's automatic ticks
        
        ytick_step : float, optional
            See `xtick_step`
    
        xminor : int, optional
            Minor ticks: None = automatic, False = none, or an integer n >= 2 meaning "n" equal
            subdivisions of each major interval (on log10 axes the subdivisions are equal in
            log10; an integer without *tick_step implies one major tick per decade).
            Automatic minors on log10 axes: 2..9 x 10^k for a step of 1, one per decade for
            an integer step > 1, none for a step < 1. With grid='both' the minor ticks also
            get grid lines.
        
        yminor : int, optional
            See `xminor`
        
        profile : list of float
            Overlay percentile line(s): for each bin along X, the percentiles of the
            distribution of Y over all Y values. None/False = off; True = the median;
            or a list such as [50, 0.99, 0.01]: a value <= 1 is a fraction (0.99, 0.01;
            1 = the maximum), a value > 1 is a percentage (50, 99), and '1%', 'p1', 'q99'
            or 'median' are also understood. [50, 0.99, 0.01] = 50th, 99th, 1st percentile.
        
        profile_axis : str, optional
            'x' (default) bins values along X with percentiles of Y.
            With 'y', it bins along Y with percentiles of X.
        
        profile_bins : int, optional
            Number of bins along the binned axis (default 100).
        
        profile_mincnt : int, optional
            Bins with fewer sources than this leave a gap in the line
            (default 10; use larger values for extreme percentiles).

        profile_weight : float, optional
            column with the number of sources of each cell.  Default: `weight` when
            reduce='sum' (the counts), otherwise `cell_weight`.
        
        profile_color : str, optional
            Colour of the profile line(s); median is solid, others are dashed
        
        profile_lw : float, optional
            Width of the profile line(s); other lines than median are 20 % thinner
        
        profile_kw : Matplotlib.dict, optional
            Dict of matplotlib Line2D properties applied to all profile lines (it wins
            over the defaults, e.g. dict(alpha=.8, linestyle='-.')).
        
        profile_legend : bool, optional
            Default: shown when there is more than one line
        
        return_profile : bool, optional
            Also return the profile as a dict of arrays (see below)
        
        Notes
        -----

        The profile is computed with the same area-weighted model as the image,
        over the whole data range of the other coordinate, and drawn in plotted
        coordinates (so also correct on log10 axes: the percentile of log10(y)
        is log10 of the percentile of y).

        The method returns (fig, ax, H, extent); extent is in plotted coordinates
        (log10 on log10 axes). With return_profile=True, a fifth item is appended:
        {<binned column>: bin centres, 'n': sources per bin, '<other column>_p50':
        ..., '<other column>_p1': ..., ...} (values in plotted coordinates,
        i.e. log10 on log10 axes; NaN in the gaps).
        """
        xts = self._dens_check_step(xtick_step, 'xtick_step')       # fail early on bad tick settings
        yts = self._dens_check_step(ytick_step, 'ytick_step')
        xmin = self._dens_check_minor(xminor, 'xminor')
        ymin = self._dens_check_minor(yminor, 'yminor')
        xs, ys, ws = (np.asarray(df[c], float) for c in (x, y, weight))
        cws = None if cell_weight is None else np.asarray(df[cell_weight], float)

        def to_log_range(lim, flag, name):
            if lim is None or not flag:
                return lim
            if min(lim) <= 0:
                raise ValueError(f"{name} must be positive when the axis is log10")
            return (np.log10(lim[0]), np.log10(lim[1]))
        xlim_p = to_log_range(xlim, xlog10, 'xlim')
        ylim_p = to_log_range(ylim, ylog10, 'ylim')

        if bins is None and binsize is None:
            bins = (max(100, int(figsize[0] * dpi * 0.8)), max(100, int(figsize[1] * dpi * 0.8)))
        H, ext, N = self._densarray(xs, ys, ws, xstep, ystep, xlim_p, ylim_p, bins or (900, 600),
                                      binsize, smooth, density, reduce=reduce, cell_weight=cws,
                                      return_n=True)

        # ---- colour scale ----
        thr = mincnt if mincnt is not None else 0
        bad = ~np.isfinite(H) | (N < thr)
        if norm == 'log':
            bad |= H <= 0
        Hm = np.ma.masked_where(bad, H)
        pos = Hm.compressed()
        lo = pos.min() if vmin is None and pos.size else vmin
        hi = pos.max() if vmax is None and pos.size else vmax
        if lo is None or hi is None:
            raise ValueError("Nothing left to plot (check mincnt / ranges"
                             + ("; a log colour scale needs positive values, try norm='linear'"
                                if norm == 'log' else "") + ")")
        if hi <= lo:
            hi = lo * 1.01 if lo > 0 else lo + 1.0
        nrm = self._dens_norm(norm, lo, hi)

        # ---- figure ----
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor=facecolor)
        else:
            fig = ax.figure
        cm = plt.get_cmap(cmap)
        if hasattr(cm, 'with_extremes'):                       # matplotlib >= 3.4
            cm = cm.with_extremes(bad=(0.0, 0.0, 0.0, 0.0))    # masked bins are transparent
        else:
            cm = cm.copy()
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
                clabel = self._dens_clabel(reduce, weight, x, y, density, xlog10, ylog10)
            cbar.set_label(clabel)

        # ticks must be set after the colorbar has taken its space (tick density depends on axes size)
        xr = (min(ext[0], ext[1]), max(ext[0], ext[1]))
        yr = (min(ext[2], ext[3]), max(ext[2], ext[3]))
        if xlog10:
            self._dens_log10_ticks(ax, 'x', xr[0], xr[1], log_labels, xts, xmin)
        elif xts is not None or xmin is not None:
            self._dens_linear_ticks(ax, 'x', xr[0], xr[1], xts, xmin)
        if ylog10:
            self._dens_log10_ticks(ax, 'y', yr[0], yr[1], log_labels, yts, ymin)
        elif yts is not None or ymin is not None:
            self._dens_linear_ticks(ax, 'y', yr[0], yr[1], yts, ymin)
        if grid:
            self._dens_grid(ax, grid, grid_kw, xlog10, ylog10, xmin, ymin)

        # ---- percentile profile lines ----
        prof_out = None
        if profile is not None and profile is not False:
            kind, _ = self._dens_parse_reduce(reduce)
            if profile_weight is not None:
                pw = np.asarray(df[profile_weight], float)
            elif kind == 'sum':
                pw = ws
            elif cws is not None:
                pw = cws
            else:
                raise ValueError("profile needs the number of sources of each cell: pass "
                                 "profile_weight='<column>' (or cell_weight='<column>')")
            if profile_axis not in ('x', 'y'):
                raise ValueError("profile_axis must be 'x' or 'y'")
            lim = (ext[0], ext[1]) if profile_axis == 'x' else (ext[2], ext[3])
            cen, npb, Q, qs = self._densprofile(xs, ys, pw, profile, xstep, ystep, lim=lim,
                                                bins=profile_bins, axis=profile_axis,
                                                min_count=profile_mincnt)
            alias = {'lw': 'linewidth', 'ls': 'linestyle', 'c': 'color'}
            user = {alias.get(k, k): v for k, v in (profile_kw or {}).items()}
            lines = []
            for q, row in zip(qs, Q):
                is_med = abs(q - 0.5) < 1e-12
                kw = dict(color=profile_color, linewidth=profile_lw if is_med else 0.8 * profile_lw,
                          linestyle='-' if is_med else '--', solid_capstyle='round',
                          dash_capstyle='round', zorder=4)
                kw.update(user)
                if 'path_effects' not in kw:                 # thin white halo: visible on any colour
                    kw['path_effects'] = [pe.withStroke(linewidth=kw['linewidth'] + 2.0,
                                                        foreground='white', alpha=0.6)]
                px, py = (cen, row) if profile_axis == 'x' else (row, cen)
                ln, = ax.plot(px, py, label=self._dens_qlabel(q), **kw)
                lines.append(ln)
            show_leg = len(qs) > 1 if profile_legend is None else bool(profile_legend)
            if show_leg:
                ax.legend(handles=lines, loc='best', framealpha=0.85, fontsize=9)
            bname, oname = (x, y) if profile_axis == 'x' else (y, x)
            prof_out = {bname: cen, 'n': npb}
            for q, row in zip(qs, Q):
                prof_out[f"{oname}_p{100.0 * q:g}"] = row

        if tofile is not None:
            fig.savefig(tofile, bbox_inches='tight', dpi=dpi, facecolor=facecolor)
        if return_profile:
            return fig, ax, H, ext, prof_out
        return fig, ax, H, ext
