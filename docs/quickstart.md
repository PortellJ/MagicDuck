These examples have been created using [this small (7.2 MB) Parquet data file](data/gmd_gdr4_demo.parquet),
with just ~300 thousand sources from GaiaDR4 using this DuckDB query on the GaiaSource table (converted to DuckDB with GaiaSource shortened to `gs`),
simply to get a small subset of nice sources:

```sql
COPY (
    SELECT source_id, parallax, parallax_error, phot_g_mean_mag, bp_rp
    FROM gs
    WHERE random_index < 10e6
        AND phot_g_mean_mag NOT NULL
        AND visibility_periods_used >= 10
        AND parallax_over_error >= 3
        AND (ruwe BETWEEN 0.95 AND 1.2)
        AND radial_velocity NOT NULL
        AND distance_gspphot NOT NULL
    ) TO 'gmd_gdr4_demo.parquet' (FORMAT 'parquet', COMPRESSION 'zstd');
```

<sub>*Gaia data are distributed under the [CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/deed.en) license. For details and guidelines concerning commercial use of the Gaia data, please see the [Terms and Conditions](https://www.cosmos.esa.int/web/esdc/terms-and-conditions) for the use of data in the ESA space science archives.*</sub>

<sub>*This work has made use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium ([DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium)).
Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.*</sub>


___


```python
import GaiaMagicDuck as gmd

# Create object and connect to a DB (assuming that you have a database in
# the indicated path), allowing DuckDB to use up to 4 threads and 8 GB of RAM
gdb = gmd.GaiaMagicDuck("data/gaia.duckdb", "gaia_source", 4, "8GB")

# You can run simple queries as-is:
gdb.con.sql("SELECT count(*) FROM gaia_source")

# ...which is equivalent to:
gdb.qget("count(*)")

# You can even use the "%%sql" 'magic' in a Notebook cell to
# write SQL as-is:
%%sql
SELECT * FROM gaia_source LIMIT 5

# Talking about magic, you can also install additional Python packages in case
# the MagicDuck deployment does not have it:
%pip install --user fapyc

# You can also use Parquet files. To make sure that your main table
# is now the Parquet one, you may reset/redefine the connection. Let's
# use the example data file mentioned above:
gdb = gmd.GaiaMagicDuck(None, None, 4, "'8GB'")
gdb.set_main_parquet("data/gmd_gdr4_demo.parquet")


# Let's make use of DuckDB's "histogram" function to get two histograms
# from the Parquet file we just registered:
hist = gdb.qget("""
    histogram(""" + gdb.quant("phot_g_mean_mag",20) + """) AS gmag,
    histogram(""" + gdb.quant("bp_rp",20) + """) FILTER(bp_rp NOT NULL) AS bprp""",
    "phot_g_mean_mag NOT NULL"
    ).df()
# ...which is equivalent to this query (note how we can indicate the
# output dataframe with "-o"):
```
```sql
%%sql -o hist
SELECT 
    histogram((round((phot_g_mean_mag) * 20) / 20)) AS gmag,
    histogram((round((bp_rp) * 20) / 20)) FILTER(bp_rp NOT NULL) AS bprp
FROM read_parquet('data/gmd_gdr4_demo.parquet') WHERE phot_g_mean_mag NOT NULL
```
```python
# ...and then you can plot the outputs e.g. like this:
import matplotlib.pyplot as plt
import numpy as np
plt.figure(figsize=(10, 6))
x = hist['gmag'].values[0].keys()
y = hist['gmag'].values[0].values()
h = plt.semilogy(x, y, label='Raw G Mag')
x = hist['bprp'].values[0].keys()
y = hist['bprp'].values[0].values()
h = plt.semilogy(x, y, label='BP-RP')
plt.xlim(-1,18.0)
plt.xticks(np.arange(-1,18.0,1))
plt.title("Gaia DR4: just a few random sources from GaiaSource")
plt.xlabel("Magnitude or colour [mag]")
plt.ylabel("Counts per 0.05mag bin")
plt.legend()
plt.grid(True)
```
![Histogram demo](images/histogram_demo.png)
```python
# Let's now get a density plot; first, the query:
hist = gdb.qget("count(*) as counts, " +
                 gdb.quant("phot_g_mean_mag",100) + " as gmag, " +
                 gdb.quantlog("parallax_error",100) + " as plx",
                 cond=None,
                 groupby = "gmag,plx").df()
# ...which can also be done like this:
hist = gdb.qdens("phot_g_mean_mag", 0.01, "gmag",
                 "parallax_error", 0.01, "plx",
                 "count(*) as counts",
                 logy = True)
# And now we can plot it, including median and percentiles:
gdb.plotdens(hist, x='gmag', y='plx', weight='counts',
            xlim=(9.0,18.0), ylim=(4e-3,0.1),
            xlabel='Raw G Magnitude [mag]', ylabel='Parallax error [mas]',
            clabel='Counts',
            title='Gaia DR4: just a few random sources from GaiaSource',
            reduce='sum', ylog10='True', grid='both', xtick_step=1, ytick_step=1,
            log_labels='plain', profile=[50,0.95,0.05], profile_lw=1.0,
            mincnt=1, figsize=(10,6))
```
![Density plot demo](images/densplot_demo.png)
```python
# Let's show another density plot:
hist = gdb.qdens("bp_rp", 100, "bprp",
                 "phot_g_mean_mag + 5*log10(parallax) - 10", 100, "absg",
                 "count(*) as counts")
gdb.plotdens(hist, x='bprp', y='absg', weight='counts',
            xlim=(0.0,3.5), ylim=(-2.0, 10.0), xlabel='BP-RP [mag]',
            ylabel='Absolute G magnitude from raw apparent G and 1/parallax [mag]',
            clabel='Counts',
            title='GaiaDR4: Colour-Magnitude Diagram of a few random sources',
            reduce='sum', xtick_step=1, ytick_step=2.5, figsize=(6,8),
            invert_y=True, grid=True, bins=(500,500), mincnt=2)
```
![Density plot demo](images/densplot_demo2.png)
```python
# And finally, let's get some skymaps.
# First a simple density map:
skymap = gdb.qskymap("count(*) as counts").df()
# Let's showcase some of the options available:
gdb.plotsky(skymap, skymap['counts'], redfunc='sum',
            binscale='cbrt', cmap='Greys_r', clabel="Source counts",
            title="Gaia DR4: just a few random sources from GaiaSource",
            fig_scale=0.5, cells_per_pixel=1, per_area=True,
            grid = True)
```
![Skymap demo](images/skymap_demo.png)
```python
# Next, a skymap of some statistical quantity:
skymap = gdb.qskymap("median(bp_rp) as medbprp", "parallax < 1").df()
# Here, supersample = 9 slows down a lot the plotting, but it's still
# reasonably fast (just a few seconds) and provides a better plot
# for this very empty map
gdb.plotsky(skymap, skymap['medbprp'], redfunc='median',
            binscale='linear', cmap='turbo', clabel="Median BP-RP colour [mag]",
            title="Gaia DR4: just a few random sources from GaiaSource",
            fig_scale=0.5, cells_per_pixel=1, supersample = 9,
            doequat = True)
```
![Skymap demo](images/skymap_demo2.png)
```python
# Finally, a sky-realistic plot including star colours!
skymap = gdb.qskymap("""count(*) as counts,
                mean(phot_g_mean_mag) as medmag,
                mean(bp_rp) as medcol""").df()
gdb.plotsky(skymap, skymap['counts'], redfunc='sum',
            binscale='cbrt', clabel="Source counts",
            title="Gaia DR4: just a few random sources from GaiaSource",
            medmag=skymap['medmag'], medcol=skymap['medcol'], hue_map='stellar',
            mag_range=(15.0,21.0), mag_floor=0.9, saturation=0.9, col_range=(0.4,3.6),
            fig_scale=0.5, cells_per_pixel=1, supersample = 9)
```
![Skymap demo](images/skymap_demo3.png)
```python
```
