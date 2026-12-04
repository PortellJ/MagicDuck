```python
from gaiamagicduck import GaiaMagicDuck

gmd = GaiaMagicDuck("gaia.duckdb", "gaia_source")
df = gmd.qskymap("count(*) as counts", "phot_g_mean_mag < 18").df()
gmd.plotsky(df, df["counts"], binscale="log", clabel="Counts", grid=True)
```
