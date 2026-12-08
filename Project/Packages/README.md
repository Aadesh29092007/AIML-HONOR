# sla_audit

A small, installable PySpark package used by the Assignment 18 pipeline.

* `sla_audit.geohash` – pure-Python `encode`/`decode` **and** `geohash_col()`, a native Spark SQL
  expression (bit interleaving + base-32 lookup) that geohashes millions of rows inside the JVM,
  with no Python UDF serialisation.
* `sla_audit.audit.SLAAuditor` – ping-quality checks (time gaps, implied teleport speeds via
  window `lag`), per-order SLA breach flags, breach summaries and rider scorecards.

```bash
python -m build --wheel          # -> dist/sla_audit-1.0.0-py3-none-any.whl
pip install dist/sla_audit-1.0.0-py3-none-any.whl
```

```python
from sla_audit import SLAAuditor, geohash_col
auditor = SLAAuditor(sla_minutes=30)
pings = pings.withColumn("gh7", geohash_col("lat", "lon", 7))
quality = auditor.ping_quality(pings)
```

To ship it to executors: `spark.sparkContext.addPyFile("dist/sla_audit-1.0.0-py3-none-any.whl")`
or `spark-submit --py-files dist/sla_audit-1.0.0-py3-none-any.whl`.
