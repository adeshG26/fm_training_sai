from datetime import datetime
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq

CUT = datetime(2027, 10, 1)  # eval_ts from the label files
SRC, OUT = "data/client_uncut", "data/client"

# Events: keep only ts < CUT, reading one row group at a time to save memory
pf = pq.ParquetFile(f"{SRC}/events.parquet")
cut = pa.scalar(CUT, type=pf.schema_arrow.field("ts").type)
n_in = n_out = 0
with pq.ParquetWriter(f"{OUT}/events.parquet", pf.schema_arrow, compression="zstd") as w:
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i); n_in += t.num_rows
        t = t.filter(pc.less(t["ts"], cut)); n_out += t.num_rows
        w.write_table(t, row_group_size=131072)
print(f"events {n_in:,} -> {n_out:,}")

# Profiles: date them at CUT and drop milestones after CUT
p = pq.read_table(f"{SRC}/profiles.parquet")
rows = p.to_pylist()
for r in rows:
    r["as_of"] = CUT
    r["lifelong"] = [m for m in r["lifelong"] if m["ts"] is None or m["ts"] < CUT]
pq.write_table(pa.Table.from_pylist(rows, schema=p.schema), f"{OUT}/profiles.parquet", compression="zstd")

print("latest event:", pc.max(pq.read_table(f"{OUT}/events.parquet", columns=["ts"])["ts"]))