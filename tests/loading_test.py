"""Dataset-loading tests for the Polars + DuckDB engine.  python tests/loading_test.py"""
import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from src import data_processor as dp, analytics as an
ok = []
def check(n, c, extra=""):
    ok.append(bool(c)); print(("PASS  " if c else "FAIL  ") + n, extra)

check("pyspark is NOT importable / not needed", __import__("importlib").util.find_spec("pyspark") is None)
check("engine info", dp.engine_info()["name"] == "Polars + DuckDB", str({k: v for k, v in dp.engine_info().items() if k != "name"}))
samples = dp.ensure_samples()
for style, label in (("cicids", "label"), ("unsw", "attack_cat")):
    f = samples[style][0]
    t = time.time(); info = dp.dataset_info(f)
    check(f"{style}: header/schema loads", len(info["columns"]) > 10 and info["suggested_label"] == label, f"({len(info['columns'])} cols, label={info['suggested_label']}, {(time.time()-t)*1000:.0f} ms)")
    ex = dp.explore_dataset(f)
    check(f"{style}: explorer shows records", ex["total_rows"] > 1000 and len(ex["preview"]) == 100 and ex["engine"] == "Polars + DuckDB",
          f"({ex['total_rows']} rows, {ex['missing_total']} missing, {ex['duplicates']} duplicates)")
    s = dp.process_dataset(f, None, is_synthetic=True)
    if style == "cicids": ref = s
    check(f"{style}: pipeline output", s["final_rows"] > 1000 and Path(s["output_path"]).is_file(), f"({s['seconds']} s)")
    k = an.sql_kpis(s["output_path"])
    check(f"{style}: DuckDB KPIs consistent", k["total"] == s["final_rows"] and k["normal"] + k["malicious"] == k["total"])
    check(f"{style}: SQL console works", an.sql_run(s["output_path"], "SELECT target_label, COUNT(*) c FROM traffic GROUP BY 1")["c"].sum() == k["total"])
try:
    an.sql_run(s["output_path"], "DROP VIEW traffic"); check("SQL console rejects non-SELECT", False)
except ValueError: check("SQL console rejects non-SELECT", True)
try: dp.dataset_info("/no/such.csv"); check("missing path -> clear error", False)
except FileNotFoundError as e: check("missing path -> clear FileNotFoundError", "No CSV file found" in str(e))
# dirty file: latin-1 bytes, Infinity/NaN, ragged line, numeric label
Path("/tmp/dirty.csv").write_bytes(b"Flow Duration,Total Fwd Packets,Flow Bytes/s,Label\n10,2,Infinity,Caf\xe9 attack\n20,3,NaN,BENIGN\n20,3,NaN,BENIGN\n-5,1,7.5,BENIGN\n30,4,,BENIGN\n")
d = dp.process_dataset("/tmp/dirty.csv", None, output_dir="/tmp/dirty_out")
check("dirty CSV: inf/NaN repaired, negative + duplicate rows removed", d["final_rows"] == 3 and d["duplicates_removed"] == 1 and d["rows_removed_negative"] == 1, str(d["final_rows"]))
# multiple files as one dataset + folder
Path("/tmp/multi").mkdir(exist_ok=True)
import shutil; shutil.copy(samples["cicids"][0], "/tmp/multi/a.csv"); shutil.copy(samples["cicids"][1], "/tmp/multi/b.csv")
m = dp.process_dataset("/tmp/multi", None, output_dir="/tmp/multi_out")
check("folder of CSVs read as one dataset", m["raw_rows"] == dp.explore_dataset(samples["cicids"][0])["total_rows"] + dp.explore_dataset(samples["cicids"][1])["total_rows"], str(m["raw_rows"]))
# lazy / streaming path for big inputs
old = dp.EAGER_MB; dp.EAGER_MB = 0
st_ = dp.process_dataset(samples["cicids"][0], None, output_dir="/tmp/lazy_out", is_synthetic=True)
dp.EAGER_MB = old
check("lazy streaming mode gives identical result", all(st_[k] == ref[k] for k in ("final_rows", "duplicates_removed", "invalid_values_replaced", "rows_removed_negative", "normal_count", "malicious_count", "label_counts")), str((st_["final_rows"], st_["duplicates_removed"])))
print(f"\n{sum(ok)}/{len(ok)} checks passed"); sys.exit(0 if all(ok) else 1)
