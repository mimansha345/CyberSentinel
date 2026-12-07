"""Runs the dashboard flow headlessly and checks charts, SQL tab and downloads.  python tests/e2e_nojava.py"""
import os, shutil, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest
import pandas as pd
ok=[]
def check(n,c,x=""): ok.append(bool(c)); print(("PASS  " if c else "FAIL  ")+n,x)
check("java is not available in this process", shutil.which("java") is None and "JAVA_HOME" not in os.environ)
check("pyspark not installed", __import__("importlib").util.find_spec("pyspark") is None)
at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=300).run()
def nav(p): at.sidebar.radio[0].set_value(p).run()
def click(l): [b for b in at.button if l in b.label][0].click().run()
def noexc(n): check(n, not at.exception and not at.error, [e.value for e in list(at.exception)+list(at.error)][:2])
at.run(); noexc("app starts without Java")
check("sidebar shows Data Processing Engine: Polars + DuckDB", any("Data Processing Engine: Polars + DuckDB" in c.value for c in at.sidebar.caption))
click("Use this dataset"); nav("Big Data Processing"); click("Run processing pipeline"); noexc("processing")
click("Run SQL"); noexc("SQL console runs"); check("SQL result table shown", len(at.dataframe) >= 4)
nav("Security Dashboard"); noexc("dashboard"); n=len(at.get("plotly_chart")); check("dashboard charts rendered", n >= 4, f"({n} plotly charts)")
nav("Intrusion Detection"); click("Train Random Forest"); click("Classify traffic"); noexc("RF train + predict")
nav("Anomaly Detection"); click("Run Isolation Forest"); noexc("Isolation Forest"); check("anomaly charts", len(at.get("plotly_chart")) >= 2)
nav("Model Evaluation"); noexc("model evaluation"); check("confusion matrix + importance charts", len(at.get("plotly_chart")) >= 2)
nav("Reports"); click("Create cleaned CSV"); noexc("reports")
dl=[b for b in at.get("download_button")]; check("download buttons present", len(dl) >= 6, f"({len(dl)} buttons)")
out=ROOT/"outputs"
csvf=out/"cleaned_dataset.csv"; pq=ROOT/"data/processed/cleaned.parquet"
check("cleaned CSV file valid", csvf.exists() and len(pd.read_csv(csvf)) == at.session_state.proc["final_rows"])
check("cleaned Parquet file valid", pd.read_parquet(pq).shape[0] == at.session_state.proc["final_rows"])
check("summary CSVs saved", len(list(out.glob("summary_*.csv"))) >= 5, str(sorted(p.name for p in out.glob("summary_*.csv"))))
check("predictions + anomaly CSVs saved", (out/"intrusion_predictions.csv").exists() and (out/"anomaly_results.csv").exists())
print(f"\n{sum(ok)}/{len(ok)} checks passed"); sys.exit(0 if all(ok) else 1)
