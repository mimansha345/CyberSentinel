"""Drives every Streamlit page headlessly with streamlit.testing and reports exceptions.  python tests/ui_test.py"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600).run()
problems = []

def check(name):
    errs = [e.value for e in at.exception]
    errs += [e.value for e in at.error]
    print(("FAIL " if errs else "PASS ") + name, errs[:2] if errs else "")
    if errs: problems.append(name)

def goto(page):
    at.sidebar.radio[0].set_value(page).run(); check(f"open {page}")

def click(label):
    b = [b for b in at.button if label in b.label]
    assert b, f"button {label!r} not found: {[x.label for x in at.button]}"
    b[0].click().run(); check(f"click {label}")

check("initial load (Data Source)")
click("Use this dataset")
goto("Dataset Explorer"); click("Run exploration")
print("   explorer KPIs:", [m.value for m in at.markdown if 'class="kpi' in m.value][:1] and "rendered")
goto("Big Data Processing"); click("Run processing pipeline")
goto("Security Dashboard")
goto("Intrusion Detection"); click("Train Random Forest"); click("Classify traffic")
goto("Anomaly Detection"); click("Run Isolation Forest")
goto("Model Evaluation")
goto("Reports")
click("Create cleaned CSV")
print("\nUI problems:", problems or "none")
sys.exit(1 if problems else 0)
