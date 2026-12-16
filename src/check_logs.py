"""Read the Hopsworks log tables directly and print them (run this if something on the dashboard is empty)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv

load_dotenv()
from store import LOGS, LOG_VERSION, get_store

st = get_store()
print("Store:", st.kind)
for name in LOGS:
    try:
        fg = st.fs.get_feature_group(name, version=LOG_VERSION)
        df = fg.read()
        print(f"{name:16s} rows={len(df)}", ("cols=" + ",".join(df.columns[:6])) if len(df) else "")
    except Exception as e:
        print(f"{name:16s} ERROR {type(e).__name__}: {str(e)[:300]}")
