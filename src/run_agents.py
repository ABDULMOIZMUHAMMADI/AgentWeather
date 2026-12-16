"""Hourly agent run (runs after the ingestion in GitHub Actions).

    python src/run_agents.py                 # real: Hopsworks + Groq
    python src/run_agents.py --local         # without Hopsworks (local_store/ + eda_output/data_snapshot.csv)
    python src/run_agents.py --local --no-llm   # LLM off too: fallback text only
"""
import argparse
import sys
from datetime import datetime, timezone

import pandas as pd

import agents
from llm import LLM
from store import WRITE_FAILURES, get_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--force-report", action="store_true", help="write the report now (do not wait for the 24h interval)")
    ap.add_argument("--now", help="for tests: ISO time, e.g. 2026-12-11T16:00:00Z")
    a = ap.parse_args()

    now = pd.Timestamp(a.now) if a.now else pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    store = get_store(local=a.local)
    llm = LLM(enabled=not a.no_llm)
    print(f"Store: {store.kind} | LLM: {'off (' + str(llm.init_error) + ')' if llm.client is None else llm.model} | now: {now}")

    out = agents.run(store, llm, now, force_report=a.force_report)
    for n in out.get("notes", []):
        print("  -", n)
    if out.get("curve") is None:
        sys.exit("The Forecast Agent failed, see the notes above.")
    rep = out.get("report")
    if rep:
        print(f"\nREPORT ({rep['source']}): {rep['headline']}\n{rep['body']}")
    for al in out.get("new_alerts", []):
        print(f"\nALERT [{al['severity']}] ({al['source']}) {al['rule']}\n  public: {al['public']}")
    if WRITE_FAILURES:
        print("\n!! These logs could NOT be written to Hopsworks (network/Kafka?):")
        for w in WRITE_FAILURES:
            print("   -", w)
        sys.exit(1)


if __name__ == "__main__":
    main()
