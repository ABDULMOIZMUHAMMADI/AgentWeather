"""Groq ka chhota test: kya naya model chal raha hai? Chalao: python src/test_groq.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv

load_dotenv()
from llm import LLM

llm = LLM()
print("Model:", llm.model, "| init_error:", llm.init_error)
out = llm.call_json(
    "test",
    "Tum ek weather assistant ho. Sirf JSON do.",
    'Karachi mein AQI 130 hai. JSON do: {"message": "<ek chhota jumla>", "severity": "advisory"}',
    validate=lambda o: isinstance(o, dict) and "message" in o,
)
r = llm.records[-1] if llm.records else {}
print("status:", r.get("status"), "| latency:", r.get("latency_s"), "s")
print("error :", r.get("error") or "-")
print("jawab :", out)
