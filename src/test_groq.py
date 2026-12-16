"""Small Groq test: is the new model working? Run: python src/test_groq.py"""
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
    "You are a weather assistant. Reply with JSON only.",
    'AQI in Karachi is 130. Reply with JSON: {"message": "<one short sentence>", "severity": "advisory"}',
    validate=lambda o: isinstance(o, dict) and "message" in o,
)
r = llm.records[-1] if llm.records else {}
print("status:", r.get("status"), "| latency:", r.get("latency_s"), "s")
print("error :", r.get("error") or "-")
print("answer:", out)
