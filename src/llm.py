"""LLM wrapper (Groq, free API). Every call is logged: prompt, response, latency, status.

The Alert and Weather Report agents talk to the LLM through this class. If the LLM fails (no key, timeout,
rate limit, invalid JSON) `call()` returns None and the agent uses its FALLBACK (template text).
Failed calls also go to failure_log (run_agents.py takes care of that).
"""
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone

DEFAULT_MODEL = "openai/gpt-oss-120b"   # Groq retired llama-3.3-70b on 16 Aug 2026. Can be changed with the GROQ_MODEL env variable
MAX_LOG_CHARS = 8000


def _now():
    return datetime.now(timezone.utc)


def extract_json(text: str):
    """The LLM sometimes wraps its answer in ```json ... ```; extract the first JSON object."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


class LLM:
    def __init__(self, client=None, model=None, enabled=True, retries=2, timeout=30):
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        self.retries, self.timeout = retries, timeout
        self.records = []           # all calls of this run (run_agents.py writes them to the store)
        self.client, self.init_error = client, None
        if client is None and enabled:
            key = os.getenv("GROQ_API_KEY")
            if not key:
                self.init_error = "GROQ_API_KEY is not set"
            else:
                try:
                    from groq import Groq
                    self.client = Groq(api_key=key, timeout=timeout)
                except Exception as e:
                    self.init_error = f"could not create the Groq client: {e}"
        elif not enabled:
            self.init_error = "LLM disabled (--no-llm)"

    def _record(self, agent, prompt, response, latency, status, error, fallback_used):
        rec = dict(id=str(uuid.uuid4()), time=_now(), agent=agent, model=self.model,
                   prompt=prompt[:MAX_LOG_CHARS], response=(response or "")[:MAX_LOG_CHARS],
                   latency_s=round(latency, 3), status=status, error=(error or "")[:500],
                   fallback_used=fallback_used)
        self.records.append(rec)
        return rec

    def call_json(self, agent, system, user, validate=None):
        """Asks for a JSON answer. Returns a dict on success, otherwise None (and the call is logged as failed).
        If validate(obj) returns False or raises, the answer counts as 'invalid_output'."""
        prompt = f"[SYSTEM]\n{system}\n\n[USER]\n{user}"
        if self.client is None:
            self._record(agent, prompt, "", 0.0, "skipped", self.init_error or "no client", True)
            return None
        last_err, text, t0 = "", "", time.time()
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                extra = {}
                if "gpt-oss" in self.model:
                    # reasoning model: thinking tokens also count towards max_tokens
                    extra["extra_body"] = {"reasoning_effort": "low"}
                r = self.client.chat.completions.create(
                    model=self.model, temperature=0.3, max_tokens=4000,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    **extra)
                text = r.choices[0].message.content or ""
                obj = extract_json(text)
                if validate is not None and not validate(obj):
                    raise ValueError("answer failed validation (required fields missing)")
                self._record(agent, prompt, text, time.time() - t0, "success", "", False)
                return obj
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                status = "invalid_output" if isinstance(e, (ValueError, json.JSONDecodeError)) else "failed"
                if attempt < self.retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                self._record(agent, prompt, text, time.time() - t0, status, last_err, True)
                return None
