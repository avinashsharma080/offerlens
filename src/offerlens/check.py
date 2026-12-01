"""Sanity-check your LLM setup.   Run:  python -m offerlens.check

- shows which provider/model .env selects
- for Groq: verifies the API key and lists the models your key can use
- sends one tiny test prompt (logged in the usage log like any other call)
"""

import os
import time

import httpx

from offerlens.config import get_settings
from offerlens.llm import get_llm


def main() -> None:
    s = get_settings()  # also loads .env into the environment
    from offerlens.tracing import setup_tracing

    print(setup_tracing())
    print(f"Provider: {s.llm_provider}   Model: {s.llm_model}")

    if s.llm_provider == "groq":
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            print("GROQ_API_KEY is empty. Paste your key into .env (https://console.groq.com/keys)")
            return
        r = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=20,
        )
        if r.status_code == 401:
            print("Groq rejected the key (401). Re-copy it from console.groq.com/keys")
            return
        r.raise_for_status()
        models = sorted(m["id"] for m in r.json()["data"])
        print(f"Key OK. {len(models)} models available:")
        for m in models:
            print(("  * " if m == s.llm_model else "    ") + m)
        if s.llm_model not in models:
            print(f"\nWARNING: '{s.llm_model}' is not in the list. Pick one above for LLM_MODEL.")
            return

    t0 = time.time()
    reply = get_llm().invoke("Reply with exactly: OK")
    print(f"\nTest call: {reply.content.strip()!r} in {time.time() - t0:.1f}s "
          f"({reply.usage_metadata})")


if __name__ == "__main__":
    main()
