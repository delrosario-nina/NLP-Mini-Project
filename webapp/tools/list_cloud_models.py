"""List Ollama Cloud model names accepted by direct API calls.

Run from the repository root with the server-side OLLAMA_API_KEY in .env or
the process environment. The key is never printed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


def main() -> int:
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not api_key:
        print("Set OLLAMA_API_KEY in the server environment or root .env file.")
        return 1

    request = Request(
        "https://ollama.com/api/tags",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            import json

            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 401:
            print("Ollama Cloud authentication failed.")
        elif exc.code == 429:
            print("Ollama Cloud usage limit reached.")
        else:
            print(f"Ollama Cloud returned HTTP {exc.code}.")
        return 1
    except (TimeoutError, URLError):
        print("Could not reach Ollama Cloud or the request timed out.")
        return 1

    names = sorted(
        {str(model.get("name", "")).strip() for model in payload.get("models", [])}
        - {""}
    )
    for name in names:
        print(name)
    if not names:
        print("No cloud model names were returned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
