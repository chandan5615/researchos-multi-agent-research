from __future__ import annotations

import os
from pathlib import Path

from researchos.server import serve


def load_env_file(path: Path = Path(__file__).with_name(".env")) -> None:
    """Load simple KEY=value settings without a dotenv runtime dependency."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


if __name__ == "__main__":
    load_env_file()
    serve(os.environ.get("RESEARCHOS_HOST", "127.0.0.1"), int(os.environ.get("RESEARCHOS_PORT", "8081")))
