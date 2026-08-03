#!/usr/bin/env python3
"""Download Who&When Algorithm-Generated JSON files from GitHub."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

REPO = "https://raw.githubusercontent.com/mingyin1/Agents_Failure_Attribution/main/Who%26When/Algorithm-Generated"
OUT = Path(__file__).parent / "data" / "whowhen_alg"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    api = "https://api.github.com/repos/mingyin1/Agents_Failure_Attribution/contents/Who%26When/Algorithm-Generated"
    with urllib.request.urlopen(api, timeout=60) as resp:
        files = json.load(resp)

    names = sorted((f["name"] for f in files if f["name"].endswith(".json")), key=lambda n: int(n.replace(".json", "")))
    for name in names:
        dest = OUT / name
        if dest.exists():
            print(f"skip {name}", flush=True)
            continue
        url = f"{REPO}/{name}"
        print(f"download {name}...", flush=True)
        with urllib.request.urlopen(url, timeout=120) as resp:
            dest.write_bytes(resp.read())
    print(f"done — {len(list(OUT.glob('*.json')))} files in {OUT}")


if __name__ == "__main__":
    main()
