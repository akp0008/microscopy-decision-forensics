#!/usr/bin/env python3
"""Download official Challenge 1.3 documentation and hackathon pages into data/docs/."""

from pathlib import Path
import urllib.request

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"
URLS = {
    "Introduction.md": (
        "https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/main/"
        "1.%20Data%20Analysis%20%26%20Reconstruction/1.3_Decision-Making%20Forensics/Introduction.md"
    ),
    "llm_decision_making.ipynb": (
        "https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/main/"
        "1.%20Data%20Analysis%20%26%20Reconstruction/1.3_Decision-Making%20Forensics/llm_decision_making.ipynb"
    ),
    "submissions.html": "https://kaliningroup.github.io/mic_hackathon_3/submissions/",
    "awards.html": "https://kaliningroup.github.io/mic_hackathon_3/awards/",
}


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        out = DOCS_DIR / fname
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        out.write_bytes(data)
        print(f"Saved {out} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
