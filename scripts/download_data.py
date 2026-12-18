#!/usr/bin/env python3
"""Download and verify the official Challenge 1.3 dataset from Google Drive.

Raw dataset files are stored in data/raw/ and excluded from git via .gitignore.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

FOLDER_URL = "https://drive.google.com/drive/folders/16W7cHBUQkrmhtqxD47n8h-u4enUifmn6?usp=sharing"
EXPECTED_FILES = [
    "scan_main_0000.ibw",
    "gpt_decision_trace_0.pkl",
    "gpt_decision_trace_1.pkl",
    "gpt_decision_trace_2.pkl",
    "simulated_decision_trace_0.pkl",
    "simulated_decision_trace_1.pkl",
    "simulated_decision_trace_2.pkl",
    "simulated_decision_trace_3.pkl",
    "simulated_decision_trace_4.pkl",
    "simulated_decision_trace_5.pkl",
    "simulated_decision_trace_6.pkl",
]
# Note: Cell 9 of llm_decision_making.ipynb also lists simulated_decision_trace_7.pkl,
# but that file does not exist in the official Google Drive folder (which has 3 GPT + 7 simulated = 10 traces).


def check_dataset(raw_dir: Path) -> list[str]:
    missing = [f for f in EXPECTED_FILES if not (raw_dir / f).exists()]
    return missing


def flatten_if_nested(raw_dir: Path) -> None:
    """If gdown created a nested subdirectory (e.g. data/raw/data/), move files up."""
    for sub in list(raw_dir.iterdir()):
        if sub.is_dir():
            for p in sub.rglob("*"):
                if p.is_file() and p.name in EXPECTED_FILES:
                    dest = raw_dir / p.name
                    if not dest.exists():
                        shutil.move(str(p), str(dest))
            # Remove empty subdirs
            try:
                shutil.rmtree(sub)
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Download/verify Challenge 1.3 dataset.")
    parser.add_argument("--check-only", action="store_true", help="Only check whether files exist.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
        help="Destination directory for raw dataset files.",
    )
    args = parser.parse_args()
    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    missing = check_dataset(raw_dir)
    if not missing:
        print(f"All {len(EXPECTED_FILES)} official dataset files already present in {raw_dir}.")
        return 0

    if args.check_only:
        print(f"Missing {len(missing)} files in {raw_dir}: {missing}", file=sys.stderr)
        return 1

    import gdown

    print(f"Downloading Challenge 1.3 dataset folder into {raw_dir} ...")
    gdown.download_folder(url=FOLDER_URL, output=str(raw_dir), quiet=False, use_cookies=False)
    flatten_if_nested(raw_dir)

    missing_after = check_dataset(raw_dir)
    if missing_after:
        print(f"ERROR: Still missing files after download: {missing_after}", file=sys.stderr)
        print(f"Contents of {raw_dir}: {[p.name for p in raw_dir.rglob('*')]}", file=sys.stderr)
        return 2

    print(f"Successfully downloaded and verified all {len(EXPECTED_FILES)} files in {raw_dir}.")
    for f in EXPECTED_FILES:
        sz = (raw_dir / f).stat().st_size
        print(f"  {f}: {sz:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
