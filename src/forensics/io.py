"""Canonical data loading utilities with strict separation of inputs vs. decision targets.

Anti-leakage guarantee:
- Candidate inputs (`patches`) are separated cleanly from decision labels
  (`selected_candidate`) and audit-only metadata (`position`, `score`, `selected_patch`).
- Feature extractors and predictive models accept ONLY candidate patches (and, for
  explicitly declared history-aware models, strictly past steps `< t`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any

from igor2 import binarywave
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DOCS_DIR = ROOT / "data" / "docs"
CORE_RESULTS_DIR = ROOT / "results" / "core"

CHANNEL_NAMES = [
    "Height",
    "Amplitude1",
    "Amplitude2",
    "Phase1",
    "Phase2",
    "Frequency",
]

GPT_TRACE_IDS = ("gpt_0", "gpt_1", "gpt_2")
SIM_TRACE_IDS = tuple(f"sim_{i}" for i in range(7))
ALL_TRACE_IDS = GPT_TRACE_IDS + SIM_TRACE_IDS

TRACE_FILES = {
    "gpt_0": "gpt_decision_trace_0.pkl",
    "gpt_1": "gpt_decision_trace_1.pkl",
    "gpt_2": "gpt_decision_trace_2.pkl",
    "sim_0": "simulated_decision_trace_0.pkl",
    "sim_1": "simulated_decision_trace_1.pkl",
    "sim_2": "simulated_decision_trace_2.pkl",
    "sim_3": "simulated_decision_trace_3.pkl",
    "sim_4": "simulated_decision_trace_4.pkl",
    "sim_5": "simulated_decision_trace_5.pkl",
    "sim_6": "simulated_decision_trace_6.pkl",
}


@dataclass(frozen=True)
class DecisionRecord:
    """One decision step with strict separation between candidate inputs and label."""

    trace_id: str
    kind: str  # "gpt" or "simulated"
    step: int  # 0-based chronological step
    patches: np.ndarray  # shape (K, H, W), float64 — ONLY legitimate visual input
    selected_candidate: int  # 0-based integer target label in [0, K-1]
    position: tuple[float, float] | None = None  # audit/spatial metadata only
    score: float | None = None  # audit-only recorded score (NEVER a model input)


def norm01(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    lo, hi = float(np.min(a)), float(np.max(a))
    if hi - lo <= 1e-15:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def load_afm_scan(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Load scan_main_0000.ibw and return all 6 channels in (C, H, W) format."""
    ibw = binarywave.load(str(raw_dir / "scan_main_0000.ibw"))
    wave = ibw["wave"]
    raw_data = np.array(wave["wData"])
    img_data = np.moveaxis(raw_data, -1, 0)  # (6, 256, 256)
    return {
        "img_data": img_data,
        "channel_names": list(CHANNEL_NAMES),
        "wave": wave,
    }


def load_trace(trace_id: str, raw_dir: Path = RAW_DIR) -> list[DecisionRecord]:
    """Load a single trace into canonical DecisionRecord objects."""
    if trace_id not in TRACE_FILES:
        raise ValueError(f"Unknown trace_id={trace_id!r}; expected one of {list(TRACE_FILES)}")
    fpath = raw_dir / TRACE_FILES[trace_id]
    with open(fpath, "rb") as f:
        raw = pickle.load(f)

    kind = "gpt" if trace_id.startswith("gpt_") else "simulated"
    steps = sorted(raw.keys()) if isinstance(raw, dict) else list(range(len(raw)))
    records: list[DecisionRecord] = []
    for s in steps:
        sd = raw[s]
        patches = np.stack([np.asarray(p, dtype=np.float64) for p in sd["patches"]], axis=0)
        sel = int(sd["selected_candidate"])
        pos = tuple(float(v) for v in sd["position"]) if "position" in sd and sd["position"] is not None else None
        sc = float(sd["score"]) if "score" in sd and sd["score"] is not None else None
        records.append(
            DecisionRecord(
                trace_id=trace_id,
                kind=kind,
                step=int(s),
                patches=patches,
                selected_candidate=sel,
                position=pos,
                score=sc,
            )
        )
    return records


def load_all_traces(
    trace_ids: tuple[str, ...] = ALL_TRACE_IDS,
    raw_dir: Path = RAW_DIR,
) -> dict[str, list[DecisionRecord]]:
    return {tid: load_trace(tid, raw_dir=raw_dir) for tid in trace_ids}
