#!/usr/bin/env python3
"""Phase 1 DGP & Spatial Registration Audit for Challenge 1.3: Decision-Making Forensics.

Inspects scan_main_0000.ibw, all 3 GPT traces, and all 8 simulated traces, performs
exact FFT-based spatial registration of every candidate patch onto the master AFM image,
and writes a complete machine-readable audit to results/core/dgp_report.json (plus
registered patch coordinates to results/core/patch_registration.npz).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
from typing import Any

from igor2 import binarywave
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DOCS_DIR = ROOT / "data" / "docs"
OUT_DIR = ROOT / "results" / "core"

CHANNEL_NAMES = [
    "Height",
    "Amplitude1",
    "Amplitude2",
    "Phase1",
    "Phase2",
    "Frequency",
]

TRACE_SPECS = [
    ("gpt_0", "gpt_decision_trace_0.pkl", "gpt"),
    ("gpt_1", "gpt_decision_trace_1.pkl", "gpt"),
    ("gpt_2", "gpt_decision_trace_2.pkl", "gpt"),
    ("sim_0", "simulated_decision_trace_0.pkl", "simulated"),
    ("sim_1", "simulated_decision_trace_1.pkl", "simulated"),
    ("sim_2", "simulated_decision_trace_2.pkl", "simulated"),
    ("sim_3", "simulated_decision_trace_3.pkl", "simulated"),
    ("sim_4", "simulated_decision_trace_4.pkl", "simulated"),
    ("sim_5", "simulated_decision_trace_5.pkl", "simulated"),
    ("sim_6", "simulated_decision_trace_6.pkl", "simulated"),
]


def load_ibw(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    ibw = binarywave.load(str(path))
    wave = ibw["wave"]
    raw_data = np.array(wave["wData"])
    img_data = np.moveaxis(raw_data, -1, 0)  # (C, H, W) matching starter notebook

    note_bytes = wave.get("note", b"")
    if isinstance(note_bytes, bytes):
        note_text = note_bytes.decode("latin-1", errors="replace")
    else:
        note_text = str(note_bytes)

    # Parse key-value metadata lines from Igor note
    note_kv: dict[str, str] = {}
    for line in note_text.replace("\r", "\n").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k and k not in note_kv:
                note_kv[k] = v

    # Extract Igor dimension labels if present
    labels_raw = wave.get("labels", [])
    labels_parsed = []
    for dim_labels in labels_raw:
        if isinstance(dim_labels, (list, tuple)):
            decoded = [
                lbl.decode("latin-1", errors="replace") if isinstance(lbl, bytes) else str(lbl)
                for lbl in dim_labels
                if lbl
            ]
            if decoded:
                labels_parsed.append(decoded)

    wh = wave.get("wave_header", {})
    sfA = [float(x) for x in wh.get("sfA", [])] if "sfA" in wh else []
    sfB = [float(x) for x in wh.get("sfB", [])] if "sfB" in wh else []

    channel_stats = {}
    for idx in range(img_data.shape[0]):
        ch = img_data[idx].astype(np.float64)
        cname = CHANNEL_NAMES[idx] if idx < len(CHANNEL_NAMES) else f"ch_{idx}"
        channel_stats[cname] = {
            "index": idx,
            "dtype": str(img_data.dtype),
            "min": float(np.nanmin(ch)),
            "max": float(np.nanmax(ch)),
            "mean": float(np.nanmean(ch)),
            "std": float(np.nanstd(ch)),
            "p05": float(np.nanpercentile(ch, 5)),
            "p50": float(np.nanpercentile(ch, 50)),
            "p95": float(np.nanpercentile(ch, 95)),
            "nan_count": int(np.isnan(ch).sum()),
        }

    interesting_keys = [
        "ScanSize",
        "FastScanSize",
        "SlowScanSize",
        "ScanPoints",
        "ScanLines",
        "ScanRate",
        "ImagingMode",
        "DriveFrequency",
        "DriveFrequency1",
        "DriveFrequency2",
        "DriveAmplitude",
        "SetPoint",
        "Sample",
        "DataType",
        "ImageNote",
        "Date",
        "Time",
    ]
    selected_note_fields = {k: note_kv[k] for k in interesting_keys if k in note_kv}

    meta = {
        "file": path.name,
        "raw_wData_shape": list(raw_data.shape),
        "raw_wData_dtype": str(raw_data.dtype),
        "img_data_shape": list(img_data.shape),
        "channels_starter_notebook": CHANNEL_NAMES,
        "igor_labels": labels_parsed,
        "sfA": sfA,
        "sfB": sfB,
        "note_length_chars": len(note_text),
        "note_key_count": len(note_kv),
        "selected_note_fields": selected_note_fields,
        "channel_stats": channel_stats,
    }
    return img_data, meta


def norm01(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float64)
    lo, hi = float(np.min(a)), float(np.max(a))
    if hi - lo <= 1e-15:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


class FastTemplateMatcher:
    """Exact sliding-window normalized cross-correlation (NCC) over a 2D master map."""

    def __init__(self, master_img: np.ndarray, patch_h: int, patch_w: int) -> None:
        self.img = master_img.astype(np.float64)
        self.H, self.W = self.img.shape
        self.ph = patch_h
        self.pw = patch_w
        self.n_pix = patch_h * patch_w
        self.valid_h = self.H - patch_h + 1
        self.valid_w = self.W - patch_w + 1

        # Exact window sums via integral images (zero floating drift compared to uniform_filter)
        cs = np.pad(self.img, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
        cs2 = np.pad(self.img ** 2, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
        self.win_sum = (
            cs[patch_h:, patch_w:]
            - cs[:-patch_h, patch_w:]
            - cs[patch_h:, :-patch_w]
            + cs[:-patch_h, :-patch_w]
        )
        self.win_sum2 = (
            cs2[patch_h:, patch_w:]
            - cs2[:-patch_h, patch_w:]
            - cs2[patch_h:, :-patch_w]
            + cs2[:-patch_h, :-patch_w]
        )
        self.win_var = np.maximum(self.win_sum2 - (self.win_sum ** 2) / self.n_pix, 1e-18)
        self.win_norm = np.sqrt(self.win_var)

    def match(self, patch: np.ndarray) -> dict[str, Any]:
        p = patch.astype(np.float64)
        p_mean = float(np.mean(p))
        p_centered = p - p_mean
        p_norm = float(np.sqrt(np.sum(p_centered ** 2)))
        if p_norm <= 1e-15:
            return {
                "row": -1,
                "col": -1,
                "ncc": 0.0,
                "second_ncc": 0.0,
                "l_inf_direct": float("inf"),
                "rmse_direct": float("inf"),
                "affine_a": 0.0,
                "affine_b": p_mean,
                "affine_rmse": 0.0,
            }
        # Valid correlation = fftconvolve(img, p_centered[::-1, ::-1], mode='valid')
        corr = fftconvolve(self.img, p_centered[::-1, ::-1], mode="valid")
        ncc_map = corr / (self.win_norm * p_norm)

        flat_idx = int(np.argmax(ncc_map))
        best_r, best_c = divmod(flat_idx, self.valid_w)
        best_ncc = float(ncc_map[best_r, best_c])

        # Second-best peak outside a 3x3 neighborhood of best peak
        ncc_copy = ncc_map.copy()
        r0, r1 = max(0, best_r - 2), min(self.valid_h, best_r + 3)
        c0, c1 = max(0, best_c - 2), min(self.valid_w, best_c + 3)
        ncc_copy[r0:r1, c0:c1] = -np.inf
        second_ncc = float(np.max(ncc_copy))

        crop = self.img[best_r : best_r + self.ph, best_c : best_c + self.pw]
        diff_direct = p - crop
        l_inf_direct = float(np.max(np.abs(diff_direct)))
        rmse_direct = float(np.sqrt(np.mean(diff_direct ** 2)))

        # Best affine fit p ~ a * crop + b
        crop_c = crop - float(np.mean(crop))
        denom = float(np.sum(crop_c ** 2))
        if denom > 1e-18:
            a = float(np.sum(crop_c * p_centered) / denom)
        else:
            a = 0.0
        b = float(p_mean - a * float(np.mean(crop)))
        affine_rmse = float(np.sqrt(np.mean((p - (a * crop + b)) ** 2)))

        # Also check per-patch min-max normalized crop match
        crop_mm = norm01(crop)
        l_inf_per_patch_mm = float(np.max(np.abs(p - crop_mm)))

        return {
            "row": int(best_r),
            "col": int(best_c),
            "ncc": best_ncc,
            "second_ncc": second_ncc,
            "l_inf_direct": l_inf_direct,
            "rmse_direct": rmse_direct,
            "l_inf_per_patch_mm": l_inf_per_patch_mm,
            "affine_a": a,
            "affine_b": b,
            "affine_rmse": affine_rmse,
        }


def bbox_iou(r1: int, c1: int, r2: int, c2: int, ph: int, pw: int) -> float:
    ir0 = max(r1, r2)
    ic0 = max(c1, c2)
    ir1 = min(r1 + ph, r2 + ph)
    ic1 = min(c1 + pw, c2 + pw)
    inter = max(0, ir1 - ir0) * max(0, ic1 - ic0)
    if inter == 0:
        return 0.0
    union = 2 * ph * pw - inter
    return float(inter / union)


def patch_hash(patch: np.ndarray) -> str:
    arr = np.ascontiguousarray(patch)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def inspect_starter_notebook_and_docs() -> dict[str, Any]:
    nb_path = DOCS_DIR / "llm_decision_making.ipynb"
    intro_path = DOCS_DIR / "Introduction.md"
    info: dict[str, Any] = {
        "introduction_md_exists": intro_path.exists(),
        "starter_notebook_exists": nb_path.exists(),
        "starter_notebook_display_layout": {
            "grid_rows": 4,
            "grid_cols": 5,
            "candidate_numbering": "0-indexed (Candidate 0 .. Candidate 19)",
            "colormap": "gray (matplotlib default per-axes autoscale vmin/vmax unless set)",
            "channel_plotted_in_notebook": "channel_index = 2 (Amplitude2), transposed (.T), min-max normalized globally",
        },
        "gpt_prompt_and_montage_disclosed": False,
        "gpt_prompt_disclosure_note": (
            "Neither Introduction.md nor llm_decision_making.ipynb contains the actual prompt wording, "
            "system prompt, image montage layout (rows/cols, numbering, colormap, or normalization), "
            "or GPT model version/temperature used during data collection. The 4x5 0-indexed gray grid "
            "is only the visualization code inside the starter notebook."
        ),
        "simulated_ground_truths_disclosed": False,
        "simulated_ground_truths_note": (
            "Introduction.md explicitly states: 'The simulated traces represent additional decision-making "
            "behaviors whose underlying objectives are not disclosed.'"
        ),
    }
    if nb_path.exists():
        nb = json.loads(nb_path.read_text())
        info["starter_notebook_cell_count"] = len(nb.get("cells", []))
        all_src = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        info["starter_notebook_mentions_prompt"] = "prompt" in all_src.lower()
        info["starter_notebook_mentions_openai"] = "openai" in all_src.lower()
    return info


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_data, ibw_meta = load_ibw(RAW_DIR / "scan_main_0000.ibw")

    # Load all traces
    traces: dict[str, dict[Any, Any]] = {}
    trace_summaries: dict[str, Any] = {}
    sample_patches: list[np.ndarray] = []

    for tid, fname, kind in TRACE_SPECS:
        fpath = RAW_DIR / fname
        with open(fpath, "rb") as f:
            tr = pickle.load(f)
        traces[tid] = tr

        raw_type = type(tr).__name__
        if isinstance(tr, dict):
            steps = sorted(tr.keys())
            get_step = lambda s: tr[s]
        else:
            steps = list(range(len(tr)))
            get_step = lambda s: tr[s]

        all_keys: set[str] = set()
        n_cands_set: set[int] = set()
        patch_shapes: set[tuple[int, ...]] = set()
        patch_dtypes: set[str] = set()
        sel_indices: list[int] = []
        exact_sel_match = 0
        max_sel_diff = 0.0
        positions: list[tuple[float, ...]] = []
        scores: list[Any] = []
        score_present_steps = 0
        patch_mins: list[float] = []
        patch_maxs: list[float] = []
        step_mins: list[float] = []
        step_maxs: list[float] = []

        for s in steps:
            sd = get_step(s)
            all_keys.update(sd.keys())
            patches = sd["patches"]
            n_cands_set.add(len(patches))
            sel_idx = int(sd["selected_candidate"])
            sel_indices.append(sel_idx)
            sel_patch = np.asarray(sd["selected_patch"])
            cand_patch = np.asarray(patches[sel_idx])
            if np.array_equal(sel_patch, cand_patch):
                exact_sel_match += 1
            max_sel_diff = max(max_sel_diff, float(np.max(np.abs(sel_patch.astype(float) - cand_patch.astype(float)))))

            if "position" in sd and sd["position"] is not None:
                pos = sd["position"]
                positions.append(tuple(float(v) for v in pos))
            if "score" in sd:
                score_present_steps += 1
                scores.append(sd["score"])

            s_lo, s_hi = float("inf"), float("-inf")
            for p in patches:
                pa = np.asarray(p)
                patch_shapes.add(tuple(pa.shape))
                patch_dtypes.add(str(pa.dtype))
                pmin, pmax = float(np.min(pa)), float(np.max(pa))
                patch_mins.append(pmin)
                patch_maxs.append(pmax)
                s_lo = min(s_lo, pmin)
                s_hi = max(s_hi, pmax)
            step_mins.append(s_lo)
            step_maxs.append(s_hi)

            if len(sample_patches) < 15 and tid == "gpt_0":
                sample_patches.append(np.asarray(patches[0]))

        # Summarize scores
        score_summary: dict[str, Any] = {"present_steps": score_present_steps}
        if scores:
            non_null = [x for x in scores if x is not None]
            score_summary["non_null_count"] = len(non_null)
            score_summary["types"] = sorted({type(x).__name__ for x in scores})
            if non_null and all(isinstance(x, (int, float, np.number)) for x in non_null):
                arr = np.array(non_null, dtype=float)
                score_summary.update(
                    {
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                        "unique_count": int(len(np.unique(arr))),
                        "sample_values": [float(x) for x in arr[:10]],
                    }
                )
            else:
                score_summary["sample_values"] = [repr(x)[:120] for x in scores[:5]]

        # Check index frequency distribution
        sel_arr = np.array(sel_indices, dtype=int)
        counts = np.bincount(sel_arr, minlength=max(n_cands_set))
        chi2_stat = float(np.sum((counts - len(sel_arr) / len(counts)) ** 2 / (len(sel_arr) / len(counts))))

        trace_summaries[tid] = {
            "file": fname,
            "kind": kind,
            "container_type": raw_type,
            "n_steps": len(steps),
            "step_key_min": int(min(steps)),
            "step_key_max": int(max(steps)),
            "step_keys_contiguous_0_based": steps == list(range(len(steps))),
            "step_fields": sorted(all_keys),
            "n_candidates_per_step": sorted(n_cands_set),
            "patch_shapes": [list(s) for s in sorted(patch_shapes)],
            "patch_dtypes": sorted(patch_dtypes),
            "selected_candidate_min": int(np.min(sel_arr)),
            "selected_candidate_max": int(np.max(sel_arr)),
            "zero_based_indices": bool(np.min(sel_arr) >= 0 and np.max(sel_arr) < max(n_cands_set)),
            "selected_patch_exact_match_count": exact_sel_match,
            "selected_patch_exact_match_all": exact_sel_match == len(steps),
            "selected_patch_max_abs_diff": max_sel_diff,
            "selected_index_histogram": [int(x) for x in counts],
            "selected_index_uniform_chi2": chi2_stat,
            "patch_min_range": [float(min(patch_mins)), float(max(patch_mins))],
            "patch_max_range": [float(min(patch_maxs)), float(max(patch_maxs))],
            "frac_patches_min_zero": float(np.mean(np.isclose(patch_mins, 0.0, atol=1e-6))),
            "frac_patches_max_one": float(np.mean(np.isclose(patch_maxs, 1.0, atol=1e-6))),
            "frac_steps_min_zero": float(np.mean(np.isclose(step_mins, 0.0, atol=1e-6))),
            "frac_steps_max_one": float(np.mean(np.isclose(step_maxs, 1.0, atol=1e-6))),
            "position_count": len(positions),
            "position_dim": len(positions[0]) if positions else 0,
            "position_min": [float(min(p[d] for p in positions)) for d in range(len(positions[0]))] if positions else [],
            "position_max": [float(max(p[d] for p in positions)) for d in range(len(positions[0]))] if positions else [],
            "score_summary": score_summary,
        }

    # --- STEP 2: Identify EXACT AFM channel & orientation matching patches ---
    ph, pw = sample_patches[0].shape
    channel_match_table = []
    for ch_idx in range(img_data.shape[0]):
        for transpose in [False, True]:
            raw_ch = img_data[ch_idx].T if transpose else img_data[ch_idx]
            norm_ch = norm01(raw_ch)
            matcher = FastTemplateMatcher(norm_ch, ph, pw)
            nccs = []
            linfs_direct = []
            linfs_mm = []
            affine_rmses = []
            for sp in sample_patches[:8]:
                m = matcher.match(sp)
                nccs.append(m["ncc"])
                linfs_direct.append(m["l_inf_direct"])
                linfs_mm.append(m["l_inf_per_patch_mm"])
                affine_rmses.append(m["affine_rmse"])
            channel_match_table.append(
                {
                    "channel_index": ch_idx,
                    "channel_name": CHANNEL_NAMES[ch_idx],
                    "transposed": transpose,
                    "mean_ncc": float(np.mean(nccs)),
                    "min_ncc": float(np.min(nccs)),
                    "max_l_inf_global_norm01": float(np.max(linfs_direct)),
                    "max_l_inf_per_patch_norm01": float(np.max(linfs_mm)),
                    "max_affine_rmse": float(np.max(affine_rmses)),
                }
            )

    channel_match_table.sort(key=lambda x: (-x["mean_ncc"], x["max_affine_rmse"]))
    best_ch = channel_match_table[0]
    master_raw = img_data[best_ch["channel_index"]].T if best_ch["transposed"] else img_data[best_ch["channel_index"]]
    master_norm = norm01(master_raw)

    # Also test exact match against RAW (unnormalized) master channel on sample patches
    raw_linf_sample = []
    norm_matcher = FastTemplateMatcher(master_norm, ph, pw)
    for sp in sample_patches[:8]:
        m = norm_matcher.match(sp)
        crop_raw = master_raw[m["row"] : m["row"] + ph, m["col"] : m["col"] + pw]
        raw_linf_sample.append(float(np.max(np.abs(sp.astype(np.float64) - crop_raw.astype(np.float64)))))

    # --- STEP 3: Register EVERY candidate patch across ALL 11 traces ---
    # Deduplicate by exact content hash first
    unique_patches: dict[str, np.ndarray] = {}
    for tid, _, _ in TRACE_SPECS:
        tr = traces[tid]
        steps = sorted(tr.keys()) if isinstance(tr, dict) else list(range(len(tr)))
        for s in steps:
            for p in tr[s]["patches"]:
                pa = np.asarray(p)
                h = patch_hash(pa)
                if h not in unique_patches:
                    unique_patches[h] = pa

    reg_cache: dict[str, dict[str, Any]] = {}
    for h, pa in unique_patches.items():
        reg_cache[h] = norm_matcher.match(pa)

    # Build structured registration arrays & audit position convention
    reg_records_npz: dict[str, np.ndarray] = {}
    position_audit: dict[str, Any] = {}
    per_trace_hashes: dict[str, list[list[str]]] = {}
    per_trace_step_set_hashes: dict[str, list[str]] = {}
    per_trace_step_ordered_hashes: dict[str, list[str]] = {}
    per_trace_coords: dict[str, np.ndarray] = {}
    per_trace_sel: dict[str, np.ndarray] = {}
    ordering_audit: dict[str, Any] = {}
    history_audit: dict[str, Any] = {}

    for tid, _, _ in TRACE_SPECS:
        tr = traces[tid]
        steps = sorted(tr.keys()) if isinstance(tr, dict) else list(range(len(tr)))
        n_steps = len(steps)
        n_cands = len(tr[steps[0]]["patches"])

        coords = np.zeros((n_steps, n_cands, 2), dtype=np.int32)  # (row, col) top-left
        nccs = np.zeros((n_steps, n_cands), dtype=np.float64)
        linf_direct = np.zeros((n_steps, n_cands), dtype=np.float64)
        linf_mm = np.zeros((n_steps, n_cands), dtype=np.float64)
        aff_a = np.zeros((n_steps, n_cands), dtype=np.float64)
        aff_b = np.zeros((n_steps, n_cands), dtype=np.float64)
        aff_rmse = np.zeros((n_steps, n_cands), dtype=np.float64)
        sel_arr = np.zeros(n_steps, dtype=np.int32)
        pos_arr = np.zeros((n_steps, 2), dtype=np.float64)

        step_hashes_list: list[list[str]] = []
        step_set_hashes: list[str] = []
        step_ord_hashes: list[str] = []

        for si, s in enumerate(steps):
            sd = tr[s]
            sel_arr[si] = int(sd["selected_candidate"])
            pos_arr[si] = np.asarray(sd["position"], dtype=np.float64)
            hs = []
            for ci, p in enumerate(sd["patches"]):
                h = patch_hash(np.asarray(p))
                hs.append(h)
                m = reg_cache[h]
                coords[si, ci] = (m["row"], m["col"])
                nccs[si, ci] = m["ncc"]
                linf_direct[si, ci] = m["l_inf_direct"]
                linf_mm[si, ci] = m["l_inf_per_patch_mm"]
                aff_a[si, ci] = m["affine_a"]
                aff_b[si, ci] = m["affine_b"]
                aff_rmse[si, ci] = m["affine_rmse"]
            step_hashes_list.append(hs)
            step_set_hashes.append(hashlib.sha256("|".join(sorted(hs)).encode()).hexdigest()[:16])
            step_ord_hashes.append(hashlib.sha256("|".join(hs).encode()).hexdigest()[:16])

        per_trace_hashes[tid] = step_hashes_list
        per_trace_step_set_hashes[tid] = step_set_hashes
        per_trace_step_ordered_hashes[tid] = step_ord_hashes
        per_trace_coords[tid] = coords
        per_trace_sel[tid] = sel_arr

        reg_records_npz[f"{tid}_coords_rc"] = coords
        reg_records_npz[f"{tid}_ncc"] = nccs
        reg_records_npz[f"{tid}_selected"] = sel_arr
        reg_records_npz[f"{tid}_recorded_pos"] = pos_arr

        # Check how recorded position (pos0, pos1) relates to registered (row, col) of selected candidate
        sel_rc = coords[np.arange(n_steps), sel_arr]  # (n_steps, 2): row, col (top-left)
        sel_center_rc = sel_rc + np.array([ph / 2.0, pw / 2.0])
        # Test hypotheses: (col, row) vs (row, col), top-left vs center
        diff_xy_tl = pos_arr - sel_rc[:, ::-1]  # pos - (col, row)
        diff_xy_ctr = pos_arr - sel_center_rc[:, ::-1]  # pos - (col+pw/2, row+ph/2)
        diff_rc_tl = pos_arr - sel_rc  # pos - (row, col)
        diff_rc_ctr = pos_arr - sel_center_rc  # pos - (row+ph/2, col+pw/2)

        position_audit[tid] = {
            "ncc_min": float(np.min(nccs)),
            "ncc_median": float(np.median(nccs)),
            "ncc_frac_gt_09999": float(np.mean(nccs > 0.9999)),
            "max_linf_vs_global_norm01": float(np.max(linf_direct)),
            "median_linf_vs_global_norm01": float(np.median(linf_direct)),
            "max_linf_vs_per_patch_norm01": float(np.max(linf_mm)),
            "median_linf_vs_per_patch_norm01": float(np.median(linf_mm)),
            "max_affine_rmse": float(np.max(aff_rmse)),
            "affine_a_range": [float(np.min(aff_a)), float(np.max(aff_a))],
            "affine_b_range": [float(np.min(aff_b)), float(np.max(aff_b))],
            "pos_minus_col_row_topleft_mean": [float(x) for x in np.mean(diff_xy_tl, axis=0)],
            "pos_minus_col_row_topleft_max_abs": float(np.max(np.abs(diff_xy_tl))),
            "pos_minus_col_row_center_mean": [float(x) for x in np.mean(diff_xy_ctr, axis=0)],
            "pos_minus_col_row_center_max_abs": float(np.max(np.abs(diff_xy_ctr))),
            "pos_minus_row_col_topleft_mean": [float(x) for x in np.mean(diff_rc_tl, axis=0)],
            "pos_minus_row_col_topleft_max_abs": float(np.max(np.abs(diff_rc_tl))),
            "pos_minus_row_col_center_mean": [float(x) for x in np.mean(diff_rc_ctr, axis=0)],
            "pos_minus_row_col_center_max_abs": float(np.max(np.abs(diff_rc_ctr))),
        }

        # Candidate ordering patterns: correlation of candidate index (0..19) with row, col, intensity mean
        c_idx = np.tile(np.arange(n_cands, dtype=float), n_steps)
        rows_flat = coords[:, :, 0].ravel().astype(float)
        cols_flat = coords[:, :, 1].ravel().astype(float)
        corr_idx_row = float(np.corrcoef(c_idx, rows_flat)[0, 1])
        corr_idx_col = float(np.corrcoef(c_idx, cols_flat)[0, 1])
        # Check if candidates within each step are sorted by row or col
        sorted_by_row = int(sum(np.all(np.diff(coords[si, :, 0]) >= 0) for si in range(n_steps)))
        sorted_by_col = int(sum(np.all(np.diff(coords[si, :, 1]) >= 0) for si in range(n_steps)))
        ordering_audit[tid] = {
            "corr_cand_idx_with_row": corr_idx_row,
            "corr_cand_idx_with_col": corr_idx_col,
            "steps_sorted_by_row": sorted_by_row,
            "steps_sorted_by_col": sorted_by_col,
        }

        # History structure: step-to-step distance of selected locations & candidate pool overlap
        sel_dists = np.linalg.norm(np.diff(sel_rc.astype(float), axis=0), axis=1)
        # Compare selected step-to-step distance vs average candidate distance to previous selection
        cand_to_prev_sel_means = []
        sel_to_prev_sel_dists = []
        prev_sel_in_next_cands = 0
        any_prior_sel_in_cands = 0
        seen_sel_hashes: set[str] = set()
        consecutive_cand_overlap = []
        for si in range(n_steps):
            hs = step_hashes_list[si]
            if si > 0:
                prev_h = step_hashes_list[si - 1][sel_arr[si - 1]]
                if prev_h in hs:
                    prev_sel_in_next_cands += 1
                if any(h in seen_sel_hashes for h in hs):
                    any_prior_sel_in_cands += 1
                consecutive_cand_overlap.append(len(set(hs) & set(step_hashes_list[si - 1])))
                d_cands = np.linalg.norm(coords[si].astype(float) - sel_rc[si - 1].astype(float), axis=1)
                cand_to_prev_sel_means.append(float(np.mean(d_cands)))
                sel_to_prev_sel_dists.append(float(d_cands[sel_arr[si]]))
            seen_sel_hashes.add(hs[sel_arr[si]])

        # Within-trace exact repeats
        all_h_flat = [h for hs in step_hashes_list for h in hs]
        sel_h_list = [step_hashes_list[si][sel_arr[si]] for si in range(n_steps)]
        history_audit[tid] = {
            "total_candidates": len(all_h_flat),
            "unique_candidates_in_trace": len(set(all_h_flat)),
            "unique_selected_in_trace": len(set(sel_h_list)),
            "prev_selected_reappears_in_next_step": prev_sel_in_next_cands,
            "steps_containing_any_prior_selected": any_prior_sel_in_cands,
            "mean_consecutive_step_exact_cand_overlap": float(np.mean(consecutive_cand_overlap)) if consecutive_cand_overlap else 0.0,
            "mean_step_to_step_selected_dist_px": float(np.mean(sel_dists)) if len(sel_dists) else 0.0,
            "mean_cand_dist_to_prev_selected_px": float(np.mean(cand_to_prev_sel_means)) if cand_to_prev_sel_means else 0.0,
            "mean_selected_dist_to_prev_selected_px": float(np.mean(sel_to_prev_sel_dists)) if sel_to_prev_sel_dists else 0.0,
        }

    # --- STEP 4: Cross-trace sharing, exact repeats, and spatial bounding-box overlaps ---
    all_tids = [t[0] for t in TRACE_SPECS]
    gpt_tids = ["gpt_0", "gpt_1", "gpt_2"]

    cross_trace_sharing: dict[str, Any] = {
        "total_candidate_instances_all_traces": sum(len(hs) * len(hs[0]) for hs in per_trace_hashes.values()),
        "total_unique_patches_all_traces": len(unique_patches),
        "n_traces_found": len(TRACE_SPECS),
        "n_gpt_traces": len(gpt_tids),
        "n_sim_traces": len(TRACE_SPECS) - len(gpt_tids),
        "missing_from_gdrive_vs_starter_notebook": ["simulated_decision_trace_7.pkl"],
        "gpt_pair_comparison": {},
        "all_vs_all_exact_step_set_matches": {},
        "gpt_spatial_overlap": {},
    }

    # Check exact candidate set sharing across ALL pairs of traces
    for i, t1 in enumerate(all_tids):
        s1_sets = set(per_trace_step_set_hashes[t1])
        s1_ords = set(per_trace_step_ordered_hashes[t1])
        p1_all = {h for hs in per_trace_hashes[t1] for h in hs}
        for t2 in all_tids[i + 1 :]:
            s2_sets = set(per_trace_step_set_hashes[t2])
            s2_ords = set(per_trace_step_ordered_hashes[t2])
            p2_all = {h for hs in per_trace_hashes[t2] for h in hs}
            exact_set_overlap = len(s1_sets & s2_sets)
            exact_ord_overlap = len(s1_ords & s2_ords)
            patch_overlap = len(p1_all & p2_all)
            if exact_set_overlap > 0 or (t1 in gpt_tids and t2 in gpt_tids):
                # Check step-by-step agreement when both have same step count
                same_step_same_set = 0
                same_step_same_order = 0
                same_step_same_choice_patch = 0
                same_step_same_choice_idx = 0
                n_min = min(len(per_trace_step_set_hashes[t1]), len(per_trace_step_set_hashes[t2]))
                for si in range(n_min):
                    if per_trace_step_set_hashes[t1][si] == per_trace_step_set_hashes[t2][si]:
                        same_step_same_set += 1
                    if per_trace_step_ordered_hashes[t1][si] == per_trace_step_ordered_hashes[t2][si]:
                        same_step_same_order += 1
                    h1 = per_trace_hashes[t1][si][per_trace_sel[t1][si]]
                    h2 = per_trace_hashes[t2][si][per_trace_sel[t2][si]]
                    if h1 == h2:
                        same_step_same_choice_patch += 1
                    if per_trace_sel[t1][si] == per_trace_sel[t2][si]:
                        same_step_same_choice_idx += 1

                entry = {
                    "exact_unique_patch_overlap": patch_overlap,
                    "t1_unique_patches": len(p1_all),
                    "t2_unique_patches": len(p2_all),
                    "shared_step_sets_any_order": exact_set_overlap,
                    "shared_step_sets_exact_order": exact_ord_overlap,
                    "same_step_idx_same_cand_set": same_step_same_set,
                    "same_step_idx_same_cand_order": same_step_same_order,
                    "same_step_idx_same_chosen_patch": same_step_same_choice_patch,
                    "same_step_idx_same_chosen_idx": same_step_same_choice_idx,
                }
                if t1 in gpt_tids and t2 in gpt_tids:
                    cross_trace_sharing["gpt_pair_comparison"][f"{t1}_vs_{t2}"] = entry
                if exact_set_overlap > 0:
                    cross_trace_sharing["all_vs_all_exact_step_set_matches"][f"{t1}_vs_{t2}"] = entry

    # Quantify spatial bounding-box overlap between GPT traces (selected patches & all candidate patches)
    for i, t1 in enumerate(gpt_tids):
        c1_all = per_trace_coords[t1].reshape(-1, 2)
        c1_sel = per_trace_coords[t1][np.arange(len(per_trace_sel[t1])), per_trace_sel[t1]]
        for t2 in gpt_tids[i + 1 :]:
            c2_all = per_trace_coords[t2].reshape(-1, 2)
            c2_sel = per_trace_coords[t2][np.arange(len(per_trace_sel[t2])), per_trace_sel[t2]]

            # Max IoU of each selected patch in t1 against any selected patch in t2
            sel_max_ious = []
            for r1, col1 in c1_sel:
                best = max(bbox_iou(int(r1), int(col1), int(r2), int(col2), ph, pw) for r2, col2 in c2_sel)
                sel_max_ious.append(best)

            # Max IoU of each candidate patch in t1 against any candidate patch in t2
            # Vectorized bbox IoU!
            r1 = c1_all[:, 0:1]
            col1 = c1_all[:, 1:2]
            r2 = c2_all[:, 0:1].T
            col2 = c2_all[:, 1:2].T
            inter_h = np.maximum(0, np.minimum(r1 + ph, r2 + ph) - np.maximum(r1, r2))
            inter_w = np.maximum(0, np.minimum(col1 + pw, col2 + pw) - np.maximum(col1, col2))
            inter = inter_h * inter_w
            iou_mat = inter / (2.0 * ph * pw - inter + 1e-12)
            cand_max_ious = np.max(iou_mat, axis=1)

            cross_trace_sharing["gpt_spatial_overlap"][f"{t1}_vs_{t2}"] = {
                "selected_frac_iou_gt_0": float(np.mean(np.array(sel_max_ious) > 0)),
                "selected_frac_iou_ge_025": float(np.mean(np.array(sel_max_ious) >= 0.25)),
                "selected_frac_iou_ge_050": float(np.mean(np.array(sel_max_ious) >= 0.50)),
                "selected_frac_exact_coord": float(np.mean(np.array(sel_max_ious) >= 0.9999)),
                "selected_mean_max_iou": float(np.mean(sel_max_ious)),
                "all_cands_frac_iou_gt_0": float(np.mean(cand_max_ious > 0)),
                "all_cands_frac_iou_ge_025": float(np.mean(cand_max_ious >= 0.25)),
                "all_cands_frac_iou_ge_050": float(np.mean(cand_max_ious >= 0.50)),
                "all_cands_frac_exact_coord": float(np.mean(cand_max_ious >= 0.9999)),
                "all_cands_mean_max_iou": float(np.mean(cand_max_ious)),
            }

    # Check if all patches lie on a fixed spatial grid (e.g. stride or quantized coordinates)
    all_coords = np.vstack([per_trace_coords[t].reshape(-1, 2) for t in all_tids])
    gpt_coords = np.vstack([per_trace_coords[t].reshape(-1, 2) for t in gpt_tids])
    coord_audit = {
        "patch_height": int(ph),
        "patch_width": int(pw),
        "master_height": int(master_norm.shape[0]),
        "master_width": int(master_norm.shape[1]),
        "all_traces_row_min_max": [int(all_coords[:, 0].min()), int(all_coords[:, 0].max())],
        "all_traces_col_min_max": [int(all_coords[:, 1].min()), int(all_coords[:, 1].max())],
        "all_traces_unique_row_count": int(len(np.unique(all_coords[:, 0]))),
        "all_traces_unique_col_count": int(len(np.unique(all_coords[:, 1]))),
        "all_traces_unique_rc_pairs": int(len(np.unique(all_coords, axis=0))),
        "gpt_traces_unique_rc_pairs": int(len(np.unique(gpt_coords, axis=0))),
        "gpt_total_candidate_instances": int(len(gpt_coords)),
        "gpt_unique_patches_by_hash": int(
            len({h for t in gpt_tids for hs in per_trace_hashes[t] for h in hs})
        ),
    }

    # Check normalization conclusion
    gpt_max_linf_global = max(position_audit[t]["max_linf_vs_global_norm01"] for t in gpt_tids)
    gpt_max_linf_per_patch = max(position_audit[t]["max_linf_vs_per_patch_norm01"] for t in gpt_tids)
    all_max_linf_global = max(position_audit[t]["max_linf_vs_global_norm01"] for t in all_tids)
    all_max_linf_per_patch = max(position_audit[t]["max_linf_vs_per_patch_norm01"] for t in all_tids)

    if all_max_linf_global < 1e-5:
        norm_conclusion = "GLOBAL_MINMAX_0_1_ON_MASTER_CHANNEL"
    elif all_max_linf_per_patch < 1e-5:
        norm_conclusion = "INDEPENDENT_PER_PATCH_MINMAX_0_1"
    elif max(raw_linf_sample) < 1e-5:
        norm_conclusion = "UNNORMALIZED_RAW_MASTER_CHANNEL"
    else:
        norm_conclusion = "OTHER_OR_MIXED_INSPECT_AFFINE_PARAMS"

    report = {
        "afm_ibw": ibw_meta,
        "docs_and_display_audit": inspect_starter_notebook_and_docs(),
        "master_channel_identification": {
            "best_match": best_ch,
            "sample_max_linf_vs_raw_unnormalized": float(max(raw_linf_sample)),
            "normalization_conclusion": norm_conclusion,
            "gpt_max_linf_vs_global_norm01": gpt_max_linf_global,
            "gpt_max_linf_vs_per_patch_norm01": gpt_max_linf_per_patch,
            "all_traces_max_linf_vs_global_norm01": all_max_linf_global,
            "all_traces_max_linf_vs_per_patch_norm01": all_max_linf_per_patch,
            "top_4_channel_orientation_candidates": channel_match_table[:4],
        },
        "trace_summaries": trace_summaries,
        "spatial_registration_and_position_audit": position_audit,
        "coordinate_grid_audit": coord_audit,
        "candidate_ordering_audit": ordering_audit,
        "history_structure_audit": history_audit,
        "cross_trace_sharing_and_overlap": cross_trace_sharing,
    }

    report_path = OUT_DIR / "dgp_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    np.savez_compressed(OUT_DIR / "patch_registration.npz", **reg_records_npz)
    print(f"Wrote {report_path} and {OUT_DIR / 'patch_registration.npz'}")
    print(json.dumps(
        {
            "best_channel": best_ch,
            "normalization_conclusion": norm_conclusion,
            "gpt_steps": {t: trace_summaries[t]["n_steps"] for t in gpt_tids},
            "sim_steps": {t: trace_summaries[t]["n_steps"] for t in all_tids if t.startswith("sim")},
            "patch_shape": [ph, pw],
            "coord_audit": coord_audit,
            "gpt_pair_comparison": cross_trace_sharing["gpt_pair_comparison"],
            "gpt_spatial_overlap": cross_trace_sharing["gpt_spatial_overlap"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
