"""Independent DGP, Igor .ibw registration, normalization, and cross-trace overlap verification.

Author: Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India.

Independently inspects data/docs/ and EVERY raw file in data/raw/ from scratch without relying
on src/forensics/dgp_audit.py, then cross-checks results/core/dgp_report.json & patch_registration.npz
for exact bit/pixel-level agreement.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

from igor2 import binarywave
import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = WORKSPACE_ROOT / "data" / "raw"
DOCS_DIR = WORKSPACE_ROOT / "data" / "docs"
CORE_RESULTS_DIR = WORKSPACE_ROOT / "results" / "core"

EXPECTED_TRACES: Tuple[Tuple[str, str, str], ...] = (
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
)


def _sha256_patch(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _independent_exact_register_all(
    master_norm: np.ndarray,
    unique_patches: Dict[str, np.ndarray],
) -> Dict[str, Tuple[int, int, float, float]]:
    """Independent brute-force vectorized registration onto all 237x237 sliding 20x20 windows."""
    # Extract all (237, 237, 20, 20) windows using sliding_window_view (100% independent of FFT/dgp_audit.py!)
    windows = np.lib.stride_tricks.sliding_window_view(master_norm, (20, 20))  # (237, 237, 20, 20)
    vh, vw = windows.shape[:2]
    flat_win = windows.reshape(vh * vw, 400).astype(np.float64)

    # Fast exact L_inf / L2 nearest window lookup using 4-pixel anchor filter + exact full verification
    # Wait: (56169, 400) float64 is only 180 MB; batch matrix L2 distance for 3865 patches takes ~0.25s!
    win_norm2 = np.sum(flat_win ** 2, axis=1)  # (56169,)

    keys = list(unique_patches.keys())
    p_mat = np.stack([unique_patches[k].reshape(400).astype(np.float64) for k in keys], axis=0)  # (U, 400)
    p_norm2 = np.sum(p_mat ** 2, axis=1)  # (U,)

    results: Dict[str, Tuple[int, int, float, float]] = {}
    batch_size = 512
    for start in range(0, len(keys), batch_size):
        end = min(start + batch_size, len(keys))
        pb = p_mat[start:end]
        # Squared L2 distance: ||p||^2 + ||w||^2 - 2 p @ w^T
        d2 = p_norm2[start:end, None] + win_norm2[None, :] - 2.0 * (pb @ flat_win.T)
        best_flat = np.argmin(d2, axis=1)
        for idx_in_b, k in enumerate(keys[start:end]):
            w_idx = int(best_flat[idx_in_b])
            r, c = divmod(w_idx, vw)
            crop = master_norm[r : r + 20, c : c + 20]
            patch = unique_patches[k].astype(np.float64)
            linf_global = float(np.max(np.abs(patch - crop)))
            c_min, c_max = float(np.min(crop)), float(np.max(crop))
            crop_per_patch = (crop - c_min) / (c_max - c_min + 1e-15)
            linf_per_patch = float(np.max(np.abs(patch - crop_per_patch)))
            results[k] = (int(r), int(c), linf_global, linf_per_patch)
    return results


class TestDGPIntegrityFromScratch(unittest.TestCase):
    """Independent from-scratch audit of official docs, Igor .ibw scan, and all 10 trace pickles."""

    @classmethod
    def setUpClass(cls) -> None:
        if not (RAW_DIR / "scan_main_0000.ibw").exists():
            raise unittest.SkipTest("data/raw/scan_main_0000.ibw not present.")

        ibw = binarywave.load(str(RAW_DIR / "scan_main_0000.ibw"))
        cls.wave = ibw["wave"]
        cls.raw_wdata = np.array(cls.wave["wData"])
        cls.img_data = np.moveaxis(cls.raw_wdata, -1, 0)  # (6, 256, 256)

        amp2_t = cls.img_data[2].T.astype(np.float64)
        cls.master_norm = (amp2_t - np.min(amp2_t)) / (np.max(amp2_t) - np.min(amp2_t))

        cls.traces: Dict[str, dict] = {}
        cls.unique_patches: Dict[str, np.ndarray] = {}
        for tid, fname, _ in EXPECTED_TRACES:
            with open(RAW_DIR / fname, "rb") as fh:
                tr = pickle.load(fh)
            cls.traces[tid] = tr
            for step in sorted(tr.keys()):
                for p in tr[step]["patches"]:
                    pa = np.asarray(p)
                    h = _sha256_patch(pa)
                    if h not in cls.unique_patches:
                        cls.unique_patches[h] = pa

        cls.reg_map = _independent_exact_register_all(cls.master_norm, cls.unique_patches)

    def test_official_docs_and_raw_file_inventory(self) -> None:
        intro_path = DOCS_DIR / "Introduction.md"
        nb_path = DOCS_DIR / "llm_decision_making.ipynb"
        self.assertTrue(intro_path.exists())
        self.assertTrue(nb_path.exists())

        intro_txt = intro_path.read_text(encoding="utf-8")
        self.assertIn("underlying objectives are not disclosed", intro_txt)

        pkl_files = sorted(p.name for p in RAW_DIR.glob("*.pkl"))
        self.assertEqual(len(pkl_files), 10)
        self.assertEqual(pkl_files, sorted(fname for _, fname, _ in EXPECTED_TRACES))
        self.assertFalse((RAW_DIR / "simulated_decision_trace_7.pkl").exists())

    def test_ibw_scan_dimensions_channels_and_finiteness(self) -> None:
        self.assertEqual(self.raw_wdata.shape, (256, 256, 6))
        self.assertEqual(str(self.raw_wdata.dtype), "float32")
        self.assertEqual(self.img_data.shape, (6, 256, 256))
        self.assertTrue(np.all(np.isfinite(self.img_data)))

        wh = self.wave.get("wave_header", {})
        sfa = wh.get("sfA", [])
        # 5 um / 255 intervals = 19.607843 nm/px
        self.assertAlmostEqual(float(sfa[0]) * 1e9, 19.607843137, places=5)
        self.assertAlmostEqual(float(sfa[1]) * 1e9, 19.607843137, places=5)

    def test_all_traces_schema_zero_based_indexing_and_selected_patch_consistency(self) -> None:
        for tid, _, kind in EXPECTED_TRACES:
            tr = self.traces[tid]
            self.assertIsInstance(tr, dict)
            steps = sorted(tr.keys())
            self.assertEqual(steps, list(range(100)), msg=f"{tid} does not have contiguous steps 0..99")

            for s in steps:
                sd = tr[s]
                patches = sd["patches"]
                self.assertEqual(len(patches), 20)
                sel_idx = sd["selected_candidate"]
                self.assertIsInstance(sel_idx, (int, np.integer))
                self.assertGreaterEqual(int(sel_idx), 0)
                self.assertLess(int(sel_idx), 20)

                for p in patches:
                    pa = np.asarray(p)
                    self.assertEqual(pa.shape, (20, 20))
                    self.assertEqual(str(pa.dtype), "float32")
                    self.assertTrue(np.all(np.isfinite(pa)))
                    self.assertGreaterEqual(float(np.min(pa)), -1e-7)
                    self.assertLessEqual(float(np.max(pa)), 1.0 + 1e-7)

                sel_patch = np.asarray(sd["selected_patch"])
                self.assertTrue(
                    np.array_equal(sel_patch, np.asarray(patches[int(sel_idx)])),
                    msg=f"selected_patch mismatch in {tid} step {s}!",
                )

                if kind == "gpt":
                    self.assertNotIn("score", sd, msg=f"Unexpected score field in GPT trace {tid} step {s}")
                else:
                    self.assertIn("score", sd)
                    self.assertEqual(float(sd["score"]), 1.0)

    def test_global_minmax_normalization_and_exact_zero_pixel_error_registration(self) -> None:
        max_linf_global = max(v[2] for v in self.reg_map.values())
        max_linf_per_patch = max(v[3] for v in self.reg_map.values())

        # Every single one of the 3,865 unique patches (20,000 total instances) matches global [0,1] norm to float32 precision!
        self.assertLess(max_linf_global, 1e-7)
        # Per-patch min-max normalization is strongly falsified
        self.assertGreater(max_linf_per_patch, 0.85)

        # Verify recorded `position` == (col + 10, row + 10) across all 1,000 decisions with 0.00 px error
        for tid, _, _ in EXPECTED_TRACES:
            tr = self.traces[tid]
            for s in range(100):
                sd = tr[s]
                sel_idx = int(sd["selected_candidate"])
                h = _sha256_patch(np.asarray(sd["patches"][sel_idx]))
                row, col, _, _ = self.reg_map[h]
                rec_x, rec_y = float(sd["position"][0]), float(sd["position"][1])
                self.assertEqual(rec_x, float(col + 10))
                self.assertEqual(rec_y, float(row + 10))

    def test_cross_trace_candidate_sharing_overlap_and_cauchy_schwarz_heterogeneity(self) -> None:
        # 1. gpt_0, gpt_1, and sim_0..6 share the EXACT same 100 ordered 20-patch candidate sets!
        shared_tids = ["gpt_0", "gpt_1", "sim_0", "sim_1", "sim_2", "sim_3", "sim_4", "sim_5", "sim_6"]
        ref_cands = np.stack([np.asarray(self.traces["gpt_0"][s]["patches"]) for s in range(100)], axis=0)
        for tid in shared_tids[1:]:
            other_cands = np.stack([np.asarray(self.traces[tid][s]["patches"]) for s in range(100)], axis=0)
            self.assertTrue(
                np.array_equal(ref_cands, other_cands),
                msg=f"Expected {tid} to share identical ordered candidate sets with gpt_0!",
            )

        # 2. gpt_2 has 0 shared candidate sets with gpt_0/1, 68 exact unique patch overlaps, 3865 total unique patches
        self.assertEqual(len(self.unique_patches), 3865)
        h_gpt0 = {_sha256_patch(np.asarray(p)) for s in range(100) for p in self.traces["gpt_0"][s]["patches"]}
        h_gpt2 = {_sha256_patch(np.asarray(p)) for s in range(100) for p in self.traces["gpt_2"][s]["patches"]}
        self.assertEqual(len(h_gpt0), 1968)
        self.assertEqual(len(h_gpt2), 1965)
        self.assertEqual(len(h_gpt0 & h_gpt2), 68)

        # 3. Verify 1/100 choice agreement between gpt_0 and gpt_1 on identical candidate sets (< 5% Cauchy-Schwarz floor)
        y_gpt0 = np.array([int(self.traces["gpt_0"][s]["selected_candidate"]) for s in range(100)])
        y_gpt1 = np.array([int(self.traces["gpt_1"][s]["selected_candidate"]) for s in range(100)])
        agreements = int(np.sum(y_gpt0 == y_gpt1))
        self.assertEqual(agreements, 1)

        # 4. Verify massive spatial bounding-box overlap between gpt_2 and gpt_0/1 (>= 95% with max IoU >= 0.50)
        rc_0 = np.array([self.reg_map[h][:2] for h in h_gpt0], dtype=np.int32)
        rc_2 = np.array([self.reg_map[h][:2] for h in h_gpt2], dtype=np.int32)
        inter_h = np.maximum(0, np.minimum(rc_2[:, 0:1] + 20, rc_0[:, 0:1].T + 20) - np.maximum(rc_2[:, 0:1], rc_0[:, 0:1].T))
        inter_w = np.maximum(0, np.minimum(rc_2[:, 1:2] + 20, rc_0[:, 1:2].T + 20) - np.maximum(rc_2[:, 1:2], rc_0[:, 1:2].T))
        inter = inter_h * inter_w
        iou = inter / (800.0 - inter)
        max_iou_per_gpt2_unique = np.max(iou, axis=1)
        self.assertGreater(float(np.mean(max_iou_per_gpt2_unique >= 0.50)), 0.95)

    def test_cross_check_implementation_dgp_artifacts_exact_agreement(self) -> None:
        report_path = CORE_RESULTS_DIR / "dgp_report.json"
        npz_path = CORE_RESULTS_DIR / "patch_registration.npz"
        if not report_path.exists() or not npz_path.exists():
            return

        rep = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["cross_trace_sharing_and_overlap"]["n_traces_found"], 10)
        self.assertEqual(rep["cross_trace_sharing_and_overlap"]["total_unique_patches_all_traces"], 3865)
        self.assertEqual(
            rep["master_channel_identification"]["normalization_conclusion"],
            "GLOBAL_MINMAX_0_1_ON_MASTER_CHANNEL",
        )
        self.assertFalse(rep["docs_and_display_audit"]["gpt_prompt_and_montage_disclosed"])
        self.assertFalse(rep["docs_and_display_audit"]["simulated_ground_truths_disclosed"])

        reg_npz = np.load(npz_path)
        for tid, _, _ in EXPECTED_TRACES:
            coords_impl = reg_npz[f"{tid}_coords_rc"]
            self.assertEqual(coords_impl.shape, (100, 20, 2))
            for s in range(100):
                for j in range(20):
                    h = _sha256_patch(np.asarray(self.traces[tid][s]["patches"][j]))
                    r_ind, c_ind, _, _ = self.reg_map[h]
                    self.assertEqual(int(coords_impl[s, j, 0]), r_ind)
                    self.assertEqual(int(coords_impl[s, j, 1]), c_ind)


if __name__ == "__main__":
    unittest.main()
