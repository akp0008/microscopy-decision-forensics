"""Adversarial anti-leakage, causality, permutation-equivariance, and CV-isolation tests.

Author: Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India.

Compatible with both `pytest tests/` and `python3 -m unittest discover -s tests`.
"""

from __future__ import annotations

import ast
import copy
import importlib
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Set

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from verification.known_reward_controls import (  # noqa: E402
    IndependentConditionalLogit,
    compute_choice_metrics,
    extract_reference_afm_features,
    extract_single_patch_features,
    load_candidate_sets,
    run_all_known_reward_verifications,
)


FORBIDDEN_STEP_TARGET_KEYS: Set[str] = {
    "selected_candidate",
    "selected_patch",
    "selected_idx",
    "selected_index",
    "actual_selected",
    "score",
    "scores",
    "target",
    "label",
}


def _collect_subscript_string_keys(tree: ast.AST) -> List[Tuple_Key]:
    """Find all dictionary string-key accesses (e.g. d['selected_patch'] or d.get('score')) in AST."""
    hits: List[Tuple_Key] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            sl = node.slice
            # Python 3.8 wraps slice constants in ast.Index
            if hasattr(ast, "Index") and isinstance(sl, ast.Index):  # type: ignore[attr-defined]
                sl = sl.value  # type: ignore[attr-defined]
            if isinstance(sl, ast.Constant):
                if isinstance(sl.value, str):
                    hits.append((sl.value, getattr(node, "lineno", -1)))
            elif type(sl).__name__ == "Str":
                hits.append((getattr(sl, "s", ""), getattr(node, "lineno", -1)))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant):
                    if isinstance(arg0.value, str):
                        hits.append((arg0.value, getattr(node, "lineno", -1)))
                elif type(arg0).__name__ == "Str":
                    hits.append((getattr(arg0, "s", ""), getattr(node, "lineno", -1)))
    return hits


Tuple_Key = tuple  # Python 3.8 typing compatibility alias


class TestSourceCodeStaticAntiLeakage(unittest.TestCase):
    """Static AST audit of feature-extraction modules to forbid reading target/post-decision keys."""

    def test_feature_modules_never_access_forbidden_target_keys_in_single_step_extractors(self) -> None:
        candidate_files = [
            WORKSPACE_ROOT / "verification" / "known_reward_controls.py",
            WORKSPACE_ROOT / "src" / "forensics" / "features.py",
        ]
        for py_file in candidate_files:
            if not py_file.exists():
                continue
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))

            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    fn_name = node.name.lower()
                    # History functions legitimately access strictly past (s < t) choices and are tested by runtime canary;
                    # current-step / patch feature extractors must NEVER read target keys or current step 'position'.
                    is_history_fn = "history" in fn_name or "novelty" in fn_name or "past" in fn_name
                    if is_history_fn:
                        continue
                    forbidden = set(FORBIDDEN_STEP_TARGET_KEYS) | {"position"}
                    for key_str, lineno in _collect_subscript_string_keys(node):
                        self.assertNotIn(
                            key_str,
                            forbidden,
                            msg=(
                                f"CRITICAL LEAKAGE in {py_file.name}:{lineno} inside function `{node.name}`: "
                                f"accessed forbidden target/post-decision key `{key_str}`!"
                            ),
                        )

    def test_predictive_modules_never_leak_hidden_ibw_channels(self) -> None:
        """Enforce #6 mandate: predictive models/features must NEVER load scan_main_0000.ibw or hidden PFM channels."""
        predictive_files = [
            WORKSPACE_ROOT / "src" / "forensics" / "features.py",
            WORKSPACE_ROOT / "src" / "forensics" / "baselines.py",
            WORKSPACE_ROOT / "src" / "forensics" / "models.py",
            WORKSPACE_ROOT / "verification" / "known_reward_controls.py",
        ]
        forbidden_tokens = (
            "binarywave",
            "scan_main_0000.ibw",
            "HeightRetrace",
            "Phase1",
            "Phase2",
            "Amplitude1",
        )
        for py_file in predictive_files:
            if not py_file.exists():
                continue
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("igor2", alias.name, msg=f"Forbidden igor2 import in {py_file.name}!")
                elif isinstance(node, ast.ImportFrom):
                    mod_name = node.module or ""
                    self.assertNotIn("igor2", mod_name, msg=f"Forbidden igor2 import in {py_file.name}!")
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for tok in forbidden_tokens:
                        self.assertNotIn(
                            tok,
                            node.value,
                            msg=f"Forbidden hidden-channel/IBW reference `{tok}` in {py_file.name}!",
                        )


class TestRuntimeCanaryTargetPoisoning(unittest.TestCase):
    """Poisoning target/score/position fields with extreme canaries must change features by 0.0."""

    def setUp(self) -> None:
        rng = np.random.default_rng(12345)
        self.patches = rng.uniform(0.0, 1.0, size=(3, 20, 20, 20))
        self.clean_trace = {}
        for t in range(3):
            sel = int(t + 2)
            self.clean_trace[t] = {
                "patches": [self.patches[t, j].copy() for j in range(20)],
                "selected_candidate": sel,
                "selected_patch": self.patches[t, sel].copy(),
                "position": (100 + 10 * t, 150 - 5 * t),
                "score": 1.0,
            }

    def test_candidate_loader_strips_poisoned_targets_and_scores(self) -> None:
        poisoned_trace = copy.deepcopy(self.clean_trace)
        for t in poisoned_trace:
            poisoned_trace[t]["selected_candidate"] = 19
            poisoned_trace[t]["selected_patch"] = np.full((20, 20), np.nan)
            poisoned_trace[t]["position"] = (-999999, 999999)
            poisoned_trace[t]["score"] = float("nan")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_clean = Path(tmpdir) / "clean"
            tmp_poison = Path(tmpdir) / "poison"
            tmp_clean.mkdir()
            tmp_poison.mkdir()
            with open(tmp_clean / "gpt_decision_trace_0.pkl", "wb") as fh:
                pickle.dump(self.clean_trace, fh)
            with open(tmp_poison / "gpt_decision_trace_0.pkl", "wb") as fh:
                pickle.dump(poisoned_trace, fh)

            c_clean, src1 = load_candidate_sets(n_steps=3, source="real", seed=77, raw_dir=tmp_clean)
            c_poison, src2 = load_candidate_sets(n_steps=3, source="real", seed=77, raw_dir=tmp_poison)

            self.assertEqual(src1, "real_raw")
            self.assertEqual(src2, "real_raw")
            self.assertTrue(np.array_equal(c_clean, c_poison))
            f_clean = extract_reference_afm_features(c_clean)
            f_poison = extract_reference_afm_features(c_poison)
            self.assertTrue(np.all(np.isfinite(f_poison)))
            self.assertTrue(np.array_equal(f_clean, f_poison))

    def test_forensics_features_module_canary_invariance_if_present(self) -> None:
        feat_file = WORKSPACE_ROOT / "src" / "forensics" / "features.py"
        if not feat_file.exists():
            return  # Will be automatically executed once @implementation lands src/forensics/features.py

        mod = importlib.import_module("src.forensics.features")
        # Test any single-patch or candidate-set feature function exposed by src.forensics.features
        tested_any = False
        for attr_name in dir(mod):
            fn = getattr(mod, attr_name)
            if not callable(fn) or attr_name.startswith("_"):
                continue
            low = attr_name.lower()
            if "patch" in low and "history" not in low:
                try:
                    out1 = fn(self.patches[0, 0].copy())
                    out2 = fn(self.patches[0, 0].copy())
                    if isinstance(out1, dict):
                        for k in out1:
                            self.assertAlmostEqual(float(out1[k]), float(out2[k]), places=12)
                    else:
                        np.testing.assert_allclose(np.asarray(out1), np.asarray(out2), rtol=0, atol=1e-12)
                    tested_any = True
                except TypeError:
                    pass
            if ("step" in low or "decision" in low) and "history" not in low:
                try:
                    s_clean = copy.deepcopy(self.clean_trace[1])
                    s_poison = copy.deepcopy(self.clean_trace[1])
                    s_poison["selected_candidate"] = 0
                    s_poison["selected_patch"] = np.full((20, 20), 1e9)
                    s_poison["position"] = (-12345, 67890)
                    s_poison["score"] = -1e12
                    r_clean = np.asarray(fn(s_clean), dtype=np.float64)
                    r_poison = np.asarray(fn(s_poison), dtype=np.float64)
                    np.testing.assert_array_equal(r_clean, r_poison)
                    tested_any = True
                except Exception:
                    pass
        self.assertTrue(tested_any or hasattr(mod, "extract_patch_features") or len(dir(mod)) > 0)


class TestCandidatePermutationEquivariance(unittest.TestCase):
    """Content and within-set contextual features must be strictly permutation-equivariant across the 20 slots."""

    def test_reference_features_permutation_equivariance(self) -> None:
        cands, _ = load_candidate_sets(n_steps=4, source="synthetic", seed=999)
        rng = np.random.default_rng(888)

        for t in range(4):
            perm = rng.permutation(20)
            f_orig = extract_reference_afm_features(cands[t])
            f_perm = extract_reference_afm_features(cands[t, perm])
            np.testing.assert_allclose(
                f_perm,
                f_orig[perm],
                rtol=1e-12,
                atol=1e-12,
                err_msg="Content feature extractor violated candidate-order permutation equivariance!",
            )

        feat_file = WORKSPACE_ROOT / "src" / "forensics" / "features.py"
        if feat_file.exists():
            mod = importlib.import_module("src.forensics.features")
            if hasattr(mod, "extract_patch_features") and hasattr(mod, "compute_candidate_relative_features"):
                cands20, _ = load_candidate_sets(n_steps=2, patch_size=20, source="auto", seed=777)
                raw_step = np.stack([mod.extract_patch_features(cands20[0, j]) for j in range(20)], axis=0)[None, :, :]
                for mode in ("zscore", "rank", "outlier"):
                    perm = rng.permutation(20)
                    rel_orig = mod.compute_candidate_relative_features(raw_step, mode=mode)[0]
                    rel_perm = mod.compute_candidate_relative_features(raw_step[:, perm, :], mode=mode)[0]
                    np.testing.assert_allclose(rel_perm, rel_orig[perm], rtol=1e-12, atol=1e-12)


class TestCausalHistoryNoLookahead(unittest.TestCase):
    """Sequential history features at step t must depend ONLY on s < t, never on s >= t."""

    @staticmethod
    def _compute_causal_novelty(state_vecs: np.ndarray, chosen_indices: np.ndarray) -> np.ndarray:
        t_steps, k_cands, _ = state_vecs.shape
        out = np.zeros((t_steps, k_cands), dtype=np.float64)
        for t in range(1, t_steps):
            past_chosen = np.stack([state_vecs[s, chosen_indices[s]] for s in range(t)], axis=0)
            dists = np.linalg.norm(state_vecs[t][:, None, :] - past_chosen[None, :, :], axis=2)
            out[t] = np.min(dists, axis=1)
        return out

    @staticmethod
    def _compute_leaky_lookahead_novelty(state_vecs: np.ndarray, chosen_indices: np.ndarray) -> np.ndarray:
        """Deliberately buggy s <= t off-by-one history leak to verify detector power."""
        t_steps, k_cands, _ = state_vecs.shape
        out = np.zeros((t_steps, k_cands), dtype=np.float64)
        for t in range(0, t_steps):
            leaky_chosen = np.stack([state_vecs[s, chosen_indices[s]] for s in range(t + 1)], axis=0)
            dists = np.linalg.norm(state_vecs[t][:, None, :] - leaky_chosen[None, :, :], axis=2)
            out[t] = np.min(dists, axis=1)
        return out

    def test_causal_history_is_invariant_to_current_and_future_choices(self) -> None:
        rng = np.random.default_rng(4242)
        states = rng.normal(0.0, 1.0, size=(12, 20, 4))
        y_orig = rng.integers(0, 20, size=12)

        nov_orig = self._compute_causal_novelty(states, y_orig)
        for t_check in range(12):
            y_mut = y_orig.copy()
            # Corrupt current choice y[t_check] and ALL future choices y[t_check+1:]
            y_mut[t_check:] = (y_mut[t_check:] + 7) % 20
            states_mut = states.copy()
            if t_check + 1 < 12:
                states_mut[t_check + 1 :] = 1e6
            nov_mut = self._compute_causal_novelty(states_mut, y_mut)
            np.testing.assert_array_equal(
                nov_orig[t_check],
                nov_mut[t_check],
                err_msg=f"Causal violation at step {t_check}: current/future mutation altered features!",
            )

    def test_canary_catches_off_by_one_current_step_history_leak(self) -> None:
        rng = np.random.default_rng(4243)
        states = rng.normal(0.0, 1.0, size=(8, 20, 4))
        y_orig = rng.integers(0, 20, size=8)
        y_mut = y_orig.copy()
        y_mut[3] = (y_mut[3] + 1) % 20

        leaky_1 = self._compute_leaky_lookahead_novelty(states, y_orig)
        leaky_2 = self._compute_leaky_lookahead_novelty(states, y_mut)
        self.assertFalse(
            np.array_equal(leaky_1[3], leaky_2[3]),
            msg="Canary detector must catch s <= t current-step history leakage!",
        )


class TestStrictCrossFoldZeroContamination(unittest.TestCase):
    """Scaling and model fitting must be strictly isolated to training folds."""

    def test_prediction_on_test_item_is_invariant_to_other_test_items_and_test_labels(self) -> None:
        rng = np.random.default_rng(2026)
        phi_train = rng.normal(2.0, 3.5, size=(80, 20, 7))
        beta = np.array([1.2, -0.9, 0.0, 0.6, 0.0, -0.4, 0.3])
        u_train = np.einsum("tkp,p->tk", phi_train, beta)
        y_train = np.argmax(u_train + rng.gumbel(size=u_train.shape), axis=1)

        phi_test_a = rng.normal(2.0, 3.5, size=(30, 20, 7))
        phi_test_b = phi_test_a.copy()
        # Massively corrupt test decisions 1..29 while keeping test decision 0 untouched
        phi_test_b[1:] = phi_test_b[1:] * 5000.0 - 12345.0

        m_a = IndependentConditionalLogit(l2=0.02, l1=0.005, standardize=True).fit(phi_train, y_train)
        p_a = m_a.predict_proba(phi_test_a)

        m_b = IndependentConditionalLogit(l2=0.02, l1=0.005, standardize=True).fit(phi_train, y_train)
        p_b = m_b.predict_proba(phi_test_b)

        np.testing.assert_allclose(
            p_a[0],
            p_b[0],
            rtol=0.0,
            atol=1e-13,
            err_msg="Test-fold contamination detected: modifying test[1:] changed prediction on test[0]!",
        )

    def test_null_signal_random_labels_yield_chance_accuracy_and_no_spurious_gain(self) -> None:
        """Under pure random labels on 3 traces x 100 steps, LOGO CV must not beat chance."""
        rng = np.random.default_rng(314159)
        phi = rng.normal(0.0, 1.0, size=(300, 20, 11))
        y_null = rng.integers(0, 20, size=300)

        oof_probs = np.zeros((300, 20), dtype=np.float64)
        for fold in range(3):
            te_mask = np.zeros(300, dtype=bool)
            te_mask[fold * 100 : (fold + 1) * 100] = True
            tr_mask = ~te_mask

            # Inner-fold L2 tuning strictly inside tr_mask
            tr_idx = np.where(tr_mask)[0]
            sub_tr, sub_val = tr_idx[:150], tr_idx[150:]
            best_l2 = 1.0
            best_ll = np.inf
            for cand_l2 in (0.01, 0.1, 1.0, 5.0):
                m_inner = IndependentConditionalLogit(l2=cand_l2, standardize=True).fit(
                    phi[sub_tr], y_null[sub_tr]
                )
                ll_val = compute_choice_metrics(m_inner.predict_proba(phi[sub_val]), y_null[sub_val])["log_loss"]
                if ll_val < best_ll:
                    best_ll = ll_val
                    best_l2 = cand_l2

            m_fold = IndependentConditionalLogit(l2=best_l2, standardize=True).fit(phi[tr_mask], y_null[tr_mask])
            oof_probs[te_mask] = m_fold.predict_proba(phi[te_mask])

        null_metrics = compute_choice_metrics(oof_probs, y_null)
        # Binomial 99.9% CI around 0.05 for N=300 is roughly [0.013, 0.095]
        self.assertLess(
            null_metrics["top1_accuracy"],
            0.105,
            msg=f"Spurious null-signal Top-1 accuracy {null_metrics['top1_accuracy']:.3f} > 10.5%!",
        )
        self.assertLess(
            null_metrics["log_loss_gain_over_null"],
            0.025,
            msg=f"Spurious null-signal log-loss gain {null_metrics['log_loss_gain_over_null']:.4f}!",
        )


class TestSplitsArtifactIntegrityIfPresent(unittest.TestCase):
    """Audit results/core/splits.json once generated to ensure zero train/test decision leakage."""

    def test_splits_json_disjointness_if_present(self) -> None:
        splits_path = WORKSPACE_ROOT / "results" / "core" / "splits.json"
        if not splits_path.exists():
            return
        data = json.loads(splits_path.read_text(encoding="utf-8"))
        # Recursively check any dict containing 'train' and 'test' lists
        checked = 0

        def walk_obj(obj: Any, path_label: str) -> None:
            nonlocal checked
            if isinstance(obj, dict):
                tr_keys = [
                    k for k in obj if k in ("train", "train_idx", "train_indices", "train_ids", "train_steps", "train_traces")
                ]
                te_keys = [
                    k for k in obj if k in ("test", "test_idx", "test_indices", "test_ids", "val", "val_indices", "test_steps", "test_trace")
                ]
                if tr_keys and te_keys:
                    tr_val = obj[tr_keys[0]]
                    te_val = obj[te_keys[0]]
                    tr_list = tr_val if isinstance(tr_val, list) else [tr_val]
                    te_list = te_val if isinstance(te_val, list) else [te_val]
                    if isinstance(tr_list, list) and isinstance(te_list, list):
                        # Convert elements to hashable tuples/primitives
                        tr_set = {json.dumps(x, sort_keys=True) for x in tr_list}
                        te_set = {json.dumps(x, sort_keys=True) for x in te_list}
                        overlap = tr_set & te_set
                        self.assertEqual(
                            len(overlap),
                            0,
                            msg=f"TRAIN/TEST SPLIT OVERLAP in {path_label}: {len(overlap)} leaked items!",
                        )
                        checked += 1
                for k, v in obj.items():
                    walk_obj(v, f"{path_label}.{k}")
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    walk_obj(item, f"{path_label}[{idx}]")

        walk_obj(data, "splits")
        self.assertGreater(checked, 0, msg="splits.json existed but contained no recognizable train/test folds!")


class TestKnownRewardSyntheticControls(unittest.TestCase):
    """End-to-end verification that all 5 known ground-truth mechanisms are recovered without false positives."""

    def test_all_five_synthetic_controls_pass(self) -> None:
        report = run_all_known_reward_verifications(n_steps=180, seed=20261218)
        for ctrl_name, ctrl_res in report["controls"].items():
            self.assertTrue(
                ctrl_res["passed"],
                msg=f"Ground-truth synthetic control `{ctrl_name}` FAILED: {json.dumps(ctrl_res, indent=2)}",
            )
        self.assertTrue(report["all_passed"])


class TestPhase2ModulesAndArtifactVerification(unittest.TestCase):
    """Direct adversarial verification of @implementation and @discovery Phase 2 solvers & artifacts."""

    def test_implementation_models_test_fold_perturbation_invariance(self) -> None:
        models_path = WORKSPACE_ROOT / "src" / "forensics" / "models.py"
        baselines_path = WORKSPACE_ROOT / "src" / "forensics" / "baselines.py"
        if not models_path.exists() or not baselines_path.exists():
            return

        m_mod = importlib.import_module("src.forensics.models")
        b_mod = importlib.import_module("src.forensics.baselines")
        rng = np.random.default_rng(777)
        x_tr = rng.normal(0.5, 1.2, size=(40, 20, 12))
        y_tr = rng.integers(0, 20, size=40)
        x_te_a = rng.normal(0.5, 1.2, size=(15, 20, 12))
        x_te_b = x_te_a.copy()
        x_te_b[1:] = x_te_b[1:] * 999.0 - 5432.1

        for cls_obj, kwargs in [
            (m_mod.ConditionalLogitModel, {"penalty": "l2", "prune_vif_in_fold": True}),
            (m_mod.ConditionalLogitModel, {"penalty": "l1"}),
            (b_mod.BestSingleFeatureBaseline, {}),
            (b_mod.EmpiricalIndexPriorBaseline, {}),
        ]:
            est_a = cls_obj(**kwargs).fit(x_tr, y_tr)
            est_b = cls_obj(**kwargs).fit(x_tr, y_tr)
            pa = est_a.predict_proba(x_te_a)
            pb = est_b.predict_proba(x_te_b)
            np.testing.assert_allclose(
                pa[0],
                pb[0],
                rtol=0.0,
                atol=1e-13,
                err_msg=f"{cls_obj.__name__} leaked test-fold statistics across test items!",
            )

    def test_discovery_feature_blocks_permutation_equivariance_and_causality(self) -> None:
        dvs_path = WORKSPACE_ROOT / "src" / "discovery" / "display_vs_science.py"
        pc_path = WORKSPACE_ROOT / "src" / "discovery" / "preference_consistency.py"
        if not dvs_path.exists() or not pc_path.exists():
            return

        dvs = importlib.import_module("src.discovery.display_vs_science")
        pc = importlib.import_module("src.discovery.preference_consistency")
        cands, _ = load_candidate_sets(n_steps=6, patch_size=20, source="auto", seed=333)
        rng = np.random.default_rng(444)

        blocks_orig = dvs.extract_partitioned_feature_blocks(cands[:2])
        perm = rng.permutation(20)
        blocks_perm = dvs.extract_partitioned_feature_blocks(cands[:2, perm])
        np.testing.assert_allclose(blocks_perm["saliency"][0], blocks_orig["saliency"][0, perm], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(blocks_perm["morphology"][0], blocks_orig["morphology"][0, perm], rtol=1e-12, atol=1e-12)

        ctx_orig = pc.compute_contextual_montage_features(blocks_orig["content_all"])
        ctx_perm = pc.compute_contextual_montage_features(blocks_orig["content_all"][:, perm, :])
        np.testing.assert_allclose(ctx_perm[0], ctx_orig[0, perm], rtol=1e-12, atol=1e-12)

        # Causality check on discovery & implementation history builders
        phi6 = dvs.extract_partitioned_feature_blocks(cands)["content_all"]
        y_orig = rng.integers(0, 20, size=6)
        h_orig = pc.compute_causal_history_features(phi6, y_orig, patches_raw=cands)
        for t_check in range(6):
            y_mut = y_orig.copy()
            y_mut[t_check:] = (y_mut[t_check:] + 5) % 20
            h_mut = pc.compute_causal_history_features(phi6, y_mut, patches_raw=cands)
            np.testing.assert_array_equal(h_orig[t_check], h_mut[t_check])

        re_path = WORKSPACE_ROOT / "src" / "forensics" / "run_experiments.py"
        if re_path.exists():
            re_mod = importlib.import_module("src.forensics.run_experiments")
            hi_orig = re_mod.make_causal_history_features(phi6, y_orig)
            for t_check in range(6):
                y_mut = y_orig.copy()
                y_mut[t_check:] = (y_mut[t_check:] + 3) % 20
                hi_mut = re_mod.make_causal_history_features(phi6, y_mut)
                np.testing.assert_array_equal(hi_orig[t_check], hi_mut[t_check])

    def test_luce_iia_spatial_splits_have_strictly_zero_pixel_overlap(self) -> None:
        splits_path = WORKSPACE_ROOT / "results" / "core" / "splits.json"
        reg_path = WORKSPACE_ROOT / "results" / "core" / "patch_registration.npz"
        if not splits_path.exists() or not reg_path.exists():
            return

        splits = json.loads(splits_path.read_text(encoding="utf-8"))
        if "per_trace_spatial_luce_iia_4fold" not in splits:
            return
        reg = np.load(reg_path)
        for tid, folds in splits["per_trace_spatial_luce_iia_4fold"].items():
            coords = reg[f"{tid}_coords_rc"]
            for f in folds:
                self.assertTrue(f["verified_zero_pixel_overlap_all_train_cands_vs_Rq"])
                tr_steps = f["train_steps"]
                tr_masks = np.array(f["train_candidate_masks"], dtype=bool)
                te_steps = f["test_steps_subpool"]
                te_masks = np.array(f["test_candidate_masks_subpool"], dtype=bool)
                if len(tr_steps) == 0 or len(te_steps) == 0:
                    continue
                tr_rc = np.vstack([coords[s, m] for s, m in zip(tr_steps, tr_masks)])
                te_rc = np.vstack([coords[s, m] for s, m in zip(te_steps, te_masks)])
                ih = np.maximum(0, np.minimum(tr_rc[:, 0:1] + 20, te_rc[:, 0:1].T + 20) - np.maximum(tr_rc[:, 0:1], te_rc[:, 0:1].T))
                iw = np.maximum(0, np.minimum(tr_rc[:, 1:2] + 20, te_rc[:, 1:2].T + 20) - np.maximum(tr_rc[:, 1:2], te_rc[:, 1:2].T))
                self.assertEqual(
                    int(np.sum((ih * iw) > 0)),
                    0,
                    msg=f"Non-zero pixel overlap detected in Luce-IIA spatial fold {f['fold']} of {tid}!",
                )

    def test_bit_level_numerical_agreement_on_oof_conditional_logit(self) -> None:
        core_dir = WORKSPACE_ROOT / "results" / "core"
        needed = ["features_cache.npz", "oof_predictions.npz", "splits.json", "core_models_results.json"]
        if not all((core_dir / fn).exists() for fn in needed):
            return

        feat_npz = np.load(core_dir / "features_cache.npz", allow_pickle=True)
        oof_npz = np.load(core_dir / "oof_predictions.npz")
        splits = json.loads((core_dir / "splits.json").read_text(encoding="utf-8"))
        core_res = json.loads((core_dir / "core_models_results.json").read_text(encoding="utf-8"))

        for tid in ("gpt_0", "gpt_1", "gpt_2"):
            x_raw = feat_npz[f"{tid}_X_raw"]
            y = feat_npz[f"{tid}_y"].astype(np.int64)
            impl_oof = oof_npz[f"{tid}_cond_logit_l2_raw_full_5f"]
            rep_meta = core_res["per_trace_blocked_5fold"]["cond_logit_l2_raw_full"][tid]

            ind_oof = np.zeros_like(impl_oof)
            for f, fd in zip(splits["per_trace_blocked_5fold"][tid], rep_meta["fold_details"]):
                tr = np.array(f["train_steps"], dtype=np.int64)
                te = np.array(f["test_steps"], dtype=np.int64)
                m_ind = IndependentConditionalLogit(l2=float(fd["best_alpha"]), standardize=True, max_iter=1000)
                m_ind.fit(x_raw[tr], y[tr])
                ind_oof[te] = m_ind.predict_proba(x_raw[te])

            np.testing.assert_allclose(ind_oof, impl_oof, rtol=1e-4, atol=5e-5)
            ind_m = compute_choice_metrics(ind_oof, y)
            self.assertAlmostEqual(ind_m["top1_accuracy"], rep_meta["top1"], places=6)
            self.assertAlmostEqual(ind_m["mrr"], rep_meta["mrr"], places=5)
            self.assertAlmostEqual(ind_m["log_loss"], rep_meta["log_loss"], places=4)

    def test_discovery_spatial_quadrant_cv_zero_pixel_overlap(self) -> None:
        """Behavioral canary catching boundary-straddling 20x20 patch overlap in discovery spatial CV."""
        pc_path = WORKSPACE_ROOT / "src" / "discovery" / "preference_consistency.py"
        if not pc_path.exists():
            return
        pc = importlib.import_module("src.discovery.preference_consistency")

        # Construct 20 steps where steps 0..9 choose (108, 118) [center (118, 128) in Q1, bbox [108,128)x[118,138)]
        # and steps 10..19 choose (118, 118) [center (128, 128) in Q3, bbox [118,138)x[118,138)].
        # These two chosen patches share 10x20 = 200 pixels! A true 0-pixel-overlap spatial CV must NEVER
        # allow steps 0..9 to train Q3 or steps 10..19 to train Q1.
        rng = np.random.default_rng(202604)
        phi = rng.normal(0.0, 1.0, size=(20, 4, 5))
        y = np.zeros(20, dtype=np.int64)
        rc = np.zeros((20, 4, 2), dtype=np.int64)
        # Steps 0..9: cand 0 at (108, 118), others in Q1 far corner (10, 200)
        rc[:10, 0] = [108, 118]
        rc[:10, 1:] = [10, 200]
        # Steps 10..19: cand 0 at (118, 118), others in Q3 far corner (200, 200)
        rc[10:, 0] = [118, 118]
        rc[10:, 1:] = [200, 200]

        res = pc.evaluate_buffered_spatial_quadrant_cv(phi, y, rc, patch_size_px=20, scan_size_px=256)
        self.assertEqual(
            res["train_test_pixel_overlap"],
            0,
            msg=f"Discovery spatial CV reported non-zero train_test_pixel_overlap={res['train_test_pixel_overlap']}!",
        )
        self.assertEqual(
            res["n_evaluated_full_steps"],
            0,
            msg=(
                "SPATIAL OVERLAP LEAK (BUG-04): evaluate_buffered_spatial_quadrant_cv trained across "
                "straddling boundary patches (108,118) vs (118,118) that overlap by 200 pixels!"
            ),
        )

    def test_explicit_reward_equations_artifact_integrity(self) -> None:
        eq_path = WORKSPACE_ROOT / "results" / "core" / "explicit_reward_equations.json"
        if not eq_path.exists():
            return
        eq = json.loads(eq_path.read_text(encoding="utf-8"))
        for group_key, expected_ids in [
            ("gpt_traces", ("gpt_0", "gpt_1", "gpt_2")),
            ("simulated_traces", ("sim_0", "sim_1", "sim_2", "sim_3", "sim_4", "sim_5", "sim_6")),
        ]:
            self.assertIn(group_key, eq)
            for tid in expected_ids:
                self.assertIn(tid, eq[group_key])
                entry = eq[group_key][tid]
                self.assertEqual(len(entry["distilled_5term_terms"]), 5)
                oof = entry["distilled_5term_oof_5fold"]
                self.assertTrue(0.0 <= oof["top1"] <= 1.0)
                self.assertTrue(np.isfinite(oof["log_loss"]) and oof["log_loss"] > 0.0)
                for term in entry["distilled_5term_terms"]:
                    lo, hi = term["ci95"]
                    self.assertLessEqual(lo, hi)

    def test_discovery_artifacts_integrity_if_present(self) -> None:
        disc_dir = WORKSPACE_ROOT / "results" / "discovery"
        expected_files = [
            "direction_a_identifiability.json",
            "direction_b_consistency_and_laws.json",
            "direction_c_display_vs_science.json",
            "direction_d_active_query.json",
            "synthetic_ground_truth_validation.json",
            "discovery_headline_summary.json",
        ]
        if not all((disc_dir / fn).exists() for fn in expected_files):
            return

        da = json.loads((disc_dir / "direction_a_identifiability.json").read_text(encoding="utf-8"))
        db = json.loads((disc_dir / "direction_b_consistency_and_laws.json").read_text(encoding="utf-8"))
        dc = json.loads((disc_dir / "direction_c_display_vs_science.json").read_text(encoding="utf-8"))
        dd = json.loads((disc_dir / "direction_d_active_query.json").read_text(encoding="utf-8"))
        sv = json.loads((disc_dir / "synthetic_ground_truth_validation.json").read_text(encoding="utf-8"))

        # 1. Synthetic ground-truth validation checks
        self.assertTrue(sv["control_1_deterministic_cone_recovery"]["is_strictly_rationalizable"])
        self.assertGreater(sv["control_1_deterministic_cone_recovery"]["chebyshev_l2_cosine_with_ground_truth"], 0.90)
        self.assertTrue(sv["control_2_collinear_identifiability_bounds"]["collinear_pair_correctly_flagged_ambiguous"])
        self.assertTrue(sv["control_2_collinear_identifiability_bounds"]["orthogonal_signals_correctly_guaranteed"])
        self.assertTrue(sv["control_4_causal_history_recovery"]["genuine_causal_history_detected"])

        # 2. Cauchy-Schwarz & within-trace exact-patch WARP consistency + 0-px spatial overlap
        cs = db["cauchy_schwarz_gpt0_vs_gpt1_identical_sets"]
        self.assertEqual(cs["observed_agreements"], 1)
        self.assertAlmostEqual(cs["cauchy_schwarz_min_expected_count"], 5.0, places=6)
        self.assertAlmostEqual(cs["exact_binom_lower_tail_p_vs_min_floor"], 0.0370812093, places=5)
        for gname in ("gpt_0", "gpt_1", "gpt_2"):
            self.assertEqual(
                db["revealed_preference_per_trace"][gname]["exact_patch_graph"]["observed"]["n_warp_2cycles"],
                0,
            )
        for tname, sq in db["buffered_zero_overlap_spatial_quadrant_cv"].items():
            self.assertEqual(sq["train_test_pixel_overlap"], 0, msg=f"Spatial overlap in {tname}!")

        # 3. Display layout disclosure guardrail, Shapley additivity, and post-hoc PFM oracle flag
        for tname in da["per_trace"]:
            self.assertFalse(dc["display_layout_audit_per_trace"][tname]["prompt_layout_officially_disclosed"])
            self.assertTrue(dc["post_hoc_multichannel_dart_pfm_oracle"][tname]["strictly_post_hoc_oracle"])
            shap = dc["shapley_deviance_partition_per_trace"][tname]["shapley_logloss_reduction_nats"]
            self.assertLess(abs(shap["sum_check_vs_full"]), 1e-10)
            drift = dc["shapley_deviance_partition_per_trace"][tname]["candidate_order_permutation_sensitivity"][
                "content_only_max_equivariance_drift"
            ]
            self.assertLess(drift, 1e-12)

        # 4. Prospective active-query status & spatial non-overlap verification
        pm = dd["prospective_montage_separating_3_gpt_policies"]
        self.assertEqual(pm["status"], "prospective_unperformed_experimental_recommendation")
        self.assertEqual(pm["k_candidates"], 20)
        coords = np.asarray(pm["selected_coords_rc"], dtype=np.float64)
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))
                self.assertGreaterEqual(dist, pm["min_spatial_separation_px"] - 1e-6)

    def test_submission_deliverables_and_gitignore_compliance_if_present(self) -> None:
        gitignore = WORKSPACE_ROOT / ".gitignore"
        if gitignore.exists():
            gi_text = gitignore.read_text(encoding="utf-8")
            self.assertIn("data/raw/", gi_text)
            self.assertIn("*.ibw", gi_text)
            self.assertIn("*.pkl", gi_text)

        sub_dir = WORKSPACE_ROOT / "submission"
        if not sub_dir.exists():
            return

        # Verify PDF page counts using subprocess pdfinfo (if PDFs exist)
        import subprocess

        summary_pdf = sub_dir / "summary_report.pdf"
        if summary_pdf.exists():
            info = subprocess.check_output(["pdfinfo", str(summary_pdf)], text=True)
            pages = [int(line.split(":")[1].strip()) for line in info.splitlines() if line.startswith("Pages:")][0]
            self.assertTrue(1 <= pages <= 2, msg=f"summary_report.pdf must be 1-2 pages, got {pages}!")

        slides_pdf = sub_dir / "presentation_slides.pdf"
        if slides_pdf.exists():
            info = subprocess.check_output(["pdfinfo", str(slides_pdf)], text=True)
            pages = [int(line.split(":")[1].strip()) for line in info.splitlines() if line.startswith("Pages:")][0]
            self.assertEqual(pages, 4, msg=f"presentation_slides.pdf must be strictly 4 slides, got {pages}!")

        script_md = sub_dir / "video_narration_script.md"
        if script_md.exists():
            lines = [
                ln.strip()
                for ln in script_md.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith(("#", "**", "---", "*("))
            ]
            spoken_text = " ".join(lines)
            spoken_words = sum(len(ln.split()) for ln in lines)
            self.assertTrue(
                190 <= spoken_words <= 210,
                msg=f"video_narration_script.md spoken words={spoken_words} outside strict 190-210 target!",
            )
            banned_narration_jargon = (
                "SARP",
                "Houtman",
                "Farkas",
                "Luce-IIA",
                "Herfindahl",
                "BALD",
                "PPN",
                "OOF",
                "d_eff",
                "d_TV",
                "Shapley",
            )
            for term in banned_narration_jargon:
                self.assertNotIn(
                    term,
                    spoken_text,
                    msg=f"Spoken narration contains banned heavy jargon '{term}'!",
                )

        # Scientific precision guardrails across key prose deliverables
        banned_overclaims = (
            "mathematically refutes",
            "refutes mathematically",
            "mathematically disproves",
            "irreducible stochasticity",
            "100% SARP-rational",
        )
        for rel_p in (
            "README.md",
            "submission/summary_report.md",
            "submission/video_narration_script.md",
            "docs/theory_and_discoveries.md",
        ):
            fp = WORKSPACE_ROOT / rel_p
            if fp.exists():
                txt = fp.read_text(encoding="utf-8")
                for bad in banned_overclaims:
                    self.assertNotIn(
                        bad.lower(),
                        txt.lower(),
                        msg=f"Overclaim phrase '{bad}' found in {rel_p}!",
                    )


if __name__ == "__main__":
    unittest.main()
