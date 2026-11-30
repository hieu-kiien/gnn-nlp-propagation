"""VN Gate 2 Go/No-Go Teacher Pilot Benchmark (140 Audited Pairs + 30 Audited Test Trees + PPI).

Evaluates candidate Vietnamese stance teachers (`baseline_cached`, `qwen3`, `vi_supervised`,
`dual_nli`) on existing human-adjudicated VN ground truth BEFORE rescoring the full corpus:
  1. 140 VN audited pairs (`pilot_calibration_vi_20.csv` + `human_audit_vi_120.csv`)
     reporting unweighted & sampling-weighted Accuracy, Macro-F1, Cohen's kappa, r, rho,
     and the critical `Support + Uncivil` third-party profanity flip rate.
  2. 30 VN audited Test trees (`human_audit_vn_30_trees.csv`) recomputing `y_polar` over
     future-window replies (`t > k_horizon`) with root-aligned orientation and measuring
     Pearson r, Spearman rho, Kendall tau_b, quadratic kappa against `gold_adjudicated_polar_grade`.
  3. Prediction-Powered Inference (`src.training.ppi_calibration`) calibration intervals.
  4. Quantitative Go/No-Go gate decision.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.compute_kappa import (
    STANCE_ORDER,
    _HOSTILITY_SYNONYMS,
    _STANCE_SYNONYMS,
    _STANCE_TO_NUM,
    _normalize_label,
    interpret_kappa_landis_koch,
)
from src.data.pyg_dataset import (
    _compute_full_tree_polarization,
    _compute_root_aligned_stances_and_orientations,
)
from src.data.schema import load_cascade_parquet
from src.nlp.dual_edge_scorer import (
    MDEBERTA_NLI_MODEL_NAME,
    QWEN3_LOCAL_PILOT_MODEL_NAME,
    NLIStanceTeacherScorer,
    Qwen3TargetAwareTeacherScorer,
)
from src.training.ppi_calibration import ppi_evaluate_stance_and_tree_audit


def load_vn_pair_audit_rows(
    pair_csvs: Sequence[Path] = (
        Path("data/interim/pilot_calibration_vi_20.csv"),
        Path("data/interim/human_audit_vi_120.csv"),
    ),
) -> list[dict[str, Any]]:
    """Load and join human-audited VN pairs with their baseline machine-key scores."""
    merged: list[dict[str, Any]] = []
    for csv_path in pair_csvs:
        p = Path(csv_path)
        if not p.is_file():
            raise FileNotFoundError(f"Pair audit CSV not found: {p}")
        key_p = p.with_name(f"{p.stem}_machine_key.csv")
        key_by_eid: dict[str, dict[str, str]] = {}
        key_by_sid: dict[str, dict[str, str]] = {}
        if key_p.is_file():
            with key_p.open("r", encoding="utf-8-sig", newline="") as kf:
                for row in csv.DictReader(kf):
                    eid = str(row.get("edge_id") or "").strip()
                    sid = str(row.get("sample_id") or "").strip()
                    if eid:
                        key_by_eid[eid] = row
                    if sid:
                        key_by_sid[sid] = row

        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                raw_gs = str(row.get("gold_adjudicated_stance") or "").strip()
                if not raw_gs:
                    s1 = str(row.get("annotator_1_stance") or "").strip()
                    s2 = str(row.get("annotator_2_stance") or "").strip()
                    if s1 and s2:
                        n1 = _normalize_label(s1, _STANCE_SYNONYMS, "annotator_1_stance")
                        n2 = _normalize_label(s2, _STANCE_SYNONYMS, "annotator_2_stance")
                        if n1 == n2:
                            raw_gs = n1
                if not raw_gs:
                    continue
                gold_stance = _normalize_label(raw_gs, _STANCE_SYNONYMS, "gold_adjudicated_stance")
                raw_gh = str(row.get("gold_adjudicated_hostility") or "").strip()
                if not raw_gh:
                    h1 = str(row.get("annotator_1_hostility") or "").strip()
                    h2 = str(row.get("annotator_2_hostility") or "").strip()
                    if h1 and h2:
                        hn1 = _normalize_label(h1, _HOSTILITY_SYNONYMS, "annotator_1_hostility")
                        hn2 = _normalize_label(h2, _HOSTILITY_SYNONYMS, "annotator_2_hostility")
                        if hn1 == hn2:
                            raw_gh = hn1
                raw_gh = raw_gh or "clean"
                gold_host = _normalize_label(raw_gh, _HOSTILITY_SYNONYMS, "gold_adjudicated_hostility")
                eid = str(row.get("edge_id") or "").strip()
                sid = str(row.get("sample_id") or "").strip()
                krow = key_by_eid.get(eid) or key_by_sid.get(sid) or {}
                base_s = float(krow.get("s_uv", 0.0) or 0.0)
                base_h = float(krow.get("h_uv", 0.0) or 0.0)
                raw_base_lbl = str(krow.get("machine_stance_label") or "").strip()
                base_lbl = (
                    _normalize_label(raw_base_lbl, _STANCE_SYNONYMS, "machine_stance_label")
                    if raw_base_lbl
                    else ("support" if base_s >= 0.1 else ("oppose" if base_s <= -0.1 else "neutral"))
                )
                try:
                    sw = float(row.get("sampling_weight") or krow.get("sampling_weight") or 1.0)
                    if not math.isfinite(sw) or sw <= 0.0:
                        sw = 1.0
                except ValueError:
                    sw = 1.0

                merged.append(
                    {
                        "source_file": p.name,
                        "sample_id": sid,
                        "cascade_id": str(row.get("cascade_id") or "").strip(),
                        "edge_id": eid,
                        "root_text": str(row.get("root_text") or ""),
                        "parent_text": str(row.get("parent_text") or ""),
                        "reply_text": str(row.get("reply_text") or ""),
                        "gold_stance": gold_stance,
                        "gold_hostility": gold_host,
                        "baseline_s_uv": base_s,
                        "baseline_h_uv": base_h,
                        "baseline_pred_label": base_lbl,
                        "sampling_weight": sw,
                    }
                )
    return merged


def _safe_stat_corr(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size < 3 or float(np.std(arr_a)) <= 1e-12 or float(np.std(arr_b)) <= 1e-12:
        return 0.0, 0.0, 0.0
    pr = float(pearsonr(arr_a, arr_b).statistic)
    sr = float(spearmanr(arr_a, arr_b).statistic)
    kt = float(kendalltau(arr_a, arr_b, variant="b").statistic)
    return (
        0.0 if math.isnan(pr) else pr,
        0.0 if math.isnan(sr) else sr,
        0.0 if math.isnan(kt) else kt,
    )


def evaluate_pair_predictions(
    rows: Sequence[Mapping[str, Any]],
    pred_labels: Sequence[str],
    pred_s: Sequence[float],
    targets_of_profanity: Sequence[str] | None = None,
) -> dict[str, Any]:
    gold = [str(r["gold_stance"]) for r in rows]
    pred = [str(p) for p in pred_labels]
    gold_num = [_STANCE_TO_NUM[g] for g in gold]
    weights = np.asarray([float(r["sampling_weight"]) for r in rows], dtype=np.float64)

    kappa = float(cohen_kappa_score(gold, pred, labels=list(STANCE_ORDER)))
    if math.isnan(kappa):
        kappa = 1.0 if gold == pred else 0.0
    pr, sr, _ = _safe_stat_corr(gold_num, pred_s)

    # Support + Uncivil slice (third-party profanity polarity-flip diagnostic)
    uncivil_sup_idx = [
        i for i, r in enumerate(rows) if r["gold_stance"] == "support" and r["gold_hostility"] == "uncivil"
    ]
    uncivil_sup_flipped_to_oppose = sum(1 for i in uncivil_sup_idx if pred[i] == "oppose")
    uncivil_sup_correct = sum(1 for i in uncivil_sup_idx if pred[i] == "support")

    out: dict[str, Any] = {
        "num_pairs": len(rows),
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, labels=list(STANCE_ORDER), average="macro", zero_division=0)),
        "weighted_accuracy": float(accuracy_score(gold, pred, sample_weight=weights)),
        "weighted_macro_f1": float(
            f1_score(gold, pred, labels=list(STANCE_ORDER), average="macro", sample_weight=weights, zero_division=0)
        ),
        "cohen_kappa_unweighted": kappa,
        "landis_koch_band": interpret_kappa_landis_koch(kappa),
        "pearson_r": pr,
        "spearman_r": sr,
        "label_order": list(STANCE_ORDER),
        "confusion_matrix": confusion_matrix(gold, pred, labels=list(STANCE_ORDER)).tolist(),
        "pred_distribution": {lbl: int(sum(1 for p in pred if p == lbl)) for lbl in STANCE_ORDER},
        "gold_distribution": {lbl: int(sum(1 for g in gold if g == lbl)) for lbl in STANCE_ORDER},
        "support_uncivil_slice": {
            "total": len(uncivil_sup_idx),
            "predicted_support": uncivil_sup_correct,
            "flipped_to_oppose": uncivil_sup_flipped_to_oppose,
            "flip_rate": (
                float(uncivil_sup_flipped_to_oppose) / float(len(uncivil_sup_idx))
                if uncivil_sup_idx
                else 0.0
            ),
        },
    }
    if targets_of_profanity is not None:
        out["target_of_profanity_counts"] = {
            k: int(sum(1 for t in targets_of_profanity if t == k))
            for k in ("parent", "third_party", "none")
        }
    return out


def extract_audited_tree_edges(
    tree_audit_csv: Path,
    parquet_dir: Path,
    *,
    k_horizon: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Load the 30 audited trees and their chronological nodes/edges from Parquet."""
    with Path(tree_audit_csv).open("r", encoding="utf-8-sig", newline="") as fh:
        tree_rows: list[dict[str, Any]] = []
        for r in csv.DictReader(fh):
            gg = str(r.get("gold_adjudicated_polar_grade") or "").strip()
            if not gg:
                g1 = str(r.get("annotator_1_polar_grade") or "").strip()
                g2 = str(r.get("annotator_2_polar_grade") or "").strip()
                if g1 and g2 and g1 == g2:
                    gg = g1
                    r = dict(r)
                    r["gold_adjudicated_polar_grade"] = gg
            if gg:
                tree_rows.append(r)

    target_cids = {str(r["cascade_id"]).strip() for r in tree_rows}
    nodes_tbl, edges_tbl = load_cascade_parquet(parquet_dir, validate=True)
    nodes_by_cid: dict[str, list[dict[str, Any]]] = {}
    for r in nodes_tbl.to_pylist():
        cid = str(r["cascade_id"])
        if cid in target_cids:
            nodes_by_cid.setdefault(cid, []).append(r)

    edges_by_cid: dict[str, list[dict[str, Any]]] = {}
    for r in edges_tbl.to_pylist():
        cid = str(r["cascade_id"])
        if cid in target_cids:
            edges_by_cid.setdefault(cid, []).append(r)

    return tree_rows, nodes_by_cid, edges_by_cid


def evaluate_vn_teacher_pilot(
    *,
    scorer: Any | None = None,
    backend: str = "baseline_cached",
    model_name: str | None = None,
    load_in_4bit: bool = False,
    pair_csvs: Sequence[Path] = (
        Path("data/interim/pilot_calibration_vi_20.csv"),
        Path("data/interim/human_audit_vi_120.csv"),
    ),
    tree_audit_csv: Path = Path("data/interim/human_audit_vn_30_trees.csv"),
    parquet_dir: Path = Path("data/processed/vn"),
    batch_size: int = 4,
    eval_trees: bool = True,
    k_horizon: int = 20,
    pair_unlabeled_s: Sequence[float] | None = None,
    tree_unlabeled_polar: Sequence[float] | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Run VN Gate 2 Go/No-Go evaluation on 140 pairs + 30 Test trees + PPI."""
    pair_rows = load_vn_pair_audit_rows(pair_csvs)
    if not pair_rows:
        raise ValueError("No valid rows loaded from pair audit CSVs")

    active_scorer = scorer
    resolved_model = str(model_name or "")
    if active_scorer is None and backend != "baseline_cached":
        if backend == "qwen3":
            resolved_model = resolved_model or QWEN3_LOCAL_PILOT_MODEL_NAME
            active_scorer = Qwen3TargetAwareTeacherScorer(
                model_name_or_path=resolved_model,
                lang="vi",
                load_in_4bit=load_in_4bit,
            )
        elif backend == "vi_supervised":
            resolved_model = resolved_model or "checkpoints/visobert_vi_stance_nli"
            active_scorer = NLIStanceTeacherScorer(
                model_name_or_path=resolved_model,
                lang="vi",
                use_stance_verbalizer=False,
            )
        elif backend == "dual_nli":
            resolved_model = resolved_model or MDEBERTA_NLI_MODEL_NAME
            active_scorer = NLIStanceTeacherScorer(
                model_name_or_path=resolved_model,
                lang="vi",
                use_stance_verbalizer=True,
            )
        else:
            raise ValueError(f"Unsupported backend={backend!r}")

    t0 = time.perf_counter()
    if backend == "baseline_cached" and scorer is None:
        pair_pred_labels = [str(r["baseline_pred_label"]) for r in pair_rows]
        pair_pred_s = [float(r["baseline_s_uv"]) for r in pair_rows]
        pair_targets = None
        parse_ok_rate = 1.0
    else:
        assert active_scorer is not None
        kw: dict[str, Any] = {"batch_size": int(batch_size), "lang": "vi"}
        if backend == "qwen3" or isinstance(active_scorer, Qwen3TargetAwareTeacherScorer) or bool(getattr(active_scorer, "include_root", False)):
            kw["root_texts"] = [str(r["root_text"]) for r in pair_rows]
        out = active_scorer.score_pairs(
            [str(r["parent_text"]) for r in pair_rows],
            [str(r["reply_text"]) for r in pair_rows],
            **kw,
        )
        pair_pred_labels = [str(x) for x in out["pred_label"]]
        pair_pred_s = [float(x) for x in out["s_uv"]]
        pair_targets = out.get("target_of_profanity")
        parse_ok_rate = float(out.get("parse_ok_rate", 1.0))
    pair_elapsed = time.perf_counter() - t0

    pair_metrics = evaluate_pair_predictions(pair_rows, pair_pred_labels, pair_pred_s, pair_targets)
    pair_metrics["elapsed_sec"] = round(pair_elapsed, 3)
    pair_metrics["sec_per_100_pairs"] = round(pair_elapsed * 100.0 / max(1, len(pair_rows)), 3)
    pair_metrics["parse_ok_rate"] = round(parse_ok_rate, 4)

    tree_metrics: dict[str, Any] | None = None
    tree_gold_norm: list[float] = []
    tree_pred_polar: list[float] = []

    if eval_trees and Path(tree_audit_csv).is_file():
        tree_rows, nodes_by_cid, edges_by_cid = extract_audited_tree_edges(
            tree_audit_csv, parquet_dir, k_horizon=k_horizon
        )
        key_csv = Path(tree_audit_csv).with_name(f"{Path(tree_audit_csv).stem}_machine_key.csv")
        base_tree_key: dict[str, dict[str, str]] = {}
        if key_csv.is_file():
            with key_csv.open("r", encoding="utf-8-sig", newline="") as kf:
                for row in csv.DictReader(kf):
                    base_tree_key[str(row.get("cascade_id") or "").strip()] = row

        # Collect edges across all 30 trees (scoring direct + root pairs in batched pass when live)
        all_parent_texts: list[str] = []
        all_reply_texts: list[str] = []
        all_root_texts: list[str] = []
        edge_refs: list[tuple[str, str, str, str]] = []  # (cid, eid, u_id, v_id)
        deep_edge_indices: list[int] = []

        tree_graphs: dict[str, dict[str, Any]] = {}
        for tr in tree_rows:
            cid = str(tr["cascade_id"]).strip()
            c_nodes = nodes_by_cid.get(cid, [])
            c_edges = edges_by_cid.get(cid, [])
            if not c_nodes:
                continue
            by_nid = {str(n["node_id"]): n for n in c_nodes}
            root_row = next((n for n in c_nodes if bool(n.get("is_root"))), c_nodes[0])
            root_id = str(root_row["node_id"])
            root_txt = str(root_row["text"] or "")

            children_adj: dict[str, list[str]] = {}
            for n in c_nodes:
                if not bool(n.get("is_root")):
                    pid = str(n.get("parent_id") or root_id)
                    children_adj.setdefault(pid, []).append(str(n["node_id"]))
            depth_map: dict[str, int] = {root_id: 0}
            bfs = deque([root_id])
            while bfs:
                cur = bfs.popleft()
                for ch in children_adj.get(cur, ()):
                    if ch not in depth_map:
                        depth_map[ch] = depth_map[cur] + 1
                        bfs.append(ch)

            replies = [n for n in c_nodes if not bool(n.get("is_root"))]
            replies.sort(key=lambda n: (n["created_at_utc"], depth_map.get(str(n["node_id"]), 999), str(n["node_id"])))
            early_k_ids = {root_id} | {str(n["node_id"]) for n in replies[:k_horizon]}
            excluded_pairs: set[tuple[str, str]] = set()
            for e in c_edges:
                u_s = str(e.get("source_id") or e.get("src_node_id") or "")
                v_s = str(e.get("target_id") or e.get("dst_node_id") or "")
                if u_s in early_k_ids and v_s in early_k_ids:
                    excluded_pairs.add((u_s, v_s))

            edge_lookup: dict[tuple[str, str], dict[str, Any]] = {}
            for e in c_edges:
                u_s = str(e.get("source_id") or e.get("src_node_id") or "")
                v_s = str(e.get("target_id") or e.get("dst_node_id") or "")
                edge_lookup[(u_s, v_s)] = e
                idx = len(edge_refs)
                edge_refs.append((cid, str(e["edge_id"]), u_s, v_s))
                u_txt = str(by_nid[u_s]["text"]) if u_s in by_nid else root_txt
                v_txt = str(by_nid[v_s]["text"]) if v_s in by_nid else ""
                all_parent_texts.append(u_txt)
                all_reply_texts.append(v_txt)
                all_root_texts.append(root_txt)
                if u_s != root_id:
                    deep_edge_indices.append(idx)

            tree_graphs[cid] = {
                "root_id": root_id,
                "children_adj": children_adj,
                "edge_lookup": edge_lookup,
                "excluded_pairs": excluded_pairs,
                "gold_grade": int(tr["gold_adjudicated_polar_grade"]),
            }

        t_tree0 = time.perf_counter()
        if backend == "baseline_cached" and scorer is None:
            for tr in tree_rows:
                cid = str(tr["cascade_id"]).strip()
                b_row = base_tree_key.get(cid)
                if b_row is None:
                    continue
                tree_gold_norm.append(float(tr["gold_adjudicated_polar_grade"]) / 4.0)
                tree_pred_polar.append(float(b_row["y_polar"]))
            tree_elapsed = 0.0
        else:
            assert active_scorer is not None
            edge_kw: dict[str, Any] = {"batch_size": int(batch_size), "lang": "vi"}
            if backend == "qwen3" or isinstance(active_scorer, Qwen3TargetAwareTeacherScorer) or bool(getattr(active_scorer, "include_root", False)):
                edge_kw["root_texts"] = all_root_texts
            edge_out = active_scorer.score_pairs(all_parent_texts, all_reply_texts, **edge_kw)
            edge_s_arr = [float(x) for x in edge_out["s_uv"]]

            root_s_by_idx: dict[int, float] = {}
            if deep_edge_indices:
                r_kw: dict[str, Any] = {"batch_size": int(batch_size), "lang": "vi"}
                if backend == "qwen3" or isinstance(active_scorer, Qwen3TargetAwareTeacherScorer) or bool(getattr(active_scorer, "include_root", False)):
                    r_kw["root_texts"] = [all_root_texts[i] for i in deep_edge_indices]
                r_out = active_scorer.score_pairs(
                    [all_root_texts[i] for i in deep_edge_indices],
                    [all_reply_texts[i] for i in deep_edge_indices],
                    **r_kw,
                )
                for pos, orig_idx in enumerate(deep_edge_indices):
                    root_s_by_idx[orig_idx] = float(r_out["s_uv"][pos])

            stance_by_cid: dict[str, dict[str, float]] = {}
            root_stance_by_cid: dict[str, dict[str, float]] = {}
            for idx, (cid, eid, u_s, v_s) in enumerate(edge_refs):
                stance_by_cid.setdefault(cid, {})[eid] = edge_s_arr[idx]
                root_stance_by_cid.setdefault(cid, {})[v_s] = root_s_by_idx.get(idx, edge_s_arr[idx])

            for tr in tree_rows:
                cid = str(tr["cascade_id"]).strip()
                g = tree_graphs.get(cid)
                if g is None:
                    continue
                aligned, _ = _compute_root_aligned_stances_and_orientations(
                    root_id=g["root_id"],
                    children_adj=g["children_adj"],
                    edge_lookup=g["edge_lookup"],
                    stance_map=stance_by_cid.get(cid, {}),
                    root_stance_map=root_stance_by_cid.get(cid, {}),
                    excluded_pairs=g["excluded_pairs"],
                )
                yp = _compute_full_tree_polarization(aligned)
                tree_gold_norm.append(float(g["gold_grade"]) / 4.0)
                tree_pred_polar.append(float(yp))
            tree_elapsed = time.perf_counter() - t_tree0

        if len(tree_pred_polar) >= 3:
            gold_grades = [int(round(x * 4.0)) for x in tree_gold_norm]
            pr_t, sr_t, kt_t = _safe_stat_corr(gold_grades, tree_pred_polar)
            order = sorted(range(len(tree_pred_polar)), key=lambda i: tree_pred_polar[i])
            pred_q = [0] * len(tree_pred_polar)
            for rank, orig_i in enumerate(order):
                pred_q[orig_i] = min(4, int(rank * 5 / len(tree_pred_polar)))
            q_kappa = float(cohen_kappa_score(gold_grades, pred_q, labels=[0, 1, 2, 3, 4], weights="quadratic"))
            if math.isnan(q_kappa):
                q_kappa = 0.0
            tree_metrics = {
                "num_trees": len(tree_pred_polar),
                "total_edges_scored": len(edge_refs),
                "deep_edges_scored": len(deep_edge_indices),
                "pearson_r": pr_t,
                "spearman_r": sr_t,
                "kendall_tau_b": kt_t,
                "quadratic_weighted_kappa_quintile": q_kappa,
                "pred_y_polar_min": float(min(tree_pred_polar)),
                "pred_y_polar_max": float(max(tree_pred_polar)),
                "pred_y_polar_mean": float(np.mean(tree_pred_polar)),
                "elapsed_sec": round(tree_elapsed, 3),
            }

    # PPI calibration summary
    has_indep_pair_pool = pair_unlabeled_s is not None and len(pair_unlabeled_s) > 0
    has_indep_tree_pool = (
        has_indep_pair_pool
        and tree_unlabeled_polar is not None
        and len(tree_unlabeled_polar) >= 1
    )
    ppi_report = ppi_evaluate_stance_and_tree_audit(
        pair_gold_s=[_STANCE_TO_NUM[r["gold_stance"]] for r in pair_rows],
        pair_pred_s=pair_pred_s,
        pair_unlabeled_s=pair_unlabeled_s if has_indep_pair_pool else pair_pred_s,
        pair_weights=[float(r["sampling_weight"]) for r in pair_rows],
        tree_gold_polar_norm=tree_gold_norm if len(tree_gold_norm) >= 2 else None,
        tree_pred_polar=tree_pred_polar if len(tree_pred_polar) >= 2 else None,
        tree_unlabeled_polar=(
            tree_unlabeled_polar
            if (has_indep_tree_pool and len(tree_gold_norm) >= 2)
            else (tree_pred_polar if (not has_indep_pair_pool and len(tree_gold_norm) >= 2) else None)
        ),
    )
    if has_indep_pair_pool:
        ppi_report["ppi_independent_unlabeled_pool"] = True
    else:
        for metric_key in ("pair_mean_stance", "pair_support_rate", "pair_oppose_rate", "tree_mean_polarization"):
            entry = ppi_report.get(metric_key)
            if isinstance(entry, dict):
                entry["n_unlabeled"] = 0
                entry["lambda_power"] = 0.0
                entry["ppi_mean"] = float(entry["classical_mean"])
                entry["ppi_se"] = float(entry["classical_se"])
                entry["ppi_ci"] = list(entry["classical_ci"])
                entry["ci_width_ppi"] = float(entry["ci_width_classical"])
                entry["ci_width_reduction_ratio"] = 0.0
                entry["effective_sample_multiplier"] = 1.0
        ppi_report["ppi_independent_unlabeled_pool"] = False
        ppi_report["warning"] = "No independent unlabeled corpus predictions supplied; classical estimators only"

    go_pair_local = pair_metrics["cohen_kappa_unweighted"] >= 0.40 and pair_metrics["parse_ok_rate"] >= 0.80
    go_pair_cloud = pair_metrics["cohen_kappa_unweighted"] >= 0.55 and pair_metrics["parse_ok_rate"] >= 0.90
    go_tree_local = bool(tree_metrics is not None and tree_metrics["spearman_r"] >= 0.35)
    go_tree_cloud = bool(tree_metrics is not None and tree_metrics["spearman_r"] >= 0.45)

    payload = {
        "meta": {
            "backend": backend,
            "model_name": resolved_model or backend,
            "load_in_4bit": bool(load_in_4bit),
            "eval_trees": bool(eval_trees),
        },
        "pair_metrics_140": pair_metrics,
        "tree_metrics_30": tree_metrics,
        "ppi_calibration": ppi_report,
        "go_no_go": {
            "pair_local_pilot_pass": bool(go_pair_local),
            "pair_cloud_full_pass": bool(go_pair_cloud),
            "tree_local_pilot_pass": go_tree_local,
            "tree_cloud_full_pass": go_tree_cloud,
        },
    }

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if active_scorer is not None and scorer is None:
        del active_scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return payload


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate VN Gate 2 Teacher Pilot (140 pairs + 30 trees + PPI).")
    parser.add_argument(
        "--backend",
        choices=("baseline_cached", "qwen3", "vi_supervised", "dual_nli"),
        default="baseline_cached",
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-trees", action="store_true")
    parser.add_argument("--k-horizon", type=int, default=20)
    parser.add_argument("--parquet-dir", type=Path, default=Path("data/processed/vn"))
    parser.add_argument("--tree-audit-csv", type=Path, default=Path("data/interim/human_audit_vn_30_trees.csv"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_vn_teacher_pilot(
        backend=args.backend,
        model_name=args.model_name,
        load_in_4bit=bool(args.load_in_4bit),
        batch_size=args.batch_size,
        eval_trees=bool(args.eval_trees),
        k_horizon=args.k_horizon,
        parquet_dir=args.parquet_dir,
        tree_audit_csv=args.tree_audit_csv,
        output_json=args.output_json,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
