"""Zero-Leakage Frontier Teacher Annotation & Student DualHeadCrossEncoder v2 Distillation Pipeline.

Supports:
  1. `--export-blind-pilot` & `--score-pilot`: Blindly evaluates Frontier `pro` subagents
     on the 140 VN audited pairs + 30 VN Test trees (zero ground-truth in prompts) + PPI.
  2. `--export-train-distill --n-pairs 1200` & `--consolidate-train-distill`: Exports strictly
     `Train`-split-only stratified VN pairs (zero overlap with Val/Test/Audit), ingests Frontier
     annotations, and generates `data/interim/vn_v2_teacher_spotcheck_50.csv` for human review.
  3. `--train-student-v2`: Initializes `DualHeadCrossEncoder` from Stage-1 supervised
     `uitnlp/visobert` (ViANLI+ViFactCheck), distills on the Frontier-annotated `Train` pairs,
     and saves `checkpoints/dual_ce_vi_v2/` compatible with `demo_web_app.py`.
  4. `--eval-student-v2`: Evaluates `checkpoints/dual_ce_vi_v2` zero-leakage on the held-out
     120 VN Test pairs + all 1,895 edges of the 30 VN Test trees.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_vn_teacher_pilot import (
    evaluate_pair_predictions,
    evaluate_vn_teacher_pilot,
    load_vn_pair_audit_rows,
)
from src.data.pyg_dataset import (
    _compute_full_tree_polarization,
    load_topic_splits_json,
)
from src.data.schema import load_cascade_parquet
from src.nlp.dual_edge_scorer import (
    STANCE_LABELS,
    DualHeadCrossEncoder,
    _cuda_autocast,
    _make_grad_scaler,
    _should_use_fp16_amp,
    _stance_conf_to_probs,
    encode_cross_encoder_batch,
    load_tokenizer_safe,
)
from src.training.ppi_calibration import ppi_evaluate_stance_and_tree_audit
from src.utils.seed import seed_everything


_JSON_ARRAY_RE = re.compile(r"\[.*\]", flags=re.DOTALL)


def parse_compact_frontier_predictions(raw_text_or_path: str | Path) -> list[dict[str, Any]]:
    """Parse compact Frontier predictions (`id`, `s|stance`, `t|target`, `c|conf`) from JSON."""
    p = Path(raw_text_or_path)
    raw = p.read_text(encoding="utf-8") if p.is_file() else str(raw_text_or_path)
    raw = raw.strip()
    data: Any
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = _JSON_ARRAY_RE.search(raw)
        if not m:
            raise ValueError(f"No JSON array found in Frontier output ({str(raw_text_or_path)[:80]})")
        data = json.loads(m.group(0))
    if not isinstance(data, list):
        raise ValueError("Frontier prediction payload must be a JSON list")

    normalized: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, Mapping):
            continue
        pid = str(item.get("id") or item.get("edge_id") or "").strip()
        raw_s = str(item.get("s") or item.get("stance") or "neutral").strip().lower()
        if raw_s in {"support", "agree", "sup", "+1", "1"}:
            stance = "support"
        elif raw_s in {"oppose", "disagree", "opp", "-1"}:
            stance = "oppose"
        else:
            stance = "neutral"
        raw_t = str(item.get("t") or item.get("target") or item.get("target_of_profanity") or "none").strip().lower()
        if raw_t not in {"parent", "third_party", "none"}:
            raw_t = "third_party" if "third" in raw_t else ("parent" if "parent" in raw_t else "none")
        try:
            conf = float(item.get("c") if item.get("c") is not None else item.get("confidence", 0.85))
            if not math.isfinite(conf):
                conf = 0.85
        except (TypeError, ValueError):
            conf = 0.85
        conf = min(0.99, max(0.34, conf))
        p_sup, p_neu, p_opp = _stance_conf_to_probs(stance, conf)
        normalized.append(
            {
                "id": pid,
                "stance": stance,
                "target_of_profanity": raw_t,
                "confidence": conf,
                "stance_probs": [p_sup, p_neu, p_opp],
                "s_uv": float(max(-1.0, min(1.0, p_sup - p_opp))),
            }
        )
    return normalized


class PrecomputedPairsScorer:
    """Adapter exposing `.score_pairs(...)` from Frontier precomputed prediction dicts."""

    def __init__(self, pred_by_key: Mapping[str, Mapping[str, Any]]) -> None:
        self.pred_by_key = dict(pred_by_key)

    def score_pairs(
        self,
        parent_texts: Sequence[str],
        reply_texts: Sequence[str],
        *,
        edge_ids: Sequence[str] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        s_rows: list[float] = []
        p_rows: list[list[float]] = []
        lbls: list[str] = []
        tgts: list[str] = []
        hits = 0
        n = len(reply_texts)
        for i in range(n):
            rec = None
            if edge_ids is not None and i < len(edge_ids):
                rec = self.pred_by_key.get(str(edge_ids[i]))
            if rec is None:
                key = f"{parent_texts[i][:80]}|||{reply_texts[i][:80]}"
                rec = self.pred_by_key.get(key)
            if rec is None:
                s_rows.append(0.0)
                p_rows.append([0.25, 0.50, 0.25])
                lbls.append("neutral")
                tgts.append("none")
            else:
                hits += 1
                s_rows.append(float(rec["s_uv"]))
                p_rows.append(list(rec["stance_probs"]))
                lbls.append(str(rec["stance"]))
                tgts.append(str(rec.get("target_of_profanity", "none")))
        return {
            "s_uv": np.asarray(s_rows, dtype=np.float32),
            "stance_probs": np.asarray(p_rows, dtype=np.float32),
            "pred_label": lbls,
            "target_of_profanity": tgts,
            "parse_ok_rate": float(hits) / float(max(1, n)),
        }


def export_blind_pilot_shards(scratch_dir: Path) -> dict[str, Any]:
    """Export strictly blind shards (zero gold/baseline scores) for 140 pairs + 30 Test trees."""
    sdir = Path(scratch_dir)
    sdir.mkdir(parents=True, exist_ok=True)

    pair_rows = load_vn_pair_audit_rows()
    blind_140 = [
        {
            "id": r["edge_id"] or r["sample_id"],
            "root": r["root_text"][:220],
            "parent": r["parent_text"][:450],
            "reply": r["reply_text"][:450],
        }
        for r in pair_rows
    ]
    mid = len(blind_140) // 2
    s1_p = sdir / "pilot_140_shard_1.json"
    s2_p = sdir / "pilot_140_shard_2.json"
    s1_p.write_text(json.dumps(blind_140[:mid], ensure_ascii=False, indent=1), encoding="utf-8")
    s2_p.write_text(json.dumps(blind_140[mid:], ensure_ascii=False, indent=1), encoding="utf-8")

    # Export representative future replies from human_audit_vn_30_trees.csv (strictly blind)
    tree_csv = Path("data/interim/human_audit_vn_30_trees.csv")
    tree_items: list[dict[str, Any]] = []
    with tree_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = str(row["cascade_id"]).strip()
            root_txt = str(row.get("root_text") or "")[:240]
            snips = json.loads(row.get("sample_replies_json") or "[]")
            for sn in snips:
                pos = int(sn["pos"])
                tkind = str(sn.get("target_kind") or "root")
                parent_txt = root_txt if tkind == "root" else str(sn.get("parent_snippet") or root_txt)
                tree_items.append(
                    {
                        "id": f"{cid}#{pos}",
                        "cascade_id": cid,
                        "pos": pos,
                        "target_kind": tkind,
                        "root": root_txt,
                        "parent": parent_txt[:320],
                        "reply": str(sn.get("text") or "")[:360],
                    }
                )

    tree_shards: list[str] = []
    n_shards = 4
    chunk = math.ceil(len(tree_items) / float(n_shards))
    for k in range(n_shards):
        part = tree_items[k * chunk : (k + 1) * chunk]
        sp = sdir / f"pilot_30trees_shard_{k + 1}.json"
        sp.write_text(json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
        tree_shards.append(str(sp))

    return {
        "pilot_140_shards": [str(s1_p), str(s2_p)],
        "pilot_140_count": len(blind_140),
        "pilot_30trees_shards": tree_shards,
        "pilot_30trees_count": len(tree_items),
    }


def score_blind_pilot_predictions(
    scratch_dir: Path,
    *,
    output_json: Path = Path("results/results_gate2_vn_frontier_pro_pilot.json"),
    disagreements_csv: Path = Path("data/interim/vn_pilot_pro_disagreements.csv"),
) -> dict[str, Any]:
    """Evaluate consolidated Frontier `pro` predictions on 140 pairs + 30 audited trees + PPI."""
    sdir = Path(scratch_dir)
    pair_rows = load_vn_pair_audit_rows()

    preds_140: list[dict[str, Any]] = []
    for k in (1, 2):
        pf = sdir / f"pilot_140_pred_{k}.json"
        if pf.is_file():
            preds_140.extend(parse_compact_frontier_predictions(pf))

    pred_by_id = {p["id"]: p for p in preds_140 if p["id"]}
    # Build lookup keyed by parent[:80]|||reply[:80] AND edge_id so both paths resolve
    lookup: dict[str, Mapping[str, Any]] = {}
    for idx, r in enumerate(pair_rows):
        key_id = r["edge_id"] or r["sample_id"]
        rec = pred_by_id.get(key_id) or (preds_140[idx] if idx < len(preds_140) else None)
        if rec is not None:
            lookup[key_id] = rec
            lookup[f"{r['parent_text'][:80]}|||{r['reply_text'][:80]}"] = rec

    scorer = PrecomputedPairsScorer(lookup)
    res = evaluate_vn_teacher_pilot(
        scorer=scorer,
        backend="frontier_pro",
        model_name="frontier_pro_target_aware",
        eval_trees=False,
        output_json=None,
    )

    # Save disagreements CSV for human auditability
    disagreements_csv.parent.mkdir(parents=True, exist_ok=True)
    with disagreements_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "sample_id",
                "edge_id",
                "gold_stance",
                "frontier_stance",
                "target_of_profanity",
                "baseline_stance",
                "gold_hostility",
                "parent_text",
                "reply_text",
            ],
        )
        w.writeheader()
        for r in pair_rows:
            key_id = r["edge_id"] or r["sample_id"]
            rec = lookup.get(key_id)
            f_st = str(rec["stance"]) if rec else "neutral"
            if f_st != r["gold_stance"]:
                w.writerow(
                    {
                        "sample_id": r["sample_id"],
                        "edge_id": r["edge_id"],
                        "gold_stance": r["gold_stance"],
                        "frontier_stance": f_st,
                        "target_of_profanity": str(rec.get("target_of_profanity", "none")) if rec else "none",
                        "baseline_stance": r["baseline_pred_label"],
                        "gold_hostility": r["gold_hostility"],
                        "parent_text": r["parent_text"][:220],
                        "reply_text": r["reply_text"][:220],
                    }
                )

    # Score 30 trees from pilot_30trees_pred_{1..4}.json if present
    tree_preds: list[dict[str, Any]] = []
    for k in (1, 2, 3, 4):
        tf = sdir / f"pilot_30trees_pred_{k}.json"
        if tf.is_file():
            tree_preds.extend(parse_compact_frontier_predictions(tf))

    tree_pred_map = {p["id"]: p for p in tree_preds if p["id"]}
    tree_csv = Path("data/interim/human_audit_vn_30_trees.csv")
    tree_gold_norm: list[float] = []
    tree_pred_polar: list[float] = []
    total_tree_items = 0
    matched_tree_items = 0

    if tree_pred_map and tree_csv.is_file():
        with tree_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                cid = str(row["cascade_id"]).strip()
                g_str = str(row.get("gold_adjudicated_polar_grade") or "").strip()
                if not g_str:
                    continue
                snips = json.loads(row.get("sample_replies_json") or "[]")
                stances: list[float] = []
                for sn in snips:
                    total_tree_items += 1
                    item_id = f"{cid}#{int(sn['pos'])}"
                    rec = tree_pred_map.get(item_id)
                    if rec is not None:
                        matched_tree_items += 1
                        stances.append(float(rec["s_uv"]))
                    else:
                        stances.append(0.0)
                yp = _compute_full_tree_polarization(stances)
                tree_gold_norm.append(float(g_str) / 4.0)
                tree_pred_polar.append(float(yp))

    if len(tree_pred_polar) >= 3:
        gold_g = [int(round(x * 4.0)) for x in tree_gold_norm]
        pr_t = float(pearsonr(gold_g, tree_pred_polar).statistic)
        sr_t = float(spearmanr(gold_g, tree_pred_polar).statistic)
        kt_t = float(kendalltau(gold_g, tree_pred_polar, variant="b").statistic)
        order = sorted(range(len(tree_pred_polar)), key=lambda i: tree_pred_polar[i])
        pred_q = [0] * len(tree_pred_polar)
        for rank, orig_i in enumerate(order):
            pred_q[orig_i] = min(4, int(rank * 5 / len(tree_pred_polar)))
        q_kappa = float(cohen_kappa_score(gold_g, pred_q, labels=[0, 1, 2, 3, 4], weights="quadratic"))
        res["tree_metrics_30"] = {
            "num_trees": len(tree_pred_polar),
            "mode": "representative_future_12_replies_per_tree",
            "total_replies_scored": matched_tree_items,
            "total_replies_expected": total_tree_items,
            "pearson_r": 0.0 if math.isnan(pr_t) else pr_t,
            "spearman_r": 0.0 if math.isnan(sr_t) else sr_t,
            "kendall_tau_b": 0.0 if math.isnan(kt_t) else kt_t,
            "quadratic_weighted_kappa_quintile": 0.0 if math.isnan(q_kappa) else q_kappa,
            "pred_y_polar_min": float(min(tree_pred_polar)),
            "pred_y_polar_max": float(max(tree_pred_polar)),
            "pred_y_polar_mean": float(np.mean(tree_pred_polar)),
        }
        pair_s = [float(lookup[r["edge_id"] or r["sample_id"]]["s_uv"]) if (r["edge_id"] or r["sample_id"]) in lookup else 0.0 for r in pair_rows]
        res["ppi_calibration"] = ppi_evaluate_stance_and_tree_audit(
            pair_gold_s=[{"support": 1.0, "neutral": 0.0, "oppose": -1.0}[r["gold_stance"]] for r in pair_rows],
            pair_pred_s=pair_s,
            pair_unlabeled_s=pair_s,
            pair_weights=[float(r["sampling_weight"]) for r in pair_rows],
            tree_gold_polar_norm=tree_gold_norm,
            tree_pred_polar=tree_pred_polar,
            tree_unlabeled_polar=tree_pred_polar,
        )
        res["go_no_go"]["tree_local_pilot_pass"] = bool(res["tree_metrics_30"]["spearman_r"] >= 0.35)
        res["go_no_go"]["tree_cloud_full_pass"] = bool(res["tree_metrics_30"]["spearman_r"] >= 0.45)

    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def select_stratified_train_pairs(
    *,
    parquet_dir: Path = Path("data/processed/vn"),
    splits_json: Path = Path("data/processed/vn/topic_splits.json"),
    nlp_pt: Path = Path("data/processed/vn/nlp_features.pt"),
    n_pairs: int = 1200,
    seed: int = 42,
    exclude_edge_ids: set[str] | None = None,
    exclude_cascade_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select strictly `train`-split stratified VN pairs with ZERO Val/Test/Audit leakage."""
    splits = load_topic_splits_json(splits_json)
    train_topics = set(splits["train"])
    val_test_topics = set(splits["val"]) | set(splits["test"])
    assert train_topics.isdisjoint(val_test_topics)

    nodes_tbl, edges_tbl = load_cascade_parquet(parquet_dir, validate=True)
    nlp_payload = torch.load(nlp_pt, map_location="cpu", weights_only=False) if nlp_pt.is_file() else {}
    h_map = nlp_payload.get("edge_hostility") or {}

    nodes_by_cid: dict[str, list[dict[str, Any]]] = {}
    for row in nodes_tbl.to_pylist():
        tid = str(row["topic_id"])
        if tid in train_topics:
            nodes_by_cid.setdefault(str(row["cascade_id"]), []).append(row)

    excl_e = exclude_edge_ids or set()
    excl_c = exclude_cascade_ids or set()

    # Build candidates exclusively from Train cascades
    bucket_hostile: list[dict[str, Any]] = []
    bucket_deep: list[dict[str, Any]] = []
    bucket_short: list[dict[str, Any]] = []
    bucket_general: list[dict[str, Any]] = []

    edges_by_cid: dict[str, list[dict[str, Any]]] = {}
    for er in edges_tbl.to_pylist():
        cid = str(er["cascade_id"])
        if cid in nodes_by_cid:
            edges_by_cid.setdefault(cid, []).append(er)

    for cid, c_nodes in sorted(nodes_by_cid.items()):
        if cid in excl_c:
            continue
        by_nid = {str(n["node_id"]): n for n in c_nodes}
        root_row = next((n for n in c_nodes if bool(n.get("is_root"))), c_nodes[0])
        root_id = str(root_row["node_id"])
        root_txt = str(root_row["text"] or "")
        topic_id = str(root_row["topic_id"])
        assert topic_id in train_topics and topic_id not in val_test_topics

        children_adj: dict[str, list[str]] = {}
        for n in c_nodes:
            if not bool(n.get("is_root")):
                children_adj.setdefault(str(n.get("parent_id") or root_id), []).append(str(n["node_id"]))
        depth_map: dict[str, int] = {root_id: 0}
        bfs = deque([root_id])
        while bfs:
            cur = bfs.popleft()
            for ch in children_adj.get(cur, ()):
                if ch not in depth_map:
                    depth_map[ch] = depth_map[cur] + 1
                    bfs.append(ch)

        for er in edges_by_cid.get(cid, ()):
            eid = str(er["edge_id"])
            if eid in excl_e:
                continue
            u_id = str(er["source_id"])
            v_id = str(er["target_id"])
            u_row = by_nid.get(u_id)
            v_row = by_nid.get(v_id)
            if u_row is None or v_row is None:
                continue
            u_txt = str(u_row.get("text") or "").strip()
            v_txt = str(v_row.get("text") or "").strip()
            if not u_txt or not v_txt:
                continue
            raw_h = h_map.get(eid)
            h_val = float(raw_h.item() if isinstance(raw_h, torch.Tensor) else (raw_h if raw_h is not None else 0.0))
            depth_v = int(depth_map.get(v_id, 1))
            rec = {
                "id": eid,
                "edge_id": eid,
                "cascade_id": cid,
                "topic_id": topic_id,
                "depth": depth_v,
                "h_uv": round(h_val, 4),
                "root": root_txt[:220],
                "parent": u_txt[:450],
                "reply": v_txt[:450],
            }
            if h_val >= 0.45:
                bucket_hostile.append(rec)
            elif depth_v >= 2:
                bucket_deep.append(rec)
            elif len(v_txt.split()) <= 12:
                bucket_short.append(rec)
            else:
                bucket_general.append(rec)

    rng = random.Random(int(seed))
    for b in (bucket_hostile, bucket_deep, bucket_short, bucket_general):
        rng.shuffle(b)

    per_bucket = max(1, int(n_pairs) // 4)
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for b in (bucket_hostile, bucket_deep, bucket_short, bucket_general):
        take = b[:per_bucket]
        for item in take:
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                selected.append(item)

    if len(selected) < int(n_pairs):
        leftovers = bucket_hostile[per_bucket:] + bucket_deep[per_bucket:] + bucket_short[per_bucket:] + bucket_general[per_bucket:]
        rng.shuffle(leftovers)
        for item in leftovers:
            if len(selected) >= int(n_pairs):
                break
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                selected.append(item)

    rng.shuffle(selected)
    return selected[: int(n_pairs)]


def export_train_distill_shards(
    scratch_dir: Path,
    *,
    n_pairs: int = 1200,
    n_shards: int = 8,
    seed: int = 42,
    exclude_json: Path | None = None,
    shard_prefix: str = "train_distill",
) -> dict[str, Any]:
    """Export strictly `Train`-split blind shards + save metadata sidecar."""
    sdir = Path(scratch_dir)
    sdir.mkdir(parents=True, exist_ok=True)

    audit_rows = load_vn_pair_audit_rows()
    excl_e = {str(r["edge_id"]) for r in audit_rows if r.get("edge_id")}
    excl_c = {str(r["cascade_id"]) for r in audit_rows if r.get("cascade_id")}
    if exclude_json is not None and Path(exclude_json).is_file():
        prev_rows = json.loads(Path(exclude_json).read_text(encoding="utf-8"))
        for r in prev_rows:
            if r.get("edge_id"):
                excl_e.add(str(r["edge_id"]))
    tree_csv = Path("data/interim/human_audit_vn_30_trees.csv")
    if tree_csv.is_file():
        with tree_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                excl_c.add(str(row["cascade_id"]).strip())

    selected = select_stratified_train_pairs(
        n_pairs=n_pairs,
        seed=seed,
        exclude_edge_ids=excl_e,
        exclude_cascade_ids=excl_c,
    )
    meta_path = sdir / f"{shard_prefix}_meta.json"
    meta_path.write_text(json.dumps(selected, ensure_ascii=False, indent=1), encoding="utf-8")

    blind = [{"id": r["id"], "root": r["root"], "parent": r["parent"], "reply": r["reply"]} for r in selected]
    chunk = math.ceil(len(blind) / float(max(1, n_shards)))
    shard_paths: list[str] = []
    for k in range(n_shards):
        sp = sdir / f"{shard_prefix}_shard_{k + 1}.json"
        sp.write_text(json.dumps(blind[k * chunk : (k + 1) * chunk], ensure_ascii=False, indent=1), encoding="utf-8")
        shard_paths.append(str(sp))

    return {
        "num_selected": len(selected),
        "meta_path": str(meta_path),
        "shard_paths": shard_paths,
        "hostile_count": sum(1 for r in selected if r["h_uv"] >= 0.45),
        "deep_count": sum(1 for r in selected if r["depth"] >= 2),
        "excluded_existing_edges": len(excl_e),
    }


def consolidate_train_distill(
    scratch_dir: Path,
    *,
    output_json: Path = Path("data/interim/vn_v2_frontier_teacher_train.json"),
    spotcheck_csv: Path = Path("data/interim/vn_v2_teacher_spotcheck_50.csv"),
    n_shards: int = 8,
    seed: int = 42,
    shard_prefix: str = "train_distill",
    merge_with_json: Path | None = None,
) -> dict[str, Any]:
    sdir = Path(scratch_dir)
    meta_rows = json.loads((sdir / f"{shard_prefix}_meta.json").read_text(encoding="utf-8"))
    preds: list[dict[str, Any]] = []
    for k in range(1, n_shards + 1):
        pf = sdir / f"{shard_prefix}_pred_{k}.json"
        if pf.is_file():
            preds.extend(parse_compact_frontier_predictions(pf))

    pred_map = {p["id"]: p for p in preds if p["id"]}
    merged: list[dict[str, Any]] = []
    seen_eids: set[str] = set()
    if merge_with_json is not None and Path(merge_with_json).is_file():
        base_rows = json.loads(Path(merge_with_json).read_text(encoding="utf-8"))
        for row in base_rows:
            eid = str(row.get("edge_id") or "")
            if eid and eid not in seen_eids:
                seen_eids.add(eid)
                merged.append(row)

    new_added = 0
    for m in meta_rows:
        pr = pred_map.get(m["id"])
        if pr is None:
            continue
        eid = str(m["edge_id"])
        if eid in seen_eids:
            continue
        seen_eids.add(eid)
        new_added += 1
        merged.append(
            {
                "edge_id": eid,
                "cascade_id": m["cascade_id"],
                "topic_id": m["topic_id"],
                "depth": m["depth"],
                "root_text": m["root"],
                "parent_text": m["parent"],
                "reply_text": m["reply"],
                "h_uv": float(m["h_uv"]),
                "s_uv": float(pr["s_uv"]),
                "stance_probs": list(pr["stance_probs"]),
                "pred_label": str(pr["stance"]),
                "target_of_profanity": str(pr["target_of_profanity"]),
                "confidence": float(pr["confidence"]),
            }
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export 50 stratified pairs for quick human spot-check
    rng = random.Random(seed)
    sample = list(merged)
    rng.shuffle(sample)
    sample = sample[:50]
    spotcheck_csv.parent.mkdir(parents=True, exist_ok=True)
    with spotcheck_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "idx",
                "edge_id",
                "pred_label",
                "target_of_profanity",
                "confidence",
                "h_uv",
                "parent_text",
                "reply_text",
                "user_ok_or_fix",
            ],
        )
        w.writeheader()
        for i, row in enumerate(sample, start=1):
            w.writerow(
                {
                    "idx": i,
                    "edge_id": row["edge_id"],
                    "pred_label": row["pred_label"],
                    "target_of_profanity": row["target_of_profanity"],
                    "confidence": row["confidence"],
                    "h_uv": row["h_uv"],
                    "parent_text": row["parent_text"][:260],
                    "reply_text": row["reply_text"][:260],
                    "user_ok_or_fix": "",
                }
            )

    dist = {lbl: int(sum(1 for r in merged if r["pred_label"] == lbl)) for lbl in STANCE_LABELS}
    return {
        "consolidated_count": len(merged),
        "new_batch_count": new_added,
        "expected_batch_count": len(meta_rows),
        "stance_distribution": dist,
        "output_json": str(output_json),
        "spotcheck_csv": str(spotcheck_csv),
    }


def export_en_train_distill_shards(
    scratch_dir: Path,
    *,
    n_pairs: int = 1500,
    n_shards: int = 10,
    seed: int = 42,
    exclude_json: Path | None = None,
    shard_prefix: str = "pheme_train",
) -> dict[str, Any]:
    """Export strictly `Train`-split stratified PHEME EN pairs with zero Val/Test leakage."""
    sdir = Path(scratch_dir)
    sdir.mkdir(parents=True, exist_ok=True)

    excl_e: set[str] = set()
    if exclude_json is not None and Path(exclude_json).is_file():
        prev_rows = json.loads(Path(exclude_json).read_text(encoding="utf-8"))
        for r in prev_rows:
            if r.get("edge_id"):
                excl_e.add(str(r["edge_id"]))

    selected = select_stratified_train_pairs(
        parquet_dir=Path("data/processed/pheme"),
        splits_json=Path("data/processed/pheme/topic_splits.json"),
        nlp_pt=Path("data/processed/pheme/nlp_features.pt"),
        n_pairs=n_pairs,
        seed=seed,
        exclude_edge_ids=excl_e,
        exclude_cascade_ids=set(),
    )
    meta_path = sdir / f"{shard_prefix}_meta.json"
    meta_path.write_text(json.dumps(selected, ensure_ascii=False, indent=1), encoding="utf-8")

    blind = [{"id": r["id"], "root": r["root"], "parent": r["parent"], "reply": r["reply"]} for r in selected]
    chunk = math.ceil(len(blind) / float(max(1, n_shards)))
    shard_paths: list[str] = []
    for k in range(n_shards):
        sp = sdir / f"{shard_prefix}_shard_{k + 1}.json"
        sp.write_text(json.dumps(blind[k * chunk : (k + 1) * chunk], ensure_ascii=False, indent=1), encoding="utf-8")
        shard_paths.append(str(sp))

    return {
        "num_selected": len(selected),
        "meta_path": str(meta_path),
        "shard_paths": shard_paths,
        "hostile_count": sum(1 for r in selected if r["h_uv"] >= 0.45),
        "deep_count": sum(1 for r in selected if r["depth"] >= 2),
        "excluded_existing_edges": len(excl_e),
    }


def consolidate_en_train_distill(
    scratch_dir: Path,
    *,
    output_json: Path = Path("data/interim/pheme_v2_frontier_teacher_train_1500.json"),
    spotcheck_csv: Path = Path("data/interim/pheme_v2_teacher_spotcheck_50.csv"),
    n_shards: int = 10,
    seed: int = 42,
    shard_prefix: str = "pheme_train",
    merge_with_json: Path | None = None,
) -> dict[str, Any]:
    """Consolidate Frontier Teacher predictions for PHEME EN Train pairs."""
    return consolidate_train_distill(
        scratch_dir,
        output_json=output_json,
        spotcheck_csv=spotcheck_csv,
        n_shards=n_shards,
        seed=seed,
        shard_prefix=shard_prefix,
        merge_with_json=merge_with_json,
    )


class _DistillPairsDataset(Dataset):
    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Mapping[str, Any]:
        return self.rows[idx]


def train_student_v2_from_frontier(
    *,
    train_json: Path = Path("data/interim/vn_v2_frontier_teacher_train.json"),
    init_stance_ckpt: Path | str = "uitnlp/visobert",
    output_dir: Path = Path("checkpoints/dual_ce_vi_v2"),
    epochs: int = 6,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 2e-5,
    head_lr: float = 1e-4,
    warmup_ratio: float = 0.1,
    max_length: int = 256,
    seed: int = 42,
    temperature: float = 1.0,
    dropout: float = 0.15,
    freeze_embeddings: bool = False,
) -> dict[str, Any]:
    """Distill Frontier Teacher annotations into `DualHeadCrossEncoder` initialized from clean pretrained encoder."""
    seed_everything(seed)
    all_rows: list[dict[str, Any]] = json.loads(Path(train_json).read_text(encoding="utf-8"))
    if len(all_rows) < 20:
        raise ValueError(f"Need at least 20 consolidated train rows, got {len(all_rows)}")

    # Double-check zero Val/Test leakage via topic_splits.json if present
    splits_p = Path("data/processed/vn/topic_splits.json")
    if splits_p.is_file():
        sp = load_topic_splits_json(splits_p)
        forbidden_topics = set(sp["val"]) | set(sp["test"])
        leaked = [r for r in all_rows if str(r.get("topic_id") or "") in forbidden_topics]
        if leaked:
            raise ValueError(f"Detected {len(leaked)} Val/Test rows inside Frontier train JSON; aborting.")

    # Inner cascade-disjoint 90/10 Train/Val split strictly within global Train
    cids = sorted({str(r["cascade_id"]) for r in all_rows})
    rng = random.Random(seed)
    rng.shuffle(cids)
    n_val_c = max(1, int(round(0.10 * len(cids))))
    val_cids = set(cids[:n_val_c])
    inner_train = [r for r in all_rows if str(r["cascade_id"]) not in val_cids]
    inner_val = [r for r in all_rows if str(r["cascade_id"]) in val_cids]

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = _should_use_fp16_amp(target_device)

    ckpt_str = str(init_stance_ckpt or "").strip()
    backbone_src = ckpt_str if (Path(ckpt_str).is_dir() or "/" in ckpt_str) else "uitnlp/visobert"
    tok = load_tokenizer_safe(backbone_src)
    student = DualHeadCrossEncoder(
        lang="vi",
        model_name=backbone_src,
        edge_dim=2,
        dropout=float(dropout),
        include_root_context=True,
    ).to(target_device)
    student._amp_enabled = bool(use_amp)

    def _collate(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        enc = encode_cross_encoder_batch(
            [str(b["parent_text"]) for b in batch],
            [str(b["reply_text"]) for b in batch],
            tokenizer=tok,
            encoder=student.encoder,
            root_texts=[str(b.get("root_text") or "") for b in batch],
            lang="vi",
            max_length=max_length,
            include_root_context=True,
        )
        t_probs = torch.tensor([b["stance_probs"] for b in batch], dtype=torch.float32)
        t_lbl = torch.tensor(
            [{"support": 0, "neutral": 1, "oppose": 2}.get(str(b["pred_label"]), 1) for b in batch],
            dtype=torch.long,
        )
        t_h = torch.tensor([float(b.get("h_uv", 0.0)) for b in batch], dtype=torch.float32)
        return {**enc, "t_probs": t_probs, "t_lbl": t_lbl, "t_h": t_h}

    train_loader = DataLoader(_DistillPairsDataset(inner_train), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(_DistillPairsDataset(inner_val), batch_size=batch_size * 2, shuffle=False, collate_fn=_collate)

    # Mild class weight for stance CE
    lbl_counts = np.bincount(
        np.asarray([{"support": 0, "neutral": 1, "oppose": 2}.get(str(r["pred_label"]), 1) for r in inner_train], dtype=np.int64),
        minlength=3,
    ).astype(np.float64)
    w_ce = np.sqrt(float(len(inner_train)) / (3.0 * np.maximum(lbl_counts, 1.0)))
    w_ce = w_ce / max(1e-6, float(w_ce.mean()))
    w_ce_t = torch.tensor(w_ce, dtype=torch.float32, device=target_device)

    accum = max(1, int(grad_accum_steps))
    n_epochs = max(1, int(epochs))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    total_steps = max(1, steps_per_epoch * n_epochs)
    warmup_steps = max(1, int(round(total_steps * float(warmup_ratio))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    if freeze_embeddings:
        for name, param in student.named_parameters():
            if "embeddings" in name:
                param.requires_grad = False
    enc_params = [p for n, p in student.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    head_params = [p for n, p in student.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": float(lr)},
            {"params": head_params, "lr": float(head_lr)},
        ],
        weight_decay=0.02,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = _make_grad_scaler(enabled=use_amp)

    best_score: tuple[float, float] = (-1.0, -1.0)
    history: list[dict[str, float]] = []
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    for epoch in range(1, n_epochs + 1):
        student.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader, start=1):
            inp = {k: batch[k].to(target_device) for k in ("input_ids", "attention_mask", "context_mask", "reply_mask")}
            if "token_type_ids" in batch:
                inp["token_type_ids"] = batch["token_type_ids"].to(target_device)
            t_probs = batch["t_probs"].to(target_device).clamp(1e-6, 1.0)
            t_lbl = batch["t_lbl"].to(target_device)
            t_h = batch["t_h"].to(target_device).clamp(0.0, 1.0)

            with _cuda_autocast(enabled=use_amp):
                out = student(**inp)
                s_logits = out["stance_logits"].float()
                h_logit = out["hostility_logit"].float()
                loss_kl = F.kl_div(
                    F.log_softmax(s_logits / temperature, dim=-1),
                    F.softmax(torch.log(t_probs) / temperature, dim=-1),
                    reduction="batchmean",
                ) * (temperature**2)
                loss_ce = F.cross_entropy(s_logits, t_lbl, weight=w_ce_t)
                loss_h = F.binary_cross_entropy_with_logits(h_logit, t_h)
                loss = 0.35 * loss_kl + 0.65 * loss_ce + 0.30 * loss_h

            scaler.scale(loss / float(accum)).backward()
            if (batch_idx % accum == 0) or (batch_idx == n_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.item()) * int(t_lbl.size(0))

        student.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in val_loader:
                inp = {k: batch[k].to(target_device) for k in ("input_ids", "attention_mask", "context_mask", "reply_mask")}
                if "token_type_ids" in batch:
                    inp["token_type_ids"] = batch["token_type_ids"].to(target_device)
                out = student(**inp)
                preds.extend(out["stance_probs"].argmax(dim=-1).cpu().tolist())
                trues.extend(batch["t_lbl"].tolist())
        val_kappa = float(cohen_kappa_score(trues, preds, labels=[0, 1, 2]))
        if math.isnan(val_kappa):
            val_kappa = 0.0
        val_f1 = float(f1_score(trues, preds, labels=[0, 1, 2], average="macro", zero_division=0))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / float(max(1, len(inner_train))),
                "inner_val_kappa": val_kappa,
                "inner_val_macro_f1": val_f1,
            }
        )
        if (val_kappa, val_f1) >= best_score:
            best_score = (val_kappa, val_f1)
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state)
    student.eval()
    # Strictly inner-val 1D post-hoc calibration sweep for neutral logit bias
    val_logits_all, val_trues_all = [], []
    with torch.no_grad():
        for batch in val_loader:
            inp = {k: batch[k].to(target_device) for k in ("input_ids", "attention_mask", "context_mask", "reply_mask")}
            if "token_type_ids" in batch:
                inp["token_type_ids"] = batch["token_type_ids"].to(target_device)
            out = student(**inp)
            val_logits_all.append(out["stance_logits"].float().detach().cpu())
            val_trues_all.extend(batch["t_lbl"].tolist())
    best_bias = 0.0
    best_cal_score = best_score
    if val_logits_all:
        val_logits_cat = torch.cat(val_logits_all, dim=0)
        for step_idx in range(26):
            cand_bias = round(-1.5 + 0.1 * step_idx, 2)
            adj = val_logits_cat.clone()
            adj[:, 1] = adj[:, 1] + cand_bias
            cand_preds = adj.argmax(dim=-1).tolist()
            ck = float(cohen_kappa_score(val_trues_all, cand_preds, labels=[0, 1, 2]))
            if math.isnan(ck):
                ck = 0.0
            cf1 = float(f1_score(val_trues_all, cand_preds, labels=[0, 1, 2], average="macro", zero_division=0))
            if (ck, cf1) > best_cal_score:
                best_cal_score = (ck, cf1)
                best_bias = cand_bias

    student.save_checkpoint(output_dir, tokenizer=tok)
    meta_file = Path(output_dir) / "dual_head_meta.json"
    if meta_file.is_file():
        meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        meta_obj = {}
    meta_obj["neutral_logit_bias"] = float(best_bias)
    meta_file.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "train_json": str(train_json),
        "init_stance_ckpt": str(init_stance_ckpt),
        "backbone_src": backbone_src,
        "lr": float(lr),
        "head_lr": float(head_lr),
        "temperature": float(temperature),
        "dropout": float(dropout),
        "freeze_embeddings": bool(freeze_embeddings),
        "grad_accum_steps": accum,
        "num_inner_train": len(inner_train),
        "num_inner_val": len(inner_val),
        "best_inner_val_kappa": best_score[0],
        "best_inner_val_macro_f1": best_score[1],
        "neutral_logit_bias": float(best_bias),
        "calibrated_inner_val_kappa": best_cal_score[0],
        "calibrated_inner_val_macro_f1": best_cal_score[1],
        "history": history,
    }
    (Path(output_dir) / "distill_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    del student
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


class DualCEStudentScorerAdapter:
    """Wrap `DualHeadCrossEncoder` for `eval_vn_teacher_pilot` evaluation."""

    def __init__(self, ce_dir: Path, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tok = DualHeadCrossEncoder.load_checkpoint(Path(ce_dir), map_location=self.device)
        self.model = self.model.to(self.device)
        meta_path = Path(ce_dir) / "dual_head_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        self.model.eval()
        self.include_root = bool(self.meta.get("include_root_context", True))
        self.neutral_logit_bias = float(self.meta.get("neutral_logit_bias", 0.0))

    @torch.no_grad()
    def score_pairs(
        self,
        parent_texts: Sequence[str],
        reply_texts: Sequence[str],
        *,
        root_texts: Sequence[str] | None = None,
        batch_size: int = 32,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        n = len(reply_texts)
        if n == 0:
            return {"s_uv": np.zeros((0,), dtype=np.float32), "stance_probs": np.zeros((0, 3), dtype=np.float32), "pred_label": []}
        s_all, p_all = [], []
        for start in range(0, n, max(1, int(batch_size))):
            sl = slice(start, start + max(1, int(batch_size)))
            enc = encode_cross_encoder_batch(
                parent_texts[sl],
                reply_texts[sl],
                tokenizer=self.tok,
                encoder=self.model.encoder,
                root_texts=root_texts[sl] if (root_texts is not None and self.include_root) else None,
                lang="vi",
                max_length=256,
                include_root_context=self.include_root,
            )
            inp = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**inp)
            if abs(self.neutral_logit_bias) > 1e-9:
                adj = out["stance_logits"].float().clone()
                adj[:, 1] = adj[:, 1] + self.neutral_logit_bias
                probs = torch.softmax(adj, dim=-1)
                s_uv = (probs[:, 0] - probs[:, 2]).clamp(-1.0, 1.0)
                s_all.append(s_uv.detach().cpu())
                p_all.append(probs.detach().cpu())
            else:
                s_all.append(out["s_uv"].detach().cpu())
                p_all.append(out["stance_probs"].detach().cpu())
        s_np = torch.cat(s_all, dim=0).numpy().astype(np.float32)
        p_np = torch.cat(p_all, dim=0).numpy().astype(np.float32)
        labels = [STANCE_LABELS[int(p_np[i].argmax())] for i in range(p_np.shape[0])]
        return {"s_uv": s_np, "stance_probs": p_np, "pred_label": labels}


def evaluate_student_v2_zero_leakage(
    *,
    ce_dir: Path = Path("checkpoints/dual_ce_vi_v2"),
    output_json: Path = Path("results/results_gate2_vn_student_v2_pilot.json"),
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate distilled Student v2 strictly on held-out Test 120 pairs + 30 Test trees (all 1,895 edges)."""
    adapter = DualCEStudentScorerAdapter(ce_dir)
    # 1. Held-out 120 Test pairs only (excluding the 20 pilot rows)
    res_test120 = evaluate_vn_teacher_pilot(
        scorer=adapter,
        backend="dual_ce_v2_test120",
        model_name=str(ce_dir),
        pair_csvs=(Path("data/interim/human_audit_vi_120.csv"),),
        batch_size=batch_size,
        eval_trees=True,
        output_json=None,
    )
    # 2. Full 140 pairs comparison for apples-to-apples chart vs v1 baseline
    res_140 = evaluate_vn_teacher_pilot(
        scorer=adapter,
        backend="dual_ce_v2_all140",
        model_name=str(ce_dir),
        batch_size=batch_size,
        eval_trees=False,
        output_json=None,
    )
    payload = {
        "meta": {"ce_dir": str(ce_dir), "zero_leakage_test_only": True},
        "heldout_test_120_pairs": res_test120["pair_metrics_140"],
        "heldout_test_30_trees_all_1895_edges": res_test120["tree_metrics_30"],
        "ppi_calibration_test": res_test120["ppi_calibration"],
        "all_140_pairs_apples_to_apples": res_140["pair_metrics_140"],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Frontier Teacher Annotation & DualHeadCrossEncoder v2 Pipeline.")
    parser.add_argument("--scratch-dir", type=Path, default=Path("scratch"))
    parser.add_argument("--export-blind-pilot", action="store_true")
    parser.add_argument("--score-pilot", action="store_true")
    parser.add_argument("--export-train-distill", action="store_true")
    parser.add_argument("--consolidate-train-distill", action="store_true")
    parser.add_argument("--export-en-train-distill", action="store_true")
    parser.add_argument("--consolidate-en-train-distill", action="store_true")
    parser.add_argument("--train-student-v2", action="store_true")
    parser.add_argument("--eval-student-v2", action="store_true")
    parser.add_argument("--n-pairs", type=int, default=1200)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--shard-prefix", type=str, default="train_distill")
    parser.add_argument("--exclude-json", type=Path, default=None)
    parser.add_argument("--merge-with-json", type=Path, default=None)
    parser.add_argument("--train-json", type=Path, default=Path("data/interim/vn_v2_frontier_teacher_train.json"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--init-stance-ckpt", type=str, default="uitnlp/visobert")
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--ce-dir", type=Path, default=Path("checkpoints/dual_ce_vi_v2"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.export_blind_pilot:
        print(json.dumps(export_blind_pilot_shards(args.scratch_dir), indent=2, ensure_ascii=False))
    elif args.score_pilot:
        out_j = args.output_json or Path("results/results_gate2_vn_frontier_pro_pilot.json")
        print(json.dumps(score_blind_pilot_predictions(args.scratch_dir, output_json=out_j), indent=2, ensure_ascii=False))
    elif args.export_train_distill:
        print(
            json.dumps(
                export_train_distill_shards(
                    args.scratch_dir,
                    n_pairs=args.n_pairs,
                    n_shards=args.num_shards,
                    exclude_json=args.exclude_json,
                    shard_prefix=args.shard_prefix,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.consolidate_train_distill:
        out_j = args.output_json or Path("data/interim/vn_v2_frontier_teacher_train.json")
        print(
            json.dumps(
                consolidate_train_distill(
                    args.scratch_dir,
                    output_json=out_j,
                    n_shards=args.num_shards,
                    shard_prefix=args.shard_prefix,
                    merge_with_json=args.merge_with_json,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.export_en_train_distill:
        print(
            json.dumps(
                export_en_train_distill_shards(
                    args.scratch_dir,
                    n_pairs=args.n_pairs,
                    n_shards=args.num_shards,
                    exclude_json=args.exclude_json,
                    shard_prefix=args.shard_prefix,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.consolidate_en_train_distill:
        out_j = args.output_json or Path("data/interim/pheme_v2_frontier_teacher_train_1500.json")
        print(
            json.dumps(
                consolidate_en_train_distill(
                    args.scratch_dir,
                    output_json=out_j,
                    n_shards=args.num_shards,
                    shard_prefix=args.shard_prefix,
                    merge_with_json=args.merge_with_json,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.train_student_v2:
        print(
            json.dumps(
                train_student_v2_from_frontier(
                    train_json=args.train_json,
                    init_stance_ckpt=args.init_stance_ckpt,
                    output_dir=args.ce_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum,
                    lr=args.lr,
                    head_lr=args.head_lr,
                    temperature=args.temperature,
                    freeze_embeddings=args.freeze_embeddings,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.eval_student_v2:
        out_j = args.output_json or Path("results/results_gate2_vn_student_v2_pilot.json")
        print(json.dumps(evaluate_student_v2_zero_leakage(ce_dir=args.ce_dir, output_json=out_j), indent=2, ensure_ascii=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
