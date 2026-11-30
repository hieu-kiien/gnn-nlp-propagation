"""Non-destructive V2 Edge Feature Extractor using distilled Student Cross-Encoder v2.

Reads processed cascade data from `--src-dir` (e.g., `data/processed/vn`), preserves
the frozen 768-D node embeddings and `topic_splits.json`, scores all edges with
length-sorted batching + FP16 AMP using `--ce-dir` (applying `neutral_logit_bias` and
`include_root_context` from `dual_head_meta.json`), computes BFS root-aligned
`node_root_stance`, validates schemas, and writes to `--dst-dir` (`data/processed/vn_v2`).
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import load_cascade_parquet
from src.models.sbi_fagat import _ste_parent_sign
from src.nlp.dual_edge_scorer import (
    STANCE_LABELS,
    DualHeadCrossEncoder,
    _cuda_autocast,
    _should_use_fp16_amp,
    encode_cross_encoder_batch,
)
from src.nlp.extract_features import validate_feature_tensors


def _compute_bfs_root_stance(
    edge_rows: Sequence[Mapping[str, Any]],
    root_by_cascade: Mapping[str, str],
    stance_by_eid: Mapping[str, float],
    neutral_eps: float = 0.1,
) -> dict[str, float]:
    """Propagate root-aligned orientation per cascade tree via topological BFS."""
    adj_by_cascade: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for e in edge_rows:
        cid = str(e["cascade_id"])
        adj_by_cascade.setdefault(cid, {}).setdefault(str(e["source_id"]), []).append(
            (str(e["target_id"]), str(e["edge_id"]))
        )

    node_root_stance: dict[str, float] = {}
    for cid, adj in adj_by_cascade.items():
        root_id = root_by_cascade.get(cid)
        if not root_id:
            continue
        node_ori: dict[str, float] = {root_id: 1.0}
        queue: deque[str] = deque([root_id])
        while queue:
            u = queue.popleft()
            p_sign = float(_ste_parent_sign(torch.tensor(node_ori[u], dtype=torch.float32), neutral_eps).item())
            for child_id, eid in adj.get(u, ()):
                if child_id in node_ori:
                    continue
                s_uv = float(stance_by_eid.get(eid, 0.0))
                aligned = max(-1.0, min(1.0, p_sign * s_uv))
                node_ori[child_id] = aligned
                node_root_stance[child_id] = aligned
                queue.append(child_id)
    return node_root_stance


def build_vn_v2_feature_bank(
    src_dir: Path = Path("data/processed/vn"),
    dst_dir: Path = Path("data/processed/vn_v2"),
    ce_dir: Path = Path("checkpoints/dual_ce_vi_v2_3k_mdeberta"),
    *,
    batch_size: int = 64,
    max_length: int = 256,
    scorer_bundle: tuple[Any, Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score all edges in `src_dir` with V2 Cross-Encoder and write cleanly to `dst_dir`."""
    t0 = time.perf_counter()
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("dst_dir must differ from src_dir to prevent overwriting v1 artifacts")

    nodes_tbl, edges_tbl = load_cascade_parquet(src_path, validate=True)
    src_pt = src_path / "nlp_features.pt"
    if not src_pt.is_file():
        raise FileNotFoundError(f"Missing source nlp_features.pt: {src_pt}")
    base_feats = torch.load(src_pt, map_location="cpu", weights_only=False)

    node_rows = nodes_tbl.to_pylist()
    edge_rows = edges_tbl.to_pylist()
    text_by_nid: dict[str, str] = {str(r["node_id"]): str(r.get("text") or "") for r in node_rows}
    root_by_cascade: dict[str, str] = {}
    for r in node_rows:
        cid = str(r["cascade_id"])
        if bool(r.get("is_root")) or cid not in root_by_cascade:
            if bool(r.get("is_root")):
                root_by_cascade[cid] = str(r["node_id"])
            elif cid not in root_by_cascade:
                root_by_cascade[cid] = str(r["node_id"])

    num_edges = len(edge_rows)
    edge_id_to_idx: dict[str, int] = dict(base_feats.get("edge_id_to_idx") or {})
    if len(edge_id_to_idx) != num_edges:
        edge_id_to_idx = {str(r["edge_id"]): idx for idx, r in enumerate(edge_rows)}

    edge_dim = 2
    s_arr = np.zeros((num_edges,), dtype=np.float32)
    h_arr = np.zeros((num_edges,), dtype=np.float32)
    lbl_arr = ["neutral"] * num_edges

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = _should_use_fp16_amp(device)
    owns_model = scorer_bundle is None
    if scorer_bundle is not None:
        model, tok, ce_meta = scorer_bundle
    else:
        model, tok = DualHeadCrossEncoder.load_checkpoint(Path(ce_dir), map_location=device)
        meta_file = Path(ce_dir) / "dual_head_meta.json"
        ce_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    model = model.to(device)
    model.eval()
    include_root = bool(ce_meta.get("include_root_context", True))
    neutral_logit_bias = float(ce_meta.get("neutral_logit_bias", 0.0))
    lang = str(base_feats.get("lang") or "vi")

    # Sort edges by combined text length for minimal padding waste during inference
    work_items: list[tuple[int, str, str, str, str, int]] = []
    for r in edge_rows:
        eid = str(r["edge_id"])
        idx = int(edge_id_to_idx[eid])
        cid = str(r["cascade_id"])
        r_nid = root_by_cascade.get(cid, str(r["source_id"]))
        root_txt = text_by_nid.get(r_nid, "")
        parent_txt = text_by_nid.get(str(r["source_id"]), "")
        reply_txt = text_by_nid.get(str(r["target_id"]), "")
        approx_len = len(root_txt) + len(parent_txt) + len(reply_txt)
        work_items.append((idx, eid, root_txt, parent_txt, reply_txt, approx_len))
    work_items.sort(key=lambda it: it[5])

    bs = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(work_items), bs):
            chunk = work_items[start : start + bs]
            roots = [it[2] for it in chunk] if include_root else None
            parents = [it[3] for it in chunk]
            replies = [it[4] for it in chunk]
            enc = encode_cross_encoder_batch(
                parents,
                replies,
                tokenizer=tok,
                root_texts=roots,
                include_root_context=include_root,
                lang=lang,
                max_length=int(max_length),
                encoder=getattr(model, "encoder", None),
            )
            inp = {k: v.to(device) for k, v in enc.items()}
            with _cuda_autocast(enabled=use_amp):
                out = model(**inp)
            logits = out["stance_logits"].float()
            if abs(neutral_logit_bias) > 1e-9:
                logits = logits.clone()
                logits[:, 1] = logits[:, 1] + neutral_logit_bias
            probs = torch.softmax(logits, dim=-1)
            s_vec = (probs[:, 0] - probs[:, 2]).clamp(-1.0, 1.0).cpu().numpy()
            h_vec = out["h_uv"].float().clamp(0.0, 1.0).cpu().numpy()
            pred_ids = probs.argmax(dim=-1).cpu().tolist()
            for j, it in enumerate(chunk):
                idx = it[0]
                s_arr[idx] = float(s_vec[j])
                h_arr[idx] = float(h_vec[j])
                lbl_arr[idx] = STANCE_LABELS[int(pred_ids[j])]

    edge_attr = torch.stack(
        [torch.from_numpy(s_arr), torch.from_numpy(h_arr)],
        dim=-1,
    ).to(dtype=torch.float32)

    edge_stance: dict[str, float] = {}
    edge_hostility: dict[str, float] = {}
    edge_pred_label: dict[str, str] = {}
    edge_oppose_flag: dict[str, bool] = {}
    for eid, idx in edge_id_to_idx.items():
        edge_stance[eid] = float(s_arr[idx])
        edge_hostility[eid] = float(h_arr[idx])
        plbl = lbl_arr[idx]
        edge_pred_label[eid] = plbl
        edge_oppose_flag[eid] = plbl == "oppose"

    node_root_stance = _compute_bfs_root_stance(edge_rows, root_by_cascade, edge_stance)

    payload: dict[str, Any] = {
        "dataset": f"{base_feats.get('dataset', src_path.name)}_v2",
        "lang": lang,
        "edge_dim": edge_dim,
        "k_horizon_metadata": int(base_feats.get("k_horizon_metadata", 20)),
        "min_total_replies_extracted": int(base_feats.get("min_total_replies_extracted", 25)),
        "node_backbone": base_feats.get("node_backbone", "uitnlp/visobert"),
        "node_pooling": base_feats.get("node_pooling", "ancestor_span_pool"),
        "node_embeddings": base_feats["node_embeddings"],
        "node_id_to_idx": dict(base_feats["node_id_to_idx"]),
        "edge_attr": edge_attr,
        "teacher_edge_attr": edge_attr.clone(),
        "edge_id_to_idx": edge_id_to_idx,
        "edge_stance": edge_stance,
        "teacher_edge_stance": dict(edge_stance),
        "edge_hostility": edge_hostility,
        "teacher_edge_hostility": dict(edge_hostility),
        "edge_oppose_flag": edge_oppose_flag,
        "teacher_edge_oppose_flag": dict(edge_oppose_flag),
        "edge_pred_label": edge_pred_label,
        "teacher_edge_pred_label": dict(edge_pred_label),
        "node_root_stance": node_root_stance,
        "teacher_node_root_stance": dict(node_root_stance),
        "v2_ce_checkpoint": str(ce_dir),
        "neutral_logit_bias": neutral_logit_bias,
        "label_provenance": {
            "edge_source": "student_v2_frontier_distilled",
            "teacher_distill_ckpt": str(ce_dir),
            "include_root_context": include_root,
            "neutral_logit_bias": neutral_logit_bias,
        },
    }
    for opt_key in ("node_embedding_valid_mask", "eligible_edge_mask", "node_features_770", "eligible_cascade_ids"):
        if opt_key in base_feats:
            payload[opt_key] = base_feats[opt_key]

    validate_feature_tensors(payload)

    dst_path.mkdir(parents=True, exist_ok=True)
    for fname in ("nodes.parquet", "edges.parquet", "topic_splits.json"):
        src_f = src_path / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst_path / fname)
    torch.save(payload, dst_path / "nlp_features.pt")

    if owns_model:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stance_counts = {lbl: int(sum(1 for x in lbl_arr if x == lbl)) for lbl in STANCE_LABELS}
    summary = {
        "src_dir": str(src_path),
        "dst_dir": str(dst_path),
        "ce_dir": str(ce_dir),
        "num_edges": num_edges,
        "stance_counts": stance_counts,
        "mean_hostility": float(h_arr.mean()) if num_edges > 0 else 0.0,
        "mean_abs_stance": float(np.abs(s_arr).mean()) if num_edges > 0 else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Build non-destructive V2 nlp_features.pt bank.")
    parser.add_argument("--src-dir", type=Path, default=Path("data/processed/vn"))
    parser.add_argument("--dst-dir", type=Path, default=Path("data/processed/vn_v2"))
    parser.add_argument("--ce-dir", type=Path, default=Path("checkpoints/dual_ce_vi_v2_3k_mdeberta"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    summary = build_vn_v2_feature_bank(
        src_dir=args.src_dir,
        dst_dir=args.dst_dir,
        ce_dir=args.ce_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
