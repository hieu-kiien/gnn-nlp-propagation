"""Package `data/interim/en_debate` into validated `data/processed/en_debate` (zero crawling).

Rebuilds cascades from `data/raw/en_debate_raw.jsonl` (when present) using
`preserve_opaque_deleted_bridges=True` so deleted/removed intermediate parents
with living descendants become explicit neutral context bridge nodes
(`text="[deleted parent — neutral context bridge]"`, `user_id_hash=""`, `is_root=False`)
instead of collapsing grandparent -> grandchild edges. When raw JSONL is absent,
inspects `data/interim/en_debate` directly (including `crawl_ckpt.jsonl` if present)
to insert/normalize neutral bridges or document exact counts.

Produces:
  - `data/processed/en_debate/nodes.parquet`
  - `data/processed/en_debate/edges.parquet`
  - `data/processed/en_debate/topic_splits.json` (70/15/15 topic-disjoint split)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.arctic_shift_en import compute_corpus_two_tier_readiness
from src.data.arctic_shift_vn import (
    build_vn_cascade_from_thread,
    cluster_vn_cascade_topics,
    extract_comments_from_arctic_payload,
)
from src.data.pyg_dataset import compute_canonical_topic_splits, save_topic_splits_json
from src.data.schema import (
    build_edges_table,
    build_nodes_table,
    load_cascade_parquet,
    save_cascade_parquet,
    validate_cascade_contract,
)

DELETED_BRIDGE_TEXT = "[deleted parent \u2014 neutral context bridge]"
_DELETED_PLACEHOLDER_TEXTS: frozenset[str] = frozenset(
    {"[deleted]", "[removed]", "[deleted_bridge]"}
)


def _normalize_comments_payload(raw_comments: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not raw_comments:
        return []
    first = raw_comments[0]
    if "fullname" in first and "text" in first:
        return [dict(c) for c in raw_comments]
    return extract_comments_from_arctic_payload(raw_comments)


def _load_ckpt_relinked_metadata(interim_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    ckpt_path = Path(interim_dir) / "crawl_ckpt.jsonl"
    if not ckpt_path.is_file():
        return {}
    relinked: dict[tuple[str, str], dict[str, Any]] = {}
    with ckpt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            st = line.strip()
            if not st:
                continue
            try:
                rec = json.loads(st)
            except ValueError:
                continue
            jfs = (rec.get("stats") or {}).get("junk_filter_stats") or {}
            for meta in jfs.get("relinked_edge_metadata") or []:
                src = str(meta.get("source_id") or "")
                tgt = str(meta.get("target_id") or "")
                if src and tgt:
                    relinked[(src, tgt)] = dict(meta)
    return relinked


def _rebuild_from_raw_jsonl(
    raw_jsonl_path: Path,
    *,
    allowed_cascade_ids: set[str] | None,
    min_total_replies: int,
    min_depth: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    all_nodes: list[dict[str, Any]] = []
    all_edges: list[dict[str, Any]] = []
    bridge_count = 0
    relinked_count = 0
    seen_cids: set[str] = set()

    with Path(raw_jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            st = line.strip()
            if not st:
                continue
            obj = json.loads(st)
            post = obj.get("post") or {}
            pid = str(post.get("id") or post.get("name") or "").strip()
            if pid.startswith("t3_"):
                pid = pid[3:]
            if not pid:
                continue
            cid = f"en_{pid}"
            if allowed_cascade_ids is not None and cid not in allowed_cascade_ids:
                continue
            if cid in seen_cids:
                continue

            comments = _normalize_comments_payload(obj.get("comments") or [])
            st_out: dict[str, Any] = {}
            built = build_vn_cascade_from_thread(
                post,
                comments,
                lang="en",
                min_comments=min_total_replies,
                min_depth=min_depth,
                min_vi_ratio=0.0,
                junk_mode="contract",
                preserve_opaque_deleted_bridges=True,
                stats_out=st_out,
            )
            if built is None:
                continue
            seen_cids.add(cid)
            nodes, edges, _ = built
            for n in nodes:
                if str(n.get("text") or "").strip() == "[deleted_bridge]":
                    n["text"] = DELETED_BRIDGE_TEXT
                    n["user_id_hash"] = ""
                    n["is_root"] = False
                    bridge_count += 1
            relinked_count += int(st_out.get("relinked_edges", 0))
            all_nodes.extend(nodes)
            all_edges.extend(edges)

    all_nodes = cluster_vn_cascade_topics(all_nodes)
    return all_nodes, all_edges, bridge_count, relinked_count


def _rebuild_from_interim_tables(
    interim_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    nodes_tbl, edges_tbl = load_cascade_parquet(interim_dir, validate=True)
    node_rows = [dict(r) for r in nodes_tbl.to_pylist()]
    edge_rows = [dict(r) for r in edges_tbl.to_pylist()]

    node_by_id: dict[str, dict[str, Any]] = {str(r["node_id"]): r for r in node_rows}
    parent_ids_with_children = {
        str(r["parent_id"]) for r in node_rows if r.get("parent_id") is not None
    }
    bridge_count = 0
    for r in node_rows:
        txt = str(r.get("text") or "").strip().lower()
        if not bool(r.get("is_root")) and txt in _DELETED_PLACEHOLDER_TEXTS:
            if str(r["node_id"]) in parent_ids_with_children:
                r["text"] = DELETED_BRIDGE_TEXT
                r["user_id_hash"] = ""
                r["is_root"] = False
                bridge_count += 1

    ckpt_relinked = _load_ckpt_relinked_metadata(interim_dir)
    relinked_detected = len(ckpt_relinked)
    if ckpt_relinked:
        new_nodes: list[dict[str, Any]] = []
        updated_edges: list[dict[str, Any]] = []
        for edge in edge_rows:
            src_id = str(edge["source_id"])
            tgt_id = str(edge["target_id"])
            meta = ckpt_relinked.get((src_id, tgt_id))
            reasons = [str(x) for x in (meta or {}).get("chain_reasons", ())]
            needs_bridge = meta is not None and (
                bool(meta.get("stance_inversion_risk")) or "deleted_or_removed" in reasons
            )
            if not needs_bridge:
                updated_edges.append(edge)
                continue

            src_node = node_by_id[src_id]
            tgt_node = node_by_id[tgt_id]
            src_dt = src_node["created_at_utc"]
            tgt_dt = tgt_node["created_at_utc"]
            if not isinstance(src_dt, datetime):
                src_dt = datetime.fromisoformat(str(src_dt)).astimezone(timezone.utc)
            if not isinstance(tgt_dt, datetime):
                tgt_dt = datetime.fromisoformat(str(tgt_dt)).astimezone(timezone.utc)
            bridge_dt = max(src_dt, min(tgt_dt, src_dt))
            bridge_fn = f"bridge_{len(new_nodes)}"
            bridge_id = f"{tgt_node['cascade_id']}_{bridge_fn}"
            while bridge_id in node_by_id:
                bridge_fn = f"bridge_{len(new_nodes)}_{bridge_count}"
                bridge_id = f"{tgt_node['cascade_id']}_{bridge_fn}"

            bridge_row = {
                "node_id": bridge_id,
                "cascade_id": tgt_node["cascade_id"],
                "topic_id": tgt_node["topic_id"],
                "parent_id": src_id,
                "is_root": False,
                "text": DELETED_BRIDGE_TEXT,
                "created_at_utc": bridge_dt,
                "lang": tgt_node["lang"],
                "source_dataset": tgt_node["source_dataset"],
                "user_id_hash": "",
                "rumor_label": tgt_node.get("rumor_label"),
            }
            node_by_id[bridge_id] = bridge_row
            new_nodes.append(bridge_row)
            tgt_node["parent_id"] = bridge_id
            bridge_count += 1

            src_fn = src_id[len(f"{tgt_node['cascade_id']}_") :] if src_id.startswith(f"{tgt_node['cascade_id']}_") else src_id
            updated_edges.append(
                {
                    "edge_id": f"{bridge_id}<-{src_fn}",
                    "cascade_id": tgt_node["cascade_id"],
                    "source_id": src_id,
                    "target_id": bridge_id,
                    "created_at_utc": bridge_dt,
                    "time_delay_sec": float(max(0.0, (bridge_dt - src_dt).total_seconds())),
                    "edge_type": edge.get("edge_type") or "reply",
                }
            )
            updated_edges.append(
                {
                    "edge_id": f"{tgt_id}<-{bridge_fn}",
                    "cascade_id": tgt_node["cascade_id"],
                    "source_id": bridge_id,
                    "target_id": tgt_id,
                    "created_at_utc": tgt_dt,
                    "time_delay_sec": float(max(0.0, (tgt_dt - bridge_dt).total_seconds())),
                    "edge_type": edge.get("edge_type") or "reply",
                }
            )
        node_rows.extend(new_nodes)
        edge_rows = updated_edges

    return node_rows, edge_rows, bridge_count, relinked_detected


def prepare_en_debate(
    interim_dir: Path = Path("data/interim/en_debate"),
    output_dir: Path = Path("data/processed/en_debate"),
    *,
    raw_jsonl: Path | None = Path("data/raw/en_debate_raw.jsonl"),
    min_total_replies: int = 25,
    min_depth: int = 3,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Package `en_debate` interim/raw data into validated processed Parquet + splits."""
    interim_path = Path(interim_dir)
    out_path = Path(output_dir)
    raw_path = Path(raw_jsonl) if raw_jsonl is not None else None

    interim_cids: set[str] | None = None
    interim_nodes_path = interim_path / "nodes.parquet"
    interim_edges_path = interim_path / "edges.parquet"
    if interim_nodes_path.is_file() and interim_edges_path.is_file():
        in_nodes_tbl, _ = load_cascade_parquet(interim_path, validate=False)
        cids_col = {str(c) for c in in_nodes_tbl.column("cascade_id").to_pylist() if c}
        if cids_col:
            interim_cids = cids_col

    if raw_path is not None and raw_path.is_file():
        source_mode = "raw_jsonl_with_deleted_bridges"
        all_nodes, all_edges, bridge_count, relinked_count = _rebuild_from_raw_jsonl(
            raw_path,
            allowed_cascade_ids=interim_cids,
            min_total_replies=min_total_replies,
            min_depth=min_depth,
        )
    elif interim_nodes_path.is_file() and interim_edges_path.is_file():
        source_mode = "interim_parquet_direct"
        all_nodes, all_edges, bridge_count, relinked_count = _rebuild_from_interim_tables(interim_path)
    else:
        raise FileNotFoundError(
            f"Neither raw JSONL ({raw_path}) nor interim Parquet ({interim_path}) exists."
        )

    if not all_nodes:
        raise ValueError("No valid cascades produced for en_debate.")

    nodes_tbl = build_nodes_table(all_nodes)
    edges_tbl = build_edges_table(all_edges)
    validate_cascade_contract(nodes_tbl, edges_tbl, raise_on_error=True)
    save_cascade_parquet(nodes_tbl, edges_tbl, output_dir=out_path, validate=True)

    splits = compute_canonical_topic_splits(
        nodes_tbl,
        min_total_replies=min_total_replies,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    assert splits["train"].isdisjoint(splits["val"]), "Train/Val topic overlap detected"
    assert splits["train"].isdisjoint(splits["test"]), "Train/Test topic overlap detected"
    assert splits["val"].isdisjoint(splits["test"]), "Val/Test topic overlap detected"

    splits_path = save_topic_splits_json(
        splits,
        out_path / "topic_splits.json",
        meta={
            "dataset": "en_debate",
            "min_total_replies": int(min_total_replies),
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio),
            "seed": int(seed),
            "source_mode": source_mode,
            "bridge_nodes_inserted": int(bridge_count),
        },
    )

    readiness = compute_corpus_two_tier_readiness(out_path)
    return {
        "dataset": "en_debate",
        "source_mode": source_mode,
        "output_dir": str(out_path),
        "topic_splits_json": str(splits_path),
        "num_cascades": int(readiness["num_cascades"]),
        "num_nodes": int(readiness["num_nodes"]),
        "num_edges": int(readiness["num_edges"]),
        "bridge_nodes_inserted": int(bridge_count),
        "relinked_edges_remaining": int(relinked_count),
        "split_topic_counts": {k: len(v) for k, v in splits.items()},
        "two_tier_readiness": readiness,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package interim en_debate corpus into validated processed Parquet + topic_splits.json (zero crawling)."
    )
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim/en_debate"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/en_debate"))
    parser.add_argument("--raw-jsonl", type=Path, default=Path("data/raw/en_debate_raw.jsonl"))
    parser.add_argument("--no-raw-jsonl", action="store_true", help="Force interim-only packaging without raw JSONL")
    parser.add_argument("--min-total-replies", type=int, default=25)
    parser.add_argument("--min-depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    summary = prepare_en_debate(
        interim_dir=args.interim_dir,
        output_dir=args.output_dir,
        raw_jsonl=None if args.no_raw_jsonl else args.raw_jsonl,
        min_total_replies=args.min_total_replies,
        min_depth=args.min_depth,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
