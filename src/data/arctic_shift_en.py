"""English recurring-user Reddit debate corpus crawler & Two-Tier readiness diagnostics.

Reuses `src.data.arctic_shift_vn.crawl_arctic_shift_discussions` with `lang="en"` and
`min_vi_ratio=0.0` across multi-thread debate subreddits (`changemyview`,
`PoliticalDiscussion`, `unpopularopinion`, `AskPolitics`), saving both validated
Parquet tables and raw unpruned JSONL threads for Path Contraction evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from src.data.arctic_shift_vn import (
    compare_prune_vs_contract_on_threads,
    crawl_arctic_shift_discussions,
)
from src.data.schema import load_cascade_parquet

DEFAULT_EN_DEBATE_SUBREDDITS: tuple[str, ...] = (
    "changemyview",
    "PoliticalDiscussion",
    "unpopularopinion",
    "AskPolitics",
)


def compute_corpus_two_tier_readiness(parquet_dir: Path) -> dict[str, Any]:
    """Measure Tier 1 + Tier 2 recurring-user interaction density on a Parquet corpus."""
    nodes_tbl, edges_tbl = load_cascade_parquet(Path(parquet_dir), validate=False)
    node_rows = nodes_tbl.to_pylist()
    edge_rows = edges_tbl.to_pylist()

    node_author: dict[str, str] = {}
    author_cascades: dict[str, set[str]] = defaultdict(set)
    author_node_counts: dict[str, int] = defaultdict(int)
    cascades: set[str] = set()
    timestamps: list[Any] = []
    valid_author_nodes = 0

    for row in node_rows:
        nid = str(row["node_id"])
        cid = str(row["cascade_id"])
        cascades.add(cid)
        ts = row.get("created_at_utc")
        if ts is not None:
            timestamps.append(ts)
        raw_u = row.get("user_id_hash")
        u = str(raw_u).strip() if raw_u is not None else ""
        if u and u.lower() not in {"none", "nan", "[deleted]", "[removed]"}:
            node_author[nid] = u
            author_cascades[u].add(cid)
            author_node_counts[u] += 1
            valid_author_nodes += 1

    multi_users = [u for u, cset in author_cascades.items() if len(cset) >= 2]
    multi_user_nodes = sum(author_node_counts[u] for u in multi_users)

    directed_pairs: set[tuple[str, str]] = set()
    total_valid_user_edges = 0
    for edge in edge_rows:
        src_n = str(edge["source_id"])
        dst_n = str(edge["target_id"])
        u_auth = node_author.get(src_n)
        v_auth = node_author.get(dst_n)
        if u_auth and v_auth and u_auth != v_auth:
            total_valid_user_edges += 1
            directed_pairs.add((v_auth, u_auth))

    n_unique = len(author_cascades)
    return {
        "parquet_dir": str(parquet_dir),
        "num_cascades": len(cascades),
        "num_nodes": len(node_rows),
        "num_edges": len(edge_rows),
        "num_valid_author_nodes": valid_author_nodes,
        "num_unique_authors": n_unique,
        "multi_thread_users": len(multi_users),
        "multi_thread_user_ratio": (float(len(multi_users)) / float(n_unique)) if n_unique > 0 else 0.0,
        "multi_thread_nodes_share": (
            float(multi_user_nodes) / float(valid_author_nodes) if valid_author_nodes > 0 else 0.0
        ),
        "num_valid_user_interaction_edges": total_valid_user_edges,
        "num_directed_user_pairs": len(directed_pairs),
        "date_min_utc": min(timestamps).isoformat() if timestamps else None,
        "date_max_utc": max(timestamps).isoformat() if timestamps else None,
    }


def crawl_en_debate_discussions(
    output_dir: Path = Path("data/interim/en_debate"),
    *,
    subreddits: Sequence[str] = DEFAULT_EN_DEBATE_SUBREDDITS,
    target_count: int = 300,
    min_comments: int = 25,
    min_depth: int = 3,
    junk_mode: str = "contract",
    initial_before: str | int = "7d",
    max_pages_per_sub: int = 200,
    checkpoint_jsonl: Path | None = None,
    raw_threads_jsonl: Path | None = Path("data/raw/en_debate_raw.jsonl"),
    allow_partial: bool = True,
) -> tuple[Path, Path]:
    """Crawl English recurring-user Reddit debates via Arctic Shift without language filtering."""
    ckpt = checkpoint_jsonl or (Path(output_dir) / "crawl_ckpt.jsonl")
    return crawl_arctic_shift_discussions(
        output_dir=output_dir,
        subreddits=subreddits,
        target_count=target_count,
        min_comments=min_comments,
        min_depth=min_depth,
        min_vi_ratio=0.0,
        lang="en",
        junk_mode=junk_mode,  # type: ignore[arg-type]
        initial_before=initial_before,
        max_pages_per_sub=max_pages_per_sub,
        checkpoint_jsonl=ckpt,
        raw_threads_jsonl=raw_threads_jsonl,
        allow_partial=allow_partial,
    )


def evaluate_raw_jsonl_contraction(
    raw_jsonl_path: Path,
    *,
    lang: str = "vi",
    min_comments: int = 25,
    min_depth: int = 3,
    min_vi_ratio: float = 0.65,
    k_horizon: int = 20,
    max_threads: int | None = None,
) -> dict[str, Any]:
    """Run `compare_prune_vs_contract_on_threads` over real saved raw JSONL Reddit threads."""
    path = Path(raw_jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw threads JSONL not found: {path}")

    threads: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            st = line.strip()
            if not st:
                continue
            threads.append(json.loads(st))
            if max_threads is not None and len(threads) >= int(max_threads):
                break

    if lang != "vi":
        # Temporarily reuse compare_prune_vs_contract with min_vi_ratio=0.0 on EN threads;
        # `build_vn_cascade_from_thread` skips vi check automatically when min_vi_ratio=0.0.
        eff_ratio = 0.0
    else:
        eff_ratio = float(min_vi_ratio)

    report = compare_prune_vs_contract_on_threads(
        threads,
        min_comments=min_comments,
        min_depth=min_depth,
        min_vi_ratio=eff_ratio,
        k_horizon=k_horizon,
    )
    report["raw_jsonl_path"] = str(path)
    report["lang"] = lang
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Crawl EN recurring-user debate threads & audit Two-Tier readiness.")
    parser.add_argument("--subreddits", nargs="+", default=list(DEFAULT_EN_DEBATE_SUBREDDITS))
    parser.add_argument("--target-count", type=int, default=300)
    parser.add_argument("--min-comments", type=int, default=25)
    parser.add_argument("--min-depth", type=int, default=3)
    parser.add_argument("--junk-mode", choices=["prune", "contract"], default="contract")
    parser.add_argument("--before", type=str, default="7d")
    parser.add_argument("--max-pages-per-sub", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim/en_debate"))
    parser.add_argument("--checkpoint-jsonl", type=Path, default=None)
    parser.add_argument("--raw-threads-jsonl", type=Path, default=Path("data/raw/en_debate_raw.jsonl"))
    parser.add_argument("--readiness-json", type=Path, default=None)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    if not args.audit_only:
        crawl_en_debate_discussions(
            output_dir=args.output_dir,
            subreddits=args.subreddits,
            target_count=args.target_count,
            min_comments=args.min_comments,
            min_depth=args.min_depth,
            junk_mode=args.junk_mode,
            initial_before=args.before,
            max_pages_per_sub=args.max_pages_per_sub,
            checkpoint_jsonl=args.checkpoint_jsonl,
            raw_threads_jsonl=args.raw_threads_jsonl,
            allow_partial=True,
        )

    readiness = compute_corpus_two_tier_readiness(args.output_dir)
    contraction: dict[str, Any] | None = None
    if args.raw_threads_jsonl is not None and Path(args.raw_threads_jsonl).is_file():
        contraction = evaluate_raw_jsonl_contraction(
            args.raw_threads_jsonl,
            lang="en",
            min_comments=args.min_comments,
            min_depth=args.min_depth,
            min_vi_ratio=0.0,
        )
    summary = {"two_tier_readiness": readiness, "raw_contraction_audit": contraction}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.readiness_json is not None:
        args.readiness_json.parent.mkdir(parents=True, exist_ok=True)
        args.readiness_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
