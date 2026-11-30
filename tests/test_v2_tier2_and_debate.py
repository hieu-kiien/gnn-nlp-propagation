"""Unit and integration tests for v2 Tier 2 fixes, k-core polarization, and en_debate packaging."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

from scripts.prepare_en_debate import DELETED_BRIDGE_TEXT, prepare_en_debate
from scripts.run_macro_signed_network import (
    _train_single_seed,
    parse_args,
    run_signed_link_benchmark,
)
from src.data.pyg_dataset import load_topic_splits_json
from src.data.schema import (
    EDGES_ARROW_SCHEMA,
    NODES_ARROW_SCHEMA,
    load_cascade_parquet,
    save_cascade_parquet,
    validate_cascade_contract,
)
from src.data.user_network import (
    _extract_k_core_subgraph,
    compute_macro_signed_network_stats,
    compute_signed_network_stats_from_interactions,
)
from src.models.signed_gnns import CausalTGNLink
from tests.test_macro_signed_network import _write_synthetic_polarized_corpus


def test_causal_tgn_logit_offset_and_stem_dropout() -> None:
    torch.manual_seed(7)
    model = CausalTGNLink(in_dim=20, hidden_dim=16, num_layers=2, dropout=0.0)
    # UserNodeStem sem_proj[0] is Dropout clamped to >= 0.25
    assert isinstance(model.stem.sem_proj[0], torch.nn.Dropout)
    assert model.stem.sem_proj[0].p == pytest.approx(0.25)

    model_hi = CausalTGNLink(in_dim=20, hidden_dim=16, num_layers=2, dropout=0.4)
    assert model_hi.stem.sem_proj[0].p == pytest.approx(0.4)

    assert float(model.logit_offset.item()) == pytest.approx(0.0)
    model.eval()
    x = torch.randn(6, 20)
    mp_ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    mp_ea = torch.tensor([[0.8, 0.1], [-0.8, 0.7], [0.6, 0.2], [-0.7, 0.6]], dtype=torch.float32)
    pairs = torch.tensor([[0, 2], [1, 3]], dtype=torch.long)

    with torch.no_grad():
        h = model.encode(x, mp_ei, mp_ea)
        model.set_pos_weight(1.0)
        assert float(model.logit_offset.item()) == pytest.approx(0.0)
        logits_w1 = model.score_pairs(h, pairs, mp_ei, mp_ea, num_users=6)

        model.set_pos_weight(4.0)
        assert float(model.logit_offset.item()) == pytest.approx(math.log(4.0), abs=1e-6)
        logits_w4 = model.score_pairs(h, pairs, mp_ei, mp_ea, num_users=6)

        expected_shift = float(model.prior_res_scale.item()) * math.log(4.0)
        assert torch.allclose(logits_w4 - logits_w1, torch.full((2,), expected_shift), atol=1e-5)

        # Clamping guard for tiny/non-positive weights
        model.set_pos_weight(0.0)
        assert float(model.logit_offset.item()) == pytest.approx(math.log(1e-4), abs=1e-5)


def test_strict_causal_timestamp_masking_and_reference_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_dir = tmp_path / "causal_ts"
    _write_synthetic_polarized_corpus(ds_dir, emb_dim=16, add_unseen_future_user=True)

    # Build a synthetic dataset dictionary directly with > 40 train edges across strict timestamps
    # so both warmup slices (<16 past edges) and causal slices (>=16 past edges) execute.
    num_users = 8
    n_train = 48
    train_pairs = torch.tensor(
        [[i % 4 for i in range(n_train)], [(i % 4) + 4 for i in range(n_train)]],
        dtype=torch.long,
    )
    train_y = torch.tensor([1.0 if i % 3 == 0 else 0.0 for i in range(n_train)], dtype=torch.float32)
    train_attr = torch.stack(
        [
            torch.where(train_y > 0.5, torch.tensor(-0.85), torch.tensor(0.85)),
            torch.where(train_y > 0.5, torch.tensor(0.75), torch.tensor(0.10)),
        ],
        dim=-1,
    )
    train_ts = torch.arange(n_train, dtype=torch.float64) * 100.0 + 1_700_000_000.0

    val_pairs = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
    val_y = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    val_attr = torch.tensor([[-0.8, 0.7], [0.8, 0.1], [-0.8, 0.7], [0.8, 0.1]], dtype=torch.float32)
    val_ts = torch.arange(4, dtype=torch.float64) * 100.0 + 1_700_010_000.0

    def _pack(p, y, a, t):
        return {
            "pairs": p,
            "y_oppose": y,
            "edge_attr": a,
            "ts": t,
            "both_seen": torch.ones_like(y, dtype=torch.bool),
            "unseen_pair_mask": torch.zeros_like(y, dtype=torch.bool),
            "unseen_pair_transductive": torch.zeros_like(y, dtype=torch.bool),
        }

    dataset = {
        "dataset": "synthetic_causal",
        "in_dim": 20,
        "num_users": num_users,
        "x": torch.randn(num_users, 20),
        "train": _pack(train_pairs, train_y, train_attr, train_ts),
        "val": _pack(val_pairs, val_y, val_attr, val_ts),
        "test": _pack(val_pairs, val_y, val_attr, val_ts + 1000.0),
    }

    recorded_batches: list[dict[str, Any]] = []
    orig_encode = CausalTGNLink.encode
    orig_score = CausalTGNLink.score_pairs

    def _spy_encode(self, x, edge_index, edge_attr=None, *, mp_ts=None):
        if self.training:
            recorded_batches.append(
                {
                    "logit_offset": float(self.logit_offset.item()),
                    "mp_ei": edge_index.detach().cpu(),
                    "mp_ts": mp_ts.detach().cpu() if mp_ts is not None else None,
                }
            )
        return orig_encode(self, x, edge_index, edge_attr, mp_ts=mp_ts)

    def _spy_score(self, h, pairs, mp_edge_index, mp_edge_attr, *, num_users=None):
        if self.training and recorded_batches:
            recorded_batches[-1]["target_pairs"] = pairs.detach().cpu()
        return orig_score(self, h, pairs, mp_edge_index, mp_edge_attr, num_users=num_users)

    monkeypatch.setattr(CausalTGNLink, "encode", _spy_encode)
    monkeypatch.setattr(CausalTGNLink, "score_pairs", _spy_score)

    _train_single_seed(
        "CausalTGN-Link",
        dataset,
        seed=42,
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
        epochs=1,
        lr=1e-3,
        patience=1,
        batch_size=12,
        device=torch.device("cpu"),
    )

    # 48 edges with eff_batch = min(12, 48 // 4) = 12 -> 4 training batches
    assert len(recorded_batches) == 4
    n_pos = float((train_y > 0.5).sum().item())
    n_neg = float((train_y <= 0.5).sum().item())
    expected_pw = min(10.0, max(0.1, n_neg / n_pos))
    assert recorded_batches[0]["logit_offset"] == pytest.approx(math.log(expected_pw), abs=1e-5)

    # Batches 0 and 1 have < 16 past edges -> fallback: exclude target pair keys and ts > batch_max_ts
    # Batches 2 (24 past edges) and 3 (36 past edges) -> strict: ALL mp_ts < batch_min_ts!
    for b_idx_num, rec in enumerate(recorded_batches):
        mp_ts = rec["mp_ts"]
        assert mp_ts is not None
        batch_slice_ts = train_ts[b_idx_num * 12 : (b_idx_num + 1) * 12]
        batch_min = float(batch_slice_ts.min().item())
        batch_max = float(batch_slice_ts.max().item())
        if b_idx_num < 2:
            assert int(mp_ts.numel()) == 0 or float(mp_ts.max().item()) <= batch_max
            # Target pairs must NOT appear in fallback mp_ei
            tgt = set(zip(rec["target_pairs"][0].tolist(), rec["target_pairs"][1].tolist()))
            mp_p = set(zip(rec["mp_ei"][0].tolist(), rec["mp_ei"][1].tolist()))
            assert tgt.isdisjoint(mp_p)
        else:
            assert int(mp_ts.numel()) == b_idx_num * 12
            assert float(mp_ts.max().item()) < batch_min

    # Check CLI & benchmark reference_model defaulting
    assert parse_args([]).reference_model is None
    assert parse_args(["--reference-model", "CausalTGN-Link"]).reference_model == "CausalTGN-Link"

    bench_causal = run_signed_link_benchmark(
        ds_dir,
        models=("BiEdgeGATv2-Link", "SBiFAGAT-Link", "CausalTGN-Link"),
        seeds=[42, 100],
        hidden_dim=16,
        num_layers=1,
        epochs=1,
        patience=1,
        batch_size=16,
    )
    assert bench_causal["reference_model"] == "CausalTGN-Link"

    bench_custom = run_signed_link_benchmark(
        ds_dir,
        models=("BiEdgeGATv2-Link", "SBiFAGAT-Link", "CausalTGN-Link"),
        seeds=[42, 100],
        hidden_dim=16,
        num_layers=1,
        epochs=1,
        patience=1,
        batch_size=16,
        reference_model="SBiFAGAT-Link",
    )
    assert bench_custom["reference_model"] == "SBiFAGAT-Link"


def test_k_core_subgraph_peeling_and_macro_integration(tmp_path: Path) -> None:
    # Build graph with:
    # - 3-core: two polarized K4 cliques {0,1,2,3} (+1) and {4,5,6,7} (+1) + cross-edges (0-4, 1-5, 2-6, 3-7) (-1)
    #   Every node in {0..7} has degree >= 4 (>= 3)!
    # - 2-core-only ring: nodes {8, 9} forming triangle (0, 8, 9) -> deg(8)=2, deg(9)=2 -> in 2-core, peeled from 3-core!
    # - 1-core leaf: node 10 attached only to 8 -> deg(10)=1 -> peeled from both 2-core and 3-core!
    edges: list[tuple[int, int, int, float]] = []
    for clique in ([0, 1, 2, 3], [4, 5, 6, 7]):
        for i in range(len(clique)):
            for j in range(i + 1, len(clique)):
                edges.append((clique[i], clique[j], 1, 1.5))
    for u, v in [(0, 4), (1, 5), (2, 6), (3, 7)]:
        edges.append((u, v, -1, 1.5))
    # 2-core triangle (0, 8, 9)
    edges.extend([(0, 8, 1, 1.0), (8, 9, 1, 1.0), (0, 9, 1, 1.0)])
    # 1-core leaf (8, 10)
    edges.append((8, 10, -1, 1.0))

    eu = np.array([e[0] for e in edges], dtype=np.int64)
    ev = np.array([e[1] for e in edges], dtype=np.int64)
    es = np.array([e[2] for e in edges], dtype=np.int8)
    ew = np.array([e[3] for e in edges], dtype=np.float64)

    core2 = _extract_k_core_subgraph(11, eu, ev, es, ew, k=2, q_n_perm=19, seed=42)
    assert core2["num_nodes"] == 10  # {0..9}, leaf 10 peeled
    assert core2["num_edges"] == len(edges) - 1
    assert -1.0 <= core2["gomez_q_signed"] <= 1.0
    assert core2["gomez_q_signed"] > 0.3
    assert np.isfinite(core2["null_mean"]) and np.isfinite(core2["z_score"])
    assert 0.0 < core2["p_value"] <= 1.0

    core3 = _extract_k_core_subgraph(11, eu, ev, es, ew, k=3, q_n_perm=19, seed=42)
    assert core3["num_nodes"] == 8  # {0..7}, ring {8,9} and leaf 10 peeled
    assert core3["num_edges"] == 16  # 6 + 6 + 4
    assert core3["gomez_q_signed"] > 0.4
    assert core3["q_signed_null_perms"] == 19

    core_empty = _extract_k_core_subgraph(11, eu, ev, es, ew, k=10, q_n_perm=19, seed=42)
    assert core_empty["num_nodes"] == 0
    assert core_empty["num_edges"] == 0
    assert core_empty["gomez_q_signed"] == 0.0
    assert core_empty["p_value"] == 1.0

    # Integration with compute_macro_signed_network_stats (existing keys untouched + k_core_polarization added)
    ds_dir = tmp_path / "kcore_corpus"
    _write_synthetic_polarized_corpus(ds_dir, add_unseen_future_user=False)
    stats = compute_macro_signed_network_stats(ds_dir, num_null_perms=10, num_q_null_perms=9, seed=42)
    assert "k_core_polarization" in stats
    assert set(stats["k_core_polarization"].keys()) == {"2-core", "3-core"}
    assert stats["k_core_polarization"]["2-core"]["num_nodes"] == 8
    assert stats["k_core_polarization"]["3-core"]["num_nodes"] == 8
    assert stats["structural_balance"]["balanced_ratio"] == 1.0
    assert stats["polarization"]["signed_modularity"] > 0.0

    # Sparse insufficient graph still includes empty k_core_polarization
    sparse = compute_signed_network_stats_from_interactions(
        [{"src_user": "a", "dst_user": "b", "s_uv": 0.8, "h_uv": 0.0, "cascade_id": "t1"}]
    )
    assert sparse["insufficient_graph"] is True
    assert sparse["k_core_polarization"]["2-core"]["num_nodes"] == 0


def test_prepare_en_debate_deleted_bridges_and_interim_fallback(tmp_path: Path) -> None:
    # 1. Raw JSONL mode: 3 threads with >= 25 replies and depth >= 3, including:
    #    - deleted intermediate parent with living child -> MUST become neutral bridge node
    #    - deleted leaf comment -> MUST NOT become a bridge node
    raw_path = tmp_path / "en_debate_raw.jsonl"
    interim_dir = tmp_path / "interim"
    out_raw = tmp_path / "processed_raw"

    threads_lines: list[str] = []
    base_ts = 1_780_000_000.0
    distinct_topics = [
        ("Carbon tax policy vs renewable subsidies", "Grid storage economics and emissions caps."),
        ("Quantum error correction surface codes", "Cryogenic qubit coherence and fault tolerance."),
        ("High speed rail zoning around transit hubs", "Commuter rail density and municipal housing."),
    ]
    for t_i, (t_title, t_body) in enumerate(distinct_topics):
        pid = f"post_{t_i}"
        t_root = base_ts + t_i * 40 * 86400.0
        post = {
            "id": pid,
            "name": f"t3_{pid}",
            "title": t_title,
            "selftext": t_body,
            "author": f"root_user_{t_i}",
            "subreddit": "changemyview",
            "created_utc": t_root,
            "is_self": True,
        }
        comments: list[dict[str, Any]] = [
            # Deleted intermediate parent at depth 1
            {
                "id": f"c_{t_i}_del_mid",
                "fullname": f"t1_c_{t_i}_del_mid",
                "link_id": f"t3_{pid}",
                "parent_id": f"t3_{pid}",
                "author_hash": None,
                "author_is_bot": False,
                "text": "[deleted]",
                "created_utc": t_root + 60.0,
            },
            # Living child of deleted intermediate parent (depth 2)
            {
                "id": f"c_{t_i}_child1",
                "fullname": f"t1_c_{t_i}_child1",
                "link_id": f"t3_{pid}",
                "parent_id": f"t1_c_{t_i}_del_mid",
                "author_hash": f"u_{t_i}_a",
                "author_is_bot": False,
                "text": "I disagree with the deleted comment above.",
                "created_utc": t_root + 120.0,
            },
            # Grandchild (depth 3)
            {
                "id": f"c_{t_i}_child2",
                "fullname": f"t1_c_{t_i}_child2",
                "link_id": f"t3_{pid}",
                "parent_id": f"t1_c_{t_i}_child1",
                "author_hash": f"u_{t_i}_b",
                "author_is_bot": False,
                "text": "Good counterpoint on depth 3.",
                "created_utc": t_root + 180.0,
            },
            # Deleted leaf comment -> should be pruned, NOT turned into a bridge
            {
                "id": f"c_{t_i}_del_leaf",
                "fullname": f"t1_c_{t_i}_del_leaf",
                "link_id": f"t3_{pid}",
                "parent_id": f"t3_{pid}",
                "author_hash": None,
                "author_is_bot": False,
                "text": "[removed]",
                "created_utc": t_root + 200.0,
            },
        ]
        for r_i in range(25):
            comments.append(
                {
                    "id": f"c_{t_i}_r_{r_i}",
                    "fullname": f"t1_c_{t_i}_r_{r_i}",
                    "link_id": f"t3_{pid}",
                    "parent_id": f"t3_{pid}",
                    "author_hash": f"u_{t_i}_{r_i % 5}",
                    "author_is_bot": False,
                    "text": f"Substantive argument number {r_i} in thread {t_i}.",
                    "created_utc": t_root + 300.0 + r_i * 30.0,
                }
            )
        threads_lines.append(json.dumps({"post": post, "comments": comments}))
    raw_path.write_text("\n".join(threads_lines) + "\n", encoding="utf-8")

    summary = prepare_en_debate(
        interim_dir=interim_dir,
        output_dir=out_raw,
        raw_jsonl=raw_path,
        min_total_replies=25,
        min_depth=3,
        seed=42,
    )
    assert summary["source_mode"] == "raw_jsonl_with_deleted_bridges"
    assert summary["num_cascades"] == 3
    assert summary["bridge_nodes_inserted"] == 3  # 1 per cascade (leaf removed is NOT bridged)
    assert summary["relinked_edges_remaining"] == 0

    ntbl, etbl = load_cascade_parquet(out_raw, validate=True)
    validate_cascade_contract(ntbl, etbl, raise_on_error=True)
    nodes_list = ntbl.to_pylist()
    bridge_nodes = [n for n in nodes_list if n["text"] == DELETED_BRIDGE_TEXT]
    assert len(bridge_nodes) == 3
    for bn in bridge_nodes:
        assert bn["user_id_hash"] == ""
        assert bn["is_root"] is False
    assert not any("del_leaf" in n["node_id"] for n in nodes_list)

    splits = load_topic_splits_json(out_raw / "topic_splits.json")
    assert splits["train"].isdisjoint(splits["val"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["val"].isdisjoint(splits["test"])

    # 2. Interim-only fallback mode (no raw JSONL, with crawl_ckpt relinked metadata)
    ts0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    ts1 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    interim_fb = tmp_path / "interim_fb"
    in_nodes = pa.Table.from_pylist(
        [
            {"node_id": f"en_p{k}_r", "cascade_id": f"en_p{k}", "topic_id": f"t_{k}", "parent_id": None, "is_root": True, "text": f"Root {k}", "created_at_utc": ts0, "lang": "en", "source_dataset": "test", "user_id_hash": f"u{k}", "rumor_label": None}
            for k in range(3)
        ]
        + [
            {"node_id": f"en_p{k}_c", "cascade_id": f"en_p{k}", "topic_id": f"t_{k}", "parent_id": f"en_p{k}_r", "is_root": False, "text": f"Child {k}", "created_at_utc": ts1, "lang": "en", "source_dataset": "test", "user_id_hash": f"v{k}", "rumor_label": None}
            for k in range(3)
        ],
        schema=NODES_ARROW_SCHEMA,
    )
    in_edges = pa.Table.from_pylist(
        [
            {"edge_id": f"e_{k}", "cascade_id": f"en_p{k}", "source_id": f"en_p{k}_r", "target_id": f"en_p{k}_c", "created_at_utc": ts1, "time_delay_sec": 300.0, "edge_type": "reply"}
            for k in range(3)
        ],
        schema=EDGES_ARROW_SCHEMA,
    )
    save_cascade_parquet(in_nodes, in_edges, interim_fb, validate=True)
    # Mark cascade 0's edge as relinked across a deleted parent in crawl_ckpt.jsonl
    (interim_fb / "crawl_ckpt.jsonl").write_text(
        json.dumps(
            {
                "post_id": "p0",
                "stats": {
                    "junk_filter_stats": {
                        "relinked_edge_metadata": [
                            {
                                "source_id": "en_p0_r",
                                "target_id": "en_p0_c",
                                "chain_reasons": ["deleted_or_removed"],
                                "stance_inversion_risk": True,
                            }
                        ]
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_fb = tmp_path / "processed_fb"
    fb_summary = prepare_en_debate(
        interim_dir=interim_fb,
        output_dir=out_fb,
        raw_jsonl=None,
        min_total_replies=1,
        min_depth=1,
        seed=42,
    )
    assert fb_summary["source_mode"] == "interim_parquet_direct"
    assert fb_summary["bridge_nodes_inserted"] == 1
    nt_fb, et_fb = load_cascade_parquet(out_fb, validate=True)
    validate_cascade_contract(nt_fb, et_fb, raise_on_error=True)
    assert sum(1 for r in nt_fb.to_pylist() if r["text"] == DELETED_BRIDGE_TEXT) == 1


def test_real_packaged_en_debate_corpus_if_present() -> None:
    proc_dir = Path("data/processed/en_debate")
    if not (proc_dir / "nodes.parquet").is_file():
        pytest.skip("data/processed/en_debate not present")
    ntbl, etbl = load_cascade_parquet(proc_dir, validate=True)
    validate_cascade_contract(ntbl, etbl, raise_on_error=True)
    splits = load_topic_splits_json(proc_dir / "topic_splits.json")
    assert splits["train"] and splits["val"] and splits["test"]
    assert splits["train"].isdisjoint(splits["val"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["val"].isdisjoint(splits["test"])
    bridges = [r for r in ntbl.to_pylist() if r["text"] == DELETED_BRIDGE_TEXT]
    assert len(bridges) > 0
    assert all(r["user_id_hash"] == "" and r["is_root"] is False for r in bridges)


def test_macro_signed_network_stats_respects_prefer_teacher_flag(tmp_path: Path) -> None:
    ds_dir = tmp_path / "prefer_teacher_ds"
    _write_synthetic_polarized_corpus(ds_dir, add_unseen_future_user=False)
    feats_path = ds_dir / "nlp_features.pt"
    feats = torch.load(feats_path, map_location="cpu", weights_only=False)
    student_stance = {str(k): float(v) for k, v in (feats.get("edge_stance") or {}).items()}
    assert student_stance, "Synthetic corpus must populate student edge_stance"
    # Flip teacher signs relative to student signs to verify zero silent fallback.
    feats["teacher_edge_stance"] = {k: -v for k, v in student_stance.items()}
    torch.save(feats, feats_path)

    stats_teacher = compute_macro_signed_network_stats(
        ds_dir,
        num_null_perms=5,
        num_q_null_perms=5,
        seed=42,
        prefer_teacher=True,
    )
    stats_student = compute_macro_signed_network_stats(
        ds_dir,
        num_null_perms=5,
        num_q_null_perms=5,
        seed=42,
        prefer_teacher=False,
    )
    assert stats_teacher["edge_label_source"] == "teacher"
    assert stats_student["edge_label_source"] == "student"
    assert stats_teacher["pos_interactions"] == stats_student["neg_interactions"]
    assert stats_teacher["neg_interactions"] == stats_student["pos_interactions"]
    assert stats_student["pos_interactions"] != stats_teacher["pos_interactions"]
