"""Unit tests for Gate 3 Ridge-Anchored Residual (`SBiFAGAT`) and `CausalTGNLink` integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.models.sbi_fagat import SBiFAGAT
from src.training.trainer import train_and_evaluate_single_seed


def _make_linear_cascade_dataset(num_graphs: int = 24, seed: int = 7) -> list[Data]:
    rng = np.random.default_rng(seed)
    items: list[Data] = []
    for i in range(num_graphs):
        stats = rng.uniform(0.0, 1.0, size=(8,)).astype(np.float32)
        ep = float(np.clip(0.15 + 0.65 * stats[7], 0.03, 0.95))
        y_size = float(0.8 + 1.4 * stats[0] + 0.9 * stats[1] - 0.3 * stats[2])
        y_polar = float(np.clip(0.12 + 0.55 * ep + 0.15 * stats[7], 0.02, 0.96))

        n_nodes = 4
        x = torch.randn((n_nodes, 770), dtype=torch.float32) * 0.1
        ei_td = torch.tensor([[0, 0, 1], [1, 2, 3]], dtype=torch.long)
        ei_bu = ei_td[[1, 0]]
        ea = torch.tensor([[0.7, 0.1], [-0.8, 0.6], [0.5, 0.2]], dtype=torch.float32)
        items.append(
            Data(
                x=x,
                edge_index_td=ei_td,
                edge_index_bu=ei_bu,
                edge_attr=ea,
                root_index=torch.tensor([0], dtype=torch.long),
                cascade_stats=torch.from_numpy(stats).unsqueeze(0),
                early_y_polar=torch.tensor([ep], dtype=torch.float32),
                y_size=torch.tensor([y_size], dtype=torch.float32),
                y_polar=torch.tensor([y_polar], dtype=torch.float32),
                y_rumor=torch.tensor([i % 2], dtype=torch.long),
                y=torch.tensor([i % 2], dtype=torch.long),
            )
        )
    return items


def test_sbifagat_tabular_anchor_fits_train_matches_ridge_and_backprops() -> None:
    ds = _make_linear_cascade_dataset(num_graphs=32, seed=42)
    train_ds = ds[:24]
    test_ds = ds[24:]
    loader = DataLoader(train_ds, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    # Compare Epoch-0 anchored SBiFAGAT against closed-form RidgeBaseline
    model = SBiFAGAT(
        in_dim=770,
        hidden_dim=16,
        edge_dim=2,
        num_rumor_classes=2,
        use_cascade_stats=True,
        predict_uncertainty=False,
        use_tabular_anchor=True,
    )
    stats_np = np.concatenate([d.cascade_stats.numpy() for d in train_ds], axis=0)
    ep_np = np.asarray([float(d.early_y_polar.item()) for d in train_ds], dtype=np.float32)
    ys_np = np.asarray([float(d.y_size.item()) for d in train_ds], dtype=np.float32)
    yp_np = np.asarray([float(d.y_polar.item()) for d in train_ds], dtype=np.float32)
    model.head.fit_tabular_anchor(stats_np, ep_np, ys_np, yp_np, alpha=10.0)
    assert bool(model.head.anchor_fitted.item()) is True

    ridge_size = Ridge(alpha=10.0).fit(stats_np, ys_np)
    test_stats_np = np.concatenate([d.cascade_stats.numpy() for d in test_ds], axis=0)
    ridge_size_pred = torch.from_numpy(ridge_size.predict(test_stats_np)).float()

    model.eval()
    batch = next(iter(test_loader))
    out = model(batch)
    assert out["y_size_pred"].shape == (8,)
    assert out["y_polar_pred"].shape == (8,)
    assert torch.isfinite(out["y_size_pred"]).all() and (out["y_size_pred"] > 0).all()
    assert torch.isfinite(out["y_polar_pred"]).all()
    assert bool((out["y_polar_pred"] >= 0.0).all() and (out["y_polar_pred"] <= 1.0).all())
    # With residual weights near 0 and biases zeroed, anchored prediction tracks Ridge closely
    assert float((out["y_size_pred"] - ridge_size_pred).abs().mean().item()) < 0.25

    # Gradients flow to both ReZero residual scales
    loss = (out["y_size_pred"] - batch.y_size).pow(2).mean() + (out["y_polar_pred"] - batch.y_polar).pow(2).mean()
    loss.backward()
    assert model.head.size_res_scale.grad is not None and torch.isfinite(model.head.size_res_scale.grad)
    assert model.head.polar_res_scale.grad is not None and torch.isfinite(model.head.polar_res_scale.grad)

    # Full trainer integration runs cleanly and remains backward compatible when use_tabular_anchor=False
    trained, metrics = train_and_evaluate_single_seed(
        lambda: SBiFAGAT(
            in_dim=770,
            hidden_dim=16,
            edge_dim=2,
            num_rumor_classes=2,
            use_cascade_stats=True,
            use_tabular_anchor=True,
        ),
        loader,
        test_loader,
        test_loader,
        seed=42,
        epochs=2,
        patience=2,
        device="cpu",
    )
    assert bool(trained.head.anchor_fitted.item()) is True
    assert np.isfinite(metrics["r2_size"]) and np.isfinite(metrics["r2_polar"])

    compat_model = SBiFAGAT(
        in_dim=770,
        hidden_dim=16,
        edge_dim=2,
        num_rumor_classes=2,
        use_cascade_stats=True,
        use_tabular_anchor=False,
    )
    out_compat = compat_model(batch)
    assert out_compat["y_size_pred"].shape == (8,)


def test_qwen_qlora_prompt_and_single_token_logit_slicing() -> None:
    from types import SimpleNamespace
    from scripts.train_qwen_qlora_stance import (
        _extract_single_token_logits,
        format_stance_prompt,
        resolve_abc_token_ids,
        resolve_nli_label_remap,
    )

    p_vi = format_stance_prompt("Chủ đề gốc", "Ý kiến cha", "Đúng quá đi mất!", lang="vi")
    assert p_vi.endswith("Trả lời 1 chữ cái (A/B/C):")
    p_en = format_stance_prompt("Root claim", "Parent post", "I disagree", lang="en")
    assert p_en.endswith("Answer (A/B/C):")

    class _StubTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return {"A": [10], "B": [11], "C": [12]}.get(s, [99])

    abc_ids = resolve_abc_token_ids(_StubTok())
    assert abc_ids == [10, 11, 12]

    # Batch=2 right-padded sequences of active lengths 3 and 5
    input_ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)

    class _DummyCausalLM(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None, use_cache=False):
            del attention_mask, use_cache
            logits = torch.zeros((input_ids.size(0), input_ids.size(1), 20), dtype=torch.float32)
            # Sample 0 ends at index 2 -> pick C (oppose, id=12)
            logits[0, 2, 12] = 6.0
            # Sample 1 ends at index 4 -> pick A (support, id=10)
            logits[1, 4, 10] = 7.0
            return SimpleNamespace(logits=logits)

    sliced = _extract_single_token_logits(_DummyCausalLM(), input_ids, attn_mask, abc_ids)
    assert sliced.shape == (2, 3)
    assert sliced.argmax(dim=-1).tolist() == [2, 0]

    # Verify NLI id2label remapping into canonical [support, neutral, oppose]
    cfg_mnli = SimpleNamespace(id2label={0: "contradiction", 1: "neutral", 2: "entailment"})
    assert resolve_nli_label_remap(cfg_mnli) == [2, 1, 0]


def test_verify_zero_leakage_rows_blocks_val_test_and_audit_overlap(tmp_path: Path) -> None:
    import json
    import pytest
    from scripts.train_qwen_qlora_stance import verify_zero_leakage_rows

    splits_p = tmp_path / "topic_splits.json"
    splits_p.write_text(json.dumps({"train": ["t_tr"], "val": ["t_va"], "test": ["t_te"]}), encoding="utf-8")
    audit_p = tmp_path / "audit.csv"
    audit_p.write_text("edge_id,label\ne_audit,support\n", encoding="utf-8")

    # Clean row passes
    verify_zero_leakage_rows(
        [{"edge_id": "e_clean", "topic_id": "t_tr"}],
        splits_json=splits_p,
        forbidden_audit_csvs=(audit_p,),
    )

    with pytest.raises(ValueError, match="Data leakage"):
        verify_zero_leakage_rows(
            [{"edge_id": "e_clean", "topic_id": "t_te"}],
            splits_json=splits_p,
            forbidden_audit_csvs=(),
        )

    with pytest.raises(ValueError, match="Audit leakage"):
        verify_zero_leakage_rows(
            [{"edge_id": "e_audit", "topic_id": "t_tr"}],
            splits_json=splits_p,
            forbidden_audit_csvs=(audit_p,),
        )


def test_merge_scored_shards_preserves_hostility_and_validates(tmp_path: Path) -> None:
    import json
    from datetime import datetime, timezone
    import pyarrow as pa
    from scripts.train_qwen_qlora_stance import merge_scored_shards_to_feature_bank
    from src.data.schema import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA, save_cascade_parquet
    from src.nlp.extract_features import validate_feature_tensors

    src_dir = tmp_path / "vn"
    dst_dir = tmp_path / "vn_v2"
    ts0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    ts1 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    ts2 = datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc)
    nodes_tbl = pa.Table.from_pylist(
        [
            {"node_id": "r1", "cascade_id": "c1", "topic_id": "t1", "parent_id": None, "user_id_hash": "u0", "created_at_utc": ts0, "text": "Root", "is_root": True, "lang": "vi", "source_dataset": "test", "rumor_label": None},
            {"node_id": "n1", "cascade_id": "c1", "topic_id": "t1", "parent_id": "r1", "user_id_hash": "u1", "created_at_utc": ts1, "text": "Reply 1", "is_root": False, "lang": "vi", "source_dataset": "test", "rumor_label": None},
            {"node_id": "n2", "cascade_id": "c1", "topic_id": "t1", "parent_id": "n1", "user_id_hash": "u2", "created_at_utc": ts2, "text": "Reply 2", "is_root": False, "lang": "vi", "source_dataset": "test", "rumor_label": None},
        ],
        schema=NODES_ARROW_SCHEMA,
    )
    edges_tbl = pa.Table.from_pylist(
        [
            {"edge_id": "e1", "cascade_id": "c1", "source_id": "r1", "target_id": "n1", "created_at_utc": ts1, "time_delay_sec": 300.0, "edge_type": "reply"},
            {"edge_id": "e2", "cascade_id": "c1", "source_id": "n1", "target_id": "n2", "created_at_utc": ts2, "time_delay_sec": 300.0, "edge_type": "reply"},
        ],
        schema=EDGES_ARROW_SCHEMA,
    )
    save_cascade_parquet(nodes_tbl, edges_tbl, output_dir=src_dir, validate=True)
    (src_dir / "topic_splits.json").write_text(json.dumps({"train": ["t1"], "val": [], "test": []}), encoding="utf-8")

    orig_emb = torch.randn((3, 768), dtype=torch.float32)
    orig_ea = torch.tensor([[0.1, 0.77], [-0.2, 0.13]], dtype=torch.float32)
    torch.save(
        {
            "dataset": "vn",
            "lang": "vi",
            "edge_dim": 2,
            "node_embeddings": orig_emb,
            "node_id_to_idx": {"r1": 0, "n1": 1, "n2": 2},
            "edge_attr": orig_ea,
            "edge_id_to_idx": {"e1": 0, "e2": 1},
        },
        src_dir / "nlp_features.pt",
    )

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    torch.save({"edge_ids": ["e1"], "indices": [0], "s_uv": [-0.85], "stance_probs": [[0.05, 0.05, 0.90]], "pred_label": ["oppose"]}, shard_dir / "s_0.pt")
    torch.save({"edge_ids": ["e2"], "indices": [1], "s_uv": [0.80], "stance_probs": [[0.85, 0.10, 0.05]], "pred_label": ["support"]}, shard_dir / "s_1.pt")

    summary = merge_scored_shards_to_feature_bank(
        src_dir=src_dir,
        dst_dir=dst_dir,
        shard_glob=str(shard_dir / "s_*.pt"),
    )
    assert summary["num_edges"] == 2
    assert summary["num_shards_merged"] == 2
    v2 = torch.load(dst_dir / "nlp_features.pt", map_location="cpu", weights_only=False)
    validate_feature_tensors(v2)
    # Existing verified hostility column is preserved identically while s_uv & BFS root stance update
    assert torch.allclose(v2["edge_attr"][:, 1], orig_ea[:, 1])
    assert abs(float(v2["edge_attr"][0, 0].item()) - (-0.85)) < 1e-5
    assert v2["node_root_stance"]["n1"] < -0.5
    assert v2["node_root_stance"]["n2"] < -0.5

