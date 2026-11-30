"""Fairness, anchoring, ablation isolation, and trainer per-task selection tests for Tier 1 v2."""

from __future__ import annotations

import argparse
import inspect
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from src.data.pyg_dataset import CascadeData
from src.models.baselines import BiEdgeGATv2, EdgeGATv2, FAGCNBaseline, MultiTaskHead
from src.models.sbi_fagat import SBiFAGAT, StanceGuidedFAConv
from src.models.sota_cascades import FriedkinJohnsenGNN
from src.training.trainer import (
    _apply_val_affine_calibration,
    _fit_ridge_shrunk_affine,
    train_and_evaluate_single_seed,
)
from src.utils.seed import seed_everything


def _make_cascade_batch(
    num_graphs: int = 16,
    *,
    seed: int = 123,
    scale_col0: float = 1.0,
) -> list[CascadeData]:
    rng = np.random.default_rng(seed)
    items: list[CascadeData] = []
    for i in range(num_graphs):
        stats = rng.uniform(0.0, 1.0, size=(8,)).astype(np.float32)
        stats[0] *= scale_col0
        ep = float(np.clip(0.15 + 0.70 * stats[7], 0.05, 0.95))
        y_size = float(0.9 + 1.5 * (stats[0] / max(scale_col0, 1e-6)) + 0.8 * stats[1])
        y_polar = float(np.clip(0.10 + 0.60 * ep + 0.20 * stats[2], 0.03, 0.97))

        ei_td = torch.tensor([[0, 0, 1], [1, 2, 3]], dtype=torch.long)
        ei_bu = ei_td[[1, 0]]
        ea = torch.tensor(
            [[0.85, 0.10], [-0.75, 0.65], [0.40, 0.15]],
            dtype=torch.float32,
        )
        torch.manual_seed(seed + i)
        x = torch.randn((4, 770), dtype=torch.float32) * 0.15
        items.append(
            CascadeData(
                x=x,
                struct_x=torch.rand((4, 10), dtype=torch.float32) * 0.2,
                edge_index=ei_td,
                edge_index_td=ei_td,
                edge_index_bu=ei_bu,
                edge_attr=ea,
                edge_stance=ea[:, 0:1],
                cascade_stats=torch.from_numpy(stats).unsqueeze(0),
                early_y_polar=torch.tensor([ep], dtype=torch.float32),
                root_index=torch.tensor([0], dtype=torch.long),
                y_size=torch.tensor([y_size], dtype=torch.float32),
                y_polar=torch.tensor([y_polar], dtype=torch.float32),
                y_rumor=torch.tensor([i % 4], dtype=torch.long),
                cascade_id=f"fair_c{i}",
                topic_id=f"fair_t{i}",
            )
        )
    return items


def test_multitask_head_polar_uses_cascade_stats_and_linear_loocv_anchor() -> None:
    seed_everything(7)
    head = MultiTaskHead(
        in_dim=16,
        hidden_dim=16,
        num_rumor_classes=4,
        dropout=0.0,
        cascade_feat_dim=8,
        use_polar_persistence_anchor=True,
        use_tabular_anchor=True,
    )
    assert head.polar_head[0].in_features == 16
    assert head.size_head[0].in_features > 16

    # Without anchor fitted, polar_head remains decoupled from cascade_stats (V1 invariance contract)
    head.eval()
    g = torch.zeros((2, 16), dtype=torch.float32)
    n = torch.zeros((4, 8), dtype=torch.float32)
    s1 = torch.zeros((2, 8), dtype=torch.float32)
    s2 = torch.ones((2, 8), dtype=torch.float32) * 3.0
    o1 = head(g, n, cascade_stats=s1)
    o2 = head(g, n, cascade_stats=s2)
    assert torch.allclose(o1["y_polar_pred"], o2["y_polar_pred"])

    # Fit tabular anchor with heterogeneous column scales + linear-space LOOCV
    rng = np.random.default_rng(99)
    n_tr = 30
    stats_tr = rng.uniform(0.0, 1.0, size=(n_tr, 8)).astype(np.float32)
    stats_tr[:, 0] *= 500.0
    ep_tr = np.clip(0.1 + 0.8 * stats_tr[:, 7], 0.02, 0.98).astype(np.float32)
    ys_tr = (1.0 + 2.0 * (stats_tr[:, 0] / 500.0) + 0.5 * stats_tr[:, 1]).astype(np.float32)
    yp_tr = np.clip(0.15 + 0.7 * ep_tr, 0.02, 0.98).astype(np.float32)

    head.fit_tabular_anchor(stats_tr, ep_tr, ys_tr, yp_tr, use_early_polar=True)
    assert bool(head.anchor_fitted.item()) is True
    assert bool(head.anchor_use_early_polar.item()) is True
    assert float(head.anchor_size_std[0].item()) > 50.0
    assert torch.isfinite(head.anchor_polar_w).all()

    g_tr = torch.zeros((n_tr, 16), dtype=torch.float32)
    n_tr_t = torch.zeros((n_tr, 8), dtype=torch.float32)
    out_fit = head(
        g_tr,
        n_tr_t,
        cascade_stats=torch.from_numpy(stats_tr),
        early_y_polar=torch.from_numpy(ep_tr),
    )
    assert float((out_fit["y_polar_pred"] - torch.from_numpy(yp_tr)).abs().mean().item()) < 0.08

    # When use_early_polar=False, early_y_polar perturbations are ignored
    head.fit_tabular_anchor(stats_tr, ep_tr, ys_tr, yp_tr, use_early_polar=False)
    assert bool(head.anchor_use_early_polar.item()) is False
    out_ep_a = head(
        g_tr[:4],
        n_tr_t[:4],
        cascade_stats=torch.from_numpy(stats_tr[:4]),
        early_y_polar=torch.zeros(4),
    )
    out_ep_b = head(
        g_tr[:4],
        n_tr_t[:4],
        cascade_stats=torch.from_numpy(stats_tr[:4]),
        early_y_polar=torch.ones(4),
    )
    assert torch.allclose(out_ep_a["y_polar_pred"], out_ep_b["y_polar_pred"])


def test_baseline_anchor_parity_and_sbifagat_ablation_and_stance_prior() -> None:
    ds = _make_cascade_batch(num_graphs=8, seed=11)
    batch = Batch.from_data_list(ds)

    for cls in (EdgeGATv2, BiEdgeGATv2, FAGCNBaseline, FriedkinJohnsenGNN):
        kwargs = {"edge_dim": 2} if cls is not FAGCNBaseline else {}
        mdl = cls(
            in_dim=770,
            hidden_dim=16,
            use_cascade_stats=True,
            use_tabular_anchor=True,
            **kwargs,
        )
        assert mdl.use_tabular_anchor is True
        assert mdl.head.use_tabular_anchor is True
        stats_np = np.concatenate([d.cascade_stats.numpy() for d in ds], axis=0)
        ep_np = np.asarray([float(d.early_y_polar.item()) for d in ds], dtype=np.float32)
        ys_np = np.asarray([float(d.y_size.item()) for d in ds], dtype=np.float32)
        yp_np = np.asarray([float(d.y_polar.item()) for d in ds], dtype=np.float32)
        mdl.head.fit_tabular_anchor(stats_np, ep_np, ys_np, yp_np)
        assert bool(mdl.head.anchor_fitted.item()) is True
        out = mdl(batch)
        assert out["y_size_pred"].shape == (8,)
        assert out["y_polar_pred"].shape == (8,)
        assert torch.isfinite(out["y_size_pred"]).all()
        assert torch.isfinite(out["y_polar_pred"]).all()

    # StanceGuidedFAConv stance attention weight (att[:, 2*hidden_dim]) starts at 0.2 and responds to s_uv
    conv = StanceGuidedFAConv(hidden_dim=16, edge_dim=2, dropout=0.0)
    assert float(conv.att[0, 2 * conv.hidden_dim].item()) == pytest.approx(0.2)
    with torch.no_grad():
        conv.att[:, : 2 * conv.hidden_dim].zero_()
        conv.att[:, 2 * conv.hidden_dim + 1 :].zero_()
        conv.cos_weight.zero_()
        conv.edge_mlp[2].weight.zero_()
        conv.edge_mlp[2].bias.zero_()
    h = torch.randn(4, 16)
    ei = torch.tensor([[0, 0, 1], [1, 2, 3]], dtype=torch.long)
    ea = torch.tensor([[0.9, 0.1], [-0.9, 0.1], [0.0, 0.1]], dtype=torch.float32)
    _, gamma = conv(h, h, h[0:1].expand(4, -1), ei, ea)
    assert torch.allclose(gamma, torch.tanh(0.2 * ea[:, 0]), atol=1e-5)

    # ablate_stance blocks early_y_polar persistence leakage; dual ablation masks semantic stats
    m_st = SBiFAGAT(
        in_dim=770,
        hidden_dim=16,
        edge_dim=2,
        ablate_stance=True,
        use_cascade_stats=True,
        dropout=0.0,
    )
    assert m_st.use_polar_persistence_anchor is True
    assert m_st.head.use_polar_persistence_anchor is False
    assert m_st.mask_semantic_stats is False
    m_st.eval()
    batch_ep_0 = batch.clone()
    batch_ep_0.early_y_polar = torch.zeros_like(batch.early_y_polar)
    batch_ep_1 = batch.clone()
    batch_ep_1.early_y_polar = torch.ones_like(batch.early_y_polar)
    with torch.no_grad():
        assert torch.allclose(m_st(batch_ep_0)["y_polar_pred"], m_st(batch_ep_1)["y_polar_pred"])

    m_both = SBiFAGAT(
        in_dim=770,
        hidden_dim=16,
        edge_dim=2,
        ablate_stance=True,
        ablate_hostility=True,
        use_cascade_stats=True,
        dropout=0.0,
    )
    assert m_both.mask_semantic_stats is True
    assert m_both.head.mask_semantic_stats is True
    assert m_both.head.use_polar_persistence_anchor is False


def test_trainer_per_task_val_best_and_affine_calibration() -> None:
    # 1. Val-only Ridge-shrunk affine calibration: improves mis-scaled predictions, skips noise
    rng = np.random.default_rng(77)
    y_val = np.linspace(0.1, 0.9, 24)
    p_val_scaled = 0.25 * y_val + 0.35 + rng.normal(0.0, 0.02, size=24)
    p_test_scaled = 0.25 * np.array([0.2, 0.5, 0.8]) + 0.35

    a_fit, b_fit = _fit_ridge_shrunk_affine(y_val, p_val_scaled, reg_lambda=1.0)
    assert 1.05 < a_fit < 4.0
    assert math.isfinite(b_fit)
    val_cal, test_cal = _apply_val_affine_calibration(
        y_val, p_val_scaled, p_test_scaled, clip_min=0.0, clip_max=1.0, reg_lambda=1.0
    )
    mse_before = float(np.mean((p_val_scaled - y_val) ** 2))
    mse_after = float(np.mean((val_cal - y_val) ** 2))
    assert mse_after < mse_before
    assert float(test_cal[2]) > float(test_cal[0])

    # Already well-calibrated predictions should NOT be needlessly perturbed (2-fold CV R^2 guard)
    well_cal_val = np.clip(y_val + rng.normal(0.0, 0.03, size=24), 0.0, 1.0)
    well_cal_test = np.array([0.2, 0.5, 0.8])
    val_w, test_w = _apply_val_affine_calibration(
        y_val, well_cal_val, well_cal_test, clip_min=0.0, clip_max=1.0, reg_lambda=1.0
    )
    assert np.allclose(val_w, well_cal_val)
    assert np.allclose(test_w, well_cal_test)

    # 2. Full trainer run with use_per_task_val_best=True on anchored BiEdgeGATv2 & ablated SBiFAGAT
    ds = _make_cascade_batch(num_graphs=28, seed=33)
    tr_l = DataLoader(ds[:12], batch_size=4, shuffle=True)
    va_l = DataLoader(ds[12:20], batch_size=4, shuffle=False)
    te_l = DataLoader(ds[20:28], batch_size=4, shuffle=False)

    mdl_bi, res_bi = train_and_evaluate_single_seed(
        lambda: BiEdgeGATv2(
            in_dim=770,
            hidden_dim=16,
            edge_dim=2,
            use_cascade_stats=True,
            use_tabular_anchor=True,
        ),
        tr_l,
        va_l,
        te_l,
        seed=42,
        epochs=6,
        patience=4,
        use_per_task_val_best=True,
        return_predictions=True,
        device="cpu",
    )
    assert bool(mdl_bi.head.anchor_fitted.item()) is True
    assert bool(mdl_bi.head.anchor_use_early_polar.item()) is True
    assert "_val_metrics" in res_bi and "val_task_loss" in res_bi and "_predictions" in res_bi
    assert math.isfinite(res_bi["r2_size"]) and math.isfinite(res_bi["r2_polar"])

    mdl_abl, res_abl = train_and_evaluate_single_seed(
        lambda: SBiFAGAT(
            in_dim=770,
            hidden_dim=16,
            edge_dim=2,
            ablate_stance=True,
            use_cascade_stats=True,
            use_tabular_anchor=True,
        ),
        tr_l,
        va_l,
        te_l,
        seed=42,
        epochs=6,
        patience=4,
        use_per_task_val_best=True,
        device="cpu",
    )
    assert bool(mdl_abl.head.anchor_fitted.item()) is True
    assert bool(mdl_abl.head.anchor_use_early_polar.item()) is False
    assert "_predictions" not in res_abl
    assert math.isfinite(res_abl["msle"])


def test_scripts_fairness_wiring() -> None:
    import scripts.run_ablation as ra
    import scripts.run_experiments as rexp

    rexp_src = Path(inspect.getsourcefile(rexp) or "").read_text(encoding="utf-8")
    ra_src = Path(inspect.getsourcefile(ra) or "").read_text(encoding="utf-8")

    assert rexp_src.count("use_tabular_anchor=bool(args.use_tabular_anchor)") >= 6
    assert ra_src.count("mask_semantic_stats=True") >= 2
    assert ra_src.count("use_tabular_anchor=use_anchor") >= 13
    assert "use_tier2_prior=use_t2" in ra_src


def test_seed_everything_enables_deterministic_warn_only() -> None:
    seed_everything(42)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled() is True
    assert torch.is_deterministic_algorithms_warn_only_enabled() is True


def test_run_experiments_anchor_control_row_and_reference_model() -> None:
    import scripts.run_experiments as rexp

    args_on = argparse.Namespace(
        eps=0.5,
        dropout=0.1,
        use_tabular_anchor=True,
        skip_sota=False,
        include_tier2_prior=True,
    )
    factories_on = rexp._build_model_factories(
        args_on,
        in_dim=770,
        h_dim=16,
        edge_dim=2,
        num_cls=4,
        use_stats=True,
        use_unc=True,
    )
    keys_on = list(factories_on.keys())
    assert "SBiFAGAT (w/o Anchor)" in factories_on
    assert "SBiFAGAT" in factories_on
    assert "SBiFAGAT + Tier2Prior" in factories_on
    assert keys_on.index("SBiFAGAT (w/o Anchor)") + 1 == keys_on.index("SBiFAGAT")

    m_wo = factories_on["SBiFAGAT (w/o Anchor)"]()
    m_ref = factories_on["SBiFAGAT"]()
    m_t2 = factories_on["SBiFAGAT + Tier2Prior"]()
    m_fagcn = factories_on["FAGCN"]()
    m_fj = factories_on["FriedkinJohnsen"]()
    assert m_wo.use_tabular_anchor is False
    assert m_ref.use_tabular_anchor is True
    assert m_t2.use_tabular_anchor is True and m_t2.use_tier2_prior is True
    assert m_fagcn.use_tabular_anchor is True
    assert m_fj.use_tabular_anchor is True

    args_off = argparse.Namespace(
        eps=0.5,
        dropout=0.1,
        use_tabular_anchor=False,
        skip_sota=False,
        include_tier2_prior=False,
    )
    factories_off = rexp._build_model_factories(
        args_off,
        in_dim=770,
        h_dim=16,
        edge_dim=2,
        num_cls=4,
        use_stats=True,
        use_unc=False,
    )
    assert "SBiFAGAT (w/o Anchor)" not in factories_off
    assert factories_off["FAGCN"]().use_tabular_anchor is False
    assert factories_off["FriedkinJohnsen"]().use_tabular_anchor is False

    # Confirm reference_model="SBiFAGAT" stays invariant regardless of anchor/tier2 flags
    rexp_src = Path(inspect.getsourcefile(rexp) or "").read_text(encoding="utf-8")
    assert 'reference_model="SBiFAGAT"' in rexp_src
    assert '"reference_model": "SBiFAGAT"' in rexp_src
    assert 'result["models"]["SBiFAGAT"]' in rexp_src
