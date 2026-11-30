"""CPU-only readiness tests for V2 checkpoint loading, TrueType PDF fonts, and dual-human IAA prep/merge."""

from __future__ import annotations

import csv
import importlib
from pathlib import Path
from typing import Any

import matplotlib
import pytest
import torch

from scripts import demo_web_app, predict_live_thread
from scripts.prepare_dual_human_audit import (
    AUDIT_CSV_FILES,
    MACHINE_KEY_FILES,
    merge_blind_workspaces,
    prepare_blind_workspaces,
)
from src.models.sbi_fagat import SBiFAGAT, load_sbifagat_from_checkpoint_payload


def _save_sbifagat_ckpt(
    path: Path,
    *,
    use_tabular_anchor: bool,
    use_tier2_prior: bool = False,
    include_flags_in_cfg: bool = True,
) -> Path:
    model = SBiFAGAT(
        in_dim=770,
        hidden_dim=16,
        edge_dim=2,
        num_rumor_classes=4,
        use_cascade_stats=True,
        predict_uncertainty=False,
        use_polar_persistence_anchor=True,
        use_tabular_anchor=use_tabular_anchor,
        use_tier2_prior=use_tier2_prior,
    )
    cfg: dict[str, Any] = {
        "hidden_dim": 16,
        "edge_dim": 2,
        "eps": 0.5,
        "dropout": 0.1,
        "use_cascade_stats": True,
        "predict_uncertainty": False,
        "use_polar_persistence_anchor": True,
    }
    if include_flags_in_cfg:
        cfg["use_tabular_anchor"] = use_tabular_anchor
        cfg["use_tier2_prior"] = use_tier2_prior
    torch.save(
        {
            "config": cfg,
            "model_state_dict": model.state_dict(),
            "in_dim": 770,
            "num_rumor_classes": 4,
        },
        path,
    )
    return path


@pytest.mark.parametrize(
    ("use_tab", "use_t2", "include_cfg"),
    [
        (False, False, True),
        (True, False, True),
        (True, False, False),
        (True, True, True),
        (True, True, False),
    ],
)
def test_load_sbifagat_from_checkpoint_payload_roundtrip(
    tmp_path: Path, use_tab: bool, use_t2: bool, include_cfg: bool
) -> None:
    ckpt = _save_sbifagat_ckpt(
        tmp_path / "ckpt.pt",
        use_tabular_anchor=use_tab,
        use_tier2_prior=use_t2,
        include_flags_in_cfg=include_cfg,
    )
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    loaded = load_sbifagat_from_checkpoint_payload(payload)
    assert loaded.use_tabular_anchor is use_tab
    assert loaded.use_tier2_prior is use_t2


def test_demo_backend_loads_v2_anchor_ckpt_and_reports_corrupt_loudly(tmp_path: Path) -> None:
    v2_ckpt = _save_sbifagat_ckpt(
        tmp_path / "best_sbifagat_vn_v2.pt",
        use_tabular_anchor=True,
        use_tier2_prior=False,
    )
    backend = demo_web_app.DemoBackend(
        data_dir=tmp_path / "missing_data",
        ckpt_path=v2_ckpt,
        ce_dir=tmp_path / "missing_ce",
        preload=False,
    )
    try:
        assert backend._gnn_ckpt_loaded is True
        assert backend._gnn_load_error is None
        assert backend._gnn_model is not None
        assert backend._gnn_model.use_tabular_anchor is True
        health = backend.get_health()
        assert health["gnn_checkpoint_loaded"] is True
        assert health["gnn_load_error"] is None
    finally:
        backend.close()

    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"not a valid torch checkpoint")
    bad_backend = demo_web_app.DemoBackend(
        data_dir=tmp_path / "missing_data",
        ckpt_path=bad_ckpt,
        ce_dir=tmp_path / "missing_ce",
        preload=False,
    )
    try:
        assert bad_backend._gnn_ckpt_loaded is False
        assert bad_backend._gnn_load_error is not None
        assert bad_backend.get_health()["gnn_load_error"] == bad_backend._gnn_load_error
    finally:
        bad_backend.close()


def test_predict_live_cascade_loads_v2_anchor_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v2_ckpt = _save_sbifagat_ckpt(
        tmp_path / "best_sbifagat_vn_v2.pt",
        use_tabular_anchor=True,
        use_tier2_prior=False,
    )
    monkeypatch.setattr(
        predict_live_thread,
        "_resolve_nlp_backends",
        lambda **kwargs: (None, None, None, None, False, "heuristic_hash_sandbox"),
    )
    raw_post, raw_comments = predict_live_thread._make_demo_offline_thread()
    post = dict(raw_post)
    post["id"] = "t_v2_live"
    comments = []
    for c in raw_comments:
        item = dict(c)
        item["link_id"] = "t3_t_v2_live"
        if item["parent_id"] == "t3_demo_vn_live01":
            item["parent_id"] = "t3_t_v2_live"
        comments.append(item)
    out = predict_live_thread.predict_live_cascade(
        post,
        comments,
        k_horizon=20,
        gnn_ckpt=v2_ckpt,
        topic_backend="lexical",
        allow_untrained=False,
        is_demo=False,
    )
    assert out["checkpoint_loaded"] is True
    assert "predicted_total_replies" in out


def test_matplotlib_truetype_fonttype_42_configured() -> None:
    for mod_name in (
        "src.data.user_network",
        "scripts.eval_large_post_topic",
        "scripts.eval_uncertainty_abstention",
    ):
        importlib.import_module(mod_name)
        assert matplotlib.rcParams["pdf.fonttype"] == 42
        assert matplotlib.rcParams["ps.fonttype"] == 42


def _write_mini_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_prepare_and_merge_dual_human_audit_fail_fast(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    bak_dir = tmp_path / "backup"
    a1_dir = tmp_path / "audit_a1"
    a2_dir = tmp_path / "audit_a2"
    out_dir = tmp_path / "merged"

    pair_cols = [
        "sample_id",
        "cascade_id",
        "edge_id",
        "root_text",
        "grandparent_text",
        "parent_text",
        "reply_text",
        "annotator_1_stance",
        "annotator_2_stance",
        "annotator_1_hostility",
        "annotator_2_hostility",
        "annotator_1_uncertain",
        "annotator_2_uncertain",
        "annotator_1_notes",
        "annotator_2_notes",
        "gold_notes",
        "gold_adjudicated_stance",
        "gold_adjudicated_hostility",
    ]
    tree_cols = [
        "sample_id",
        "cascade_id",
        "topic_id",
        "target_window",
        "num_replies",
        "num_target_replies",
        "root_text",
        "sample_replies",
        "sample_replies_json",
        "annotator_1_polar_grade",
        "annotator_2_polar_grade",
        "gold_adjudicated_polar_grade",
        "annotator_1_uncertain",
        "annotator_2_uncertain",
        "annotator_1_notes",
        "annotator_2_notes",
        "gold_notes",
    ]
    for fname in ("pilot_calibration_vi_20.csv", "human_audit_vi_120.csv"):
        _write_mini_csv(
            src_dir / fname,
            pair_cols,
            [
                {
                    "sample_id": "p1",
                    "cascade_id": "c1",
                    "edge_id": "e1",
                    "root_text": "R",
                    "grandparent_text": "",
                    "parent_text": "P1",
                    "reply_text": "V1",
                    "gold_notes": "old_note",
                    "gold_adjudicated_stance": "support",
                    "gold_adjudicated_hostility": "clean",
                },
                {
                    "sample_id": "p2",
                    "cascade_id": "c2",
                    "edge_id": "e2",
                    "root_text": "R",
                    "grandparent_text": "",
                    "parent_text": "P2",
                    "reply_text": "V2",
                    "gold_notes": "old_note_2",
                    "gold_adjudicated_stance": "oppose",
                    "gold_adjudicated_hostility": "uncivil",
                },
            ],
        )
    _write_mini_csv(
        src_dir / "human_audit_vn_30_trees.csv",
        tree_cols,
        [
            {
                "sample_id": "t1",
                "cascade_id": "c1",
                "topic_id": "top1",
                "target_window": "future_only",
                "num_replies": "30",
                "num_target_replies": "10",
                "root_text": "R1",
                "sample_replies": "S1",
                "sample_replies_json": "[]",
                "gold_adjudicated_polar_grade": "2",
                "gold_notes": "old_tree_1",
            },
            {
                "sample_id": "t2",
                "cascade_id": "c2",
                "topic_id": "top2",
                "target_window": "future_only",
                "num_replies": "35",
                "num_target_replies": "15",
                "root_text": "R2",
                "sample_replies": "S2",
                "sample_replies_json": "[]",
                "gold_adjudicated_polar_grade": "3",
                "gold_notes": "old_tree_2",
            },
        ],
    )
    for mk in MACHINE_KEY_FILES:
        (src_dir / mk).write_text("sample_id,s_uv\np1,0.5\n", encoding="utf-8")

    prepare_blind_workspaces(
        src_dir=src_dir,
        backup_dir=bak_dir,
        a1_dir=a1_dir,
        a2_dir=a2_dir,
        out_dir=out_dir,
        instructions_path=tmp_path / "README_DUAL_AUDIT_INSTRUCTIONS.md",
    )

    # Machine keys stay out of blind dirs, original src_dir untouched
    for mk in MACHINE_KEY_FILES:
        assert (bak_dir / mk).is_file()
        assert not (a1_dir / mk).exists()
        assert not (a2_dir / mk).exists()
    assert _read_csv_rows(src_dir / "human_audit_vi_120.csv")[0]["gold_adjudicated_stance"] == "support"

    # Blind copies must have all gold & annotator fields cleared
    for fname in AUDIT_CSV_FILES:
        for d in (a1_dir, a2_dir):
            for r in _read_csv_rows(d / fname):
                for k, v in r.items():
                    if k.startswith(("annotator_1_", "annotator_2_", "gold_adjudicated_")) or k == "gold_notes":
                        assert v == ""

    # Populate A1 & A2 with unanimous rows + disagreements (including |v1 - v2| == 1 on trees)
    for fname in ("pilot_calibration_vi_20.csv", "human_audit_vi_120.csv"):
        r1 = _read_csv_rows(a1_dir / fname)
        r2 = _read_csv_rows(a2_dir / fname)
        r1[0]["annotator_1_stance"], r1[0]["annotator_1_hostility"] = "support", "clean"
        r2[0]["annotator_2_stance"], r2[0]["annotator_2_hostility"] = "support", "clean"
        r1[1]["annotator_1_stance"], r1[1]["annotator_1_hostility"] = "support", "uncivil"
        r2[1]["annotator_2_stance"], r2[1]["annotator_2_hostility"] = "oppose", "clean"
        _write_mini_csv(a1_dir / fname, pair_cols, r1)
        _write_mini_csv(a2_dir / fname, pair_cols, r2)

    tr1 = _read_csv_rows(a1_dir / "human_audit_vn_30_trees.csv")
    tr2 = _read_csv_rows(a2_dir / "human_audit_vn_30_trees.csv")
    tr1[0]["annotator_1_polar_grade"] = "2"
    tr2[0]["annotator_2_polar_grade"] = "2"
    tr1[1]["annotator_1_polar_grade"] = "2"
    tr2[1]["annotator_2_polar_grade"] = "3"  # |v1 - v2| == 1 MUST stay blank for adjudication!
    _write_mini_csv(a1_dir / "human_audit_vn_30_trees.csv", tree_cols, tr1)
    _write_mini_csv(a2_dir / "human_audit_vn_30_trees.csv", tree_cols, tr2)

    report = merge_blind_workspaces(
        src_dir=src_dir,
        a1_dir=a1_dir,
        a2_dir=a2_dir,
        out_dir=out_dir,
        summary_json=tmp_path / "summary.json",
        require_complete=False,
    )
    assert report["total_unresolved_disagreements"] == 5  # 2+2 pair tasks + 1 tree task

    merged_pairs = _read_csv_rows(out_dir / "human_audit_vi_120.csv")
    assert merged_pairs[0]["gold_adjudicated_stance"] == "support"
    assert merged_pairs[0]["gold_adjudicated_hostility"] == "clean"
    assert merged_pairs[1]["gold_adjudicated_stance"] == ""
    assert merged_pairs[1]["gold_adjudicated_hostility"] == ""

    merged_trees = _read_csv_rows(out_dir / "human_audit_vn_30_trees.csv")
    assert len(merged_trees) == 2
    assert merged_trees[0]["gold_adjudicated_polar_grade"] == "2"
    assert merged_trees[1]["gold_adjudicated_polar_grade"] == ""

    with pytest.raises(SystemExit) as exc_info:
        merge_blind_workspaces(
            src_dir=src_dir,
            a1_dir=a1_dir,
            a2_dir=a2_dir,
            out_dir=out_dir,
            require_complete=True,
        )
    assert exc_info.value.code == 2
