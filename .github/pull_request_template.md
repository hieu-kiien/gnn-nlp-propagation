## Summary
- **Jira Ticket:** `[SBIF-xx]` (link to `https://sbifagat-research.atlassian.net/browse/SBIF-xx`)
- **Pipeline Scope:** V1 2D NLP & GNN / V2 Gate 2–3 (`Single-Token LoRA`/`RoBERTa-large-mnli`, `CausalTGN-Link`, `en_debate`/`vn_v2`, `use_tabular_anchor` fair opt-in) / Docs / Governance

## Five Iron Laws Verification Checklist
- [ ] **No Fake Results:** No synthetic or mock tensors are used in benchmark result tables, `results/*.tex`, or `results/*.json`.
- [ ] **Zero Data Leakage:** Node/edge inputs strictly use root + earliest replies ($K \le 20, N \ge 25$ VN; $K \le 10, N \ge 15$ PHEME Tier 2A), canonical `topic_splits.json`, `edge_source="teacher"` / `--exclude-all-pheme` for LOO, and `--prefer-student` for non-overwritten V2 Tier 2 features.
- [ ] **Verified Citations Only:** Any citation added to `archive/docs_v1/paper/references.bib` or active reports has verified authors, venue, year, and DOI/arXiv ID.
- [ ] **Compute & Reproducibility:** Offline `.pt` separation respected; 5-seed protocol `[42, 100, 2024, 777, 999]` preserved.
- [ ] **Test-Gated & Clean Tree:** `python -m pytest -q` passes 100% and zero `.pt`, `.parquet`, `.zip`, `.secret`, `scratch/`, or `_machine_key.csv` files are staged.
